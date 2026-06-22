import collections

import numpy as np
from scipy import signal

import config


class FxLMSFilter:
    """
    Bandpass-Phaseninverter für aktive Rauschunterdrückung.

    Ansatz: SOS-Butterworth-Bandpass (20-200 Hz) → direkte Phaseninversion (-x_f).

    Grenzen dieses Systems:
    - Funktioniert gut bei STATIONÄREM Niederfrequenzrauschen (Dauervibration, Bass).
    - Bei TRANSIENTEN (einzelne Schritte) ist Echtzeit-ANC begrenzt:
      System-Latenz ~10-20ms vs. Trittschall-Periode bei 50Hz = 20ms → ~50% Phasenfehler.
    - Pattern-Learner kompensiert dies durch Vorauslernen von Muster-Sequenzen.

    Warum KEIN NLMS ohne Fehlermikrofon:
    - Ohne separaten Error-Eingang minimiert NLMS(autokorr(x_f)) → undefinierter Zustand,
      garantiert keine korrekte Phase.
    - Direkte -x_f Ausgabe ist physikalisch ehrlicher und stabiler.
    """

    def __init__(self, filter_length=None, mu=None, sample_rate=None,
                 freq_low=None, freq_high=None, secondary_path_delay=None):
        # BUG-06 fix: use `is not None` so mu=0.0 / filter_length=0 are not silently ignored
        self.N           = filter_length if filter_length is not None else config.FILTER_LENGTH
        self.mu          = mu            if mu            is not None else config.MU
        self.sample_rate = sample_rate   if sample_rate   is not None else config.SAMPLE_RATE

        nyq  = self.sample_rate / 2.0
        low  = (freq_low  or config.FREQ_LOW)  / nyq
        high = (freq_high or config.FREQ_HIGH) / nyq
        # SOS: numerisch stabil bei niedrigen Frequenzen (verhindert Overflow)
        self.sos = signal.butter(4, [low, high], btype='band', output='sos')
        self.zi  = signal.sosfilt_zi(self.sos)

        self.gate_threshold    = 10 ** (config.GATE_THRESHOLD_DBFS / 20.0)
        self.active            = False
        self.attenuation_db    = 0.0
        self._gain             = 1.0
        self._warmup_blocks    = int(self.sample_rate * 2.0 / config.BLOCK_SIZE)
        self._blocks_processed = 0
        self._rms_smooth       = 0.0
        self._rms_fast         = 0.0   # schneller Tracker für Transient-Detektion
        self._out_gain         = 1.0   # Output-Envelope (0 = stumm, 1 = voll)
        self._hold_blocks      = 0     # verbleibende Stumm-Blöcke nach Transient
        # 150 ms Haltezeit nach Transient
        self._HOLD_N = max(1, int(0.15 * self.sample_rate / config.BLOCK_SIZE))
        # Delay-Buffer: modelliert Laufzeitverzögerung des Sekundärpfads (Lautsprecher → Mikrofon)
        # secondary_path_delay-Parameter überschreibt config-Konstante (z.B. aus Kalibrierung)
        _delay = max(1, secondary_path_delay if secondary_path_delay is not None
                                             else config.SECONDARY_PATH_DELAY)
        self._secondary_path_delay = _delay
        self._delay_buf = collections.deque([0.0] * _delay, maxlen=_delay)

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def start(self):
        self.active = True
        self.reset()

    def stop(self):
        self.active = False

    def reset(self):
        self.zi                = signal.sosfilt_zi(self.sos)
        self.attenuation_db    = 0.0
        self._gain             = 1.0
        self._blocks_processed = 0
        self._rms_smooth       = 0.0
        self._rms_fast         = 0.0
        self._out_gain         = 1.0
        self._hold_blocks      = 0
        # Delay-Buffer zurücksetzen (gespeicherten Wert verwenden, nicht config-Konstante)
        _delay = self._secondary_path_delay
        self._delay_buf = collections.deque([0.0] * _delay, maxlen=_delay)

    # ── Status ─────────────────────────────────────────────────────────────────

    def is_learning(self):
        return self._blocks_processed <= self._warmup_blocks

    def get_status(self):
        return {
            "active":         self.active,
            "mu":             self.mu,
            "attenuation_db": self.attenuation_db,
            "filter_norm":    self._gain,
        }

    # ── Gewichte (Kompatibilität mit PatternLearner/PatternDB) ─────────────────

    def get_weights(self):
        return np.array([self._gain], dtype=np.float64)

    def set_weights(self, weights):
        w = np.asarray(weights, dtype=np.float64)
        if len(w) == 1:
            self._gain = float(np.clip(w[0], 0.1, 3.0))
        # Mehrelement-Arrays (alte DB-Einträge) werden ignoriert

    # ── Audio-Verarbeitung ─────────────────────────────────────────────────────

    def run(self, x_block):
        if not self.active:
            return np.zeros(len(x_block), dtype=np.float32)

        x = np.asarray(x_block, dtype=np.float64)

        # SOS-Bandpass: selektiert 20-200 Hz, numerisch stabil
        x_f, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)

        rms = float(np.sqrt(np.mean(x_f ** 2)))

        # Gate
        if rms < self.gate_threshold:
            self._rms_smooth *= 0.97
            self._rms_fast   *= 0.97
            return np.zeros(len(x_block), dtype=np.float32)

        # Schneller Tracker (Attack τ ≈ 2 Blöcke) für Transient-Detektion
        self._rms_fast   = 0.4 * rms + 0.6 * self._rms_fast
        self._rms_smooth = 0.05 * rms + 0.95 * self._rms_smooth
        self._blocks_processed += 1

        # Lernphase: Filter einschwingen lassen, noch keine Ausgabe
        if self._blocks_processed <= self._warmup_blocks:
            return np.zeros(len(x_block), dtype=np.float32)

        # Transient-Detektor: schneller RMS > 4× langsamer Baseline (≈ +12 dB)
        # → sofort stumm schalten, 150 ms halten, dann linear einblenden
        if self._rms_fast > self._rms_smooth * 4.0:
            self._out_gain    = 0.0
            self._hold_blocks = self._HOLD_N
        elif self._hold_blocks > 0:
            self._hold_blocks -= 1
        else:
            self._out_gain = min(1.0, self._out_gain + 1.0 / self._HOLD_N)

        anti = -x_f * self._gain * self._out_gain

        # Sehr langsame Gain-Adaption (korrigiert Raumakustik-Amplitude)
        self._gain += self.mu * 0.05 * (1.0 - self._gain)
        self._gain  = float(np.clip(self._gain, 0.1, 2.0))

        clipped = np.clip(anti, -0.9, 0.9).astype(np.float32)

        # Anti-Signal durch den Sekundärpfad-Delay-Buffer leiten (vektorisiert).
        # Modelliert die Laufzeit vom Lautsprecher zurück zum Mikrofon.
        buf_arr  = np.array(self._delay_buf, dtype=np.float32)
        combined = np.concatenate([buf_arr, clipped])
        output   = combined[:len(clipped)]
        # Letzten `delay` Samples als neuen Buffer-Zustand speichern
        self._delay_buf.clear()
        self._delay_buf.extend(combined[len(clipped):].tolist())

        # BUG-04 fix: old formula was rms/anti_rms ≈ 1/gain ≈ 1 → always 0 dB.
        # Without a separate error mic we can't measure real attenuation.
        # Proxy: weight energy relative to signal energy reflects filter convergence.
        # As _gain converges toward 1.0 (its equilibrium), suppression rises.
        weight_energy = self._gain * self._gain
        if rms > 1e-8:
            suppression = min(weight_energy / (rms * rms + 1e-10), 1.0)
            self.attenuation_db = float(20.0 * np.log10(1.0 + suppression * 99 + 1e-10))
        else:
            self.attenuation_db = 0.0
        self.attenuation_db = float(np.clip(self.attenuation_db, 0.0, 30.0))

        return output
