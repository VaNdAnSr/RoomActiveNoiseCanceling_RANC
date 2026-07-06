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
                 freq_low=None, freq_high=None, secondary_path_delay=None,
                 gate_threshold_dbfs=None):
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

        # Gate-Schwelle: konfigurierbar (z.B. adaptiv aus Kalibrierung:
        # Rauschboden + 10 dB). Feste -40 dBFS waren fuer typische Raum-
        # mikrofone zu hoch → Gate immer zu → Konvergenz blieb 0 %.
        _gate_db = (gate_threshold_dbfs if gate_threshold_dbfs is not None
                    else config.GATE_THRESHOLD_DBFS)
        self.gate_threshold_dbfs = float(_gate_db)
        self.gate_threshold    = 10 ** (_gate_db / 20.0)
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

        # ── Zeitbasierte Glaettungs-Koeffizienten ───────────────────────────
        # Frueher als feste Pro-Block-Konstanten fuer 256er-Bloecke getunt
        # (0.4 / 0.05 / 0.97 / 0.995). Seit BLOCK_SIZE=64 laeuft der Callback
        # 4x oefter — Konstanten werden jetzt aus Zeitkonstanten abgeleitet,
        # damit das Zeitverhalten unabhaengig von BLOCK_SIZE gleich bleibt.
        _block_dt = config.BLOCK_SIZE / float(self.sample_rate)
        # RMS-Tracker: Attack ~12 ms (Transient-Detektion) / Baseline ~116 ms
        self._ALPHA_FAST = 1.0 - float(np.exp(-_block_dt / 0.012))
        self._ALPHA_SLOW = 1.0 - float(np.exp(-_block_dt / 0.116))
        # Decay bei geschlossenem Gate (~190 ms) und fuer die Anzeige
        # (Halbwertszeit ~0.8 s — Trittschall-Pausen ueberbruecken)
        self._GATE_DECAY = float(np.exp(-_block_dt / 0.19))
        self._ATT_DECAY  = float(np.exp(-_block_dt / 1.16))
        # Gate-Envelope (Peak-Hold, Release ~50 ms): bei BLOCK_SIZE=64 ist ein
        # Block (1.45 ms) viel kuerzer als eine Bass-Periode (50 Hz = 20 ms) —
        # das Block-RMS pendelt innerhalb JEDER Schwingung durch Null. Ein
        # instantanes Gate flackerte deshalb pro Periode auf/zu und zerhackte
        # das Anti-Signal. Envelope haelt das Gate ueber Nulldurchgaenge offen.
        self._GATE_RELEASE = float(np.exp(-_block_dt / 0.05))
        self._gate_env     = 0.0
        # Gain-Adaption: entspricht mu*0.05 pro 256er-Block (≈ mu*8.6 / s)
        self._gain_adapt = self.mu * 8.6 * _block_dt

        # ── Divergenz-Erkennung (Larsen-/Rueckkopplungsschutz) ──────────────
        # EMA-Fenster ~0.5 s, aus der Block-Dauer abgeleitet
        self._DIV_ALPHA          = 1.0 - float(np.exp(-_block_dt / 0.5))
        self._rms_in_ema         = 0.0   # gleitender RMS des Eingangssignals
        self._rms_anti_ema       = 0.0   # gleitender RMS des Anti-Signals
        self._clip_frac_ema      = 0.0   # Anteil geclippter Samples (EMA)
        self._DIV_CLIP_FRAC      = 0.25  # >25 % Clipping ueber ~0.5 s = Larsen
        # Flag fuer die GUI (main.py liest und setzt es zurueck).
        # Einfaches bool-Attribut — GIL reicht, kein Lock noetig.
        self.divergence_detected = False
        # ~200 ms Stummschaltung nach Divergenz-Reset (via _out_gain-Envelope)
        self._DIV_MUTE_N = max(1, int(0.2 * self.sample_rate / config.BLOCK_SIZE))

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
        self._gate_env         = 0.0
        self._out_gain         = 1.0
        self._hold_blocks      = 0
        # Delay-Buffer zurücksetzen (gespeicherten Wert verwenden, nicht config-Konstante)
        _delay = self._secondary_path_delay
        self._delay_buf = collections.deque([0.0] * _delay, maxlen=_delay)
        # Divergenz-Zustand zuruecksetzen (reset() laeuft nur bei start())
        self._rms_in_ema         = 0.0
        self._rms_anti_ema       = 0.0
        self._clip_frac_ema      = 0.0
        self.divergence_detected = False

    def reset_weights(self):
        """
        Setzt Filtergewichte, Delay-Buffer und Bandpass-Zustand zurueck —
        wird bei erkannter Divergenz (Rueckkopplung) automatisch aufgerufen,
        kann aber auch extern (z.B. aus main.py) getriggert werden.
        Der Ausgang wird ~200 ms stummgeschaltet und blendet dann sanft ein.
        """
        self._gain = 0.0                       # Gewicht auf Null
        self._delay_buf.clear()                # Delay-Buffer leeren ...
        self._delay_buf.extend([0.0] * self._secondary_path_delay)  # ... und mit Stille fuellen
        self.zi = signal.sosfilt_zi(self.sos)  # Bandpass-Zustand neutralisieren
        self._rms_anti_ema  = 0.0
        self._clip_frac_ema = 0.0
        self.attenuation_db = 0.0
        # ~200 ms Mute, danach linearer Fade-in ueber die _out_gain-Envelope
        self._out_gain    = 0.0
        self._hold_blocks = self._DIV_MUTE_N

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
        # Auf denselben Bereich wie die Adaption clippen (0.1-2.0) —
        # alte DB-Eintraege mit gain > 2 drueckten sonst match/Konvergenz auf 0.
        if len(w) == 1:
            self._gain = float(np.clip(w[0], 0.1, 2.0))
        # Mehrelement-Arrays (alte DB-Einträge) werden ignoriert

    def preload_weights(self, weights):
        """
        Predictive ANC (2026-07-06): Gewichte aus der Pattern-DB SOFORT
        vorladen, sobald ein bekanntes Muster in den ersten Millisekunden
        erkannt wurde — noch bevor der Hauptschall vollstaendig da ist.

        Unterschied zu set_weights():
        - _gain startet mindestens bei 0.3 (nicht 0/0.1), damit das
          Anti-Signal sofort wirkt; die langsame Gain-Adaption zieht den
          Wert danach regulaer Richtung 1.0.
        - Die Warmup-Phase wird uebersprungen — sonst bliebe der Ausgang
          trotz geladener Gewichte weitere ~2 s stumm und der zeitliche
          Vorteil des Early-Match verpuffte.
        Nur einfache float/int-Zuweisungen (GIL-atomar) — darf aus einem
        Hintergrund-Thread aufgerufen werden, NIE aus dem Audio-Callback.
        """
        try:
            w = np.asarray(weights, dtype=np.float64).ravel()
            g = float(w[0]) if w.size >= 1 else 0.3
        except Exception:
            g = 0.3
        # Startwert 0.3: Filter wirkt sofort, ohne volle Konvergenz abzuwarten
        self._gain = float(np.clip(max(g, 0.3), 0.3, 2.0))
        self._blocks_processed = max(self._blocks_processed,
                                     self._warmup_blocks + 1)

    # ── Audio-Verarbeitung ─────────────────────────────────────────────────────

    def run(self, x_block):
        if not self.active:
            return np.zeros(len(x_block), dtype=np.float32)

        x = np.asarray(x_block, dtype=np.float64)

        # SOS-Bandpass: selektiert 20-200 Hz, numerisch stabil
        x_f, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)

        rms_in = float(np.sqrt(np.mean(x ** 2)))
        rms    = float(np.sqrt(np.mean(x_f ** 2)))

        # Gate: auf dem ROHEN Eingangssignal pruefen, nicht auf dem Bandpass-Signal.
        # Das Bandpass-Signal (20-200 Hz) enthaelt nur einen Bruchteil der
        # Gesamtenergie — gegen die Full-Scale-Schwelle (-40 dBFS) verglichen war
        # das Gate praktisch immer geschlossen → Warmup endete nie → Konvergenz 0 %.
        # Peak-Hold-Envelope statt Block-RMS (s. __init__: Bass-Nulldurchgaenge).
        self._gate_env = max(rms_in, self._gate_env * self._GATE_RELEASE)
        if self._gate_env < self.gate_threshold:
            self._rms_smooth   *= self._GATE_DECAY
            self._rms_fast     *= self._GATE_DECAY
            # Divergenz-Tracker abklingen lassen (kein Output → keine Rueckkopplung)
            self._rms_in_ema    *= self._GATE_DECAY
            self._rms_anti_ema  *= self._GATE_DECAY
            self._clip_frac_ema *= self._GATE_DECAY
            # Sanfter Decay (Halbwertszeit ~0.8 s): bei intermittierendem
            # Signal (Trittschall!) fiel die Anzeige sonst zwischen zwei
            # Ereignissen sofort auf 0 % zurueck.
            self.attenuation_db = float(self.attenuation_db * self._ATT_DECAY)
            return np.zeros(len(x_block), dtype=np.float32)

        # Schneller Tracker (Attack τ ≈ 12 ms) für Transient-Detektion
        self._rms_fast   = self._ALPHA_FAST * rms + (1.0 - self._ALPHA_FAST) * self._rms_fast
        self._rms_smooth = self._ALPHA_SLOW * rms + (1.0 - self._ALPHA_SLOW) * self._rms_smooth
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

        # ── Divergenz-Erkennung (Larsen-Effekt: Mikrofon zu nah am Lautsprecher) ──
        # Gleitender RMS (EMA ~0.5 s) von Eingang und Anti-Signal. Waechst das
        # Anti-Signal auf mehr als DIVERGENCE_RATIO × Eingang, koppelt der Loop
        # zurueck → Gewichte sofort nullen, Buffer leeren, Output kurz muten.
        rms_anti = float(np.sqrt(np.mean(anti ** 2)))
        a = self._DIV_ALPHA
        self._rms_in_ema   = (1.0 - a) * self._rms_in_ema   + a * rms_in
        self._rms_anti_ema = (1.0 - a) * self._rms_anti_ema + a * rms_anti
        # Sekundaer-Kriterium: anhaltendes Clipping des Anti-Signals.
        # Da gain auf 2.0 geclippt ist und rms(x_f) <= rms(x), kann das reine
        # Ratio-Kriterium bei diesem Phaseninverter kaum ansprechen — eine
        # echte Rueckkopplung treibt den Ausgang aber dauerhaft in die
        # ±0.9-Begrenzung. >25 % geclippte Samples ueber ~0.5 s = Larsen.
        clip_frac = float(np.mean(np.abs(anti) >= 0.9))
        self._clip_frac_ema = (1.0 - a) * self._clip_frac_ema + a * clip_frac
        ratio_div = (self._rms_in_ema > 1e-6 and
                     self._rms_anti_ema > self._rms_in_ema * config.DIVERGENCE_RATIO)
        clip_div  = self._clip_frac_ema > self._DIV_CLIP_FRAC
        if ratio_div or clip_div:
            self.reset_weights()
            self.divergence_detected = True   # main.py zeigt Warnung und setzt zurueck
            return np.zeros(len(x_block), dtype=np.float32)

        # Sehr langsame Gain-Adaption (korrigiert Raumakustik-Amplitude)
        self._gain += self._gain_adapt * (1.0 - self._gain)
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

        # Konvergenz-Proxy (0-30 → GUI skaliert auf 0-100 %).
        # Ohne Fehler-Mikrofon ist echte Daempfung nicht messbar.
        # Alte Formel (gain²/rms²) war dimensional kaputt: bei leisen Signalen
        # saturierte sie sofort auf Maximum, bei geschlossenem Gate blieb sie 0.
        # Neuer Proxy: Einschwing-Fortschritt nach dem Warmup (0→1 in weiteren
        # ~2 s Signal ueber dem Gate) × Amplituden-Match des Phaseninverters
        # (out_gain faellt bei Transienten auf 0 und blendet wieder ein).
        progress = min((self._blocks_processed - self._warmup_blocks)
                       / float(max(1, self._warmup_blocks)), 1.0)
        # match nur aus _gain (Filterzustand), NICHT aus _out_gain:
        # _out_gain faellt bei jedem Transienten kurz auf 0 — das ist
        # gewolltes Muting, keine verlorene Konvergenz. Mit _out_gain im
        # Produkt sprang die Anzeige bei Trittschall staendig auf 0 %.
        match = max(0.0, 1.0 - abs(1.0 - self._gain))
        self.attenuation_db = float(np.clip(30.0 * progress * match, 0.0, 30.0))

        return output
