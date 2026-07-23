"""
tonal_anc.py — Feature #5: Adaptiver Tonaler ANC
=================================================
Quadratur-Oszillator (IIR-Rotation) + per-Frequenz LMS-Amplitudenadaption.

Gegenueber dem alten numpy-sin-Ansatz:
  - Kein t-Array pro Block (keine Heap-Allokation per Block)
  - Phasenkontinuitaet durch IIR-Zustandsvektor (kein Phasensprung an Blockgrenzen)
  - LMS passt Amplitude pro Frequenz anhand des Mikrofon-Fehlersignals an

Laeuft im audio_callback-Thread — komplett lock-frei (GIL-atomare Zuweisungen).
Kein Python-Sample-Loop in generate(). Nur numpy, kein scipy.
"""

import numpy as np

MU_TONAL  = 1e-4   # LMS-Lernrate fuer Amplitudenadaption

# ── Erweiterung #20: Frequenz-Drift-Tracking ──────────────────────────────
# Wenn die LMS-Amplitude eines Tons um mehr als 10 % unter den besten bisher
# beobachteten Wert fällt, ist die Quellfrequenz möglicherweise gedriftet
# (z.B. Netzbrumm kalt→warm). Nach N_STALE Blöcken ohne Erholung wird die
# effektive Synthesefrequenz um DRIFT_HZ in die aktuelle Suchrichtung
# verschoben. Steigt die Amplitude wieder, wird die Richtung umgekehrt.
_N_STALE   = 8      # Blöcke mit <90 % best_amp bis zur Frequenzverschiebung
_DRIFT_HZ  = 0.5   # Schrittweite pro Drift-Ereignis in Hz
_MAX_DRIFT = 5.0   # maximaler Drift von der Basisfrequenz in Hz


class TonalSynthesizer:
    """
    Erzeugt ein synthetisches Gegenphasen-Signal fuer stationaere Toene.

    Zustandsmodell pro Frequenz f:
      _osc_state[f] = (s, c)  mit  s = sin(phi), c = cos(phi)
      Initialisierung: (0.0, 1.0)  entspricht phi = 0

    Pro Block (vektorisiert, kein Sample-Loop):
      ks        = arange(n)
      block_sin = s*cos(w*ks) + c*sin(w*ks)   [= sin(phi + w*k)]
      output   -= amp * block_sin              [Gegenphasen: pi-Versatz = Negation]
      Zustand nach Block:
        s_new =  s*cos(w*n) + c*sin(w*n)
        c_new = -s*sin(w*n) + c*cos(w*n)

    Thread-Modell (lock-frei):
      set_freqs() / set_amplitude() / set_enabled(): GUI-Thread.
        Schreibops sind GIL-atomare dict-Swaps oder skalare Zuweisungen.
      generate(): Audio-Thread (sounddevice-Callback).
    """

    def __init__(self, sample_rate=44100):
        self._sr         = int(sample_rate)
        self._freqs      = []    # aktive Frequenzen Hz (list)
        self._osc_state  = {}    # freq -> (s, c)
        self._amplitudes = {}    # freq -> per-Frequenz LMS-Amplitude
        self._base_amp   = 0.3   # Basis-Amplitude; reset-Wert fuer set_amplitude()
        self._enabled    = False
        # Erweiterung #20: Drift-Zustand pro Basisfrequenz
        # {"dir": ±1, "stale_count": int, "best_amp": float, "actual_hz": float}
        self._drift_state = {}   # base_freq -> drift-dict

    # ── Konfiguration (GUI-Thread) ───────────────────────────────────────────

    def set_freqs(self, freqs):
        """Frequenzliste ersetzen.

        Bestehende Phasen-/Amplitudenzustaende bleiben erhalten;
        neue Frequenzen starten bei (0.0, 1.0) und Basis-Amplitude.
        GIL-atomar durch dict-Neubau + Listenswap.
        """
        freqs = [float(f) for f in freqs if 1.0 <= float(f) <= self._sr / 2.0 - 1.0]
        new_state = {f: self._osc_state.get(f, (0.0, 1.0)) for f in freqs}
        new_amps  = {f: self._amplitudes.get(f, self._base_amp) for f in freqs}
        # Erweiterung #20: bestehende Drift-Zustände erhalten; neue auf Basis setzen
        new_drift = {f: self._drift_state.get(f, {
            "dir": +1, "stale_count": 0, "best_amp": 0.0, "actual_hz": f
        }) for f in freqs}
        self._osc_state   = new_state   # atomar
        self._amplitudes  = new_amps    # atomar
        self._drift_state = new_drift   # atomar
        self._freqs       = freqs       # atomar

    def set_amplitude(self, amp):
        """Basis-Amplitude setzen und LMS-Zustand aller Frequenzen zuruecksetzen."""
        amp = float(np.clip(amp, 0.0, 1.0))
        self._base_amp   = amp
        self._amplitudes = {f: amp for f in self._freqs}  # atomar
        # Amplitude-Reset: Drift-best_amp zurücksetzen (neuer Startpunkt)
        self._drift_state = {
            f: {"dir": +1, "stale_count": 0, "best_amp": 0.0,
                "actual_hz": self._drift_state.get(f, {}).get("actual_hz", f)}
            for f in self._freqs
        }

    def set_enabled(self, en):
        """Tonale ANC ein- oder ausschalten."""
        self._enabled = bool(en)

    # ── Status ──────────────────────────────────────────────────────────────

    @property
    def enabled(self):
        return self._enabled

    @property
    def active_freqs(self):
        return list(self._freqs)

    def get_amplitudes(self) -> dict:
        """{freq: amp} — aktuell adaptierte LMS-Amplituden fuer GUI-Anzeige."""
        return dict(self._amplitudes)

    def get_drift_status(self) -> dict:
        """Erweiterung #20: {base_freq: actual_hz} fuer alle aktiven Frequenzen.
        Wenn actual_hz == base_freq, ist kein Drift aufgetreten."""
        return {f: ds.get("actual_hz", f)
                for f, ds in self._drift_state.items()}

    # ── Audio-Thread ────────────────────────────────────────────────────────

    def generate(self, n_samples, error=None) -> np.ndarray:
        """
        Gibt numpy-Array (float32, Laenge n_samples) zurueck.
        Null-Array wenn deaktiviert oder keine Frequenzen.

        error: optionales Mikrofon-Fehlersignal (float32) fuer LMS-Adaption.
               Ohne error laeuft der Oszillator mit fixer Amplitude weiter.
        """
        if not self._enabled or not self._freqs:
            return np.zeros(n_samples, dtype=np.float32)

        # Lokale Referenzen einmal greifen (lock-frei)
        freqs  = self._freqs
        states = self._osc_state
        amps   = self._amplitudes
        drifts = self._drift_state
        sr     = self._sr

        ks  = np.arange(n_samples, dtype=np.float64)
        out = np.zeros(n_samples, dtype=np.float64)
        err64 = error.astype(np.float64) if error is not None else None

        for f in freqs:
            # Erweiterung #20: effektive Frequenz aus Drift-Zustand
            ds       = drifts.get(f)
            actual_f = ds["actual_hz"] if ds else f

            w     = 2.0 * np.pi * actual_f / sr
            s, c  = states.get(f, (0.0, 1.0))
            amp_f = amps.get(f, self._base_amp)

            # Quadratur-Oszillator: sin(phi + w*k) — kein t-Array, kein Alloc
            block_sin = s * np.cos(w * ks) + c * np.sin(w * ks)

            # Gegenphasen-Ausgabe (pi-Versatz = Negation)
            out -= amp_f * block_sin

            # LMS-Amplitudenadaption (nur wenn Fehlersignal vorliegt)
            if err64 is not None:
                grad  = np.dot(err64, block_sin) / n_samples
                amp_f = float(np.clip(amp_f - MU_TONAL * grad, 0.05, 0.95))
                self._amplitudes[f] = amp_f

                # ── Drift-Tracking (Erweiterung #20) ──────────────────────
                if ds is not None:
                    if amp_f > ds["best_amp"]:
                        # Amplitude gestiegen: Richtung umkehren, best_amp merken
                        ds["best_amp"]    = amp_f
                        ds["dir"]         = -ds["dir"]
                        ds["stale_count"] = 0
                    elif amp_f < 0.9 * ds["best_amp"]:
                        # Amplitude >10 % unter Best: stale_count erhöhen
                        ds["stale_count"] += 1
                        if ds["stale_count"] >= _N_STALE:
                            # Frequenz verschieben und suchen
                            new_hz = actual_f + _DRIFT_HZ * ds["dir"]
                            new_hz = float(np.clip(new_hz,
                                                   f - _MAX_DRIFT, f + _MAX_DRIFT))
                            ds["actual_hz"]   = new_hz
                            ds["stale_count"] = 0

            # IIR-Zustandsupdate nach Block (exakte Rotation, actual_f-basiert)
            cos_wn = np.cos(w * n_samples)
            sin_wn = np.sin(w * n_samples)
            self._osc_state[f] = (
                 s * cos_wn + c * sin_wn,
                -s * sin_wn + c * cos_wn,
            )

        # Weiches Normalisieren statt hartem Clip
        peak = np.max(np.abs(out))
        if peak > 0.9:
            out *= 0.9 / peak

        return out.astype(np.float32)
