"""
tonal_anc.py — Erweiterung #9: Tonale Synthese-ANC
====================================================
Generiert synthetische Gegenphasen-Sinusse fuer stationaere Toene
(Netzbrumm 50 Hz, Oberwellen 100/150/200 Hz, Motorbrumm).

Laeuft im audio_callback-Thread — komplett lock-frei (nur numpy-Ops
und GIL-atomare Zuweisungen). Kein Lock, keine scipy-Abhaengigkeit.
"""

import numpy as np


class TonalSynthesizer:
    """
    Erzeugt ein synthetisches Gegenphasen-Signal fuer stationaere Toene.

    Thread-Modell (lock-frei):
      - set_freqs() / set_amplitude() / set_enabled():
            Koennen aus dem GUI-Thread aufgerufen werden.
            Alle Schreiboperationen sind GIL-atomare Zuweisungen oder
            dict-Swaps — sicher ohne explizites Lock.
      - generate():
            Laeuft im sounddevice-Audio-Thread.
            Greift self._freqs / self._phases / self._amplitude /
            self._enabled einmal pro Block — harmlos wenn die GUI-
            Referenz zwischenzeitlich getauscht wird.
    """

    def __init__(self, sample_rate=44100):
        self._sr        = int(sample_rate)
        self._freqs     = []          # aktive Frequenzen in Hz (list)
        self._phases    = {}          # freq -> aktuelle Phase (0..2pi)
        self._amplitude = 0.3         # global, anpassbar 0.0-1.0
        self._enabled   = False

    # ── Konfiguration (GUI-Thread) ────────────────────────────────────────────

    def set_freqs(self, freqs):
        """Frequenzliste ersetzen.

        Phasen bestehender Frequenzen werden beibehalten (kein erneutes
        Einschwingen); neue Frequenzen starten bei Phase 0.
        GIL-atomar durch dict-Neubau und anschliessenden Listen-Swap.
        """
        freqs = [float(f) for f in freqs if 1.0 <= float(f) <= self._sr / 2.0 - 1.0]
        new_phases = {f: self._phases.get(f, 0.0) for f in freqs}
        self._phases = new_phases     # atomar
        self._freqs  = freqs          # atomar

    def set_amplitude(self, amp):
        """Amplitude setzen (0.0 = stumm, 1.0 = Maximum, Default 0.3)."""
        self._amplitude = float(np.clip(amp, 0.0, 1.0))

    def set_enabled(self, en):
        """Tonale ANC ein- oder ausschalten."""
        self._enabled = bool(en)

    # ── Status ───────────────────────────────────────────────────────────────

    @property
    def enabled(self):
        return self._enabled

    @property
    def active_freqs(self):
        return list(self._freqs)

    # ── Audio-Thread ─────────────────────────────────────────────────────────

    def generate(self, n_samples):
        """
        Gibt ein numpy-Array der Laenge n_samples zurueck (float32).
        Bei ausgeschaltetem Synthesizer oder leerer Frequenzliste
        wird ein Null-Array zurueckgegeben (keine Allokation).

        Gibt einen Gegenphasen-Sinus (pi-Versatz) fuer jede Frequenz aus.
        Die Phase wird blockweise weitergefuehrt — der Sinus laeuft ohne
        Phasensprung ueber Block-Grenzen hinweg.
        """
        if not self._enabled or not self._freqs:
            return np.zeros(n_samples, dtype=np.float32)

        # Lokale Referenzen einmal greifen (lock-frei).
        # ACHTUNG: phases = self._phases ist nur ein Alias auf dasselbe Dict-Objekt.
        # Wenn set_freqs() im GUI-Thread self._phases durch ein neues Dict ersetzt,
        # wuerde phases[f] = ... in das veraltete Dict schreiben — Phasensprung!
        # Fix: Phase direkt in self._phases[f] schreiben; der Guard-Check vorher
        # (self._freqs leer → return) stellt sicher, dass self._phases konsistent ist.
        freqs  = self._freqs
        phases = self._phases   # Referenz; Schreibzugriff direkt auf self._phases
        amp    = self._amplitude
        sr     = self._sr

        t   = np.arange(n_samples, dtype=np.float64) / sr
        out = np.zeros(n_samples, dtype=np.float64)

        for f in freqs:
            phase = phases.get(f, 0.0)
            # Gegenphasen-Sinus: pi-Versatz gegenueber dem Stoergeraeusch
            out += amp * np.sin(2.0 * np.pi * f * t + phase + np.pi)
            # Phase kontinuierlich weiterrechnen — direkt in self._phases schreiben,
            # damit set_freqs()-Replacement das Update nicht verliert.
            new_phase = (phase + 2.0 * np.pi * f * n_samples / sr) % (2.0 * np.pi)
            self._phases[f] = new_phase
            phases[f] = new_phase   # lokalen Alias synchron halten (Konsistenz)

        # Clipping vermeiden — weiches Normalisieren statt hartem Clip
        peak = np.max(np.abs(out))
        if peak > 0.9:
            out *= 0.9 / peak

        return out.astype(np.float32)
