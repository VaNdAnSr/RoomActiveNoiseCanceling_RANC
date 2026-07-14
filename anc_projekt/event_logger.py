"""
event_logger.py — Erweiterung #13: Ereignisbasiertes Laermprotokoll.

Sammelt Ereignis-METADATEN (Zeitpunkte, Pegel, Frequenzen) in
ranc_events.csv. Es wird NIE Audio gespeichert — IMPACT-Bloecke werden
nur transient fuer die Frequenzbestimmung durch die Queue gereicht und
danach verworfen.

Thread-Modell (Producer/Consumer):
    LOG.log(...) / LOG.log_impact(...)   JEDER Thread — nur queue.put_nowait,
                                          kein Disk-I/O, kein Lock, kein FFT.
    LOG.flush()                           NUR GUI-Hauptthread (-METER--Tick
                                          + Cleanup). Einziger Datei-Writer.
"""
import csv
import os
import queue
import time
from datetime import datetime

import numpy as np

import config

_HEADER = ["timestamp", "event", "freq_hz", "pegel_dbfs", "quelle",
           "pattern_id", "muster_name", "wert_ms", "extra"]

_COMMENT = ("# RANC Laermprotokoll (Erweiterung #13) — nur Metadaten, "
            "kein Audio. Zeitstempel: lokale Zeit, ISO-8601.")


def _dominant_freq(blocks, sr=None, lo=20.0, hi=500.0):
    """Dominante Frequenz der konkatenierten Bloecke (zero-padded FFT +
    Parabel-Interpolation). Laeuft im GUI-Thread (flush), NIE im
    Audio-Callback. Gibt None zurueck, wenn nichts Sinnvolles messbar ist."""
    sr = float(sr or config.SAMPLE_RATE)
    try:
        x = np.concatenate(blocks).astype(np.float64)
        if len(x) < 64:
            return None
        x -= np.mean(x)
        x *= np.hanning(len(x))
        n_fft = max(8192, len(x))            # ~5.4 Hz Bin-Abstand @ 44.1 kHz
        spec = np.abs(np.fft.rfft(x, n=n_fft))
        f = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        band = np.where((f >= lo) & (f <= hi))[0]
        if len(band) == 0:
            return None
        idx = int(band[np.argmax(spec[band])])
        if 1 <= idx < len(spec) - 1:         # Parabel ueber 3 Bins
            a, b, c = spec[idx - 1], spec[idx], spec[idx + 1]
            denom = a - 2.0 * b + c
            delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
            return round(float((idx + delta) * sr / n_fft), 1)
        return round(float(f[idx]), 1)
    except Exception:
        return None                          # Log-Feature darf nie crashen


class EventLogger:
    def __init__(self, path):
        self.path = path
        # maxsize deckelt Speicher, falls der GUI-Thread haengt:
        # 512 Events x ~6 KB (IMPACT-Bloecke) = max ~3 MB.
        self._q = queue.Queue(maxsize=512)
        self._retry = []      # fertige Zeilen, die wegen Datei-Lock warten

    # ── Producer-API — aus JEDEM Thread erlaubt ──────────────────────────
    def log(self, event, freq_hz=None, pegel_dbfs=None, quelle=None,
            pattern_id=None, muster_name=None, wert_ms=None, extra=None,
            _blocks=None):
        """Non-blocking. Bei voller Queue wird das Event still verworfen
        (Logging darf den Audio-Pfad unter keinen Umstaenden bremsen)."""
        try:
            self._q.put_nowait((time.time(), event, freq_hz, pegel_dbfs,
                                quelle, pattern_id, muster_name, wert_ms,
                                extra, _blocks))
        except queue.Full:
            pass

    def log_impact(self, pegel_dbfs, blocks):
        """Audio-Thread: Trittschall-Ereignis. `blocks` = Liste bereits
        KOPIERTER numpy-Bloecke (Preroll + aktueller Block). Die dominante
        Frequenz wird erst in flush() im GUI-Thread per FFT bestimmt."""
        self.log("IMPACT", pegel_dbfs=round(float(pegel_dbfs), 1),
                 _blocks=blocks)

    # ── Consumer-API — NUR GUI-Hauptthread ──────────────────────────────
    def flush(self):
        rows = self._retry
        self._retry = []
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            rows.append(self._to_row(item))
        if not rows:
            return
        try:
            new_file = not os.path.isfile(self.path)
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new_file:
                    f.write(_COMMENT + "\n")
                    w.writerow(_HEADER)
                w.writerows(rows)
        except OSError:
            # Datei gesperrt (typisch: CSV ist in Excel offen) — Zeilen
            # behalten, naechster Tick versucht es erneut. Deckel gegen
            # unbegrenztes Wachstum:
            self._retry = rows[-2000:]

    @staticmethod
    def _to_row(item):
        (t, event, freq_hz, pegel, quelle, pid, name,
         wert_ms, extra, blocks) = item
        if blocks is not None and freq_hz is None:
            freq_hz = _dominant_freq(blocks)     # FFT hier, nicht im Callback
        ts = datetime.fromtimestamp(t).isoformat(timespec="milliseconds")
        def _s(v):
            return "" if v is None else v
        return [ts, event, _s(freq_hz), _s(pegel), _s(quelle),
                _s(pid), _s(name), _s(wert_ms), _s(extra)]


# Modul-Singleton — analog _notch_bank/_anti_buf in main.py.
LOG = EventLogger(config.EVENTS_FILE)
