"""
step_predictor.py — Erweiterung #16: Praediktiver Schritt-ANC.

AntiSignalBuffer
    Lock-freier Ausgabe-Slot nach dem NotchBank-Muster (anc_engine.py):
    preload() tauscht [Template, Soll-Startzeit] mit EINEM Referenz-
    Assignment (GIL-atomar). Der Audio-Callback berechnet den Sample-
    Offset PRO BLOCK aus time.monotonic() - Soll-Startzeit — die Phase
    ist damit immun gegen threading.Timer-Jitter (Windows-Tick ~15.6 ms);
    es bleibt nur die Block-Quantisierung (±1/2 Block).

StepPredictor
    Daemon-Thread. Empfaengt Impact-Zeitstempel aus dem Audio-Callback
    (deque.append + Event.set — non-blocking), schaetzt den Schritt-
    Rhythmus (gleitender Mittelwert der letzten PRED_HISTORY Intervalle)
    und armiert einen threading.Timer, der das Waveform-Template
    output_latency + safety VOR dem vorhergesagten Aufprall in den
    AntiSignalBuffer laedt.

    Soll-Startzeit = predicted_impact - output_latency
    (der Block, den der Callback zur Zeit T uebergibt, ist erst
     T + Output-Latenz hoerbar).

Thread-Safety:
    note_impact()      Audio-Thread   deque.append + Event.set (GIL-atomar)
    set_template() u.a. Hintergrund-/GUI-Thread, unter self._lock
    _fire()            Timer-Thread   beruehrt den Callback NUR via Slot-Swap
"""
import threading
import collections
import time

import numpy as np

import config
from event_logger import LOG as event_log


def _prepare_template(waveform, sample_rate, max_len_samples=None):
    """
    Template fuer die Wiedergabe aufbereiten: float32, optional gekuerzt
    (mit NEU angewendetem Fade-out), Peak-Begrenzung auf 0.5, TPL_GAIN,
    Fade-in/out gegen Klick-Artefakte. Die Phasenumkehr ist bereits im
    gespeicherten Template enthalten (PatternLearner speichert -raw).
    """
    wf = np.asarray(waveform, dtype=np.float64).ravel().copy()
    if max_len_samples is not None and 0 < max_len_samples < len(wf):
        wf = wf[:max_len_samples].copy()
    if len(wf) == 0:
        return np.zeros(0, dtype=np.float32)
    peak = float(np.max(np.abs(wf)))
    if peak > 0.5:                       # Sicherheits-Normierung (Clipping-Puffer)
        wf *= 0.5 / peak
    wf *= config.TPL_GAIN
    n_in  = min(len(wf), max(1, int(config.TPL_FADE_IN_MS  / 1000.0 * sample_rate)))
    n_out = min(len(wf), max(1, int(config.TPL_FADE_OUT_MS / 1000.0 * sample_rate)))
    wf[:n_in]   *= np.linspace(0.0, 1.0, n_in)
    wf[-n_out:] *= np.linspace(1.0, 0.0, n_out)
    return wf.astype(np.float32)


class AntiSignalBuffer:
    def __init__(self, sample_rate=None):
        self.sr = float(sample_rate if sample_rate is not None
                        else config.SAMPLE_RATE)
        self._slot = None    # [waveform float32 (fertig aufbereitet), start_t] | None

    def preload(self, waveform, start_t):
        """Timer-/Hintergrund-Thread: Slot komplett neu, EIN Assignment."""
        self._slot = [np.asarray(waveform, dtype=np.float32), float(start_t)]

    def clear(self):
        self._slot = None

    def active(self):
        return self._slot is not None

    def mix_into(self, y, now):
        """
        Audio-Thread. Mischt das Template additiv und PHASENRICHTIG in den
        Block y (float32). `now` = time.monotonic() beim Callback-Eintritt.
        Gibt y unveraendert zurueck, solange der Startzeitpunkt nicht im
        aktuellen Block liegt; loescht den Slot, wenn das Template durch ist.
        """
        slot = self._slot                 # Referenz EINMAL greifen
        if slot is None:
            return y
        wf, start_t = slot
        n = len(y)
        block_dt = n / self.sr
        if now + block_dt <= start_t:
            return y                      # noch nicht dran
        off = int(round((now - start_t) * self.sr))
        if off >= len(wf):
            self._slot = None             # Template komplett verspielt
            return y
        out = y.copy()
        if off < 0:
            # Template beginnt MITTEN in diesem Block
            pad = -off
            seg = wf[:max(0, n - pad)]
            out[pad:pad + len(seg)] += seg
        else:
            seg = wf[off:off + n]
            out[:len(seg)] += seg
            if off + n >= len(wf):
                self._slot = None         # letzter Teil-Block
        return np.clip(out, -1.0, 1.0)


class StepPredictor:
    """
    Timing-Vorhersage + Template-Scheduling. Ein StepPredictor pro
    START-Session (wie PatternLearner in main.py).
    """

    def __init__(self, anti_buffer, latency_ms_fn=None, db=None, prime_fn=None):
        self._buf = anti_buffer
        self._latency_ms_fn = latency_ms_fn or (
            lambda: config.STREAM_LATENCY * 1000.0)
        self._db = db                       # PatternDB oder None (Timing-Persistenz)
        self._prime_fn = prime_fn           # Modus A: anc_filter.prime() o.ae.

        self._lock = threading.Lock()
        self._pending = collections.deque(maxlen=64)   # Audio-Thread -> Worker
        self._event = threading.Event()
        self._running = True

        self._enabled = False               # GUI-Checkbox "Praediktiv"
        self._intervals = collections.deque(maxlen=config.PRED_HISTORY)
        self._seeded = 0                    # Anzahl Pseudo-Intervalle aus DB-Timing
        self._last_t = None
        self._predicted_t = None
        self._miss_count = 0
        self._hits = 0
        self._preds = 0
        self._steps_seen = 0
        self._since_persist = 0

        self._template = None               # fertig aufbereitet (float32)
        self._template_raw = None           # unaufbereitet (fuer Stride-Kuerzung)
        self._template_name = None
        self._pattern_id = None

        self._timer = None
        self._pred_played = False   # Erw. #13: letzte Prognose wurde abgespielt

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    # ── Audio-Thread-API (non-blocking) ────────────────────────────────────

    def note_impact(self, t):
        """NUR deque.append + Event.set — GIL-atomar, blockiert nie."""
        self._pending.append(t)
        self._event.set()

    # ── GUI-/Hintergrund-API ───────────────────────────────────────────────

    def set_enabled(self, on):
        with self._lock:
            self._enabled = bool(on)
            if not self._enabled:
                self._cancel_timer_locked()
        if not on:
            self._buf.clear()

    def set_template(self, pattern_id, name, waveform, timing_mean_ms=None):
        """
        Aus dem _tpl_worker des PatternLearners (Hintergrund-Thread).
        Seedet bei gespeicherter Timing-Statistik die Intervall-Historie,
        damit die Wiedergabe schon nach 1 konsistenten Real-Intervall startet.
        """
        with self._lock:
            self._pattern_id = pattern_id
            self._template_name = name
            self._template_raw = np.asarray(waveform, dtype=np.float64).ravel()
            self._template = _prepare_template(self._template_raw,
                                               config.SAMPLE_RATE)
            if (timing_mean_ms and timing_mean_ms > 0
                    and len(self._intervals) == 0):
                seed = float(timing_mean_ms) / 1000.0
                if config.PRED_MIN_INTERVAL_S < seed < config.PRED_MAX_INTERVAL_S:
                    self._intervals.extend([seed, seed])
                    self._seeded = 2

    def clear_template(self):
        with self._lock:
            self._template = None
            self._template_raw = None
            self._template_name = None
            self._pattern_id = None
        self._buf.clear()

    def get_status(self):
        """Snapshot fuer die GUI (-METER--Tick)."""
        with self._lock:
            n = len(self._intervals)
            stride = float(np.mean(self._intervals)) * 1000.0 if n else None
            cv = (float(np.std(self._intervals) / np.mean(self._intervals))
                  if n >= 2 else None)
            return {
                "steps":         self._steps_seen,
                "stride_ms":     stride,
                "cv":            cv,
                "enabled":       self._enabled,
                "armed":         self._timer is not None,
                "template_name": self._template_name,
                "hits":          self._hits,
                "preds":         self._preds,
                "misses":        self._miss_count,
            }

    def reset(self):
        with self._lock:
            self._soft_reset_locked()
            self._steps_seen = 0
            self._hits = 0
            self._preds = 0
        self._buf.clear()

    def stop(self):
        self._running = False
        self._event.set()
        with self._lock:
            self._cancel_timer_locked()
        self._buf.clear()

    # ── Intern ─────────────────────────────────────────────────────────────

    def _cancel_timer_locked(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _soft_reset_locked(self):
        self._cancel_timer_locked()
        self._intervals.clear()
        self._seeded = 0
        self._predicted_t = None
        self._miss_count = 0
        self._last_t = None

    def _worker(self):
        while self._running:
            self._event.wait(timeout=0.5)
            self._event.clear()
            if not self._running:
                break
            while True:
                try:
                    t = self._pending.popleft()
                except IndexError:
                    break
                try:
                    self._handle_impact(t)
                except Exception:
                    pass  # Fehler im Hintergrund-Thread nie propagieren

    def _handle_impact(self, t):
        with self._lock:
            self._steps_seen += 1
            if self._last_t is not None:
                dt = t - self._last_t
                if dt < config.PRED_MIN_INTERVAL_S:
                    return  # Prellen/Nachhall desselben Aufpralls — ignorieren
                if dt > config.PRED_MAX_INTERVAL_S:
                    self._soft_reset_locked()     # Gang unterbrochen
                    self._last_t = t
                    return
                # Trefferkontrolle der letzten Prognose (retrospektiv, s. Plan E3)
                if self._predicted_t is not None:
                    stride = (float(np.mean(self._intervals))
                              if self._intervals else dt)
                    tol = config.PRED_HIT_TOL_FRAC * stride
                    dev_ms = round(abs(t - self._predicted_t) * 1000.0, 1)
                    if abs(t - self._predicted_t) <= tol:
                        self._hits += 1
                        self._miss_count = 0
                        # Erw. #13: nur loggen, wenn wirklich gespielt wurde
                        # (kein Log-Spam im reinen Beobachtungsmodus).
                        # event_log.log = queue.put_nowait — unter Lock ok.
                        if self._pred_played:
                            event_log.log("PREDICTION_HIT",
                                          pattern_id=self._pattern_id,
                                          wert_ms=dev_ms)
                    else:
                        self._miss_count += 1
                        if self._pred_played:
                            event_log.log("PREDICTION_MISS",
                                          pattern_id=self._pattern_id,
                                          wert_ms=dev_ms)
                        if self._miss_count >= config.PRED_MISS_LIMIT:
                            self._pred_played = False
                            self._soft_reset_locked()
                            self._last_t = t
                            self._buf.clear()
                            return
                    self._predicted_t = None
                    self._pred_played = False
                # Seed-Intervalle sukzessive durch echte ersetzen
                if self._seeded > 0:
                    self._intervals.popleft()
                    self._seeded -= 1
                self._intervals.append(dt)
                # Timing-Persistenz (alle PRED_PERSIST_EVERY Intervalle)
                self._since_persist += 1
                if (self._db is not None and self._pattern_id is not None
                        and self._since_persist >= config.PRED_PERSIST_EVERY
                        and len(self._intervals) >= config.PRED_MIN_INTERVALS):
                    self._since_persist = 0
                    m = float(np.mean(self._intervals)) * 1000.0
                    s = float(np.std(self._intervals)) * 1000.0
                    pid = self._pattern_id
                    # DB-Write ausserhalb des Locks nicht noetig: PatternDB
                    # hat eigenen Lock + WAL; Dauer < 1 ms, kein Audio-Pfad.
                    try:
                        self._db.update_timing(pid, m, s)
                    except Exception:
                        pass
            self._last_t = t
            self._arm_locked(t)

    def _arm_locked(self, t):
        """Naechsten Schritt vorhersagen und ggf. Timer setzen (unter Lock)."""
        if len(self._intervals) < config.PRED_MIN_INTERVALS:
            return
        stride = float(np.mean(self._intervals))
        cv = float(np.std(self._intervals) / stride) if stride > 0 else 1.0
        predicted = t + stride
        self._predicted_t = predicted     # fuer Trefferkontrolle IMMER setzen

        if not self._enabled or self._template is None or cv > config.PRED_MAX_CV:
            return                        # nur beobachten, nicht spielen

        latency_s = (self._latency_ms_fn() + config.PRED_LATENCY_OFFSET_MS) / 1000.0
        start_t = predicted - latency_s
        fire_delay = (start_t - config.PRED_SAFETY_MS / 1000.0) - time.monotonic()
        if fire_delay < 0.005:
            # Stride kuerzer als Latenz + Marge: einen Schritt ueberspringen
            predicted += stride
            start_t += stride
            fire_delay += stride
            if fire_delay < 0.005:
                return
        # Wiedergabe-Laenge an den Rhythmus anpassen (Plan E1)
        max_len = int(config.TPL_MAX_STRIDE_FRAC * stride * config.SAMPLE_RATE)
        wf = (self._template if len(self._template) <= max_len
              else _prepare_template(self._template_raw, config.SAMPLE_RATE,
                                     max_len_samples=max_len))
        self._cancel_timer_locked()
        self._timer = threading.Timer(fire_delay, self._fire, args=(start_t, wf))
        self._timer.daemon = True
        self._timer.start()

    def _fire(self, start_t, wf):
        """Timer-Thread: nur Slot-Swap + optional FxLMS primen."""
        with self._lock:
            self._timer = None
            if not self._enabled or not self._running:
                return
            self._preds += 1
            self._pred_played = True          # Erw. #13
        self._buf.preload(wf, start_t)
        if self._prime_fn is not None:
            try:
                self._prime_fn()          # Modus A: Gate offen + Warmup skip
            except Exception:
                pass
