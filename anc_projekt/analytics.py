"""
analytics.py — Block-genaues Analyse- und Ueberwachungsmodul fuer RANC.

Thread-Modell (Producer/Consumer):
    push_block()        Audio-Callback-Thread: nur queue.put_nowait() — KEIN I/O
    _analytics_loop()   Daemon-Thread: Ring-Buffer, Anomalien, CSV-Flush, SQLite

Kein Import von main.py.  Externe Abhaengigkeiten: nur numpy (kein scipy noetig).
"""
import collections
import csv
import json
import os
import queue
import sqlite3
import threading
import time
from datetime import datetime

import numpy as np

import config

# ── Optional: Anomalien in bestehende ranc_events.csv routen ─────────────────
# Wenn event_logger importierbar ist (Normalfall), landen Warnungen automatisch
# in ranc_events.csv.  Sonst: eigene Datei im analytics_log-Verzeichnis.
try:
    from event_logger import LOG as _event_log
except ImportError:
    _event_log = None

# ── Pfade ─────────────────────────────────────────────────────────────────────
_DIR              = os.path.dirname(os.path.abspath(__file__))
ANALYTICS_LOG_DIR = os.path.join(_DIR, "analytics_log")
ANALYTICS_DB_FILE = os.path.join(_DIR, "analytics.db")

# ── Konfigurations-Konstanten ─────────────────────────────────────────────────
RINGBUF_SIZE     = 10_000   # max. gepufferte Bloecke im Ring-Buffer
WINDOW_SIZE      =    500   # Sliding-Window fuer Muster-Analyse (Bloecke)
FLUSH_INTERVAL_S =   60.0   # CSV-Flush-Intervall in Sekunden
QUEUE_MAXSIZE    =    500   # max. Eintraege in der Audio→Analytics-Queue

# Anomalie-Schwellen
_BLOCK_DT_MS          = config.BLOCK_SIZE / config.SAMPLE_RATE * 1000.0  # ~11.6 ms
_DROPOUT_THRESH_MS    = 2.0 * _BLOCK_DT_MS   # >2x normale Block-Dauer = Aussetzer
_CLIPPING_DBFS        = -1.0                  # dBFS-Schwelle
_CLIPPING_RMS         = 10 ** (_CLIPPING_DBFS / 20.0)  # ≈ 0.891
_DIV_TREND_BLOCKS     =   10   # Fensterlaenge fuer Divergenz-Trend
_GATE_STUCK_S         = 30.0   # Sekunden bis Gate-Stuck-Warnung
_AMPL_CONSEC_BLOCKS   =    5   # aufeinanderfolgende Bloecke fuer Verstaerkungs-Warnung
_AMPL_DB_THRESH       = -3.0   # dB-Schwelle (suppression_db < -3)
_GRACE_S              = 10.0   # Anlaufzeit: keine Gate-Stuck-Warnungen in den ersten 10 s

# Anomalie-Typen (als Modul-Konstanten exportiert)
WARN_DIVERGENCE_TREND = "WARN_DIVERGENZ_TREND"
WARN_GATE_STUCK       = "WARN_GATE_HAENGT"
WARN_CLIPPING         = "WARN_CLIPPING"
WARN_DROPOUT          = "WARN_AUSSETZER"
WARN_AMPLIFICATION    = "WARN_VERSTAERKUNG"

_WARN_LABELS = {
    WARN_DIVERGENCE_TREND: "Divergenz-Trend (Filtergewichte monoton steigend)",
    WARN_GATE_STUCK:       "Gate dauerhaft unveraendert (offen oder geschlossen)",
    WARN_CLIPPING:         "Clipping am Eingang (Pegel zu hoch)",
    WARN_DROPOUT:          "Audio-Aussetzer (Callback zu langsam)",
    WARN_AMPLIFICATION:    "Filter verstaerkt Signal (negative Daempfung)",
}

# CSV-Header fuer den Ring-Buffer-Log
_CSV_HEADER = [
    "timestamp", "input_rms_db", "output_rms_db", "suppression_db",
    "gate_open", "divergence_flag", "classifier_label",
    "callback_duration_ms", "filter_norm",
]


# ── Analytics-Klasse ──────────────────────────────────────────────────────────

class Analytics:
    """
    Block-genaues Analyse- und Ueberwachungsmodul.

    Oeffentliche API:
        analytics = Analytics()           # Instanz erzeugen
        analytics.start()                 # Daemon-Thread starten
        analytics.push_block(data_dict)   # aus Audio-Callback (non-blocking)
        analytics.stop()                  # stoppen, flushen, Report schreiben
        analytics.get_anomalies()         # aktuelle Anomalie-Liste
        analytics.get_window_stats()      # aktuelle Fenster-Statistiken

    Optionaler Callback:
        analytics.on_anomaly = fn(typ, nachricht)   # aus beliebigem Thread setzbar
    """

    def __init__(self):
        os.makedirs(ANALYTICS_LOG_DIR, exist_ok=True)

        self._session_ts    = ""       # Zeitstempel fuer Dateinamen (bei start() gesetzt)
        self._session_start = 0.0

        # Queue: Audio-Thread → Analytics-Thread
        self._q             = queue.Queue(maxsize=QUEUE_MAXSIZE)
        self._dropped_blocks = 0       # Zaehler verworfener Bloecke (GIL-atomares int)

        # Ring-Buffer: alle empfangenen Bloecke (nur Analytics-Thread liest/schreibt)
        self._ring          = collections.deque(maxlen=RINGBUF_SIZE)

        # Noch nicht in CSV geschriebene Bloecke
        self._unflushed     = []
        self._last_flush    = 0.0

        # Anomalien dieser Session (Analytics-Thread schreibt, get_anomalies liest)
        self._anomalies     = []
        self._anomaly_lock  = threading.Lock()

        # Callback fuer Echtzeit-Anomalie-Events (Optional)
        self.on_anomaly     = None   # fn(typ: str, nachricht: str)

        # Fenster-Statistiken (Analytics-Thread schreibt, get_window_stats liest)
        self._window_stats  = {}
        self._stats_lock    = threading.Lock()

        # SQLite fuer Langzeit-Korrelation
        self._db            = None

        # Interne Anomalie-Zustandsmaschinen (nur Analytics-Thread)
        self._filter_norms  = collections.deque(maxlen=_DIV_TREND_BLOCKS)
        self._gate_state    = None    # letzter gate_open-Wert
        self._gate_stuck_since = None
        self._ampl_count    = 0       # aufeinanderfolgende Verstaerkungs-Bloecke

        self._running = False
        self._thread  = None

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def start(self):
        """Startet den Analytics-Daemon-Thread. Idempotent."""
        if self._running:
            return
        self._session_ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._session_start = time.time()
        self._dropped_blocks = 0
        self._ring.clear()
        self._unflushed     = []
        self._last_flush    = time.time()
        with self._anomaly_lock:
            self._anomalies.clear()
        with self._stats_lock:
            self._window_stats.clear()
        self._filter_norms.clear()
        self._gate_state       = None
        self._gate_stuck_since = None
        self._ampl_count       = 0

        self._db = sqlite3.connect(ANALYTICS_DB_FILE, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._init_db_schema()

        self._running = True
        self._thread  = threading.Thread(target=self._analytics_loop,
                                         name="analytics", daemon=True)
        self._thread.start()

    def stop(self):
        """Stoppt Thread, flusht alle Daten, generiert Session-Report.
        Gibt das Report-Dict zurueck."""
        if not self._running:
            return {}
        self._running = False
        try:
            self._q.put_nowait(None)    # Wakeup-Sentinel
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        # Letzter Flush + Report (im aufrufenden Thread)
        self._flush_csv(force=True)
        report = self.generate_session_report()
        self._write_report(report)
        if self._db is not None:
            self._db.close()
            self._db = None
        return report

    # ── Producer-API (Audio-Callback-Thread) ───────────────────────────────────

    def push_block(self, data):
        """
        Aus Audio-Callback: NIEMALS blockierend.  Bei voller Queue wird der
        Block lautlos verworfen (Zaehler in _dropped_blocks erhoehen).

        Erwartete Felder in data (dict):
            timestamp           float  time.time()
            input_rms           float  RMS des Eingangsignals (linear, 0..1)
            output_rms          float  RMS des Anti-Signals (linear, 0..1)
            suppression_db      float  Konvergenz-Proxy aus anc_filter (0..30)
                                       Oder: 20*log10(output_rms/input_rms) fuer echte Messung
            gate_open           bool   True = Pegel ueber Gate-Schwelle
            divergence_flag     bool   True = Divergenz erkannt (anc_filter.divergence_detected)
            classifier_label    str    Label aus noise_classifier (oder '')
            callback_duration_ms float Messung der Callback-Dauer
            filter_norm         float  Filtergewicht-Skalar (anc_filter.get_status()['filter_norm'])
        """
        try:
            self._q.put_nowait(data)
        except queue.Full:
            self._dropped_blocks += 1  # GIL-atomares int-Inkrement

    # ── Consumer (Analytics-Thread) ────────────────────────────────────────────

    def _analytics_loop(self):
        """Haupt-Loop: Queue leeren, Ring-Buffer befuellen, Anomalien pruefen."""
        while self._running:
            try:
                item = self._q.get(timeout=1.0)
            except queue.Empty:
                # Tick: Flush + Fenster-Update auch ohne neuen Block
                self._flush_csv()
                self._update_window_stats()
                continue

            if item is None:    # Sentinel bei stop()
                break

            self._ring.append(item)
            self._unflushed.append(item)

            self._check_anomalies(item)

            self._flush_csv()

            # Fenster-Statistik alle 10 Bloecke aktualisieren
            if len(self._ring) % 10 == 0:
                self._update_window_stats()

            # Stunden-Korrelation alle ~500 Bloecke (~5.8 s) in SQLite speichern
            if len(self._ring) % 500 == 0:
                self._save_hourly_sample(item)

        # Finaler Flush nach Schleifenende
        self._flush_csv(force=True)
        self._update_window_stats()

    # ── Anomalie-Erkennung ─────────────────────────────────────────────────────

    def _check_anomalies(self, blk):
        """Prueft einen Block auf alle Anomalie-Typen.  Nur Analytics-Thread."""
        ts  = blk.get("timestamp", time.time())

        # Anlaufzeit: Gate-Stuck-Warnungen erst nach _GRACE_S ignorieren
        session_age = ts - self._session_start

        # 1) WARN_DIVERGENCE_TREND: filter_norm monoton steigend ueber N Bloecke
        fn = blk.get("filter_norm", 1.0)
        self._filter_norms.append(fn)
        if len(self._filter_norms) == _DIV_TREND_BLOCKS:
            norms = list(self._filter_norms)
            if all(norms[i] < norms[i + 1] for i in range(_DIV_TREND_BLOCKS - 1)):
                self._emit_anomaly(
                    WARN_DIVERGENCE_TREND,
                    f"Filtergewicht stieg {_DIV_TREND_BLOCKS} Bloecke monoton "
                    f"(aktuell {fn:.4f}) — moegliche Divergenz",
                    ts,
                )
                self._filter_norms.clear()  # Reset: naechste Warnung erst nach N neuen Bloecken

        # 2) WARN_GATE_STUCK: gate_open fuer > _GATE_STUCK_S unveraendert
        gate = bool(blk.get("gate_open", False))
        if self._gate_state is None:
            self._gate_state       = gate
            self._gate_stuck_since = ts
        elif gate != self._gate_state:
            self._gate_state       = gate
            self._gate_stuck_since = ts
        elif session_age > _GRACE_S:
            stuck_s = ts - (self._gate_stuck_since or ts)
            if stuck_s >= _GATE_STUCK_S:
                zustand = "offen" if gate else "geschlossen"
                self._emit_anomaly(
                    WARN_GATE_STUCK,
                    f"Gate seit {stuck_s:.0f} s dauerhaft {zustand} — "
                    f"Gate-Threshold oder Raumakustik pruefen",
                    ts,
                )
                # Reset: naechste Warnung erst nach weiteren _GATE_STUCK_S
                self._gate_stuck_since = ts

        # 3) WARN_CLIPPING: Eingangs-RMS ueber -1 dBFS
        rms_in = blk.get("input_rms", 0.0)
        if rms_in > _CLIPPING_RMS:
            pegel = 20.0 * np.log10(max(rms_in, 1e-10))
            self._emit_anomaly(
                WARN_CLIPPING,
                f"Eingangs-RMS {pegel:.1f} dBFS (Schwelle {_CLIPPING_DBFS:.0f} dBFS) "
                f"— Mikrofonpegel senken",
                ts,
            )

        # 4) WARN_DROPOUT: Callback-Dauer > 2x normale Block-Zeit
        cb_ms = blk.get("callback_duration_ms", 0.0)
        if cb_ms > _DROPOUT_THRESH_MS:
            self._emit_anomaly(
                WARN_DROPOUT,
                f"Callback {cb_ms:.1f} ms (Normal {_BLOCK_DT_MS:.1f} ms, "
                f"Schwelle {_DROPOUT_THRESH_MS:.1f} ms) — BLOCK_SIZE erhoehen?",
                ts,
            )

        # 5) WARN_AMPLIFICATION: suppression_db < -3 dB ueber _AMPL_CONSEC_BLOCKS Bloecke
        sup_db = blk.get("suppression_db", 0.0)
        if sup_db < _AMPL_DB_THRESH:
            self._ampl_count += 1
            if self._ampl_count >= _AMPL_CONSEC_BLOCKS:
                self._emit_anomaly(
                    WARN_AMPLIFICATION,
                    f"Konvergenz-Proxy {sup_db:.1f} dB fuer {self._ampl_count} "
                    f"Bloecke unter {_AMPL_DB_THRESH:.0f} dB — Kalibrierung pruefen",
                    ts,
                )
                self._ampl_count = 0   # Reset nach Warnung
        else:
            self._ampl_count = 0

    def _emit_anomaly(self, typ, nachricht, ts=None):
        """Anomalie registrieren, Callback feuern, in Ereignis-Log schreiben."""
        ts     = ts or time.time()
        ts_iso = datetime.fromtimestamp(ts).isoformat(timespec="seconds")
        with self._anomaly_lock:
            self._anomalies.append((ts_iso, typ, nachricht))
        # Echtzeit-Callback (z.B. fuer GUI-Popup)
        if self.on_anomaly is not None:
            try:
                self.on_anomaly(typ, nachricht)
            except Exception:
                pass
        # Ereignis-Log: wenn event_logger verfuegbar → ranc_events.csv
        # andernfalls → eigene analytics_log/anomalies_SESSION.csv
        if _event_log is not None:
            _event_log.log(typ, quelle="analytics", extra=nachricht)
        else:
            _append_anomaly_row(
                os.path.join(ANALYTICS_LOG_DIR, f"anomalies_{self._session_ts}.csv"),
                ts_iso, typ, nachricht,
            )

    # ── Fenster-Statistiken ────────────────────────────────────────────────────

    def _update_window_stats(self):
        """Berechnet Sliding-Window-Metriken.  Nur Analytics-Thread."""
        if len(self._ring) < 2:
            return
        window = list(self._ring)[-WINDOW_SIZE:]

        sup_arr   = np.array([b.get("suppression_db", 0.0) for b in window], dtype=np.float64)
        gate_arr  = [b.get("gate_open", False) for b in window]
        labels    = [b.get("classifier_label", "") for b in window if b.get("classifier_label")]

        avg_sup  = float(np.mean(sup_arr))
        gate_pct = 100.0 * sum(gate_arr) / len(gate_arr)

        # Linearer Trend: manuelle Linreg (numpy polyfit reicht, kein scipy noetig)
        n    = len(sup_arr)
        x    = np.arange(n, dtype=np.float64)
        slope = float(np.polyfit(x, sup_arr, 1)[0])   # dB / Block
        if slope > 0.01:
            trend = "steigend"
        elif slope < -0.01:
            trend = "fallend"
        else:
            trend = "stabil"

        # Haeufigste Classifier-Labels (Counter aus collections, kein weiterer Import)
        label_counts = collections.Counter(l for l in labels if l)
        top_labels   = [l for l, _ in label_counts.most_common(3)]

        stats = {
            "window_size":           n,
            "avg_suppression_db":    round(avg_sup, 2),
            "gate_duty_cycle_pct":   round(gate_pct, 1),
            "suppression_trend":     trend,
            "slope_db_per_block":    round(slope, 5),
            "top_labels":            top_labels,
        }
        with self._stats_lock:
            self._window_stats = stats

    # ── Public Query-API ───────────────────────────────────────────────────────

    def get_anomalies(self):
        """Gibt eine thread-safe Kopie aller Anomalie-Eintraege zurueck.
        Jedes Element: (timestamp_iso, typ, nachricht)."""
        with self._anomaly_lock:
            return list(self._anomalies)

    def get_window_stats(self):
        """Gibt eine thread-safe Kopie der aktuellen Fenster-Statistiken zurueck."""
        with self._stats_lock:
            return dict(self._window_stats)

    # ── CSV-Flush ─────────────────────────────────────────────────────────────

    def _flush_csv(self, force=False):
        """Schreibt ausstehende Bloecke in die Session-CSV.  Nur Analytics-Thread."""
        now = time.time()
        if not force and (now - self._last_flush < FLUSH_INTERVAL_S):
            return
        if not self._unflushed:
            self._last_flush = now
            return

        path     = os.path.join(ANALYTICS_LOG_DIR, f"session_{self._session_ts}.csv")
        new_file = not os.path.isfile(path)
        rows     = self._unflushed
        self._unflushed   = []
        self._last_flush  = now

        try:
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new_file:
                    f.write(f"# RANC Analytics-Log — Session {self._session_ts}\n")
                    f.write(f"# SAMPLE_RATE={config.SAMPLE_RATE}  "
                            f"BLOCK_SIZE={config.BLOCK_SIZE}  "
                            f"MU={config.MU}\n")
                    w.writerow(_CSV_HEADER)
                for blk in rows:
                    ts_val  = blk.get("timestamp", now)
                    rms_in  = blk.get("input_rms",  0.0)
                    rms_out = blk.get("output_rms", 0.0)
                    w.writerow([
                        datetime.fromtimestamp(ts_val).isoformat(timespec="milliseconds"),
                        round(20.0 * np.log10(max(rms_in,  1e-10)), 2),
                        round(20.0 * np.log10(max(rms_out, 1e-10)), 2),
                        round(blk.get("suppression_db",       0.0), 2),
                        int(bool(blk.get("gate_open",         False))),
                        int(bool(blk.get("divergence_flag",   False))),
                        blk.get("classifier_label",           ""),
                        round(blk.get("callback_duration_ms", 0.0), 2),
                        round(blk.get("filter_norm",          1.0), 4),
                    ])
        except OSError:
            # Datei gesperrt (z.B. Excel) — Zeilen zwischenspeichern
            self._unflushed = rows + self._unflushed

    # ── SQLite Langzeit-Korrelation ────────────────────────────────────────────

    def _init_db_schema(self):
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS hourly_stats (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                recorded_at      TEXT    NOT NULL,
                weekday          INTEGER NOT NULL,
                hour             INTEGER NOT NULL,
                avg_suppression  REAL,
                avg_input_rms_db REAL,
                noise_label      TEXT
            )
        """)
        self._db.commit()

    def _save_hourly_sample(self, blk):
        """Einen Stunden-Messpunkt fuer Langzeit-Tageszeit-Korrelation sichern."""
        if self._db is None:
            return
        ts  = blk.get("timestamp", time.time())
        dt  = datetime.fromtimestamp(ts)
        with self._stats_lock:
            stats = dict(self._window_stats)
        rms_in = blk.get("input_rms", 0.0)
        try:
            top = stats.get("top_labels", [])
            self._db.execute(
                """INSERT INTO hourly_stats
                   (recorded_at, weekday, hour, avg_suppression,
                    avg_input_rms_db, noise_label)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    dt.isoformat(timespec="seconds"),
                    dt.weekday(),          # 0=Montag … 6=Sonntag
                    dt.hour,
                    stats.get("avg_suppression_db"),
                    round(20.0 * np.log10(max(rms_in, 1e-10)), 2),
                    top[0] if top else None,
                ),
            )
            self._db.commit()
        except sqlite3.Error:
            pass   # DB-Fehler darf Session nicht unterbrechen

    # ── Session-Report ─────────────────────────────────────────────────────────

    def generate_session_report(self):
        """Generiert den Session-Report als Dict.
        Kann auch waehrend laufender Session aufgerufen werden (thread-safe)."""
        now      = time.time()
        duration = now - self._session_start
        blocks   = list(self._ring)
        total    = len(blocks)

        if total == 0:
            return {
                "session_ts":         self._session_ts,
                "session_duration_s": round(duration, 1),
                "total_blocks":       0,
                "hinweis":            "Keine Bloecke empfangen.",
                "recommendations":    ["System pruefen: kein Audio-Eingang?"],
            }

        sup_vals  = [b.get("suppression_db", 0.0) for b in blocks]
        gate_vals = [b.get("gate_open", False)     for b in blocks]
        labels    = [b.get("classifier_label", "")  for b in blocks
                     if b.get("classifier_label")]

        avg_sup  = float(np.mean(sup_vals))
        max_sup  = float(np.max(sup_vals))
        min_sup  = float(np.min(sup_vals))
        gate_pct = 100.0 * sum(gate_vals) / total

        with self._anomaly_lock:
            anomalies_copy = list(self._anomalies)
        anom_counts = dict(collections.Counter(a[1] for a in anomalies_copy))

        label_counts = collections.Counter(l for l in labels if l)
        top_labels   = [l for l, _ in label_counts.most_common(5)]

        recs = _build_recommendations(gate_pct, anom_counts, avg_sup,
                                      self._dropped_blocks, total)

        return {
            "session_ts":           self._session_ts,
            "session_duration_s":   round(duration, 1),
            "total_blocks":         total,
            "blocks_gated_pct":     round(gate_pct, 1),
            "avg_suppression_db":   round(avg_sup, 2),
            "max_suppression_db":   round(max_sup, 2),
            "min_suppression_db":   round(min_sup, 2),
            "anomaly_counts":       anom_counts,
            "top_noise_labels":     top_labels,
            "dropped_blocks":       self._dropped_blocks,
            "recommendations":      recs,
        }

    def _write_report(self, report):
        """Report als JSON + lesbaren Text im analytics_log-Verzeichnis speichern."""
        ts = self._session_ts
        try:
            with open(os.path.join(ANALYTICS_LOG_DIR, f"report_{ts}.json"),
                      "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
        except OSError:
            pass
        try:
            with open(os.path.join(ANALYTICS_LOG_DIR, f"report_{ts}.txt"),
                      "w", encoding="utf-8") as f:
                f.write(_format_report_text(report))
        except OSError:
            pass


# ── Modul-Ebene: Hilfsfunktionen ──────────────────────────────────────────────

def _append_anomaly_row(path, ts_iso, typ, nachricht):
    """Fallback: Anomalie-Zeile in eigene CSV schreiben (wenn event_logger fehlt)."""
    _HDR = ["timestamp", "typ", "nachricht"]
    try:
        new_file = not os.path.isfile(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(_HDR)
            w.writerow([ts_iso, typ, nachricht])
    except OSError:
        pass


def _build_recommendations(gate_pct, anom_counts, avg_sup, dropped, total):
    """Menschenlesbare Handlungsempfehlungen aus den Session-Metriken ableiten."""
    recs = []

    # Gate zu oft geschlossen: Threshold vermutlich zu hoch
    if gate_pct < 20.0:
        recs.append(
            f"Gate-Threshold zu hoch: Gate war nur {gate_pct:.0f} % der Zeit offen. "
            f"Kalibrierung durchfuehren oder GATE_THRESHOLD_DBFS absenken "
            f"(aktuell {config.GATE_THRESHOLD_DBFS} dBFS)."
        )

    # Haeufige Divergenz-Trends: MU reduzieren
    div_n = anom_counts.get(WARN_DIVERGENCE_TREND, 0)
    if div_n >= 3:
        mu_new = round(config.MU * 0.7, 5)
        recs.append(
            f"Haeufige Divergenz-Trends ({div_n}x). "
            f"Lernrate MU reduzieren: {config.MU} → {mu_new} (in config.py)."
        )

    # Clipping: Mikrofonpegel senken
    clip_n = anom_counts.get(WARN_CLIPPING, 0)
    if clip_n >= 5:
        recs.append(
            f"Clipping erkannt ({clip_n}x). "
            f"Mikrofon-Eingangspegel in der Systemsteuerung senken."
        )

    # Audio-Aussetzer: Block-Groesse erhoehen
    drop_n = anom_counts.get(WARN_DROPOUT, 0)
    if drop_n >= 10:
        bs_new = min(config.BLOCK_SIZE * 2, 2048)
        recs.append(
            f"Audio-Aussetzer ({drop_n}x). "
            f"BLOCK_SIZE erhoehen: {config.BLOCK_SIZE} → {bs_new} "
            f"(mehr Latenz, aber stabiler)."
        )

    # Verstaerkung: Kalibrierung oder Delay-Korrektur
    ampl_n = anom_counts.get(WARN_AMPLIFICATION, 0)
    if ampl_n >= 5:
        recs.append(
            f"Filter hat Signal verstaerkt ({ampl_n}x). "
            f"Kalibrierung empfohlen: SECONDARY_PATH_DELAY koennte falsch sein."
        )

    # Verworfene Bloecke: System unter Last
    if dropped > 0 and total > 0:
        drop_pct = 100.0 * dropped / (total + dropped)
        if drop_pct > 1.0:
            recs.append(
                f"{dropped} Analytics-Bloecke verworfen ({drop_pct:.1f} %). "
                f"System unter hoher Last — QUEUE_MAXSIZE in analytics.py erhoehen."
            )

    if not recs:
        recs.append("Keine Auffaelligkeiten. System lief stabil.")

    return recs


def _format_report_text(report):
    """Lesbarer Langtext-Report (fuer GUI-Popup oder Textdatei)."""
    lines = [
        "=" * 62,
        f"  RANC Session-Report  [{report.get('session_ts', '')}]",
        "=" * 62,
        f"  Dauer:              {report.get('session_duration_s', 0):.0f} s",
        f"  Bloecke gesamt:     {report.get('total_blocks', 0)}",
        f"  Gate offen:         {report.get('blocks_gated_pct', 0):.1f} %",
        f"  Verworfene Bloecke: {report.get('dropped_blocks', 0)}",
        "",
        "  Daempfung (Konvergenz-Proxy 0–30 dB):",
        f"    Mittelwert:  {report.get('avg_suppression_db', 0):.2f} dB",
        f"    Maximum:     {report.get('max_suppression_db', 0):.2f} dB",
        f"    Minimum:     {report.get('min_suppression_db', 0):.2f} dB",
        "",
        "  Anomalien:",
    ]
    anom = report.get("anomaly_counts", {})
    if anom:
        for typ, cnt in sorted(anom.items(), key=lambda x: -x[1]):
            label = _WARN_LABELS.get(typ, typ)
            lines.append(f"    {cnt:3d}x  {label}")
    else:
        lines.append("    Keine")

    top = report.get("top_noise_labels", [])
    if top:
        lines += ["", f"  Haeufigste Geraeusch-Labels:  {', '.join(top)}"]

    lines += ["", "  Empfehlungen:"]
    for rec in report.get("recommendations", []):
        first = True
        for part in _wrap(rec, 58):
            lines.append(f"    {'→ ' if first else '  '}{part}")
            first = False
    lines.append("=" * 62)
    return "\n".join(lines) + "\n"


def _wrap(text, width):
    """Einfacher Zeilenumbruch ohne externe Abhaengigkeiten."""
    words, lines, line = text.split(), [], ""
    for w in words:
        if line and len(line) + 1 + len(w) > width:
            lines.append(line)
            line = w
        else:
            line = (line + " " + w).lstrip()
    if line:
        lines.append(line)
    return lines or [""]


# ── Integration-Hinweis fuer main.py ──────────────────────────────────────────
#
# 1) IMPORT + INIT  (Modulebene in main.py, nach den anderen Importen):
#
#    from analytics import Analytics
#    analytics = Analytics()
#
# 2) START  (im START-Handler, direkt nach audio_io.start()):
#
#    analytics.start()
#    analytics.on_anomaly = lambda typ, msg: window.write_event_value("-ANALYTICS-WARN-", (typ, msg))
#
# 3) PUSH BLOCK  (am Ende von audio_callback(), nach dem RMS-Berechnen):
#
#    _cb_t1 = time.monotonic()   # am Anfang von audio_callback setzen
#    analytics.push_block({
#        "timestamp":            time.time(),
#        "input_rms":            rms,
#        "output_rms":           float(np.sqrt(np.mean(y ** 2))),
#        "suppression_db":       anc_filter.attenuation_db,
#        "gate_open":            rms > anc_filter.gate_threshold,
#        "divergence_flag":      anc_filter.divergence_detected,
#        "classifier_label":     pattern_learner.get_last_classification()[0]
#                                if pattern_learner else "",
#        "callback_duration_ms": (time.monotonic() - _cb_t1) * 1000.0,
#        "filter_norm":          anc_filter.get_status()["filter_norm"],
#    })
#
# 4) STOP  (im STOP-Handler, nach audio_io.stop()):
#
#    report = analytics.stop()
#    # Optional: report["recommendations"] als Popup anzeigen
#
# 5) GUI-EVENT -ANALYTICS-WARN- verarbeiten (im Event-Loop):
#
#    elif event == "-ANALYTICS-WARN-":
#        typ, msg = values["-ANALYTICS-WARN-"]
#        sg.popup_no_wait(f"Analytics-Warnung\n{typ}\n\n{msg}", title="RANC")
#
# (keine Aenderungen an main.py vornehmen — nur obige 4-5 Zeilen einfuegen)
