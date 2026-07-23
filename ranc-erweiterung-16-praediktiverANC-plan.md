# Erweiterung #16 — Implementierungsplan: Prädiktiver Schritt-ANC mit Multi-Muster-Erkennung

Stand: 2026-07-14
Basis: `ranc-erweiterung-16-praediktiverANC-konzept.md`
Status: Plan — bereit zur Umsetzung

---

## 0. Überblick

Gleicher Nachbar, verschiedene Gangarten (normal, schnell, schwere Schuhe): jedes
Schrittmuster bekommt einen eigenen DB-Eintrag mit **Fingerprint** (Identität),
**Timing-Statistik** (Schrittabstand Mittelwert/Streuung) und **Waveform-Template**
(phasenumgekehrter Impuls als `.npy`). Nach 3 erkannten Schritten sagt der
`StepPredictor` den nächsten Aufprall voraus und lädt das Template so in einen
lock-freien `AntiSignalBuffer`, dass es — um die Systemlatenz vorverlegt —
zeitgleich mit dem realen Bodenschall aus dem Lautsprecher kommt.

**Neue Datei:** `anc_projekt/step_predictor.py` (`StepPredictor` + `AntiSignalBuffer`)
**Geänderte Dateien:** `config.py`, `pattern_db.py`, `pattern_learner.py`, `anc_engine.py`, `audio_io.py`, `main.py`

---

## 1. Architektur-Entscheidungen (begründet)

### E1 — Template-Länge: 200 ms Aufnahme, Wiedergabe dynamisch auf 0.6 × Schrittabstand gekürzt

- **Aufnahme fix 200 ms** (+ 2 Blöcke Pre-Roll ≈ 23 ms für den Attack): deckt die
  80–250-ms-Impulsdauer aus dem Konzept ab, hält aber die `_tpl_queue`-Payload klein
  (200 ms × 44100 ≈ 8820 Samples ≈ 70 KB float64 — unkritisch).
- **Wiedergabe gekürzt auf `min(Template-Länge, 0.6 × stride)`**: bei schnellem Gang
  (Stride 400 ms) würde ein 200-ms-Template 50 % Duty-Cycle erreichen und sich mit dem
  nächsten Impuls/Template überlappen. Die Kürzung passiert in `set_template()` beim
  Vorbereiten (inkl. neu angewendetem Fade-out), nicht in der DB — das gespeicherte
  Template bleibt vollständig.
- Die dynamische Onset-to-noise-floor-Messung aus dem Konzept (Kapitel „Offene Fragen 2")
  ist **Stufe 2** — für die Erstimplementierung reicht die fixe Länge.

### E2 — Schritte bis zur Prediction: 3 Impacts für Timing-Anzeige, Wiedergabe erst ab 3 Intervallen UND CV < 0.25

- 2 Intervalle (= 3 Impacts) sind das Minimum für einen Mittelwert → erste Prognose/Anzeige.
- **Template-Wiedergabe** zusätzlich erst wenn der Variationskoeffizient der letzten
  (max. 5) Intervalle unter 0.25 liegt. Biomechanik-Schätzung aus dem Konzept:
  5–10 % Varianz bei konstantem Gehen — CV 0.25 ist großzügig genug für echte Schritte
  und blockt chaotisches Klopfen/Poltern zuverlässig.
- **Multi-Muster-Bonus:** Bei einem Fingerprint-Match mit gespeicherter
  `timing_mean_ms` wird die Intervall-Historie mit dem gespeicherten Wert **geseedet**
  (2 Pseudo-Intervalle) — die Wiedergabe startet dann schon nach dem **ersten** real
  gemessenen, konsistenten Intervall statt nach dreien.

### E3 — Falsche Prediction: Template läuft durch, retrospektive Miss-Zählung, 2 Misses → Reset

Ein Abbruch mid-play ist prinzipbedingt sinnlos: das Template startet ja
`latency + safety` **vor** dem vorhergesagten Aufprall — ob die Prognose falsch war,
weiß man erst, wenn das Template schon (fast) durchgespielt ist (≤ 200 ms).
Absicherung stattdessen dreifach:

1. **Leise spielen:** `TPL_GAIN = 0.5` + Peak-Normierung auf max. 0.5 → ein
   fälschlich gespieltes Template ist ein leiser dumpfer Puls, keine Störung.
2. **Retrospektive Trefferkontrolle:** kommt der nächste Impact nicht innerhalb
   ±25 % des Strides um den vorhergesagten Zeitpunkt → Miss. **2 Misses in Folge**
   → `reset()`: Timer canceln, Buffer leeren, Intervalle verwerfen, neu sammeln.
3. **Pausen-Reset:** bleibt ein Schritt > `PRED_MAX_INTERVAL_S` (3 s) aus → Reset
   (Konzept-Vorgabe).

### E4 — FxLMS pausiert NICHT während der Template-Wiedergabe

Der FxLMS (`anc_engine.py` Zeile 359–367) hat bereits einen eigenen
Transient-Detektor: `rms_fast > 4 × rms_smooth` → `_out_gain = 0` für 150 ms.
**Genau beim Schritt-Impact mutet sich der Phaseninverter also selbst** — das
Template und der FxLMS-Ausgang überlappen im Impact-Moment praktisch nie mit
voller Amplitude. Additive Mischung + `np.clip(-1, 1)` reicht als Schutz
(Konzept „Offene Fragen 6"). Ein explizites Pausieren würde zusätzlich Zustand in
den Audio-Callback tragen — unnötig. Siehe Abschnitt 7 (Abgrenzung).

### E5 — Timer nur zum Vorladen, Phasen-Ausrichtung über Zeitstempel im Callback

`threading.Timer` unter Windows hat ~15.6 ms Tick-Jitter (Konzept „Offene Fragen 4").
Deshalb bestimmt **nicht der Timer-Zeitpunkt** die Wiedergabe-Phase:

- Der Timer feuert `PRED_SAFETY_MS` (20 ms) **zu früh** und legt nur
  `[Template, soll_start_t]` per GIL-atomarem Slot-Swap in den `AntiSignalBuffer`.
- Der Audio-Callback berechnet **pro Block** den Sample-Offset aus
  `time.monotonic() − soll_start_t` — selbstkorrigierend, Timer-Jitter fällt
  komplett raus. Restfehler: Block-Quantisierung ±½ Block (±5.8 ms bei 512) +
  Latenz-Schätzfehler.
- `soll_start_t = predicted_impact − output_latency`: der Block, den der Callback
  zur Zeit T übergibt, ist erst T + Output-Latenz hörbar — deshalb wird die
  **Output**-Latenz (neu: `audio_io.output_latency_ms`, PortAudio-Messwert)
  subtrahiert, plus manuell trimmbarer Offset `PRED_LATENCY_OFFSET_MS`
  (bis Erweiterung #14 den echten Roundtrip misst).

### E6 — Threading-Modell (konsequent nach bestehenden Mustern)

| Pfad | Mechanismus | Vorbild im Code |
|---|---|---|
| Impact-Timestamp aus Audio-Callback | `deque.append` + `Event.set` (non-blocking) | Konzept-Datenfluss |
| Waveform-Rohdaten aus Audio-Callback | Block-Liste sammeln → `Queue.put_nowait` | `PatternLearner._fp_queue` |
| Template → Audio-Callback | Slot-Swap (EIN Referenz-Assignment) | `NotchBank._slot`, `FxLMSFilter._bp_slot` |
| Klassifikation/Fingerprint/DB | eigener Daemon-Thread (`_tpl_worker`) | `_fp_worker` |
| GUI-Updates aus fremden Threads | `window.write_event_value` | alle bestehenden Callbacks |

Kein FFT, kein SQLite, kein Lock-Wait im Audio-Callback — die Key Constraints
aus `CLAUDE.md` bleiben eingehalten.

### E7 — DB: Footstep-Muster strikt von Stationär-Mustern getrennt

Neue Spalten (`ALTER TABLE`, rückwärtskompatibel) + separates `.npy` für die
Waveform (`waveform_file`), **nicht** im `weight_file` — sonst würde
`_check_convergence()` → `update_weights()` das Template mit einem Gain-Array
überschreiben. `find_best_match()` bekommt `only_type` / `exclude_type`:

- Footstep-Matching sucht **nur** `noise_type='footstep_waveform'`.
- Die drei bestehenden Match-Aufrufe in `pattern_learner.py` **schließen**
  Footstep-Muster **aus** — sonst würde `preload_weights()` versehentlich mit
  einem Footstep-Platzhalter-Gain gefüttert.

`waveform_file` als vierte neue Spalte (zusätzlich zu den drei aus der Aufgabe):
explizit ist robuster als Pfad-Ableitung aus `weight_file`.

### E8 — Opt-in per GUI-Checkbox

Wiedergabe eines synthetischen Signals ist der invasivste Eingriff des Systems
bisher → Checkbox „Prädiktiv" (Default AUS, in `settings.json` persistiert).
Timing-**Anzeige** (Rhythmus-Erkennung, Muster-Speicherung) läuft immer;
nur die **Wiedergabe** hängt an der Checkbox.

---

## 2. Neue / geänderte Dateien — vollständiger Code

### 2.1 `config.py` — Konstanten anhängen

**Einfügepunkt:** ans Dateiende, nach dem Block `LEARN_PROGRESS_S = 0.5` (Zeile 109).

```python
# ── Prädiktiver Schritt-ANC (Erweiterung #16) ─────────────────────────
# Timing-Vorhersage
PRED_MIN_INTERVAL_S    = 0.25   # Refraktärzeit: schnellster plausibler Schritt (~240 BPM);
                                # darunter = Prellen/Nachhall desselben Aufpralls
PRED_MAX_INTERVAL_S    = 3.0    # Pause > 3 s -> Predictor-Reset (Konzept-Vorgabe)
PRED_HISTORY           = 5      # gleitender Mittelwert ueber die letzten 5 Intervalle
PRED_MIN_INTERVALS     = 2      # Intervalle (= 3 Impacts) bis zur ersten Prognose
PRED_MAX_CV            = 0.25   # Variationskoeffizient-Schwelle fuer Template-Wiedergabe
PRED_SAFETY_MS         = 20.0   # Timer feuert so viel FRUEHER (Windows-Tick ~15.6 ms)
PRED_MISS_LIMIT        = 2      # Fehlprognosen in Folge -> Reset + Wiedergabe-Stopp
PRED_HIT_TOL_FRAC      = 0.25   # |Ist - Soll| < 25 % des Strides = Treffer
PRED_LATENCY_OFFSET_MS = 0.0    # manueller Trimm auf audio_io.output_latency_ms
                                # (bis Erweiterung #14 den echten Roundtrip misst)
PRED_PERSIST_EVERY     = 10     # alle N Intervalle Timing-Statistik in die DB schreiben

# Waveform-Template
TPL_LEN_MS             = 200.0  # Aufnahmelaenge ab Onset
TPL_PREROLL_BLOCKS     = 2      # Bloecke VOR dem Onset mitschneiden (Attack)
TPL_GAIN               = 0.5    # Wiedergabe-Amplitude (Sicherheitsfaktor, s. Plan E3)
TPL_MAX_STRIDE_FRAC    = 0.6    # Wiedergabe-Laenge <= 60 % des Schrittabstands
TPL_FADE_IN_MS         = 5.0
TPL_FADE_OUT_MS        = 10.0
TPL_EMA_ALPHA          = 0.3    # Template-Drift (Konzept: EMA alle 10 Schritte)
TPL_EMA_EVERY          = 10
TPL_MATCH_THRESHOLD    = 0.80   # Fingerprint-Score fuer Schrittmuster (Impulse
                                # streuen staerker als stationaerer Bass -> < 0.85)
TPL_NEW_MIN_IMPACTS    = 3      # so viele konsistente Impulse bis NEUES Muster angelegt wird
TPL_NEW_SELF_SIM       = 0.80   # Mindest-Selbstaehnlichkeit der Kandidaten untereinander
FOOTSTEP_NOISE_TYPE    = "footstep_waveform"   # noise_type in patterns-Tabelle
```

---

### 2.2 `pattern_db.py` — Schema + Timing/Waveform-API

**Änderung 1 — Migration erweitern.** In `_init_schema()` (Zeile 85) die
Spaltenliste ersetzen:

```python
        # Migration: add columns to existing DBs that lack them
        for col, defn in [
            ("noise_type", "TEXT"),
            ("confidence", "REAL NOT NULL DEFAULT 0.0"),
            # Erweiterung #16 — Praediktiver Schritt-ANC:
            ("timing_mean_ms", "REAL"),      # mittlerer Schrittabstand
            ("timing_std_ms",  "REAL"),      # Streuung des Schrittabstands
            ("waveform_len",   "INTEGER"),   # Template-Laenge in Samples
            ("waveform_file",  "TEXT"),      # .npy-Pfad des Waveform-Templates
        ]:
            try:
                self._conn.execute(f"ALTER TABLE patterns ADD COLUMN {col} {defn}")
            except sqlite3.OperationalError:
                pass  # column already exists
```

**Änderung 2 — `save_pattern()` gibt die neue ID zurück** (rückwärtskompatibel,
bestehende Aufrufer ignorieren den Rückgabewert). Zeilen 92–107 ersetzen:

```python
    def save_pattern(self, name, fingerprint, weights, attenuation_db,
                     noise_type=None, confidence=0.0):
        ts = int(datetime.now().timestamp() * 1000)
        weight_file = os.path.join(WEIGHTS_DIR, f"pattern_{ts}.npy")
        np.save(weight_file, weights.astype(np.float64))
        with self._lock:
            cur = self._conn.execute(
                """INSERT INTO patterns
                   (name, fingerprint, weight_file, created_at, avg_attenuation,
                    noise_type, confidence)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (name, json.dumps(fingerprint.tolist()), weight_file,
                 datetime.now().isoformat(timespec="seconds"), round(attenuation_db, 2),
                 noise_type, round(confidence, 3))
            )
            self._conn.commit()
            return cur.lastrowid
```

**Änderung 3 — `find_best_match()` mit Typ-Filter.** Zeilen 109–128 ersetzen:

```python
    def find_best_match(self, fingerprint, threshold=0.85,
                        only_type=None, exclude_type=None):
        """
        only_type:    nur Muster dieses noise_type vergleichen (z.B. Footsteps).
        exclude_type: Muster dieses noise_type ueberspringen (z.B. Footsteps
                      aus dem regulaeren Stationaer-Matching heraushalten —
                      deren weight_file enthaelt nur einen Platzhalter-Gain).
        Beide None -> bisheriges Verhalten (alle Muster).
        """
        query = "SELECT id, name, fingerprint, weight_file, noise_type FROM patterns"
        params = ()
        if only_type is not None:
            query += " WHERE noise_type = ?"
            params = (only_type,)
        elif exclude_type is not None:
            query += " WHERE noise_type IS NULL OR noise_type != ?"
            params = (exclude_type,)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()

        best_score, best_row = 0.0, None
        for row in rows:
            score = _cosine_sim(fingerprint, np.array(json.loads(row["fingerprint"])))
            if score > best_score:
                best_score, best_row = score, row

        if best_row is None or best_score < threshold:
            return None
        try:
            weights = np.load(best_row["weight_file"])
        except (FileNotFoundError, ValueError):
            return None
        return {"id": best_row["id"], "name": best_row["name"],
                "score": round(best_score, 3), "weights": weights}
```

**Änderung 4 — neue Methoden.** Direkt nach `update_weights()` (nach Zeile 153)
einfügen:

```python
    # ── Erweiterung #16: Timing-Statistik + Waveform-Template ──────────────

    def save_timing_waveform(self, pattern_id, mean_ms, std_ms, waveform_array):
        """
        Waveform-Template als separates .npy speichern (NICHT im weight_file —
        update_weights() wuerde es sonst mit dem Gain-Array ueberschreiben)
        und Timing-Spalten setzen. Idempotent: ueberschreibt Bestehendes.
        Rueckgabe: True bei Erfolg.
        """
        wf = np.asarray(waveform_array, dtype=np.float64).ravel()
        with self._lock:
            row = self._conn.execute(
                "SELECT waveform_file FROM patterns WHERE id = ?", (pattern_id,)
            ).fetchone()
            if row is None:
                return False
            wf_file = row["waveform_file"] or os.path.join(
                WEIGHTS_DIR, f"waveform_{pattern_id}.npy")
            np.save(wf_file, wf)
            self._conn.execute(
                """UPDATE patterns SET timing_mean_ms = ?, timing_std_ms = ?,
                   waveform_len = ?, waveform_file = ? WHERE id = ?""",
                (round(float(mean_ms), 1), round(float(std_ms), 1),
                 int(len(wf)), wf_file, pattern_id)
            )
            self._conn.commit()
        return True

    def update_timing(self, pattern_id, mean_ms, std_ms):
        """Nur die Timing-Statistik aktualisieren (Waveform unangetastet)."""
        with self._lock:
            self._conn.execute(
                "UPDATE patterns SET timing_mean_ms = ?, timing_std_ms = ? WHERE id = ?",
                (round(float(mean_ms), 1), round(float(std_ms), 1), pattern_id)
            )
            self._conn.commit()

    def load_timing_waveform(self, pattern_id):
        """
        Rueckgabe: {"timing_mean_ms", "timing_std_ms", "waveform"} oder None
        (kein Eintrag / keine Waveform / Datei fehlt).
        """
        with self._lock:
            row = self._conn.execute(
                """SELECT timing_mean_ms, timing_std_ms, waveform_file
                   FROM patterns WHERE id = ?""", (pattern_id,)
            ).fetchone()
        if row is None or not row["waveform_file"]:
            return None
        try:
            wf = np.load(row["waveform_file"])
        except (FileNotFoundError, ValueError):
            return None
        return {"timing_mean_ms": row["timing_mean_ms"],
                "timing_std_ms":  row["timing_std_ms"],
                "waveform":       wf}
```

**Änderung 5 — `delete_pattern()` räumt die Waveform mit auf.** Zeilen 170–181
ersetzen:

```python
    def delete_pattern(self, pattern_id):
        with self._lock:
            row = self._conn.execute(
                "SELECT weight_file, waveform_file FROM patterns WHERE id = ?",
                (pattern_id,)
            ).fetchone()
            if row:
                for f in (row["weight_file"], row["waveform_file"]):
                    if f:
                        try:
                            os.remove(f)
                        except FileNotFoundError:
                            pass
            self._conn.execute("DELETE FROM patterns WHERE id = ?", (pattern_id,))
            self._conn.commit()
```

---

### 2.3 NEU: `anc_projekt/step_predictor.py`

```python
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
                    if abs(t - self._predicted_t) <= tol:
                        self._hits += 1
                        self._miss_count = 0
                    else:
                        self._miss_count += 1
                        if self._miss_count >= config.PRED_MISS_LIMIT:
                            self._soft_reset_locked()
                            self._last_t = t
                            self._buf.clear()
                            return
                    self._predicted_t = None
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
        self._buf.preload(wf, start_t)
        if self._prime_fn is not None:
            try:
                self._prime_fn()          # Modus A: Gate offen + Warmup skip
            except Exception:
                pass
```

---

### 2.4 `pattern_learner.py` — Waveform-Pipeline (`_tpl_worker`)

**Änderung 1 — Import + Konstante.** Nach Zeile 25
(`AUDIO_HISTORY_BLOCKS = ...`) ergänzen:

```python
# ── Erweiterung #16: Schrittmuster (Waveform-Templates) ──────────────────
FOOTSTEP_TYPE = config.FOOTSTEP_NOISE_TYPE
```

**Änderung 2 — `__init__` erweitern.** Nach dem `_fp_queue`-Block
(Zeilen 46–50) einfügen:

```python
        # Erweiterung #16: Queue fuer Impact-Rohsignale (Template-Kandidaten).
        # Audio-Thread steckt fertige Block-Listen rein (put_nowait),
        # _tpl_worker uebernimmt Klassifikation, Fingerprint, DB — analog
        # zum _fp_worker-Muster.
        self.on_footstep_matched = None   # fn(pattern_id, name, score, timing_mean_ms, waveform)
        self.on_footstep_saved = None     # fn(pattern_id, name)
        self._tpl_queue = queue.Queue(maxsize=4)
        self._tpl_seen = {}               # pattern_id -> Impacts seit letztem EMA-Update
        self._tpl_pending = collections.deque(maxlen=6)  # (fp, raw) unzugeordnete Kandidaten
        _t2 = threading.Thread(target=self._tpl_worker, daemon=True)
        _t2.start()
```

**Änderung 3 — neue Methoden.** Nach `feed()` (nach Zeile 63) einfügen:

```python
    def feed_impact(self, blocks):
        """
        Aus dem Audio-Thread: fertig gesammelte Impact-Aufnahme
        (Pre-Roll + TPL_LEN_MS ab Onset) einreihen. Non-blocking.
        """
        try:
            self._tpl_queue.put_nowait(blocks)
        except queue.Full:
            pass  # Kandidat verwerfen wenn der Worker nicht mitkommt

    def _tpl_worker(self):
        """Background-Thread: Impact klassifizieren, matchen, Template pflegen."""
        while True:
            blocks = self._tpl_queue.get()
            try:
                self._handle_impact(blocks)
            except Exception:
                pass  # Fehler im Hintergrund-Thread nie propagieren

    def _handle_impact(self, blocks):
        # 1) Nur bass-dominante Impulse (Trittschall) werden Templates.
        #    classify() liefert fuer genau diese Klasse NUISANCE mit
        #    Crest > 3 + Bass >= 50 % (noise_classifier.py Regel 2).
        label, conf, reason = nc.classify(blocks)
        if label != nc.NUISANCE:
            return
        fp = extract_fingerprint(blocks)
        raw = np.concatenate([np.asarray(b, dtype=np.float64) for b in blocks])

        match = self._db.find_best_match(fp, config.TPL_MATCH_THRESHOLD,
                                         only_type=FOOTSTEP_TYPE)
        if match is not None:
            pid = match["id"]
            self._db.update_usage(pid, 0.0)
            tw = self._db.load_timing_waveform(pid)
            # 2a) EMA-Drift: alle TPL_EMA_EVERY Impacts Template nachziehen
            cnt = self._tpl_seen.get(pid, 0) + 1
            self._tpl_seen[pid] = cnt
            if tw is not None and cnt % config.TPL_EMA_EVERY == 0:
                a = config.TPL_EMA_ALPHA
                old = tw["waveform"]
                new = -raw                          # Phasenumkehr wie beim Anlegen
                L = min(len(old), len(new))
                blended = (1.0 - a) * old[:L] + a * new[:L]
                self._db.save_timing_waveform(
                    pid, tw["timing_mean_ms"] or 0.0,
                    tw["timing_std_ms"] or 0.0, blended)
                tw = {"timing_mean_ms": tw["timing_mean_ms"],
                      "timing_std_ms": tw["timing_std_ms"],
                      "waveform": blended}
            # 2b) Predictor informieren (main.py verbindet den Callback)
            if tw is not None and self.on_footstep_matched:
                self.on_footstep_matched(pid, match["name"], match["score"],
                                         tw["timing_mean_ms"], tw["waveform"])
            return

        # 3) Kein Match: Kandidaten sammeln, erst nach TPL_NEW_MIN_IMPACTS
        #    UNTEREINANDER konsistenten Impulsen ein neues Muster anlegen —
        #    verhindert Einweg-Muster durch Tuerknall/Einzelstoss.
        self._tpl_pending.append((fp, raw))
        if len(self._tpl_pending) < config.TPL_NEW_MIN_IMPACTS:
            return
        recent = list(self._tpl_pending)[-config.TPL_NEW_MIN_IMPACTS:]
        fps = [r[0] for r in recent]
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                num = float(np.dot(fps[i], fps[j]))
                den = float(np.linalg.norm(fps[i]) * np.linalg.norm(fps[j])) + 1e-12
                if num / den < config.TPL_NEW_SELF_SIM:
                    return  # noch nicht konsistent genug
        # Template = phasenumgekehrter Mittelwert der Kandidaten (gleiche Laenge)
        L = min(len(r[1]) for r in recent)
        template = -np.mean(np.stack([r[1][:L] for r in recent]), axis=0)
        mean_fp = np.mean(np.stack(fps), axis=0)
        n = np.linalg.norm(mean_fp)
        if n > 1e-9:
            mean_fp = mean_fp / n
        name = f"Gang {datetime.now().strftime('%d.%m %H:%M')}"
        pid = self._db.save_pattern(name, mean_fp, np.array([1.0]), 0.0,
                                    noise_type=FOOTSTEP_TYPE,
                                    confidence=round(conf, 3))
        self._db.save_timing_waveform(pid, 0.0, 0.0, template)
        self._tpl_pending.clear()
        if self.on_footstep_saved:
            self.on_footstep_saved(pid, name)
```

**Änderung 4 — Footstep-Muster aus dem Stationär-Matching ausschließen.**
Drei Aufrufe von `find_best_match` bekommen `exclude_type` (sonst würde
`preload_weights()` den Footstep-Platzhalter-Gain laden):

- Zeile 113 (`try_match_and_load`):
  ```python
  match = self._db.find_best_match(fp, MATCH_THRESHOLD, exclude_type=FOOTSTEP_TYPE)
  ```
- Zeile 157 (`try_early_match`):
  ```python
  match = self._db.find_best_match(fp, EARLY_MATCH_THRESHOLD, exclude_type=FOOTSTEP_TYPE)
  ```
- Zeile 217 (`_check_convergence`):
  ```python
  match = self._db.find_best_match(fingerprint, MATCH_THRESHOLD, exclude_type=FOOTSTEP_TYPE)
  ```

---

### 2.5 `anc_engine.py` — `prime()` für Modus A

**Einfügepunkt:** in `FxLMSFilter`, direkt nach `preload_weights()` (nach Zeile 312):

```python
    def prime(self):
        """
        Erweiterung #16 (Modus A): Filter unmittelbar vor einem vorhergesagten
        Impact "scharf" stellen — Warmup ueberspringen und Gate-Envelope
        anheben, damit das Gate beim Eintreffen des Schritts bereits offen
        ist (der Peak-Hold-Release wuerde sonst 1-2 Bloecke kosten).
        Nur GIL-atomare Zuweisungen — darf aus Timer-/Hintergrund-Threads
        aufgerufen werden, NIE aus dem Audio-Callback.
        Der Transient-Mute (_out_gain) bleibt bewusst unangetastet:
        Phaseninversion eines Transienten mit ~100 ms Latenz ist schaedlich —
        die Impuls-Kompensation uebernimmt das Waveform-Template.
        """
        self._blocks_processed = max(self._blocks_processed,
                                     self._warmup_blocks + 1)
        self._gate_env = max(self._gate_env, self.gate_threshold * 2.0)
```

---

### 2.6 `audio_io.py` — Output-Latenz separat exponieren

**Änderung 1:** in `__init__` nach Zeile 69 (`self.latency_ms = 0.0`):

```python
        self.output_latency_ms = 0.0   # Erweiterung #16: nur Ausgaberichtung
```

**Änderung 2:** in `start()` nach Zeile 156 (dem `self.latency_ms = ...`-Block):

```python
        # Erweiterung #16: Der StepPredictor braucht NUR die Ausgabe-Latenz —
        # der Block, den der Callback zur Zeit T uebergibt, ist erst
        # T + Output-Latenz hoerbar. PortAudio-Schaetzwert; via
        # config.PRED_LATENCY_OFFSET_MS manuell trimmbar.
        self.output_latency_ms = round(self._stream.latency[1] * 1000.0, 1)
```

---

### 2.7 `main.py` — Callback, START/STOP, GUI

**Änderung 1 — Import.** Nach Zeile 29 (`from pattern_learner import PatternLearner`):

```python
from step_predictor import StepPredictor, AntiSignalBuffer
```

**Änderung 2 — Globals.** Nach Zeile 55 (`_gate_dbfs: float = ...`) einfügen:

```python
# ── Erweiterung #16: Praediktiver Schritt-ANC ─────────────────────────────
# _anti_buf lebt auf Modulebene (wie _notch_bank) — der Audio-Callback greift
# ihn lock-frei; step_predictor wird pro START-Session neu erzeugt.
_anti_buf = AntiSignalBuffer()
step_predictor: StepPredictor = None
_pred_enabled: bool = False
# Template-Aufnahme-Zustandsmaschine (nur der Audio-Thread schreibt):
_TPL_CAPTURE_BLOCKS = int(np.ceil(
    config.TPL_LEN_MS / 1000.0 * config.SAMPLE_RATE / config.BLOCK_SIZE))
_tpl_preroll: collections.deque = collections.deque(maxlen=config.TPL_PREROLL_BLOCKS)
_tpl_blocks: list = []
_tpl_capture_left: int = 0
```

**Änderung 3 — `audio_callback()`.** Die Zeilen 191–197 (RMS/rise_db-Block)
ersetzen durch:

```python
    rms = float(np.sqrt(np.mean(x_block ** 2)))
    _current_input_rms = rms
    if _prev_rms > 1e-6:
        rise_db = 20.0 * np.log10(max(rms / _prev_rms, 1e-10))
        if rise_db > 20.0:
            _trittschall_count += 1
            # Erweiterung #16: Impact-Zeitstempel an den Predictor
            # (deque.append + Event.set — non-blocking, GIL-atomar)
            if step_predictor is not None:
                step_predictor.note_impact(time.monotonic())
            # Template-Aufnahme starten (nicht waehrend laufender Aufnahme)
            if _tpl_capture_left == 0 and pattern_learner is not None:
                _tpl_blocks = [b for b in _tpl_preroll]   # Attack-Vorlauf
                _tpl_capture_left = _TPL_CAPTURE_BLOCKS
    _prev_rms = rms

    # Erweiterung #16: Pre-Roll-Ring + laufende Template-Aufnahme.
    # Nur list.append/copy — kein FFT, kein Lock, kein DB-Zugriff.
    _tpl_preroll.append(x_block.copy())
    if _tpl_capture_left > 0:
        _tpl_blocks.append(x_block.copy())
        _tpl_capture_left -= 1
        if _tpl_capture_left == 0 and pattern_learner is not None:
            pattern_learner.feed_impact(_tpl_blocks)   # put_nowait
            _tpl_blocks = []
```

Dazu die `global`-Zeile der Funktion (Zeile 169–170) erweitern:

```python
    global anc_filter, visualizer, spectrogram, pattern_learner, _trittschall_count, _prev_rms
    global _current_input_rms, _mic_gain
    global _tpl_blocks, _tpl_capture_left
```

**Änderung 4 — Template einmischen.** Direkt nach dem `_learn_muted`-Block
(Zeilen 188–189, `y = np.zeros(...)`) einfügen:

```python
    # Erweiterung #16: vorgeladenes Anti-Template phasenrichtig einmischen.
    # Im Lernmodus (Erweiterung #8) bleibt auch das Template stumm.
    elif _anti_buf.active():
        y = _anti_buf.mix_into(y.astype(np.float32), time.monotonic())
```

(Das `elif` hängt am bestehenden `if _learn_muted:` — Lernmodus mutet alles.)

**Änderung 5 — Layout.** In `make_layout()`-Signatur (Zeile 241–245)
`default_pred=False` ergänzen; nach der „Muster"-Zeile (Zeilen 381–382) einfügen:

```python
        [sg.Text("Schritt-Muster", size=(12, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Text("—", key="-PRED-", font=F, background_color=_BG),
         sg.Checkbox("Prädiktiv", key="-PRED-ON-", default=default_pred,
                     enable_events=True, font=FH, background_color=_BG,
                     text_color=_DIM, pad=((14, 0), (0, 0)))],
```

**Änderung 6 — Settings.** Beim Fensteraufbau (Zeilen 562–579):

```python
    _pred_saved = bool(_settings.get("predictive", False))
```

… und `make_layout(...)`-Aufruf (Zeile 583) um `default_pred=_pred_saved`
erweitern; nach dem Aufbau `_pred_enabled = _pred_saved` setzen (globals-Zeile
der `main()` um `step_predictor, _pred_enabled` ergänzen, Zeile 535–539).
Im Save-Dict beim Schließen (Zeilen 711–722) ergänzen:

```python
                    "predictive":          bool(values.get("-PRED-ON-", _pred_enabled)),
```

**Änderung 7 — START-Verdrahtung.** Nach dem `_do_initial_match`-Block
(nach Zeile 812, noch innerhalb des `if pattern_db is not None:`-Zweigs, sowie
ein Fallback im `else`-Zweig) einfügen:

```python
                    # ── Erweiterung #16: StepPredictor pro Session ────────
                    step_predictor = StepPredictor(
                        _anti_buf,
                        latency_ms_fn=lambda: (audio_io.output_latency_ms
                                               if audio_io else
                                               config.STREAM_LATENCY * 1000.0),
                        db=pattern_db,
                        prime_fn=(lambda: anc_filter.prime()
                                  if anc_filter else None),
                    )
                    step_predictor.set_enabled(_pred_enabled)

                    def _on_footstep_matched(pid, name, score, mean_ms, wf):
                        # Laeuft im _tpl_worker-Thread — kein sg.* hier!
                        if step_predictor is not None:
                            step_predictor.set_template(pid, name, wf, mean_ms)
                        window.write_event_value("-FOOTSTEP-MATCH-", (name, score))

                    def _on_footstep_saved(pid, name):
                        window.write_event_value("-FOOTSTEP-SAVED-", name)

                    pattern_learner.on_footstep_matched = _on_footstep_matched
                    pattern_learner.on_footstep_saved = _on_footstep_saved
```

Hinweis: `step_predictor` steht in der `global`-Deklaration von `main()`.
Im `else`-Zweig (Zeile 813–814, `pattern_learner = None`) zusätzlich
`step_predictor = None` setzen (ohne Pattern-DB keine Templates — der reine
Timing-Modus A wäre möglich, ist aber ohne DB-Anbindung wenig wert).

**Änderung 8 — STOP.** In `_do_stop()` (Zeilen 846–858) vor
`window.write_event_value("-STOP_DONE-", None)`:

```python
                global step_predictor
                if step_predictor:
                    step_predictor.stop()
                    step_predictor = None
                _anti_buf.clear()
```

**Änderung 9 — Event-Handler.** Nach dem `-PATTERN_SAVED-`-Handler
(nach Zeile 1185) einfügen:

```python
        elif event == "-FOOTSTEP-MATCH-":
            name, score = values[event]
            _append_log(window, f"Schrittmuster erkannt: {name} ({score:.0%})")

        elif event == "-FOOTSTEP-SAVED-":
            _append_log(window, f"Neues Schrittmuster gespeichert: {values[event]}")

        elif event == "-PRED-ON-":
            _pred_enabled = bool(values["-PRED-ON-"])
            if step_predictor is not None:
                step_predictor.set_enabled(_pred_enabled)
            _append_log(window, "Prädiktiver Modus AN — Templates werden "
                                "vorausschauend abgespielt" if _pred_enabled
                        else "Prädiktiver Modus AUS")
```

**Änderung 10 — `-METER-`-Tick.** Im `if pattern_learner:`-Block
(nach Zeile 1364) ergänzen:

```python
                if step_predictor is not None:
                    ps = step_predictor.get_status()
                    if ps["stride_ms"]:
                        cv_txt = (f" ±{ps['cv'] * 100:.0f} %"
                                  if ps["cv"] is not None else "")
                        name = ps["template_name"] or "Rhythmus"
                        txt = f"{name} — {ps['stride_ms']:.0f} ms{cv_txt}"
                        if ps["enabled"] and ps["template_name"]:
                            txt += f"   {ps['hits']}/{ps['preds']} Treffer"
                        window["-PRED-"].update(
                            txt, text_color=_GRN if ps["armed"] else _TEXT)
                    else:
                        window["-PRED-"].update("—", text_color=_DIM)
```

---

## 3. Datenfluss (implementierte Fassung)

```
audio_callback()  [sounddevice-Thread, 11.6 ms/Block]
  ├─ rise_db > 20 dB?
  │    ├─ step_predictor.note_impact(monotonic)      deque+Event, non-blocking
  │    └─ Capture-Start: _tpl_blocks = Pre-Roll, Zaehler = 18 Bloecke (200 ms)
  ├─ Capture laeuft? Block anhaengen; fertig -> feed_impact() [put_nowait]
  ├─ y = FxLMS.run(x_nf)
  └─ _anti_buf.mix_into(y, monotonic)                Slot-Read, phasenrichtig

StepPredictor._worker  [Daemon]
  ├─ Intervalle sammeln (Refraktaer 250 ms, Reset > 3 s, Hit/Miss-Zaehlung)
  ├─ stride = mean(letzte 5); predicted = last + stride
  └─ enabled + Template + CV<0.25?  -> Timer(fire_delay) -> _fire()
        _fire(): _anti_buf.preload(template, predicted - out_latency)
                 + anc_filter.prime()                       [Modus A]

PatternLearner._tpl_worker  [Daemon]
  ├─ classify() == NUISANCE?  (Bass-Impuls-Regel, noise_classifier Z.111)
  ├─ find_best_match(only_type='footstep_waveform', 0.80)
  │    ├─ Match: EMA-Update alle 10 Impacts; on_footstep_matched
  │    │         -> step_predictor.set_template(+Timing-Seed)
  │    └─ kein Match: 3 selbst-konsistente Kandidaten -> save_pattern
  │                   + save_timing_waveform; on_footstep_saved
  └─ Timing-Persistenz: StepPredictor -> db.update_timing (alle 10 Intervalle)
```

---

## 4. Pitfalls

1. **Windows-Timer-Präzision (~15.6 ms Tick).** Gelöst durch Design E5: der Timer
   lädt nur vor (20 ms Safety), die Phase kommt aus `monotonic − start_t` im
   Callback. Restfehler = ±½ Block (5.8 ms) + Latenz-Schätzfehler. **Ehrliche
   Grenze:** 5.8 ms sind bei 100 Hz bereits ~208° Phase — destruktive Auslöschung
   ist nur im Kernbereich 20–80 Hz (Trittschall-Fundament, `low_bass`-Band des
   Classifiers) verlässlich; darüber ist das Template eher Maskierung als
   Auslöschung. Erst Erweiterung #14 (gemessener Roundtrip statt
   PortAudio-Schätzwert) und kleinere Blöcke verbessern das.
2. **`audio_io.output_latency_ms` ist ein PortAudio-SCHÄTZWERT.** MME liegt real
   oft höher. Deshalb `PRED_LATENCY_OFFSET_MS` als manueller Trimm in `config.py`
   — beim Einmessen (Test 6) Spektrogramm beobachten und Offset anpassen.
   Falscher Wert kippt das Template in konstruktive Überlagerung → dann wirkt es
   wie ein zweiter (leiser) Schritt. `TPL_GAIN = 0.5` begrenzt den Schaden.
3. **Waveform-Länge vs. Schrittfrequenz.** Schneller Gang (Stride < 350 ms) +
   200-ms-Template = Überlappung mit dem Folgeimpuls. Gelöst durch Kürzung auf
   `TPL_MAX_STRIDE_FRAC × stride` bei der Wiedergabe (mit neuem Fade-out).
   Zusätzlich: ist `stride < out_latency + safety`, wird ein Schritt übersprungen
   und auf den übernächsten gezielt (`_arm_locked`).
4. **False-Positives bei Nicht-Trittschall** (Türknall, Klatschen, Möbelrücken):
   vier Verteidigungslinien — (a) `classify()` verlangt NUISANCE (Bass ≥ 50 % +
   Crest > 3), Breitband-Knalle werden TRANSIENT; (b) neues Muster erst nach 3
   untereinander ähnlichen Impulsen (`TPL_NEW_SELF_SIM`); (c) Wiedergabe erst bei
   rhythmischer Konsistenz (CV < 0.25); (d) Miss-Zähler stoppt nach 2 Fehlprognosen.
5. **`rise_db`-Trigger feuert auch auf den Nachhall** desselben Schritts (RMS
   steigt blockweise mehrfach). Refraktärzeit `PRED_MIN_INTERVAL_S = 0.25 s` im
   Predictor UND `_tpl_capture_left == 0`-Guard bei der Aufnahme verhindern
   Doppel-Timestamps/Doppel-Captures. `_trittschall_count` bleibt absichtlich
   unverändert (bestehende Anzeige-Semantik).
6. **Audio-Callback-Budget.** Neu im Callback: 1× `deque.append`, 1× `Event.set`,
   1–2× `np.copy` (Block, 512 Samples), bei aktivem Template 1× `y.copy()` +
   Addition + Clip. Alles O(Block), kein FFT/Lock/SQLite. Bei Xruns:
   `TPL_PREROLL_BLOCKS` und Capture prüfen — notfalls Capture auf jeden 2. Block
   dünnen (nicht erwartet bei 512er-Blöcken).
7. **Waveform darf NIE ins `weight_file`.** `update_weights()` (läuft bei jedem
   Stationär-Match) überschreibt `weight_file` — deshalb eigene Spalte
   `waveform_file` + eigene `.npy` (`waveform_<id>.npy`). Footstep-Muster tragen
   im `weight_file` nur den Platzhalter `[1.0]`.
8. **Footstep-Muster im Stationär-Matching.** Ohne die `exclude_type`-Anpassung
   der drei `find_best_match`-Aufrufe (Abschnitt 2.4, Änderung 4) würde
   `try_early_match()` einen Footstep matchen und `preload_weights([1.0, ...])`
   mit Unsinn füttern. Diese Änderung ist PFLICHT, nicht optional.
9. **`_check_convergence` legt weiterhin Stationär-Muster an** — ein 8 s
   durchgehender Trittschall-Burst könnte parallel als Stationär-Muster UND als
   Footstep-Muster landen. Harmlos (getrennte Typen), aber bei DB-Aufräumaktionen
   im Pattern-Manager sichtbar. `list_patterns()` zeigt `noise_type` bereits an.
10. **GUI-Thread-Regeln:** `on_footstep_*`-Callbacks laufen im `_tpl_worker` —
    ausschließlich `write_event_value`, nie `sg.*` (bestehendes Muster).
11. **DB-Migration:** additiv per `ALTER TABLE ... ADD COLUMN` mit
    `OperationalError`-Fallthrough — bestehende `noise_patterns.db` (inkl. WAL)
    funktioniert unverändert; alte Zeilen haben `NULL` in den neuen Spalten,
    `load_timing_waveform()` gibt dafür `None` zurück.
12. **`time.monotonic()` im Callback:** basiert unter Windows auf QPC
    (µs-Auflösung) — unkritisch. Aber: der Callback-Zeitpunkt ist der
    Übergabezeitpunkt, nicht der Abspielzeitpunkt — deshalb die
    Output-Latenz-Kompensation in `start_t` (E5), nicht doppelt in `mix_into`.

---

## 5. Testanweisung

**Vorbereitung:** `cd anc_projekt`, bestehende `calibration.json` und
`noise_patterns.db` bleiben liegen (Migrationstest inklusive).

1. **DB-Migration:**
   `python -c "from pattern_db import PatternDB; db=PatternDB(); print([c[1] for c in db._conn.execute('PRAGMA table_info(patterns)')])"`
   → Ausgabe muss `timing_mean_ms, timing_std_ms, waveform_len, waveform_file`
   enthalten; zweiter Aufruf darf nicht crashen (Idempotenz).
2. **AntiSignalBuffer-Unit-Test** (Offset-Mathematik, ohne Audio):
   ```python
   import numpy as np, config
   from step_predictor import AntiSignalBuffer
   buf = AntiSignalBuffer(); sr = config.SAMPLE_RATE
   wf = np.ones(1024, dtype=np.float32) * 0.1
   buf.preload(wf, start_t=1.0)
   y = np.zeros(512, dtype=np.float32)
   assert np.all(buf.mix_into(y, now=0.90) == 0)            # zu frueh
   out = buf.mix_into(y, now=1.0 - 256 / sr)                 # startet Block-Mitte
   assert out[255] == 0 and abs(out[256] - 0.1) < 1e-6
   out = buf.mix_into(y, now=1.0 + 512 / sr)                 # laeuft, Offset > 0
   assert abs(out[0] - 0.1) < 1e-6
   buf.mix_into(y, now=1.0 + 1024 / sr)                      # durch -> Slot leer
   assert not buf.active()
   print("AntiSignalBuffer OK")
   ```
3. **Synthetischer Schritttest (Kernszenario):** ANC starten, „Prädiktiv" AN.
   Mit Handy/zweitem Rechner alle ~600 ms einen 60-Hz-Burst (100–150 ms) abspielen
   oder rhythmisch dumpf auf den Tisch neben dem Mikro klopfen.
   Erwartung im Event-Log: Trittschall-Zähler steigt; nach ~3–4 Impulsen
   „Neues Schrittmuster gespeichert: Gang …"; `-PRED-`-Zeile zeigt
   „Gang … — 600 ms ±x %", wird grün wenn ein Timer armiert ist, und die
   Treffer-Quote (`hits/preds`) steigt. Kein Knacken, keine Xruns.
4. **Wiedererkennung (Multi-Muster):** STOP → START → gleiches Klopfen.
   Erwartung: „Schrittmuster erkannt: Gang … (xx %)" statt Neuanlage; dank
   Timing-Seed wird der Timer schon nach dem 2. Impact grün. Danach ein
   ZWEITES, deutlich anderes Muster klopfen (härter/schneller) → zweiter
   DB-Eintrag, Anzeige wechselt auf das neue Muster.
5. **Reset-Verhalten:** Klopfen abrupt stoppen → nach 3 s zeigt `-PRED-` wieder
   „—". Unregelmäßig klopfen (CV > 0.25) → Anzeige zeigt Rhythmus, aber kein
   „aktiv"/grün (keine Wiedergabe). 2 bewusste Aussetzer → Miss-Reset im Status.
6. **Phasen-/Wirksamkeitscheck:** Spektrogramm-Fenster öffnen, Klopfrhythmus
   laufen lassen, `-PRED-ON-` togglen und das 20–80-Hz-Band der Impacts
   vergleichen (bzw. Erweiterung-#6-PNG-Export mit/ohne). Wird der Impact mit
   Template LAUTER → Vorzeichen der Latenz-Korrektur prüfen und
   `PRED_LATENCY_OFFSET_MS` in 10-ms-Schritten trimmen.
7. **Regression Stationär-Pfad:** Dauerbass (Waschmaschinen-Sample) abspielen →
   bestehendes Muster-Matching/Speichern (`-PATTERN-`-Zeile) funktioniert wie
   vorher; kein Footstep-Muster wird dafür angelegt; `preload_weights` lädt
   keine Footstep-Einträge (Log prüfen).
8. **Lernmodus-Kompatibilität:** Lernmodus starten, dabei klopfen → Ausgabe
   bleibt KOMPLETT stumm (auch Templates), Rhythmus-Anzeige darf weiterlaufen.
9. **Stress:** 5 Minuten Dauerbetrieb mit Klopfen — RAM stabil (Queues begrenzt),
   `anc_log.csv` läuft weiter, STOP beendet sauber (kein hängender Timer:
   `step_predictor.stop()` cancelt).

---

## 6. Abgrenzung: FxLMS allein / Template / beide parallel

| Situation | Aktiver Pfad | Warum |
|---|---|---|
| Stationärer Bass (Brummen, Waschmaschine, Lüfter) | **nur FxLMS** (+ Notches/#9) | Kontinuierliches Signal, Phaseninverter konvergiert; Predictor sieht keine Impacts (kein `rise_db`-Trigger) → Template inaktiv |
| Einzelner Impuls / unregelmäßiges Poltern | **keiner von beiden aktiv kompensiert** | FxLMS mutet sich selbst (Transient-Detektor, 150 ms Hold — reaktive Inversion wäre phasenschädlich); Predictor spielt nichts (CV-Gate / zu wenige Intervalle). Bewusst: im Zweifel Stille statt Verstärkung |
| Rhythmischer Trittschall, Muster bekannt, „Prädiktiv" AN | **Template führend, FxLMS parallel** | Beim Impact ist der FxLMS-Ausgang durch den eigenen Transient-Mute ohnehin ~0 — es spielt praktisch nur das Template. Zwischen den Schritten (Nachhall/Restbass) blendet der FxLMS wieder ein und arbeitet normal. Additive Mischung + `np.clip` als Schutz; kein explizites Pausieren (E4) |
| Rhythmischer Trittschall, „Prädiktiv" AUS | **FxLMS + Modus-A-Priming light** | `prime()` wird nur bei Wiedergabe gefeuert (im `_fire`) — ohne Checkbox bleibt alles wie bisher (reaktiv + Early-Match/preload_weights) |
| Trittschall + gleichzeitiges Dauerbrummen | **beide parallel, konfliktfrei** | Nicht überlappende Signalklassen (Konzept, Abgrenzung zu #9): FxLMS/Notches auf dem Dauerton, Template auf den Impulsen; Clipping-Schutz am Summenausgang |

**Merksatz:** Der FxLMS ist das Rückgrat für alles Stationäre; das Template ist
ein chirurgischer Zusatz, der ausschließlich bei *rhythmisch bestätigten,
bass-dominanten, als Muster bekannten* Impulsen feuert — und sich bei der
kleinsten Inkonsistenz (CV, Misses, Pause) selbst deaktiviert.

---

## 7. Umsetzungs-Reihenfolge (Commits)

1. `config.py` + `pattern_db.py` (Schema, API) + Migrationstest (Test 1)
2. `step_predictor.py` + Unit-Test (Test 2)
3. `audio_io.py` (`output_latency_ms`) + `anc_engine.py` (`prime()`)
4. `pattern_learner.py` (`_tpl_worker` + `exclude_type`-Pflichtänderung)
5. `main.py` (Callback, START/STOP, GUI) — danach Tests 3–9
6. Nach jedem Schritt committen (siehe Memory: Git-Commits pro fertigem Teil)

*Ende des Implementierungsplans.*
