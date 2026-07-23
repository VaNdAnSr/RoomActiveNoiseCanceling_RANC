# RANC Erweiterung #13 — Lärmprotokoll-Export

**Implementierungsplan** · Stand 2026-07-14 · basiert auf dem aktuellen Code in `anc_projekt/`
(main.py 1490 Zeilen, spectrogram.py, step_predictor.py, config.py — alle Anker unten wurden gegen den Ist-Stand verifiziert).

---

## 1. Architektur-Entscheidungen (begründet)

### E1 — Neues Modul `event_logger.py` mit Modul-Singleton `LOG`

Ereignisse entstehen in **vier verschiedenen Threads**:

| Quelle | Thread |
|---|---|
| `IMPACT` (Trittschall) | sounddevice-Audio-Thread (`audio_callback`) |
| `NOTCH_ADD/REMOVE`, `LEARN_DONE` | Plot-Thread des Spektrogramms |
| `PREDICTION_HIT/MISS` | StepPredictor-Worker-Thread |
| `PATTERN_MATCH` (Schrittmuster) | `_tpl_worker`-Thread des PatternLearners |
| `ANC_START/STOP`, `BAND_CHANGE`, `PATTERN_MATCH` (Bass) | GUI-Hauptthread |

Ein Modul-Singleton (`from event_logger import LOG`) ist hier die richtige Wahl — analog zu `_notch_bank` und `_anti_buf`, die aus demselben Grund auf Modulebene leben. Kein Objekt muss durch fünf Konstruktoren durchgereicht werden, und `step_predictor.py` kann direkt importieren (kein Zirkular-Import: `event_logger` importiert nur `config`, stdlib und numpy).

### E2 — Producer/Consumer über `queue.Queue`, Disk-Write NUR im GUI-Thread

`LOG.log(...)` macht ausschließlich `queue.put_nowait()` — GIL-atomar, blockiert nie, kein Lock, kein Disk-I/O. Damit ist es aus dem Audio-Callback erlaubt (Key Constraint: „Audio-Loop nie blockieren").
`LOG.flush()` wird **nur** vom GUI-Thread aufgerufen: einmal pro `-METER-`-Tick (alle 250 ms) und einmal im Cleanup. Genau **ein** Writer → keine Datei-Locks nötig, keine Interleaving-Probleme.

Warum nicht der 60-s-`_log_tick`? Der läuft in einem `threading.Timer`-Thread und **nur bei laufendem ANC**. Notch-Klicks und Lernmodus-Ende sollen aber auch protokolliert werden, wenn ANC gerade gestoppt wird — der METER-Tick läuft immer.

### E3 — Kein FFT im Audio-Callback: dominante Frequenz erst beim Flush berechnen

`IMPACT` braucht `dominante_freq_hz`, aber FFT im Audio-Thread ist verboten (Key Constraint). Lösung: der Callback legt **Kopien der Audio-Blöcke** (2 Preroll-Blöcke aus `_tpl_preroll` + aktueller Block ≈ 35 ms ≈ 6 KB) mit in die Queue; die FFT (zero-padded auf 8192 + Parabel-Interpolation, sonst wäre die Auflösung bei 1536 Samples nur ~29 Hz) rechnet der GUI-Thread beim Flush. Die Blöcke werden danach verworfen — **es wird kein Audio gespeichert**, nur die eine Frequenzzahl landet auf der Platte.

### E4 — Eine CSV mit festem Superset-Schema statt „key=value"-Blob

`ranc_events.csv` bekommt feste Spalten, die alle Ereignistypen abdecken. Nicht belegte Felder bleiben leer. Vorteil: direkt in Excel/pandas filterbar (`df[df.event=="IMPACT"]`), kein Parsen nötig.

```
timestamp, event, freq_hz, pegel_dbfs, quelle, pattern_id, muster_name, wert_ms, extra
```

**Feld-Belegung pro Ereignistyp:**

| event | freq_hz | pegel_dbfs | quelle | pattern_id | muster_name | wert_ms | extra |
|---|---|---|---|---|---|---|---|
| `IMPACT` | dominante Freq | RMS-Pegel | | | | | |
| `NOTCH_ADD` | Notch-Freq | | click/auto/adaptive/learn | | | | |
| `NOTCH_REMOVE` | Notch-Freq | | click/learn | | | | |
| `PATTERN_MATCH` | | | bass/schritt | id (nur Schritt) | Name | timing_ms | score=… |
| `PREDICTION_HIT` | | | | id | | Abweichung ms | |
| `PREDICTION_MISS` | | | | id | | Abweichung ms | |
| `LEARN_DONE` | | | | | | | gefundene Freqs |
| `ANC_START` | | | | | | | Band + Gate |
| `ANC_STOP` | | | | | | | |
| `BAND_CHANGE` | low_hz | | | | | | high=…Hz |

### E5 — Notch-Quelle: `source`-Parameter durch die bestehende Callback-Kette

Alle Notch-Änderungen laufen heute schon durch **einen** Trichter: `spectrogram._notify_notch_change()` → `on_notch_change(freqs)` → `-NOTCH-CHANGED-`-Event im GUI-Thread. Die Quelle (Klick / Auto-Vorschlag / Adaptiv / Lernmodus) kennt nur der jeweilige Aufrufer in `spectrogram.py`. Statt Heuristik: `_notify_notch_change(source)` bekommt einen String, der bis zum GUI-Event durchgereicht wird. Der GUI-Thread hält die letzte Frequenzliste (`_last_notch_freqs`) und **difft** — daraus entstehen `NOTCH_ADD`/`NOTCH_REMOVE`-Einträge. Vier kleine Call-Site-Änderungen, keine neue Datenstruktur im Plot-Thread.

### E6 — `anc_log.csv`: neues Spaltenformat `events_delta`, Altdatei einmalig wegrotieren

Delta statt kumulativ ändert die **Semantik** der Spalte. Alte und neue Zeilen in derselben Datei mit derselben Spaltenüberschrift wären eine Falle bei der Auswertung. Deshalb: beim ersten Schreiben mit neuem Format wird eine vorhandene Altdatei nach `anc_log_alt.csv` umbenannt und frisch mit Kommentar-Header + neuer Spalte `events_delta` begonnen. Der Kommentar `# attenuation_db = Konvergenz-Proxy …` steht als `#`-Zeile über dem Header (pandas: `comment="#"`).

### E7 — Export-Button: Flush + `os.startfile()`

Windows-only-Projekt → `os.startfile(config.EVENTS_FILE)` öffnet die CSV mit der Standard-App (Excel/Editor). Vorher ein Flush, damit auch die Events der letzten 250 ms drin sind. Existiert die Datei noch nicht oder schlägt das Öffnen fehl → deutsches Popup mit dem Pfad.

---

## 2. Neue Datei: `anc_projekt/event_logger.py` (komplett)

```python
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
```

---

## 3. `config.py` — eine Zeile

**Einfügepunkt:** direkt nach Zeile 61 (`SETTINGS_FILE = …`), im Block „Pfade relativ zur Quelldatei":

```python
EVENTS_FILE      = os.path.join(_DIR, "ranc_events.csv")   # Erweiterung #13
```

Damit liegt `ranc_events.csv` garantiert im selben Verzeichnis wie `anc_log.csv` (beide via `_DIR`).

---

## 4. `main.py` — Änderungen im Detail

### 4.1 Import (nach Zeile 31, `import noise_classifier as nc`)

```python
from event_logger import LOG as event_log
```

### 4.2 `IMPACT` im `audio_callback` (Zeilen 211–223)

**Anker** — bestehender Block:

```python
    if _prev_rms > 1e-6:
        rise_db = 20.0 * np.log10(max(rms / _prev_rms, 1e-10))
        if rise_db > 20.0:
            _trittschall_count += 1
```

**Neu** — direkt nach `_trittschall_count += 1` einfügen (VOR dem `step_predictor`-Block):

```python
            # Erweiterung #13: IMPACT-Metadaten in die Log-Queue.
            # NUR put_nowait + Block-Kopien — FFT rechnet der GUI-Thread
            # beim Flush. _tpl_preroll enthaelt hier die 2 Bloecke VOR
            # diesem (der aktuelle wird erst weiter unten appended).
            event_log.log_impact(
                20.0 * np.log10(max(rms, 1e-10)),
                [b for b in _tpl_preroll] + [x_block.copy()])
```

Die Preroll-Blöcke sind bereits Kopien (`_tpl_preroll.append(x_block.copy())` in Zeile 227) — nur der aktuelle Block braucht ein `.copy()`. Kosten im Callback: eine 512-Sample-Kopie + ein `put_nowait` ≈ wenige µs.

### 4.3 Flush im `-METER-`-Tick (Zeile 1405)

**Anker:**

```python
        # ── METER TICK ────────────────────────────────────────────────────────
        elif event == "-METER-":
```

**Neu** — als erste Zeile im Handler:

```python
            event_log.flush()      # Erweiterung #13: Event-Queue -> CSV (nur hier + Cleanup!)
```

### 4.4 `ANC_START` (im START-Handler)

**Anker** (Zeile 886):

```python
                window["-DOT-"].update(text_color=_GRN)
```

**Neu** — direkt davor:

```python
                event_log.log("ANC_START",
                              extra=f"band={freq_low:.0f}-{freq_high:.0f}Hz;"
                                    f"gate={_gate_dbfs:.0f}dBFS")
```

(An dieser Stelle ist `audio_io.start()` bereits erfolgreich durch — Fehlstarts landen im `except` und werden nicht als ANC_START protokolliert. Gewollt.)

Zusätzlich im selben Handler bei Zeile 809 (`_trittschall_count = 0`) das Delta-Tracking zurücksetzen (siehe 4.9):

```python
                _trittschall_count = 0
                global _last_logged_events          # NEU (falls nicht schon oben deklariert)
                _last_logged_events = 0             # NEU: Delta-Basis fuer log_status()
```

*Hinweis:* `main()` hat bereits eine lange `global`-Liste am Funktionsanfang (Zeilen 576–581) — dort `_last_logged_events` ergänzen, dann entfällt das lokale `global`-Statement:

```python
    global _trittschall_count, _log_timer_active, _meter_timer_active, _db_history, _rms_history
```
→
```python
    global _trittschall_count, _log_timer_active, _meter_timer_active, _db_history, _rms_history
    global _last_logged_events
```

### 4.5 `ANC_STOP` (im STOP-Handler)

**Anker** (Zeile 908/909):

```python
        elif event == "STOP":
```

**Neu** — als erste Zeile im Handler (GUI-Thread, nicht im `_do_stop`-Thread — der Zeitstempel „Nutzer hat STOP gedrückt" ist der interessante):

```python
            event_log.log("ANC_STOP")
```

### 4.6 `BAND_CHANGE` (debounced Band-Anwendung)

**Anker** (Zeile 750):

```python
            _append_log(window, f"ANC-Band: {_freq_low:.0f}-{_freq_high:.0f} Hz")
```

**Neu** — direkt danach:

```python
            event_log.log("BAND_CHANGE", freq_hz=round(_freq_low, 1),
                          extra=f"high={_freq_high:.0f}Hz")
```

Durch den Debounce (0.4 s) entsteht pro Slider-Zieh-Vorgang genau **ein** Eintrag — kein Spam.

### 4.7 `PATTERN_MATCH` — zwei Stellen

**a) Bass-Muster** — Anker `-PATTERN_MATCH-`-Handler (Zeile 1250):

```python
        elif event == "-PATTERN_MATCH-":
            name, score = values[event]
```

**Neu** — nach dem Unpacking:

```python
            event_log.log("PATTERN_MATCH", quelle="bass", muster_name=name,
                          extra=f"score={score:.2f}")
```

**b) Schrittmuster** — hier NICHT im GUI-Handler loggen, sondern in `_on_footstep_matched` (Zeile 871), weil nur dort `pid` und `mean_ms` verfügbar sind:

**Anker:**

```python
                    def _on_footstep_matched(pid, name, score, mean_ms, wf):
                        # Laeuft im _tpl_worker-Thread — kein sg.* hier!
                        if step_predictor is not None:
                            step_predictor.set_template(pid, name, wf, mean_ms)
                        window.write_event_value("-FOOTSTEP-MATCH-", (name, score))
```

**Neu** — vor `window.write_event_value(...)`:

```python
                        event_log.log("PATTERN_MATCH", quelle="schritt",
                                      pattern_id=pid, muster_name=name,
                                      wert_ms=(round(float(mean_ms), 1)
                                               if mean_ms else None),
                                      extra=f"score={score:.2f}")
```

(`event_log.log` ist aus dem `_tpl_worker`-Thread erlaubt — nur Queue.)

### 4.8 `LEARN_DONE` (im `-LEARN-DONE-`-Handler)

**Anker** (Zeile 1376):

```python
        elif event == "-LEARN-DONE-":
            freqs, cancelled = values[event]
            was_active = _learn_ui_active
            _reset_learn_ui()
```

**Neu** — nach `_reset_learn_ui()`:

```python
            if not cancelled:
                event_log.log("LEARN_DONE",
                              extra=(";".join(f"{f:.1f}Hz" for f in freqs)
                                     if freqs else "keine"))
```

Abbrüche werden bewusst nicht protokolliert (kein Analyse-Ergebnis).

### 4.9 `log_status()` ersetzen — Delta + Kommentar-Header (Zeilen 254–268)

**Ersetze die komplette Funktion** durch:

```python
_last_logged_events = 0   # Modulebene, direkt UEBER def log_status() einfuegen


def log_status():
    """Minuetliches Status-Log (Timer-Thread). Erweiterung #13:
    `events_delta` = neue Trittschall-Ereignisse SEIT dem letzten Eintrag
    (frueher: kumulativer Zaehler). Altdatei im alten Format wird einmalig
    nach anc_log_alt.csv wegrotiert — gemischte Semantik in einer Datei
    waere eine Auswertungs-Falle."""
    global _last_logged_events
    if anc_filter is None:
        return
    status = anc_filter.get_status()

    header_needed = True
    if os.path.isfile(config.LOG_FILE):
        try:
            with open(config.LOG_FILE, "r", encoding="utf-8") as f:
                head = f.readline() + f.readline()
            if "events_delta" in head:
                header_needed = False               # schon neues Format
            else:
                os.replace(config.LOG_FILE,         # Altformat wegrotieren
                           config.LOG_FILE.replace(".csv", "_alt.csv"))
        except OSError:
            header_needed = False                   # im Zweifel nur anhaengen

    delta = _trittschall_count - _last_logged_events
    if delta < 0:                # Zaehler wurde bei START zurueckgesetzt
        delta = _trittschall_count
    _last_logged_events = _trittschall_count

    try:
        with open(config.LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if header_needed:
                f.write("# attenuation_db = Konvergenz-Proxy (Filterkonvergenz"
                        " 0-30), KEIN kalibrierter dB-Daempfungswert\n")
                writer.writerow(["timestamp", "attenuation_db",
                                 "events_delta", "mu"])
            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                round(status["attenuation_db"], 2),
                delta,
                round(status["mu"], 6),
            ])
    except OSError:
        pass                     # Datei gesperrt (Excel) — Eintrag entfaellt
```

`log_status()` läuft weiterhin im `_log_tick`-Timer-Thread — das ist okay: es ist der einzige Writer von `anc_log.csv` (BUG-05-Fix garantiert genau eine Timer-Kette), und `ranc_events.csv` ist eine **andere** Datei mit eigenem Writer (GUI-Thread).

### 4.10 Export-Button im Layout

**Anker** — Bottom-Actions-Zeile (Zeile 439 ff.), Button ergänzen nach `"Muster verwalten"`:

```python
         sg.Button("Muster verwalten", key="Muster verwalten", size=(16, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((0, 0), (0, 6))),
```
→ Komma-Anschluss und neuer Button:

```python
         sg.Button("Muster verwalten", key="Muster verwalten", size=(16, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((0, 4), (0, 6))),
         sg.Button("Protokoll", key="-EXPORT-LOG-", size=(10, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((0, 0), (0, 6)))],
```

(Achtung: die schließende `]` der Zeile wandert hinter den neuen Button; beim alten Button `pad` von `(0, 0)` auf `(0, 4)` ändern, damit Abstand stimmt.)

### 4.11 Export-Handler in der Event-Schleife

**Einfügepunkt:** nach dem `Muster verwalten`-Handler (Zeile 1247, nach `show_pattern_manager(pattern_db, window)`):

```python
        # ── LAERMPROTOKOLL EXPORT (Erweiterung #13) ───────────────────────
        elif event == "-EXPORT-LOG-":
            event_log.flush()                        # letzte 250 ms mitnehmen
            if os.path.isfile(config.EVENTS_FILE):
                try:
                    os.startfile(config.EVENTS_FILE)     # Standard-App (Excel)
                    _append_log(window,
                                f"Laermprotokoll geoeffnet: {config.EVENTS_FILE}")
                except OSError:
                    sg.popup(f"Protokoll-Datei:\n\n{config.EVENTS_FILE}",
                             title="Laermprotokoll",
                             background_color=_SURF, text_color=_TEXT)
            else:
                sg.popup("Noch keine Ereignisse protokolliert.\n\n"
                         f"Die Datei wird angelegt unter:\n{config.EVENTS_FILE}",
                         title="Laermprotokoll",
                         background_color=_SURF, text_color=_TEXT)
```

### 4.12 Notch-Diff im `-NOTCH-CHANGED-`-Handler

**Vorbereitung** — vor der `while True:`-Schleife (z.B. direkt nach dem `_log_tick`-Def, Zeile ~731):

```python
    _last_notch_freqs = []   # Erweiterung #13: Diff-Basis fuer NOTCH_ADD/REMOVE
```

**Callback-Signatur anpassen** — Anker (Zeile 640):

```python
    def _on_notch_change(freqs):
        """Laeuft im PLOT-Thread des Spektrogramms, NICHT im GUI-Thread!
        NotchBank.set_freqs ist lock-frei (Slot-Swap); das GUI-Label darf
        aus fremden Threads NUR via write_event_value aktualisiert werden."""
        _notch_bank.set_freqs(freqs)
        window.write_event_value("-NOTCH-CHANGED-", list(freqs))
```
→ ersetzen durch:

```python
    def _on_notch_change(freqs, source="click"):
        """Laeuft im PLOT-Thread des Spektrogramms, NICHT im GUI-Thread!
        NotchBank.set_freqs ist lock-frei (Slot-Swap); das GUI-Label darf
        aus fremden Threads NUR via write_event_value aktualisiert werden.
        source (Erw. #13): click | auto | adaptive | learn."""
        _notch_bank.set_freqs(freqs)
        window.write_event_value("-NOTCH-CHANGED-", (list(freqs), source))
```

**Handler ersetzen** — Anker (Zeilen 1285–1289):

```python
        elif event == "-NOTCH-CHANGED-":
            freqs = values[event]
            label = ",  ".join(f"{f:.0f} Hz" for f in freqs) if freqs else "—"
            window["-NOTCH-"].update(label)
            _append_log(window, f"Notch-Filter: {label}")
```
→ ersetzen durch:

```python
        elif event == "-NOTCH-CHANGED-":
            freqs, notch_src = values[event]
            label = ",  ".join(f"{f:.0f} Hz" for f in freqs) if freqs else "—"
            window["-NOTCH-"].update(label)
            _append_log(window, f"Notch-Filter: {label}")
            # Erweiterung #13: Diff alt/neu -> ADD/REMOVE-Ereignisse.
            # Beim Lernmodus (Satz-Ersetzung) entstehen so korrekt
            # n REMOVEs + m ADDs in einem Rutsch.
            for f in freqs:
                if f not in _last_notch_freqs:
                    event_log.log("NOTCH_ADD", freq_hz=round(f, 1),
                                  quelle=notch_src)
            for f in _last_notch_freqs:
                if f not in freqs:
                    event_log.log("NOTCH_REMOVE", freq_hz=round(f, 1),
                                  quelle=notch_src)
            _last_notch_freqs = list(freqs)
```

*Hinweis:* `_last_notch_freqs` wird hier zugewiesen — da es eine **lokale Variable von `main()`** ist und der Handler direkt im `while`-Body von `main()` steht (keine nested function), braucht es kein `nonlocal`.

### 4.13 Flush im Cleanup

**Anker** (Zeile 1469 ff.):

```python
    # ── Cleanup ───────────────────────────────────────────────────────────────
    _meter_timer_active = False
    _log_timer_active = False
```

**Neu** — direkt danach:

```python
    event_log.flush()          # Erweiterung #13: Rest-Events sichern
```

---

## 5. `spectrogram.py` — vier Call-Sites + Signatur

### 5.1 `_notify_notch_change` (Zeilen 605–611)

**Ersetzen:**

```python
    def _notify_notch_change(self):
        if self.on_notch_change is None:
            return
        try:
            self.on_notch_change(list(self._notch_freqs))
        except Exception:
            pass   # Callback-Fehler duerfen den Plot-Thread nie killen
```
→
```python
    def _notify_notch_change(self, source="click"):
        """source (Erw. #13): click | auto | adaptive | learn — wird bis in
        die ranc_events.csv durchgereicht (NOTCH_ADD/REMOVE-Quelle)."""
        if self.on_notch_change is None:
            return
        try:
            self.on_notch_change(list(self._notch_freqs), source)
        except Exception:
            pass   # Callback-Fehler duerfen den Plot-Thread nie killen
```

### 5.2 Call-Sites

| Zeile (Ist) | Kontext | Ersetzen durch |
|---|---|---|
| 365 | `_add_notch_direct` (bestätigter Auto-Vorschlag bei geschlossenem Fenster) | `self._notify_notch_change("auto")` |
| 644 | `_on_click` (manuelles Setzen/Entfernen) | `self._notify_notch_change("click")` |
| 668 | `_apply_notch_add` (Erw. #4 bestätigt / Erw. #7 adaptiv) | `self._notify_notch_change("adaptive" if adaptive else "auto")` |
| 956 | `_finish_learning` (Lernmodus ersetzt Notch-Satz) | `self._notify_notch_change("learn")` |

Alle vier Stellen lauten heute identisch `self._notify_notch_change()` — beim Editieren **den umgebenden Kontext mit ins `old_string` nehmen**, sonst ist der Match nicht eindeutig.

`spectrogram.py` braucht **keinen** `event_logger`-Import — die Quelle reist als String durch den bestehenden Callback.

---

## 6. `step_predictor.py` — `PREDICTION_HIT` / `PREDICTION_MISS`

### 6.1 Import (nach `import config`, Zeile 35)

```python
from event_logger import LOG as event_log
```

(Kein Zirkular-Import: `event_logger` importiert nur `config` + stdlib + numpy.)

### 6.2 Flag „Prognose wurde tatsächlich gespielt"

Hit/Miss soll nur geloggt werden, wenn ein **Anti-Signal wirklich abgefeuert** wurde (`_fire` gelaufen) — `_predicted_t` wird ja auch im reinen Beobachtungs-Modus gesetzt (Checkbox aus / kein Template / CV zu hoch).

**In `__init__`** (Anker Zeile 137, nach `self._since_persist = 0`):

```python
        self._pred_played = False   # Erw. #13: letzte Prognose wurde abgespielt
```

**In `_fire`** (Anker Zeilen 340–347) — Flag unter dem bestehenden Lock setzen:

```python
    def _fire(self, start_t, wf):
        """Timer-Thread: nur Slot-Swap + optional FxLMS primen."""
        with self._lock:
            self._timer = None
            if not self._enabled or not self._running:
                return
            self._preds += 1
            self._pred_played = True          # NEU (Erw. #13)
        self._buf.preload(wf, start_t)
```

### 6.3 Hit/Miss-Auswertung in `_handle_impact`

**Anker** — bestehender Block (Zeilen 269–284):

```python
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
```

**Ersetzen durch:**

```python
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
```

---

## 7. Pitfalls — beim Implementieren beachten

1. **Kein Disk-Write, kein FFT, kein Lock im Audio-Thread.** Die einzige erlaubte Operation im `audio_callback` ist `event_log.log_impact(...)` = `queue.put_nowait` + eine Block-Kopie. NIEMALS `flush()` oder `_dominant_freq()` von dort aufrufen. Wer das Schema später erweitert: `log()` darf keine Berechnung machen, nur Werte einpacken.

2. **`flush()` hat genau einen Aufrufer-Thread** (GUI: METER-Tick + Cleanup + Export-Button — alle drei laufen im GUI-Hauptthread). Nicht zusätzlich aus `_log_tick` (Timer-Thread) aufrufen — sonst zwei Writer auf derselben Datei ohne Lock.

3. **Excel-Lock:** Ist `ranc_events.csv` in Excel geöffnet, wirft `open(..., "a")` unter Windows `PermissionError` (Subklasse von `OSError`). Der `_retry`-Puffer fängt das ab; ohne ihn gingen die gedraineten Events verloren. Der 2000-Zeilen-Deckel verhindert Memory-Wachstum, wenn die Datei stundenlang offen bleibt.

4. **Queue-Deckel statt unbegrenzter Puffer:** `maxsize=512` + `put_nowait` in `try/except queue.Full`. Ein `put()` ohne `_nowait` würde bei vollem Puffer den **Audio-Callback blockieren** — genau der GAU, den die Architektur verhindert. Event-Verlust bei Überlast ist akzeptabel, ein Audio-Dropout nicht.

5. **Kein Audio auf der Platte:** Die `_blocks` in der Queue sind transient und werden in `_to_row` nach der Frequenzbestimmung verworfen. Beim Erweitern des Loggers nie auf die Idee kommen, Blöcke „zur Diagnose" mitzuschreiben — rechtlich heikel (Sprache in der Wohnung), und exakt das schließt die Anforderung aus.

6. **Zeitstempel bei `log()`-Aufruf, nicht beim Flush:** `time.time()` wird im Producer erfasst. Sonst bekämen alle Events eines Ticks denselben (bis zu 250 ms verspäteten) Stempel — für Schrittmuster-Analysen (Timing!) unbrauchbar.

7. **`-NOTCH-CHANGED-`-Payload-Format ändert sich** von `list` zu `(list, source)`-Tupel. Beide Enden (Callback in 4.12, Handler in 4.12) müssen im selben Commit umgestellt werden, sonst crasht das Unpacking. Gleiches gilt für `_notify_notch_change`: erst Signatur, dann alle vier Call-Sites (5.2) — `spectrogram.py` hat sonst einen `TypeError` im Plot-Thread, der dort still geschluckt wird (`except Exception: pass` in `_notify_notch_change`) → Notches funktionieren scheinbar, aber `NotchBank` wird nie aktualisiert. **Deshalb nach dem Umbau zwingend den Notch-Klick-Test aus Abschnitt 8 fahren.**

8. **`os.replace` bei der `anc_log.csv`-Rotation kann fehlschlagen** (Datei in Excel offen). Der `try/except OSError` um den Lese-/Rotations-Block lässt `header_needed=False` → es wird ans alte Format angehängt. Kompromiss: lieber eine gemischte Altdatei als ein Crash im Timer-Thread.

9. **`#`-Kommentarzeile in CSVs:** Excel zeigt sie als normale Zeile — kosmetisch. pandas: `pd.read_csv(path, comment="#")`. Wer die Datei maschinell einliest, muss das wissen; steht deshalb als Kommentartext direkt in der Datei.

10. **`_last_notch_freqs` nur im GUI-Thread anfassen.** Der Diff läuft bewusst im `-NOTCH-CHANGED-`-Handler (GUI) und nicht im Plot-Thread-Callback — `write_event_value` ist FIFO, die Reihenfolge der Diffs stimmt also immer.

11. **Float-Vergleich im Notch-Diff:** funktioniert, weil `spectrogram.py` alle Frequenzen auf `round(f, 1)` normiert **bevor** sie in `_notch_freqs` landen und die Liste unverändert durchgereicht wird — es werden identische Python-Floats verglichen, keine neu berechneten.

---

## 8. Testanweisung

Vorbereitung: `cd C:\Users\mathi\Projekte\RANC\anc_projekt`, alte `ranc_events.csv` ggf. löschen, `python main.py`.

**T1 — Smoke + ANC_START/STOP:**
START drücken, 5 s warten, STOP. Dann Button **Protokoll** → CSV muss sich öffnen und enthalten: Kommentarzeile, Header, eine `ANC_START`-Zeile (mit `band=…;gate=…` in `extra`) und eine `ANC_STOP`-Zeile. Zeitstempel plausibel (Millisekunden-ISO).

**T2 — IMPACT:**
ANC starten, 3–4× kräftig auf den Tisch neben dem Mikrofon klopfen. GUI-Zähler „Trittschall" muss hochzählen; nach ≤1 s Protokoll öffnen: pro Klopfer eine `IMPACT`-Zeile mit `pegel_dbfs` (plausibel −20…−60) und `freq_hz` (Klopfen: typisch 30–150 Hz). `freq_hz` darf leer sein, wenn die FFT nichts findet — aber nie crashen.

**T3 — NOTCH_ADD/REMOVE + Quellen:**
Spektrogramm öffnen. (a) Ins linke Panel klicken → `NOTCH_ADD` mit `quelle=click`. (b) Auf dieselbe Linie klicken → `NOTCH_REMOVE`, `quelle=click`. (c) Adaptiv-Checkbox an, Dauerton (z.B. 50-Hz-Brummen/Testton) 30 s laufen lassen → `NOTCH_ADD` mit `quelle=adaptive`. (d) Lernmodus 1 min mit Dauerton → nach Ablauf `LEARN_DONE` mit Frequenzliste in `extra` UND für den ersetzten Satz `NOTCH_REMOVE`/`NOTCH_ADD` mit `quelle=learn`. **Zusätzlich prüfen: Notch wirkt hörbar/sichtbar weiter** (NotchBank-Kette, s. Pitfall 7).

**T4 — BAND_CHANGE-Debounce:**
„Band oben"-Slider in einem Zug von 200 auf 400 ziehen. Es darf genau **eine** `BAND_CHANGE`-Zeile entstehen (nicht eine pro Slider-Schritt), `freq_hz`=low, `extra`=`high=400Hz`.

**T5 — PATTERN_MATCH / PREDICTION:**
Prädiktiv-Checkbox an, rhythmisch im 0.5-s-Takt klopfen (≥6 Schläge). Erwartung: `PATTERN_MATCH` mit `quelle=schritt`, `pattern_id`, `wert_ms`; danach `PREDICTION_HIT`- bzw. `PREDICTION_MISS`-Zeilen mit `wert_ms` (Abweichung). GUI-Zähler „x/y Treffer" muss mit der Zeilenzahl übereinstimmen (Hits = HIT-Zeilen, aber nur ab dem Moment, wo Wiedergabe aktiv war).

**T6 — anc_log.csv-Migration + Delta:**
Vor dem Test eine alte `anc_log.csv` (kumulatives Format) liegen lassen. ANC ≥2 min laufen lassen, dabei in Minute 1 dreimal, in Minute 2 nicht klopfen. Erwartung: Altdatei liegt als `anc_log_alt.csv` daneben; neue Datei hat `#`-Kommentar + `events_delta`-Spalte; Zeile 1 `events_delta=3`, Zeile 2 `events_delta=0`. Danach STOP + erneut START + 1 min: kein negatives Delta (Reset-Fall).

**T7 — Excel-Lock (Robustheit):**
`ranc_events.csv` in Excel öffnen, dann in der App klopfen/Notch klicken (30 s). Kein Crash, keine Fehler-Popups. Excel schließen → binnen 250 ms (nächster METER-Tick) müssen die zwischengepufferten Zeilen in der Datei ankommen (Protokoll-Button → nachsehen).

**T8 — Audio-Pfad-Regression:**
Mit geöffnetem Spektrogramm 5 min laufen lassen und auf Xruns/Knacken achten (Latenz-Anzeige stabil). Der Logger darf die Callback-Zeit nicht messbar verändern — falls Knacken neu auftritt, zuerst prüfen, ob versehentlich `flush()`/FFT in den Audio-Pfad gerutscht ist.

---

## 9. Dateiübersicht der Änderung

| Datei | Art | Inhalt |
|---|---|---|
| `anc_projekt/event_logger.py` | **neu** | EventLogger + `_dominant_freq` + Singleton `LOG` (Abschnitt 2) |
| `anc_projekt/config.py` | +1 Zeile | `EVENTS_FILE` (Abschnitt 3) |
| `anc_projekt/main.py` | ~12 Stellen | Import, IMPACT-Hook, Flush im METER-Tick, START/STOP/BAND/PATTERN/LEARN-Logs, `log_status()`-Ersatz, Export-Button + Handler, Notch-Diff, Cleanup-Flush (Abschnitt 4) |
| `anc_projekt/spectrogram.py` | 5 Stellen | `_notify_notch_change(source)` + 4 Call-Sites (Abschnitt 5) |
| `anc_projekt/step_predictor.py` | 4 Stellen | Import, `_pred_played`-Flag, `_fire`, Hit/Miss-Block (Abschnitt 6) |

Empfohlene Commit-Reihenfolge (jeweils lauffähig): ① `event_logger.py` + `config.py` + METER-Flush + Export-Button, ② IMPACT + ANC_START/STOP + BAND_CHANGE, ③ Notch-Kette (spectrogram.py + Handler **zusammen**), ④ Predictor + PATTERN_MATCH, ⑤ `log_status()`-Umbau. Nach jedem Commit T1 als Smoke-Test.
