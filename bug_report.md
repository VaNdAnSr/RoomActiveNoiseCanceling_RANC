# RANC — Bug-Analyse

> Analysiert: alle Dateien unter `anc_projekt/`  
> Datum: 2026-06-16

---

## 1. Kritische Bugs (Crash / falsche Funktion)

---

### BUG-01 · `pattern_db.py`, Zeilen 11–12 — Relative Pfade für DB und Weights-Verzeichnis

```python
DB_FILE = "noise_patterns.db"
WEIGHTS_DIR = os.path.join("noise_db", "weights")
```

**Problem:** Beide Pfade sind relativ zum **aktuellen Arbeitsverzeichnis (CWD)**. Wenn das Programm nicht aus `anc_projekt/` heraus gestartet wird (z. B. `python anc_projekt/main.py` aus `RANC/`), wird die Datenbank in einem falschen Verzeichnis angelegt — oder eine *zweite* parallele DB entsteht, während die alte nicht gefunden wird.

`config.py` setzt für alle anderen Pfade korrekt `_DIR = os.path.dirname(os.path.abspath(__file__))`. `pattern_db.py` macht das nicht.

**Lösung:**
```python
_DIR      = os.path.dirname(os.path.abspath(__file__))
DB_FILE   = os.path.join(_DIR, "noise_patterns.db")
WEIGHTS_DIR = os.path.join(_DIR, "noise_db", "weights")
```

---

### BUG-02 · `main.py`, Zeile 118 — FFT im Audio-Thread (Latenz-Verletzung)

```python
# in audio_callback(), sounddevice-Thread:
match = pattern_learner.try_match_and_load(x_block)
```

`try_match_and_load()` (pattern_learner.py, Zeile 74) ruft **direkt** `nc.classify()` und `extract_fingerprint()` auf — beide führen FFT über 16×256 = 4096 Samples durch. Das läuft im Audio-Callback-Thread.

Bei BLOCK_SIZE=256 / 44100 Hz hat der Callback nur **≈ 5.8 ms** Zeit. Eine FFT + Kreuzkorrelation über 4096 Samples kann deutlich länger dauern → Audio-Aussetzer / Xruns.

CLAUDE.md schreibt explizit: *„Audio-Loop nie blockieren (keine GUI-Calls im Callback, kein FFT im Audio-Thread)"*.

Der `_fp_worker`-Thread wurde genau für diesen Zweck eingebaut, aber `try_match_and_load` nutzt ihn nicht.

**Lösung:** `try_match_and_load` per `_fp_queue.put_nowait()` in den Worker-Thread auslagern oder, einfacher, `_match_pending` nur nach genug gefülltem Buffer setzen und die Klassifikation komplett im Worker durchführen.

---

### BUG-03 · `pattern_learner.py`, Zeile 70 — Race Condition: `_audio_buf` ohne Lock

```python
# try_match_and_load() — kein Lock:
self._audio_buf.append(audio_block.copy())

# feed() — korrekt mit Lock:
with self._lock:
    self._audio_buf.append(audio_block.copy())
```

`try_match_and_load()` schreibt in `_audio_buf` **ohne** `self._lock`, während `_fp_worker` sie gleichzeitig unter Lock liest. `feed()` verwendet den Lock korrekt, `try_match_and_load()` nicht.

In CPython schützt der GIL einfache deque-Operationen, aber logische Konsistenz (Snapshot nehmen, dann classify) ist ohne Lock nicht garantiert.

**Lösung:**
```python
def try_match_and_load(self, audio_block):
    with self._lock:
        self._audio_buf.append(audio_block.copy())
        if len(self._audio_buf) < AUDIO_HISTORY_BLOCKS:
            return None
        snapshot = list(self._audio_buf)
    ...
```

---

### BUG-04 · `anc_engine.py`, Zeilen 157–162 — `attenuation_db` zeigt immer ~0 dB

```python
anti = -x_f * self._gain * self._out_gain
...
anti_rms = float(np.sqrt(np.mean(anti ** 2))) + 1e-10
self.attenuation_db = float(
    np.clip(20.0 * np.log10((rms + 1e-10) / anti_rms), 0.0, 30.0)
)
```

Da `anti = -x_f * gain * out_gain` und `rms = sqrt(mean(x_f²))`, gilt:

```
anti_rms = rms * gain * out_gain + 1e-10
ratio    = (rms + 1e-10) / anti_rms ≈ 1 / gain
```

Bei `gain ≈ 1.0` ist `ratio ≈ 1.0`, also `20·log10(1) = 0 dB`.  
Das Ergebnis wird auf `[0, 30]` geclippt → **immer 0 dB** in der Normaloperation.

Der Dämpfungsgraph im GUI zeigt damit nie einen sinnvollen Wert. Konvergenzbedingung (`CONVERGENCE_ATT_DB = 8 dB`) wird nie erreicht → PatternLearner lernt **keine Muster**.

Die echte Dämpfung ist ohne Fehlermikrofon nicht messbar. Als Proxy könnte man stattdessen die Signalpegeländerung durch den Gain und out_gain anzeigen, oder schlicht "Signal aktiv" kommunizieren.

**Lösung (pragmatisch):** `attenuation_db` als Funktion von `_out_gain` und `_gain` skalieren, oder als "Anti-Signal-Pegel relativ zum Eingang" definieren und entsprechend dokumentieren. Kritisch ist, dass die Schwelle in `PatternLearner._check_convergence()` nie erreicht wird.

---

### BUG-05 · `main.py`, Zeilen 434–439 + 491 — `_log_tick` Timer-Leak bei mehrfachem START

```python
def _log_tick():
    if audio_io and audio_io.is_running():
        log_status()
    t = threading.Timer(60.0, _log_tick)  # startet sich immer neu
    t.daemon = True
    t.start()

# Bei jedem START-Klick:
threading.Timer(60.0, _log_tick).start()  # Zeile 491
```

`_log_tick` startet sich rekursiv neu — auch wenn Audio gestoppt wird. Bei N×START existieren N parallele Timer-Ketten. Jede schreibt minütlich in `anc_log.csv`.

Folge: doppelte/N-fache Log-Zeilen; außerdem Race Condition beim Header-Check (Zeile 151–155 in `log_status()`):
```python
file_exists = os.path.isfile(config.LOG_FILE)  # Check
# ← anderer Timer-Thread öffnet die Datei hier
with open(config.LOG_FILE, "a") as f:           # Header wird doppelt geschrieben
```

**Lösung:** Guard-Variable einführen:
```python
_log_timer_running = False

def _log_tick():
    global _log_timer_running
    if audio_io and audio_io.is_running():
        log_status()
    if _log_timer_running:
        threading.Timer(60.0, _log_tick, daemon=True).start()
```
Und beim STOP setzen: `_log_timer_running = False`.

---

## 2. Mittlere Bugs (schlechte Performance / Edge Cases)

---

### BUG-06 · `anc_engine.py`, Zeilen 29–31 — `or`-Fallback ignoriert `0.0` als gültigen Wert

```python
self.N           = filter_length or config.FILTER_LENGTH
self.mu          = mu or config.MU
self.sample_rate = sample_rate or config.SAMPLE_RATE
```

`0 or default` = `default`. Falls `mu=0.0` übergeben wird (deaktivierter Filter), oder `filter_length=0` (Edge Case), greift der Fallback fälschlicherweise. Besonderes Risiko: `mu=0.0` aus einer fehlerhaften `calibration.json` würde stillschweigend durch den Config-Wert ersetzt.

**Lösung:**
```python
self.N           = filter_length if filter_length is not None else config.FILTER_LENGTH
self.mu          = mu            if mu            is not None else config.MU
self.sample_rate = sample_rate   if sample_rate   is not None else config.SAMPLE_RATE
```

---

### BUG-07 · `calibration.py` — SECONDARY_PATH_DELAY wird nicht berechnet/gespeichert

CLAUDE.md fordert explizit: *„SECONDARY_PATH_DELAY korrekt per Kreuzkorrelation messen und in calibration.json speichern statt als Konstante."*

Die Kreuzkorrelation wird berechnet (Zeile 100), aber der **Peak** — der den echten Laufzeit-Delay in Samples angibt — wird nie extrahiert:

```python
corr = np.correlate(recorded, sweep[:ref_len], mode="valid")
h    = corr / (np.max(np.abs(corr)) + 1e-9)
# idx_90 schätzt Raumimpulsantwort-Länge, NICHT den Peak-Delay
```

`SECONDARY_PATH_DELAY` bleibt auf dem Konstanten-Default `8` stehen und wird nie angepasst.

**Lösung:** Peak der Korrelation ermitteln und speichern:
```python
peak_delay = int(np.argmax(np.abs(corr)))  # Samples Laufzeit
result["secondary_path_delay"] = peak_delay
```

Dann in `main.py` beim START laden:
```python
config.SECONDARY_PATH_DELAY = cal.get("secondary_path_delay", config.SECONDARY_PATH_DELAY)
```

---

### BUG-08 · `pattern_db.py`, Zeile 61 — DB-Verbindungsfehler wird nicht abgefangen

```python
# PatternDB.__init__:
self._conn = sqlite3.connect(DB_FILE, check_same_thread=False)
```

Wenn das Verzeichnis nicht schreibbar ist oder die DB korrupt ist, wirft `sqlite3.connect` eine Exception. In `main.py`, Zeile 415:
```python
pattern_db = PatternDB()  # kein try/except
```

Das Programm crasht beim Start ohne Fehlermeldung auf Deutsch (Anforderung laut CLAUDE.md).

**Lösung:** `PatternDB.__init__` mit try/except umschließen und im Fehlerfall einen klaren Laufzeitfehler auf Deutsch werfen; in `main.py` entsprechend abfangen und als `sg.popup_error` anzeigen.

---

### BUG-09 · `pattern_learner.py`, Zeilen 128–129, 141, 148 — GUI-Callbacks unter `_lock`

```python
# _fp_worker ruft _check_convergence unter self._lock auf:
with self._lock:
    self._check_convergence(fp, weights, attenuation_db)

# _check_convergence feuert Callbacks UNTER DEM LOCK:
if self.on_signal_protected:
    self.on_signal_protected(label, reason)  # → window.write_event_value(...)
```

Callbacks werden unter `self._lock` aufgerufen. Wenn ein GUI-Callback je (direkt oder indirekt) denselben Lock anfordern würde, entsteht ein **Deadlock**. Aktuell passiert das nicht, aber es ist eine fragile Konstruktion.

**Lösung:** Callbacks außerhalb des Locks auslösen:
```python
def _check_convergence(self, ...):
    ...
    protected_signal = None
    matched_pattern  = None
    ...
    if label in (nc.SPEECH, nc.MUSIC):
        protected_signal = (label, reason)
    ...
    # NACH dem with-Block:
if protected_signal and self.on_signal_protected:
    self.on_signal_protected(*protected_signal)
```

---

### BUG-10 · `main.py`, Zeile 617–621 — `_rec_busy` bleibt True wenn `write_event_value` wirft

```python
def _do_rec(idx=in_idx):
    global _rec_buffer, _rec_busy
    try:
        ...
        window.write_event_value("-REC_DONE-", None)  # kann Exception werfen
    except Exception as ex:
        _rec_busy = False
        window.write_event_value("-REC_ERR-", str(ex))
```

Wenn `sd.wait()` erfolgreich abschließt und dann `write_event_value("-REC_DONE-")` eine Exception wirft (z. B. Fenster bereits geschlossen), fällt der Code in den `except`-Block — der aber wieder `write_event_value` aufruft. Beide können fehlschlagen, `_rec_busy` bleibt `True`. Der Aufnahme-Button ist dann permanent deaktiviert.

**Lösung:**
```python
    try:
        ...
        _rec_buffer = buf[:, 0]
    except Exception as ex:
        window.write_event_value("-REC_ERR-", str(ex))
        return
    finally:
        _rec_busy = False  # immer zurücksetzen
    window.write_event_value("-REC_DONE-", None)
```

---

### BUG-11 · `main.py`, Zeile 122 — Zugriff auf privates Attribut ohne Lock im Audio-Thread

```python
elif len(pattern_learner._audio_buf) >= 16:
    _match_pending = False
```

Direkter Zugriff auf `_audio_buf` (privat, ohne Lock) im Audio-Thread, während `_fp_worker` die deque unter Lock liest. Funktioniert in CPython durch GIL, ist aber eine Kapselungsverletzung und potentiell problematisch bei anderen Python-Implementierungen.

**Lösung:** Methode `has_enough_history()` in `PatternLearner` exponieren:
```python
def has_enough_history(self):
    with self._lock:
        return len(self._audio_buf) >= AUDIO_HISTORY_BLOCKS
```

---

## 3. Minor Issues / Code-Qualität

---

### MINOR-01 · `visualizer.py`, Zeile 33 — `stop()` stoppt matplotlib-Thread nicht

```python
def stop(self):
    self._running = False  # hat keinen Einfluss auf plt.show()
```

`plt.show()` blockiert den Thread bis das Fenster manuell geschlossen wird. `stop()` setzt nur ein Flag, stoppt aber nicht die blockierende Anzeige. Im Cleanup von `main.py` wird `visualizer.stop()` aufgerufen, aber das Spektrum-Fenster bleibt offen.

**Lösung:** `plt.close('all')` in `stop()` aufrufen (thread-safe über Matplotlib's `close`-Mechanismus), oder `matplotlib.use('TkAgg')` mit `fig.canvas.manager.window.destroy()`.

---

### MINOR-02 · `anc_engine.py`, Zeilen 143–144 — Gain-Adaption ist bedeutungslos

```python
self._gain += self.mu * 0.05 * (1.0 - self._gain)
self._gain  = float(np.clip(self._gain, 0.1, 2.0))
```

Das ist kein adaptiver Algorithmus — es ist eine exponentielle Dämpfung gegen `1.0`. Der Gain konvergiert deterministisch zu 1.0, unabhängig vom Eingangssignal. Kein Rückkopplungssignal fließt ein. `mu` aus der Kalibrierung hat hier daher **keine Wirkung** auf die Anpassungsgeschwindigkeit (weil das Ergebnis ohnehin immer Richtung 1.0 geht).

---

### MINOR-03 · `main.py`, Zeilen 427–432 — `_meter_tick` schreibt in geschlossenes Fenster

```python
def _meter_tick():
    window.write_event_value("-METER-", None)  # kein try/except
    ...
```

Nach dem Schließen des Fensters kann `write_event_value` eine Exception werfen. Da kein try/except vorhanden ist, stirbt der Timer-Thread stillschweigend. Kein Crash, aber Fehlermeldungen im Terminal.

**Lösung:** try/except um `write_event_value` und Timer-Neustart:
```python
def _meter_tick():
    try:
        window.write_event_value("-METER-", None)
        t = threading.Timer(0.5, _meter_tick)
        t.daemon = True
        t.start()
    except Exception:
        pass
```

---

### MINOR-04 · `calibration.py`, Zeilen 99–104 — Kreuzkorrelation liefert `filter_length`, nicht `secondary_path_delay`

Der Index `idx_90` (90%-Energiepunkt der Kreuzkorrelation) schätzt die **Breite** der Raumimpulsantwort — das ist die Grundlage für `suggested_length`. Korrekt.

Der **Peak** der Kreuzkorrelation (= `secondary_path_delay`) wird nicht ermittelt. Diese zwei Größen sind konzeptuell verschieden und sollten beide berechnet werden (siehe BUG-07).

---

### MINOR-05 · `pattern_db.py`, Zeilen 92–94 — Timestamp-Race bei gleichzeitigem Speichern

```python
ts = int(datetime.now().timestamp() * 1000)
weight_file = os.path.join(WEIGHTS_DIR, f"pattern_{ts}.npy")
```

Wenn zwei Patterns in derselben Millisekunde gespeichert werden (theoretisch möglich), überschreiben sich die `.npy`-Dateien. Der DB-Eintrag verweist dann auf die gleiche Datei. Wahrscheinlichkeit ist gering, Lösung: `uuid.uuid4()` statt Timestamp verwenden.

---

## Zusammenfassung Prioritäten

| Prio | Bug | Datei | Auswirkung |
|------|-----|-------|------------|
| 🔴 | BUG-01 | pattern_db.py | DB im falschen Verzeichnis → Datenverlust |
| 🔴 | BUG-02 | main.py | FFT im Audio-Thread → Xruns / Aussetzer |
| 🔴 | BUG-03 | pattern_learner.py | Race Condition auf _audio_buf |
| 🔴 | BUG-04 | anc_engine.py | Dämpfung zeigt immer 0 dB → Pattern-Learner lernt nie |
| 🔴 | BUG-05 | main.py | Log-Timer multipliziert sich → doppelte Einträge |
| 🟡 | BUG-06 | anc_engine.py | mu=0.0 aus Kalibrierung wird ignoriert |
| 🟡 | BUG-07 | calibration.py | SECONDARY_PATH_DELAY nie kalibriert |
| 🟡 | BUG-08 | pattern_db.py | DB-Fehler = Crash ohne Fehlermeldung |
| 🟡 | BUG-09 | pattern_learner.py | Callbacks unter Lock = Deadlock-Risiko |
| 🟡 | BUG-10 | main.py | _rec_busy kann permanent True bleiben |
| 🟡 | BUG-11 | main.py | Privates Attribut ohne Lock |
| 🟢 | MINOR-01..05 | diverse | Qualität / Robustheit |
