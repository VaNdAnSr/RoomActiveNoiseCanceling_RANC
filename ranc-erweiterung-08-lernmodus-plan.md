# RANC Erweiterung #8 — Lernmodus

Implementierungsplan, Stand 2026-07-14. Basis: aktueller Code von `spectrogram.py`, `anc_engine.py`, `main.py`, `config.py`, `pattern_learner.py`, `pattern_db.py`.

**Funktion:** Button „Lernmodus starten" schaltet den Gegenschall stumm (nur Aufnahme), sammelt über eine einstellbare Dauer (1–10 min, Standard 5) persistente Störfrequenzen aus dem Spektrogramm, setzt am Ende automatisch bis zu `NOTCH_MAX` (= 3) Notch-Filter und zeigt ein Ergebnis-Popup. Progressbar im Hauptfenster, Abbruch jederzeit möglich.

---

## 1. Architektur-Entscheidungen (begründet)

### 1.1 Wie ANC stumm schalten? → Modul-Flag `_learn_muted` in `main.py`, Mute NACH `anc_filter.run()`

```
x → NotchBank → FxLMSFilter.run() → [MUTE: y = 0] → Lautsprecher
```

- **Kein FxLMSFilter-Flag, kein `reset_weights()`:** `run()` läuft während der Lernphase normal weiter. Damit bleiben `_gain`, Warmup-Zähler, Bandpass-`zi` und Delay-Buffer vollständig erhalten — genau die Anforderung „ohne die Filtergewichte zu nullen". Der Filter ist feed-forward (kein Fehlermikrofon), sein interner Zustand ist von der physischen Ausgabe unabhängig; nach der Lernphase arbeitet er nahtlos weiter, ohne neue 2-s-Warmup-Phase.
- **Mute-Punkt ist die einzige Stelle, an der das Signal das System verlässt** (`audio_callback`-Return). Ein GIL-atomares `bool`-Read pro Block, keine Allokation außer einem `np.zeros` (das der Callback im Gate-zu-Fall ohnehin ständig macht).
- `visualizer.update_data(...)` und `spectrogram.feed_output(...)` bekommen das **gestummte** `y` — das rechte Panel („Ausgang") zeigt ehrlich Stille, das linke den ungelöschten Rohschall. Das ist gewollt: Die Analyse (`_Z_in`) sieht während der Lernphase den **unverfälschten** Störschall, weil kein Anti-Signal in den Raum geht.
- Divergenz-Erkennung bleibt aktiv, kann aber physisch nicht ansprechen (keine Rückkopplung ohne Output) — harmlos.

### 1.2 Wo lebt der Lernmodus-Zustand? → In `SpectrogramWindow` (Plot-Thread), `main.py` hält nur Mute + UI-Spiegel

Die Datenbasis (`_Z_in`, `_data_cols`) und `_persistent_candidates()` gehören ausschließlich dem Plot-Thread. Jede Variante mit Zustand in `main.py` müsste die Analyse trotzdem per Request/Response in den Plot-Thread reichen — doppelte Komplexität. Deshalb:

- **Plot-Thread besitzt:** Timing, Kandidaten-Akkumulator, Notch-Setzen am Ende, Progress-Berechnung.
- **GUI-Thread besitzt:** `_learn_muted` (liest der Audio-Callback), Button/Progressbar/Slider, Popups.
- **Kommunikation nach bewährtem Muster der Datei:** GUI→Plot über `threading.Event` + GIL-atomare Attribute (wie `_save_req`/`set_band`); Plot→GUI über Callbacks, die NUR `window.write_event_value()` aufrufen (wie `on_auto_suggest`/`on_saved`).
- **Konsequenz:** Der Lernmodus braucht ein offenes Spektrogramm-Fenster. Der `-LEARN-`-Handler öffnet es automatisch (`_ensure_spectrogram()`), das ist für den Nutzer transparent und zeigt nebenbei live, was analysiert wird.

### 1.3 Wie timen? → `time.monotonic()`-Deadline in `_tick()` des Plot-Threads

- **Kein `threading.Timer`:** würde in einem fremden Thread feuern und dürfte weder Artists noch `_learn_clusters` anfassen — ein Race wäre vorprogrammiert.
- **Nicht der `-METER-`-Takt in `main.py`:** der Zustand lebt im Plot-Thread (1.2); dort gibt es mit `_tick()` (alle 100 ms) bereits einen zuverlässigen Takt, der schon heute monotonic-basiertes Timing macht (Auto-Save, Erw. #6). Deadline-Check und Abbruch-Event werden **vor** dem Queue-Drain geprüft — reagiert also auch, wenn gerade keine Audio-Daten fließen (z.B. STOP während der Lernphase).
- Progress-Events an die GUI gedrosselt auf ~2/s (nicht bei jedem 100-ms-Tick — `write_event_value` mit 10 Hz wäre unnötiger Event-Loop-Traffic).

### 1.4 Analyse: akkumulieren statt Einmal-Snapshot

`_persistent_candidates()` sieht immer nur die letzten 30 s (`_Z_in` ist ein 30-s-Ring). Ein einziger Aufruf am Ende der Lernphase würde 4,5 von 5 Minuten wegwerfen — und intermittierenden Störschall (Trittschall!) verpassen, der zufällig in den letzten 30 s pausiert. Deshalb:

- Während der Lernphase wird bei **jedem Persistenz-Check (~1×/s)** `_persistent_candidates()` aufgerufen und das Ergebnis in **Frequenz-Cluster** einsortiert (Zusammenfassen innerhalb `NOTCH_TOL_HZ` = 8 Hz, gegen Drift/Bin-Wackeln).
- Pro Cluster: Trefferzahl `n` und Summe der mittleren dB → am Ende Ranking.
- Erw. #4 (Popup) und #7 (adaptiv) werden während der Lernphase **ausgesetzt** — sonst würde die Automatik schon mitten in der Lernphase Notches setzen bzw. Vorschlags-Popups spammen, und das Endergebnis wäre nicht mehr definiert.
- **Kein `spectrogram.reset()` beim Lernstart:** Die `_Z_in`-Historie ist auch vor dem Mute gültiges Mikrofon-Signal; ein Reset würde die ersten 30 s der Lernphase komplett blind machen (`_data_cols`-Guard). Die maximal 30 s „Alt-Daten" am Anfang sind bei 1–10 min Dauer vernachlässigbar.

### 1.5 Wie viele Notches setzen? → Top-`NOTCH_MAX` (3) nach Lautstärke, Satz wird ERSETZT

- Ranking: Cluster nach mittlerem dB-Pegel absteigend („Ranking nach Lautstärke" laut Anforderung); zusätzlich Mindest-Präsenz `LEARN_MIN_HIT_FRAC` (25 % der Checks) gegen Eintagsfliegen; Dedupe innerhalb 8 Hz.
- **Der gefundene Satz ERSETZT alle bestehenden Notches** (manuelle wie adaptive, inkl. `_adaptive_tracks`). Begründung: Der Nutzer startet die Lernphase explizit als „Neuvermessung" — nur so stimmt das Ergebnis-Popup („Notch-Filter gesetzt") mit dem realen Zustand überein. Wer manuelle Notches behalten will, klickt sie danach wieder. Ausnahme: Werden **0** Frequenzen gefunden, bleibt der bestehende Satz unangetastet.
- Die neuen Notches werden als **normale (rote) Notches** gesetzt, NICHT als adaptive Tracks: sie sollen nicht nach `ADAPT_HOLD_S` = 15 s von der Hysterese wieder entfernt werden, wenn die Störquelle pausiert. Läuft der Adaptiv-Modus danach weiter, führt er sie nicht nach — bewusst: das Lernergebnis ist ein fester Snapshot.

### 1.6 PatternLearner / pattern_db → KEINE DB-Integration

- Das `patterns`-Schema speichert Fingerprint + FxLMS-Gewichte (Gain-Skalar) — Notch-**Frequenzen** passen dort semantisch nicht rein; ein neues Feld/Tabelle nur dafür ist YAGNI.
- Der `PatternLearner` läuft während der Lernphase einfach weiter (er hängt an `x_nf`, nicht am Output) — er profitiert sogar: das Mikrofon hört ungelöschten Störschall, also sauberes Lernmaterial für Fingerprints.
- Nachrüst-Pfad, falls später gewünscht: `"learned_notch_freqs"` in `settings.json` speichern und beim Start in `_notch_bank.set_freqs()` + `SpectrogramWindow._notch_freqs` laden. Bewusst NICHT Teil dieses Plans.

---

## 2. Vollständiger Code

### 2.1 `config.py` — neue Konstanten

**Einfügepunkt:** ans Dateiende, nach dem Block „Session-Recording (Erweiterung #6)" (Zeile 98).

```python
# ── Lernmodus (Erweiterung #8) ────────────────────────────────────────
# ANC-Ausgabe wird stummgeschaltet (nur Aufnahme), persistente Frequenzen
# werden ueber die gesamte Dauer akkumuliert und am Ende als Notches gesetzt.
LEARN_DEFAULT_MIN  = 5      # Standard-Dauer (Minuten)
LEARN_MIN_MIN      = 1      # Slider-Untergrenze
LEARN_MAX_MIN      = 10     # Slider-Obergrenze
# Ein Frequenz-Cluster muss in mind. diesem Anteil der ~1-s-Checks
# aufgetaucht sein, um als Stoerfrequenz zu gelten (gegen Eintagsfliegen).
LEARN_MIN_HIT_FRAC = 0.25
LEARN_PROGRESS_S   = 0.5    # Progress-Event-Intervall an die GUI
```

### 2.2 `spectrogram.py`

**(a) Konstantenblock** — nach dem Block „Adaptive Notch (Erweiterung #7)" (nach Zeile 108, vor `# Farben passend zum bestehenden Visualizer`):

```python
# ── Lernmodus (Erweiterung #8) ────────────────────────────────────────
# Button im Hauptfenster: Gegenschall stumm (Mute passiert in main.py),
# hier laeuft NUR die Analyse — Kandidaten aus _persistent_candidates()
# werden ueber die gesamte Lerndauer in Frequenz-Cluster akkumuliert,
# am Ende ersetzen die Top-NOTCH_MAX (nach Lautstaerke) den Notch-Satz.
# Zustand + Logik leben im Plot-Thread; GUI-Thread setzt nur Events.
```

**(b) Konstruktor-Signatur + Init-Zustand** — Signatur in Zeile 123 ersetzen:

```python
    def __init__(self, on_notch_change=None, on_auto_suggest=None, on_saved=None,
                 on_learn_progress=None, on_learn_done=None):
```

Und am Ende von `__init__` (nach dem `self._last_autosave = 0.0`-Block, Zeile 181) anfügen:

```python
        # Lernmodus (Erweiterung #8). GUI-MAIN-Thread schreibt nur
        # _learn_duration (float, GIL-atomar) + die beiden Events;
        # ALLER Arbeits-Zustand gehoert dem Plot-Thread.
        # on_learn_progress(pct, remaining_s) / on_learn_done(freqs, cancelled)
        # laufen im PLOT-Thread — nur window.write_event_value() erlaubt!
        self.on_learn_progress = on_learn_progress
        self.on_learn_done = on_learn_done
        self._learn_start_evt = threading.Event()
        self._learn_cancel_evt = threading.Event()
        self._learn_duration = 300.0
        self._learn_running = False     # Plot-Thread schreibt, GUI liest
        # Nur Plot-Thread:
        self._learn_t0 = 0.0
        self._learn_deadline = 0.0
        self._learn_checks = 0
        self._learn_clusters = []       # [{"f_sum","db_sum","n"}]
        self._learn_last_prog = 0.0
```

**(c) Öffentliche Steuerungs-API** — direkt nach `request_save()` (nach Zeile 303) einfügen:

```python
    def start_learning(self, duration_s):
        """Lernmodus starten (GUI-MAIN-Thread). Threadsicher: float-Write
        (GIL-atomar) + Event; der Plot-Thread initialisiert seinen Zustand
        selbst beim naechsten _tick. -> False wenn Fenster zu oder schon
        eine Lernphase laeuft."""
        if not self._running or self._learn_running:
            return False
        self._learn_duration = float(duration_s)
        self._learn_cancel_evt.clear()
        self._learn_start_evt.set()
        return True

    def cancel_learning(self):
        """Lernphase abbrechen (GUI-MAIN-Thread). Idempotent — der
        Plot-Thread beendet mit cancelled=True, setzt KEINE Notches."""
        self._learn_start_evt.clear()   # Start noch nicht verarbeitet? Weg damit.
        self._learn_cancel_evt.set()

    def learning_active(self):
        """True solange eine Lernphase laeuft ODER ein Start-Request noch
        nicht vom Plot-Thread verarbeitet wurde (schliesst die Luecke
        zwischen start_learning() und dem naechsten _tick, sonst wuerde
        der Failsafe in main.py die Phase sofort wieder abraeumen)."""
        return self._running and (self._learn_running
                                  or self._learn_start_evt.is_set())
```

**(d) Stale-State beim Fenster-Reopen** — in `_run()`, direkt nach `self._save_req.clear()` (Zeile 317):

```python
        # Lernmodus (Erweiterung #8): stale Zustand aus geschlossener
        # Session verwerfen — eine Lernphase ueberlebt das Fenster nicht.
        self._learn_start_evt.clear()
        self._learn_cancel_evt.clear()
        self._learn_running = False
```

**(e) Kernlogik** — die beiden neuen Methoden direkt VOR `_column()` (vor Zeile 847) einfügen:

```python
    # ── Lernmodus (Erweiterung #8) — alles im Plot-Thread ────────────────
    def _learn_accumulate(self, cands):
        """Kandidaten EINES Persistenz-Checks (~1x/s) in Frequenz-Cluster
        einsortieren. Cluster = Frequenzen innerhalb NOTCH_TOL_HZ um den
        laufenden Cluster-Mittelwert — faengt Drift und Bin-Wackeln ab."""
        self._learn_checks += 1
        avg_db = self._Z_in.mean(axis=1)
        for idx, f_ref, _frac in cands:
            db = float(avg_db[idx])
            for cl in self._learn_clusters:
                if abs(cl["f_sum"] / cl["n"] - f_ref) <= NOTCH_TOL_HZ:
                    cl["f_sum"] += f_ref
                    cl["db_sum"] += db
                    cl["n"] += 1
                    break
            else:
                self._learn_clusters.append(
                    {"f_sum": f_ref, "db_sum": db, "n": 1})

    def _finish_learning(self, cancelled):
        """Lernphase beenden (Timeout oder Abbruch). Bei Erfolg ersetzen
        die Top-NOTCH_MAX Cluster (lauteste zuerst) den KOMPLETTEN
        Notch-Satz; bei 0 Funden bleibt der bestehende Satz unangetastet.
        Feuert IMMER on_learn_done — main.py haengt Mute-Reset daran."""
        self._learn_running = False
        freqs = []
        if not cancelled and self._learn_checks > 0:
            min_n = max(1, int(np.ceil(self._learn_checks
                                       * config.LEARN_MIN_HIT_FRAC)))
            ranked = sorted(
                (cl for cl in self._learn_clusters if cl["n"] >= min_n),
                key=lambda cl: cl["db_sum"] / cl["n"], reverse=True)
            for cl in ranked:                     # lauteste zuerst + Dedupe
                f = round(float(np.clip(cl["f_sum"] / cl["n"],
                                        FREQ_MIN + 2.0, FREQ_MAX - 2.0)), 1)
                if any(abs(f - g) <= NOTCH_TOL_HZ for g in freqs):
                    continue
                freqs.append(f)
                if len(freqs) >= NOTCH_MAX:
                    break
            if freqs:
                # Satz ERSETZEN: definierter Endzustand — Popup-Text
                # ("Notch-Filter gesetzt") stimmt mit der Realitaet ueberein.
                for old in list(self._notch_freqs):
                    self._erase_notch(old)
                self._notch_freqs.clear()
                self._adaptive_tracks.clear()     # alte adaptive Tracks mit raus
                for f in freqs:
                    self._notch_freqs.append(f)
                    self._draw_notch(f)           # rot = fester Notch, NICHT adaptiv
                self._update_peaks()
                self._canvas.draw_idle()
                self._notify_notch_change()
        self._learn_clusters = []
        if self.on_learn_done is not None:
            try:
                self.on_learn_done(list(freqs), bool(cancelled))
            except Exception:
                pass   # Callback-Fehler duerfen den Plot-Thread nie killen
```

**(f) `_tick()`-Integration, Teil 1: Start/Abbruch/Timeout/Progress** — in `_tick()` direkt NACH dem Auto-Save-Block (nach Zeile 904, VOR dem `# Auto-Notch (Erweiterung #4)`-Drain). Bewusst vor dem Queue-Drain: Abbruch und Timeout reagieren auch ohne Datenfluss (STOP-Fall):

```python
        # Lernmodus (Erweiterung #8): Start / Abbruch / Timeout / Progress.
        # VOR dem Queue-Drain — muss auch ohne Datenfluss reagieren.
        if self._learn_start_evt.is_set():
            self._learn_start_evt.clear()
            self._learn_running = True
            self._learn_t0 = time.monotonic()
            self._learn_deadline = self._learn_t0 + self._learn_duration
            self._learn_checks = 0
            self._learn_clusters = []
            self._learn_last_prog = 0.0
        if self._learn_running:
            _now = time.monotonic()
            if self._learn_cancel_evt.is_set():
                self._learn_cancel_evt.clear()
                self._finish_learning(cancelled=True)
            elif _now >= self._learn_deadline:
                self._finish_learning(cancelled=False)
            elif _now - self._learn_last_prog >= config.LEARN_PROGRESS_S:
                self._learn_last_prog = _now
                if self.on_learn_progress is not None:
                    pct = min(100.0, (_now - self._learn_t0)
                              / max(self._learn_duration, 0.001) * 100.0)
                    try:
                        self.on_learn_progress(pct, self._learn_deadline - _now)
                    except Exception:
                        pass
```

**(g) `_tick()`-Integration, Teil 2: Analyse-Hook** — im `if updated:`-Block den bestehenden Dreizeiler (Zeilen 938–940)

```python
                cands = self._persistent_candidates()
                self._check_adaptive(cands)      # Erw. #7 (no-op wenn aus)
                self._check_persistent(cands)    # Erw. #4 (stumm wenn #7 an)
```

ersetzen durch:

```python
                cands = self._persistent_candidates()
                if self._learn_running:
                    # Erw. #8: waehrend der Lernphase NUR sammeln —
                    # #4-Popups und #7-Automatik pausieren, sonst wuerde
                    # schon mitten in der Phase genotcht/gefragt.
                    self._learn_accumulate(cands)
                else:
                    self._check_adaptive(cands)      # Erw. #7 (no-op wenn aus)
                    self._check_persistent(cands)    # Erw. #4 (stumm wenn #7 an)
```

### 2.3 `main.py`

**(a) Modul-Globals** — nach `_notch_bank = NotchBank()` (Zeile 68):

```python
# Lernmodus (Erweiterung #8): _learn_muted liest der Audio-Callback
# (GIL-atomares bool) — True = Gegenschall stumm, Filtergewichte laufen
# intern weiter. _learn_ui_active spiegelt den Button/Progressbar-Zustand.
_learn_muted: bool = False
_learn_ui_active: bool = False
```

**(b) `audio_callback`** — Mute direkt nach `y = anc_filter.run(x_nf)` (Zeile 177):

```python
    y = anc_filter.run(x_nf)

    # Lernmodus (Erweiterung #8): Gegenschall stumm — Filterzustand
    # (Gewichte, Warmup, zi) laeuft intern normal weiter. Visualizer und
    # Spektrogramm-Ausgangspanel bekommen das gestummte y (ehrliche Anzeige).
    if _learn_muted:
        y = np.zeros(len(x_block), dtype=np.float32)
```

(Kein weiterer Eingriff — `visualizer.update_data(x_block, y, ...)`, `spectrogram.feed_output(y)` und `return y` weiter unten nutzen automatisch das gestummte `y`.)

**(c) Layout** — in `make_layout()` NACH dem „Controls"-Block (nach der `-REC-`/`-PLAY-`-Zeile, Zeile 311) und VOR dem folgenden `HorizontalSeparator` einfügen:

```python
        _sec("LERNMODUS"),
        [sg.Text("Dauer", size=(8, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Slider(range=(config.LEARN_MIN_MIN, config.LEARN_MAX_MIN),
                   default_value=config.LEARN_DEFAULT_MIN, resolution=1,
                   orientation="h", key="-LEARN-DUR-", size=(30, 14),
                   enable_events=True, font=FH, background_color=_BG),
         sg.Text(f"{config.LEARN_DEFAULT_MIN} min", key="-LEARN-DUR-LBL-",
                 size=(6, 1), font=FB, text_color=_GRN, background_color=_BG)],
        [sg.Button("Lernmodus starten", key="-LEARN-", size=(17, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((4, 4), (2, 2))),
         sg.ProgressBar(100, orientation="h", size=(26, 10), key="-LEARN-PROG-",
                        bar_color=(_GRN, "#0d0d18"), pad=((0, 6), (2, 2)),
                        visible=False),
         sg.Text("", key="-LEARN-STATUS-", size=(12, 1), font=FH,
                 text_color=_GRN, background_color=_BG)],
```

**(d) `main()`: global-Liste erweitern** — Zeile 508/509 um die neuen Namen ergänzen:

```python
    global _rec_buffer, _rec_busy, _mic_gain, _mic_check_active, _gate_dbfs
    global _freq_low, _freq_high, _band_pending, _band_last_change
    global _learn_muted, _learn_ui_active
```

**(e) Callbacks + Helper** — direkt nach `_on_spectro_saved` (nach Zeile 582) einfügen:

```python
    def _on_learn_progress(pct, remaining_s):
        """Laeuft im PLOT-Thread — nur Event weiterreichen, kein sg.*!"""
        window.write_event_value("-LEARN-PROGRESS-", (pct, remaining_s))

    def _on_learn_done(freqs, cancelled):
        """Laeuft im PLOT-Thread — nur Event weiterreichen, kein sg.*!"""
        window.write_event_value("-LEARN-DONE-", (freqs, cancelled))

    def _ensure_spectrogram():
        """Spektrogramm-Fenster erzeugen/konfigurieren/oeffnen (GUI-Thread).
        Gemeinsamer Pfad fuer den Spektrogramm-Button und den Lernmodus."""
        global spectrogram
        if spectrogram is None:
            spectrogram = SpectrogramWindow(on_notch_change=_on_notch_change,
                                            on_auto_suggest=_on_auto_suggest,
                                            on_saved=_on_spectro_saved,
                                            on_learn_progress=_on_learn_progress,
                                            on_learn_done=_on_learn_done)
        # Band + Adaptiv-Zustand VOR start() — _run() liest beides beim Aufbau.
        spectrogram.set_band(_freq_low, _freq_high)
        spectrogram.set_adaptive(_adaptive_on)
        spectrogram.start()     # idempotent

    def _reset_learn_ui():
        """Mute aufheben + Lernmodus-UI zuruecksetzen. Idempotent —
        wird von -LEARN-DONE- UND vom Failsafe im -METER- gerufen."""
        global _learn_muted, _learn_ui_active
        _learn_muted = False
        _learn_ui_active = False
        window["-LEARN-"].update(text="Lernmodus starten",
                                 button_color=(_TEXT, _MUTE))
        window["-LEARN-PROG-"].update(visible=False, current_count=0)
        window["-LEARN-STATUS-"].update("")
```

**Achtung:** `_ensure_spectrogram` und `_reset_learn_ui` referenzieren `_adaptive_on` bzw. `window` — beide Helper müssen daher (wie gezeigt) INNERHALB von `main()` und NACH der Definition von `_adaptive_on` (Zeile 564) bzw. `window` stehen. Da `_on_notch_change` etc. schon nach `window` definiert sind, ist der Einfügepunkt nach `_on_spectro_saved` korrekt. (`_adaptive_on` wird erst bei Zeile 564 gebunden — die Helper werden aber erst im Event-Loop AUFGERUFEN, Closure-Lookup passiert zur Laufzeit: kein Problem.)

**(f) Handler „Spektrogramm oeffnen" vereinfachen** — den bestehenden Block (Zeilen 1070–1079) ersetzen durch:

```python
        # ── SPEKTROGRAMM ──────────────────────────────────────────────────────
        elif event == "Spektrogramm oeffnen":
            _ensure_spectrogram()
```

**(g) Neue Event-Handler** — direkt nach dem `-ADAPT-NOTCH-`-Block (nach Zeile 1180), VOR dem `-METER-`-Block einfügen:

```python
        # ── LERNMODUS (Erweiterung #8) ────────────────────────────────────────
        elif event == "-LEARN-DUR-":
            window["-LEARN-DUR-LBL-"].update(f"{int(values['-LEARN-DUR-'])} min")

        elif event == "-LEARN-":
            if _learn_ui_active:
                # Button ist im "Abbrechen"-Zustand
                if spectrogram is not None:
                    spectrogram.cancel_learning()   # -LEARN-DONE- raeumt auf
                continue
            if not (audio_io and audio_io.is_running()):
                sg.popup_error(
                    "ANC laeuft nicht.\nBitte zuerst START druecken — der "
                    "Lernmodus braucht den laufenden Audio-Stream (Aufnahme).",
                    title="Fehler", background_color=_SURF, text_color=_TEXT)
                continue
            _ensure_spectrogram()   # Analyse laeuft im Spektrogramm-Fenster
            dur_min = int(values["-LEARN-DUR-"])
            if not spectrogram.start_learning(dur_min * 60.0):
                sg.popup_error(
                    "Lernmodus konnte nicht gestartet werden\n"
                    "(laeuft bereits oder Fenster nicht bereit).",
                    title="Fehler", background_color=_SURF, text_color=_TEXT)
                continue
            _learn_muted = True
            _learn_ui_active = True
            window["-LEARN-"].update(text="Abbrechen",
                                     button_color=(_BG, "#cc2222"))
            window["-LEARN-PROG-"].update(visible=True, current_count=0)
            window["-LEARN-STATUS-"].update(f"{dur_min}:00 min")
            window["-STATUS-"].update(
                "Lernmodus — nur Aufnahme, Gegenschall stumm", text_color=_TEXT)
            _append_log(window, f"Lernmodus gestartet: {dur_min} min, "
                                f"ANC-Ausgabe stummgeschaltet")

        elif event == "-LEARN-PROGRESS-":
            if _learn_ui_active:                 # stale Events ignorieren
                pct, remaining = values[event]
                window["-LEARN-PROG-"].update(current_count=int(pct))
                m, s = divmod(int(max(0.0, remaining)), 60)
                window["-LEARN-STATUS-"].update(f"{m}:{s:02d} min")

        elif event == "-LEARN-DONE-":
            freqs, cancelled = values[event]
            was_active = _learn_ui_active
            _reset_learn_ui()
            if cancelled:
                if was_active:
                    window["-STATUS-"].update("Lernmodus abgebrochen",
                                              text_color=_DIM)
                    _append_log(window, "Lernmodus abgebrochen — "
                                        "keine Notches geaendert")
            elif freqs:
                liste = ", ".join(f"{f:.0f} Hz" for f in freqs)
                _append_log(window, f"Lernphase fertig: {len(freqs)} "
                                    f"Stoerfrequenz(en) — {liste}")
                sg.popup(
                    f"Lernphase abgeschlossen.\n\n"
                    f"{len(freqs)} Stoerfrequenz(en) gefunden: {liste}.\n"
                    f"Notch-Filter gesetzt.",
                    title="Lernmodus", background_color=_SURF, text_color=_TEXT)
            else:
                _append_log(window, "Lernphase fertig: keine persistenten "
                                    "Stoerfrequenzen gefunden")
                sg.popup(
                    "Lernphase abgeschlossen.\n\n"
                    "Keine persistenten Stoerfrequenzen gefunden.\n"
                    "Bestehende Notch-Filter bleiben unveraendert.",
                    title="Lernmodus", background_color=_SURF, text_color=_TEXT)
```

**(h) STOP-Handler erweitern** — im `elif event == "STOP":`-Block (Zeile 774), als ERSTE Zeilen vor `def _do_stop():`:

```python
            # Lernmodus (Erweiterung #8): STOP bricht eine laufende
            # Lernphase ab — ohne Audio-Stream gibt es nichts zu lernen.
            # cancel_learning() -> Plot-Thread feuert -LEARN-DONE-
            # (cancelled=True) -> _reset_learn_ui hebt den Mute auf.
            if _learn_ui_active and spectrogram is not None:
                spectrogram.cancel_learning()
```

**(i) Failsafe im `-METER-`-Handler** — im `elif event == "-METER-":`-Block als ERSTE Zeilen (vor dem Divergenz-Check, Zeile 1184):

```python
            # Lernmodus (Erweiterung #8) Failsafe: wurde das Spektrogramm-
            # Fenster waehrend der Lernphase geschlossen, stirbt der
            # Plot-Thread und -LEARN-DONE- kommt NIE an — der Mute waere
            # sonst fuer immer aktiv (ANC liefe lautlos weiter!).
            if _learn_ui_active and (spectrogram is None
                                     or not spectrogram.learning_active()):
                _reset_learn_ui()
                window["-STATUS-"].update("Lernmodus abgebrochen "
                                          "(Fenster geschlossen)",
                                          text_color="#ff9900")
                _append_log(window, "Lernmodus abgebrochen — Spektrogramm-"
                                    "Fenster wurde geschlossen")
```

---

## 3. Exakte Einfügepunkte (Übersicht)

| # | Datei | Anker (aktueller Code) | Aktion |
|---|-------|------------------------|--------|
| 1 | `config.py` | nach `AUTO_SAVE_INTERVAL_S = 300.0` (Z. 98, Dateiende) | Block 2.1 anhängen |
| 2 | `spectrogram.py` | nach `_ADAPT_COLOR = "#ff9030"` (Z. 108) | Kommentarblock 2.2a |
| 3 | `spectrogram.py` | `def __init__(self, on_notch_change=None, ...)` (Z. 123) | Signatur 2.2b ersetzen |
| 4 | `spectrogram.py` | nach `self._last_autosave = 0.0` (Z. 181, Ende `__init__`) | Init-Block 2.2b |
| 5 | `spectrogram.py` | nach `request_save()` (Z. 303) | Methoden 2.2c |
| 6 | `spectrogram.py` | in `_run()`, nach `self._save_req.clear()` (Z. 317) | Stale-Clear 2.2d |
| 7 | `spectrogram.py` | vor `def _column(self, ring):` (Z. 847) | Methoden 2.2e |
| 8 | `spectrogram.py` | in `_tick()`, nach Auto-Save-Block (Z. 904) | Block 2.2f |
| 9 | `spectrogram.py` | in `_tick()`, Dreizeiler `cands = ... / _check_adaptive / _check_persistent` (Z. 938–940) | durch 2.2g ersetzen |
| 10 | `main.py` | nach `_notch_bank = NotchBank()` (Z. 68) | Globals 2.3a |
| 11 | `main.py` | in `audio_callback`, nach `y = anc_filter.run(x_nf)` (Z. 177) | Mute 2.3b |
| 12 | `main.py` | in `make_layout()`, nach `-REC-`/`-PLAY-`-Zeile (Z. 311) | Layout 2.3c |
| 13 | `main.py` | `global`-Zeilen am Anfang von `main()` (Z. 506–509) | um 2.3d ergänzen |
| 14 | `main.py` | nach `def _on_spectro_saved(...)` (Z. 582) | Helper 2.3e |
| 15 | `main.py` | Handler `"Spektrogramm oeffnen"` (Z. 1070–1079) | durch 2.3f ersetzen |
| 16 | `main.py` | nach `-ADAPT-NOTCH-`-Block (Z. 1180) | Handler 2.3g |
| 17 | `main.py` | Anfang `elif event == "STOP":` (Z. 774) | Guard 2.3h |
| 18 | `main.py` | Anfang `elif event == "-METER-":` (Z. 1184) | Failsafe 2.3i |

Zeilennummern beziehen sich auf den Stand vom 2026-07-14 — beim Einfügen verschieben sie sich; die Anker-Snippets sind maßgeblich.

---

## 4. Pitfalls

1. **ANC-Stummschaltung ohne Gewicht-Reset.** NICHT `anc_filter.stop()`, `reset()` oder `reset_weights()` verwenden — alle drei nullen Gain/Buffer/Zustand. Der Mute passiert ausschließlich in `audio_callback` NACH `run()`. Damit läuft der Filter „im Leerlauf" weiter: `_gain` bleibt, `attenuation_db`/Konvergenz-Anzeige bleibt plausibel, kein neuer Warmup nach der Lernphase.
2. **Progressbar nur im GUI-Thread.** `on_learn_progress`/`on_learn_done` laufen im PLOT-Thread — dort ist jedes `sg.*` (Popup, `window[...].update`) verboten. Ausschließlich `window.write_event_value()`, die Handler `-LEARN-PROGRESS-`/`-LEARN-DONE-` machen die UI-Arbeit. Exakt dasselbe Muster wie `on_auto_suggest`/`on_saved`.
3. **Abbruch-/Fenster-zu-Handling — der Mute darf NIE hängen bleiben.** Drei Pfade führen zurück:
   - regulär/abgebrochen → `_finish_learning` → `on_learn_done` → `-LEARN-DONE-` → `_reset_learn_ui()`;
   - Spektrogramm-Fenster geschlossen (Plot-Thread tot, kein Event mehr) → Failsafe im `-METER-`-Tick (2.3i), greift spätestens nach 250 ms;
   - App-Ende → Cleanup stoppt Audio ohnehin.
   `learning_active()` muss `_learn_start_evt.is_set()` mit einschließen, sonst räumt der Failsafe die Phase in der bis zu 100 ms langen Lücke zwischen `start_learning()` und dem nächsten Plot-Tick sofort wieder ab (Race Button→Tick).
4. **STOP während Lernphase.** Audio-Stream weg → `_Z_in` bekommt keine Spalten mehr, aber die monotonic-Deadline liefe weiter und würde nach Minuten „fertig" melden — mit veralteten Daten. Deshalb bricht der STOP-Handler die Phase explizit ab (2.3h). Der Plot-Thread verarbeitet den Cancel auch ohne Datenfluss, weil der Lern-Block in `_tick()` VOR dem Queue-Drain steht.
5. **Erw. #4/#7 während der Lernphase pausieren** (2.2g). Sonst setzt der Adaptiv-Modus schon mitten in der Phase Notches (die `_finish_learning` dann wieder wegwirft) und das Vorschlags-Popup unterbricht die Aufnahme. Nach der Phase laufen beide automatisch weiter; die `_adaptive_tracks` werden beim Satz-Ersetzen mit geleert, sonst würde Schritt 0 von `_check_adaptive` verwaiste Tracks auf die NEUEN (gleichfrequenten) Notches anwenden bzw. Alt-Tracks entsorgen — sauberer Nullzustand.
6. **Erste 30 s liefern keine Kandidaten**, wenn kurz nach START gelernt wird: `_persistent_candidates()` hat den `_data_cols >= N_COLS`-Guard (volle 30-s-Historie). Bei `LEARN_MIN_MIN = 1` bleiben also mindestens ~30 s effektive Analysezeit — akzeptabel, aber in der Doku/im Log erwähnen. KEIN `spectrogram.reset()` beim Lernstart (siehe 1.4).
7. **`-LEARN-DUR-` während laufender Phase:** Slider bleibt bedienbar, wirkt aber erst auf die NÄCHSTE Phase (`_learn_duration` wird nur bei `start_learning()` gelesen). Kein Bug, nur Verhalten kennen.
8. **`np.ceil` in `_finish_learning`:** `numpy` ist in `spectrogram.py` bereits importiert (`np`), `config` ebenfalls — keine neuen Imports nötig. In `main.py` ebenfalls keine.
9. **Stale `-LEARN-PROGRESS-`-Events** können nach dem Failsafe-Reset noch in der Event-Queue stehen — der Handler prüft `_learn_ui_active`, bevor er die (unsichtbare) Progressbar anfasst.

---

## 5. Testanweisung

Vorbereitung: konstante Störquelle mit definierter Frequenz — am einfachsten Handy-Tongenerator (z.B. 100 Hz Sinus) neben dem Mikrofon, alternativ ein Ventilator.

1. **Happy Path:** App starten → START → Störquelle an → Lernmodus-Slider auf 1 min → „Lernmodus starten".
   Erwartung: Spektrogramm-Fenster öffnet sich automatisch; Ortizan-Box ist STILL (vorher ggf. Anti-Signal hörbar); rechtes Panel „Ausgang" wird dunkel, linkes zeigt die Störlinie; Progressbar füllt sich, Countdown zählt `1:00 → 0:00`; Button zeigt „Abbrechen" (rot).
2. **Ergebnis:** Nach Ablauf Popup „Lernphase abgeschlossen. 1 Störfrequenz(en) gefunden: 100 Hz. Notch-Filter gesetzt." Rote Notch-Linie bei ~100 Hz in beiden Panels, `-NOTCH-`-Label im Hauptfenster aktualisiert, Eintrag im Event-Log. Box gibt wieder Anti-Signal aus (Mute aufgehoben).
3. **Gewichte erhalten:** Konvergenz-%-Anzeige vor der Lernphase notieren — sie darf während und nach der Phase NICHT auf 0 fallen und es darf keine neue „(Lernphase...)"-Warmup-Anzeige erscheinen.
4. **Kein Fund:** Lernphase 1 min in stiller Umgebung → Popup „Keine persistenten Störfrequenzen gefunden", bestehende Notches unverändert.
5. **Abbruch:** Phase starten, nach ~20 s „Abbrechen" → UI sofort zurückgesetzt, Status „Lernmodus abgebrochen", KEINE Notch-Änderung, Box wieder aktiv.
6. **STOP während Phase:** Phase starten → STOP → UI muss sich via `-LEARN-DONE-`(cancelled) zurücksetzen; danach START ohne Anomalien.
7. **Fenster-zu-Failsafe:** Phase starten → Spektrogramm-Fenster per X schließen → binnen ~0,5 s Status „Lernmodus abgebrochen (Fenster geschlossen)", Button/Progressbar zurückgesetzt, Anti-Signal wieder hörbar (Mute weg!). Das ist der kritischste Test.
8. **Mehrere Frequenzen:** Zwei Tongeneratoren (z.B. 60 + 120 Hz) → Popup listet beide, maximal 3 Notches, Reihenfolge nach Lautstärke.
9. **Ersetzen-Semantik:** Vor der Phase manuell einen Notch bei 300 Hz klicken → nach erfolgreicher Phase ist er weg, nur die gelernten Frequenzen stehen im Satz (Log prüfen).
10. **Adaptiv-Interplay:** „Adaptiv"-Checkbox AN, Phase starten → während der Phase dürfen KEINE orangen Auto-Notches erscheinen und kein Vorschlags-Popup; nach der Phase arbeitet der Adaptiv-Modus normal weiter.
11. **Regression:** Erw. #2 (Klick-Notch), #4 (Vorschlag ohne Adaptiv), #5 (Band-Slider), #6 (PNG) einmal durchklicken — der geänderte `_tick()`-Pfad und der refaktorierte „Spektrogramm oeffnen"-Handler dürfen nichts brechen.
