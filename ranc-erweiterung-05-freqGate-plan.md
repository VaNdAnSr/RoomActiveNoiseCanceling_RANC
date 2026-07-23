# RANC Erweiterung #5 — Frequenz-Gate (Implementierungsplan)

*Stand: 2026-07-13 — basiert auf dem aktuellen Code in `anc_projekt/` (nach Erweiterung #4)*

Ziel: Das ANC-Arbeitsband (FREQ_LOW–FREQ_HIGH) wird aus der GUI heraus einstellbar,
der Bandpass in `FxLMSFilter` wird **im laufenden Betrieb** lock-frei neu gesetzt,
und das Spektrogramm zeigt die aktive Gate-Zone als aktualisierbare Markierungslinien.

---

## 1. Architektur-Entscheidungen (begründet)

### 1.1 Slider statt Input-Felder
**Entscheidung: zwei `sg.Slider` (horizontal), Auflösung 5 Hz.**

- Die GUI hat bereits einen horizontalen Slider (Mic-Gain, Zeile ~261 in main.py) —
  zwei weitere Slider fügen sich nahtlos ein, Input-Felder wären ein Stilbruch.
- 5-Hz-Auflösung reicht völlig: Der Butterworth-4 hat weiche Flanken (~24 dB/Okt),
  eine 1-Hz-Präzision wäre Scheingenauigkeit. Für chirurgische Präzision gibt es
  bereits die Notch-Filter (Erweiterung #2).
- Slider-Wertebereiche: **LOW 20–480 Hz, HIGH 40–500 Hz**, erzwungener Mindestabstand
  **20 Hz** (der bewegte Slider schiebt den anderen vor sich her — kein Fehler-Popup
  nötig, keine ungültigen Zustände möglich).
- Obergrenze 500 Hz deckt sich mit `FREQ_MAX` des Spektrogramms — die Gate-Zone
  ist damit immer sichtbar.

### 1.2 Live-Update: Slot-Swap wie NotchBank
**Entscheidung: `self.sos` + `self.zi` werden zu EINEM Slot `self._bp_slot = [sos, zi]`
zusammengefasst; `set_band()` baut den Slot komplett neu und tauscht ihn mit einem
einzigen Referenz-Assignment (GIL-atomar).**

- Exakt das bewährte Thread-Modell von `NotchBank` (anc_engine.py Zeilen 20–26):
  GUI-Thread baut neu → ein Assignment → Audio-Thread greift die Referenz einmal
  pro Block und schreibt `zi` in *denselben* Slot zurück. Wird der Slot
  zwischenzeitlich ersetzt, landet das zi-Write im verwaisten alten Slot — harmlos.
- Warum nicht einfach `self.sos = ...; self.zi = ...` einzeln zuweisen? Zwischen den
  beiden Zuweisungen könnte der Audio-Callback `sosfilt(neue_sos, zi=alte_zi)`
  aufrufen. Die Shapes passen zwar zufällig immer (butter(4, band) → stets (4,6)/(4,2)),
  aber der Zustand wäre inkonsistent — der Slot-Swap kostet nichts und ist korrekt.
- `zi` startet nach dem Swap frisch bei `sosfilt_zi(sos)` (gleiche Semantik wie
  `reset()`). Das kurze Neu-Einschwingen des Bandpass (< 100 ms bei 20–500 Hz) ist
  unkritisch — Gain, Warmup-Zähler und Divergenz-Tracker bleiben unangetastet, der
  Filter muss NICHT neu konvergieren.

### 1.3 Recompute-Frequenz: Debounce 400 ms
**Entscheidung: Slider-Events setzen nur ein Pending-Flag + Zeitstempel; angewendet
wird erst, wenn der Slider ≥ 400 ms ruhig ist.**

- `butter()` + `sosfilt_zi()` kosten zwar nur ~100 µs — das eigentliche Problem ist
  nicht die CPU, sondern das **zi-Neueinschwingen**: würde bei jedem Slider-Tick
  (FreeSimpleGUI feuert beim Ziehen zig Events/s) der Filterzustand genullt, wäre
  der Bandpass während des Ziehens permanent im Einschwingzustand → hörbares
  Pumpen/Zerhacken des Anti-Signals.
- Umsetzung ohne neuen Timer: Der Event-Loop läuft bereits mit `timeout=500` und
  bekommt alle 250 ms ein `-METER-`-Event — ein Check am Loop-Anfang
  (`pending and now - last_change >= 0.4`) reicht. Kein zusätzlicher Thread.

### 1.4 Linien statt Shading im Spektrogramm
**Entscheidung: zwei `axhline` pro Panel (4 Linien-Artists), Update via `set_ydata()`.**

- Das Muster existiert bereits dreifach in spectrogram.py (Notch-Linien,
  Peak-Marker, 50-Hz-Referenz) — gleiche Artist-Recycling-Philosophie
  („NIE neue Artists, nur set_ydata/set_text/set_visible", Zeile 327).
- Shading (`axhspan` → Polygon, Update via `set_xy()` mit Blend-Transform) ist
  updatebar, aber: die plasma-Colormap ist selbst flächig bunt — ein Alpha-Overlay
  darüber verfälscht die dB-Ablesung und ist bei hellen Spalten kaum sichtbar.
  Linien markieren die Grenzen eindeutig, ohne die Daten zu überdecken.
- Die bisherigen **statischen** Band-Linien in `_style()` (Zeilen 289–290) und der
  statische Text „ANC-Band 20-200 Hz" (Zeilen 298–300) werden **entfernt** und
  durch die neuen updatebaren Artists ersetzt (sonst Doppel-Linien).

### 1.5 Persistenz: settings.json, nicht config.py
**Entscheidung: `freq_low`/`freq_high` wandern in die bestehende `settings.json`
(load_settings/save_settings existieren bereits, main.py Zeilen 99–112).
`config.FREQ_LOW/FREQ_HIGH` bleiben unveränderte Code-Defaults.**

- config.py ist eine Quelldatei mit Kommentaren/Historie — ein Programm, das seine
  eigene Quelldatei umschreibt, ist fragil (Encoding, Kommentare, Git-Diffs).
- settings.json speichert bereits Geräteauswahl, mic_gain und mode_wide beim
  Schließen — gleicher Mechanismus, zwei Keys mehr, null neue Infrastruktur.

### 1.6 Modus-Radios werden Presets (Verhaltensänderung!)
Bisher setzt das Radio „Breitband" beim START hart `freq_high = 800` (main.py
Zeile 590). Mit frei einstellbarem Band ist das ein Konflikt.
**Entscheidung: START liest ab jetzt die Slider-Werte; die Radios werden zu
Preset-Buttons, die die Slider setzen: Bass → 20–200 Hz, Breitband → 20–500 Hz.**

⚠️ **Breitband ändert sich damit von 800 → 500 Hz.** Begründung: 500 Hz ist das
Slider-/Spektrogramm-Maximum (`FREQ_MAX = 500`) — eine Gate-Zone bei 800 Hz wäre
unsichtbar und der Slider könnte den Wert nie wieder darstellen. Falls 800 Hz
gebraucht wird: Slider-Range UND `FREQ_MAX` in spectrogram.py gemeinsam auf 800
anheben (ein Zweizeiler, im Plan nicht enthalten).

---

## 2. Vollständiger Code

### 2.1 anc_engine.py — `set_band()` + Bandpass-Slot

**Änderung A — `__init__`: Bandpass als Slot statt sos/zi-Attribute.**

Anker (Zeilen 115–120), ERSETZEN:

```python
        nyq  = self.sample_rate / 2.0
        low  = (freq_low  or config.FREQ_LOW)  / nyq
        high = (freq_high or config.FREQ_HIGH) / nyq
        # SOS: numerisch stabil bei niedrigen Frequenzen (verhindert Overflow)
        self.sos = signal.butter(4, [low, high], btype='band', output='sos')
        self.zi  = signal.sosfilt_zi(self.sos)
```

DURCH:

```python
        # ── Frequenz-Gate (Erweiterung #5) ─────────────────────────────────
        # Bandgrenzen als Instanz-Attribute; Bandpass lebt in EINEM Slot
        # [sos, zi] — lock-freier Austausch nach dem NotchBank-Muster:
        # set_band() baut den Slot komplett NEU und tauscht ihn mit EINEM
        # Referenz-Assignment (GIL-atomar). run() greift die Referenz einmal
        # pro Block und schreibt zi in DENSELBEN Slot zurueck.
        self.freq_low  = float(freq_low  if freq_low  is not None else config.FREQ_LOW)
        self.freq_high = float(freq_high if freq_high is not None else config.FREQ_HIGH)
        self._bp_slot  = self._build_band_slot(self.freq_low, self.freq_high)
```

*(Nebeneffekt-Fix: das alte `freq_low or config.FREQ_LOW` hatte dieselbe
Truthiness-Falle wie BUG-06 — `is not None` ist konsistent mit dem Rest des Konstruktors.)*

**Änderung B — neue Methoden.** Anker: direkt VOR `# ── Lifecycle ────` (Zeile 183) einfügen:

```python
    # ── Frequenz-Gate (Erweiterung #5) ─────────────────────────────────────────

    def _build_band_slot(self, low, high):
        """Butterworth-Bandpass-Slot [sos, zi] fuer die gegebenen Grenzen bauen.
        SOS: numerisch stabil bei niedrigen Frequenzen (verhindert Overflow)."""
        nyq  = self.sample_rate / 2.0
        low  = float(np.clip(low,  1.0, nyq * 0.90))
        high = float(np.clip(high, low + 1.0, nyq * 0.95))
        sos  = signal.butter(4, [low / nyq, high / nyq], btype='band', output='sos')
        return [sos, signal.sosfilt_zi(sos)]

    def set_band(self, low, high):
        """Bandpass-Grenzen im LAUFENDEN Betrieb aendern (GUI-Thread).

        Lock-frei wie NotchBank.set_freqs(): Slot [sos, zi] komplett neu
        bauen, dann EIN Referenz-Assignment (GIL-atomar). Der Audio-Thread
        arbeitet einen ggf. schon gegriffenen alten Slot noch zu Ende —
        harmlos, ab dem naechsten Block gilt das neue Band.

        Gain, Warmup-Zaehler und Divergenz-Tracker bleiben unangetastet:
        der Phaseninverter muss nach einem Bandwechsel NICHT neu konvergieren,
        nur der Bandpass schwingt kurz neu ein (< 100 ms).
        """
        low, high = float(low), float(high)
        if not (0.0 < low < high):
            raise ValueError("FREQ_LOW muss > 0 und < FREQ_HIGH sein")
        self.freq_low, self.freq_high = low, high
        self._bp_slot = self._build_band_slot(low, high)   # EIN Assignment
```

**Änderung C — `reset()`.** Anker (Zeile 193), ERSETZEN:

```python
        self.zi                = signal.sosfilt_zi(self.sos)
```

DURCH:

```python
        self._bp_slot          = self._build_band_slot(self.freq_low, self.freq_high)
```

**Änderung D — `reset_weights()`.** Anker (Zeile 221), ERSETZEN:

```python
        self.zi = signal.sosfilt_zi(self.sos)  # Bandpass-Zustand neutralisieren
```

DURCH:

```python
        # Bandpass-Zustand neutralisieren (Slot-Swap — Audio-Thread-sicher)
        self._bp_slot = self._build_band_slot(self.freq_low, self.freq_high)
```

**Änderung E — `run()`: Slot einmal greifen.** Anker (Zeilen 289–290), ERSETZEN:

```python
        # SOS-Bandpass: selektiert 20-200 Hz, numerisch stabil
        x_f, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
```

DURCH:

```python
        # SOS-Bandpass (Frequenz-Gate): Slot-Referenz EINMAL greifen (lock-frei),
        # zi in DENSELBEN Slot zurueckschreiben — s. set_band()-Docstring.
        slot = self._bp_slot
        x_f, zi_new = signal.sosfilt(slot[0], x, zi=slot[1])
        slot[1] = zi_new
```

*(Hinweis: `self.sos`/`self.zi` existieren danach nicht mehr — grep bestätigt:
außerhalb von anc_engine.py greift niemand darauf zu.)*

---

### 2.2 spectrogram.py — updatebare Gate-Zone

**Änderung A — `__init__`: Band-Zustand.** Anker: direkt NACH dem
`self._declined = {}`-Block (Zeile 137) einfügen:

```python
        # Frequenz-Gate (Erweiterung #5): aktives ANC-Band. set_band() laeuft
        # im GUI-MAIN-Thread und macht NUR ein Tuple-Assignment (GIL-atomar)
        # + Event; die Linien-Artists fasst ausschliesslich der Plot-Thread
        # an (_run() beim Aufbau, _tick() beim Update).
        self._band = (float(config.FREQ_LOW), float(config.FREQ_HIGH))
        self._band_dirty = threading.Event()
        self._band_lines = []      # [lo_in, hi_in, lo_out, hi_out] — gerade Indizes = low
        self._band_label = None
```

**Änderung B — `set_band()`.** Anker: direkt NACH der Methode
`suggestion_result()` (nach Zeile 224, vor `_add_notch_direct`) einfügen:

```python
    def set_band(self, low, high):
        """Erweiterung #5: aktive ANC-Bandgrenzen setzen (GUI-MAIN-Thread).
        Threadsicher ohne Lock: Tuple-Assignment + Event. Ist das Fenster
        geschlossen, zeichnet _run() beim naechsten Oeffnen direkt das
        aktuelle Band (liest self._band beim Artist-Aufbau)."""
        self._band = (float(low), float(high))
        self._band_dirty.set()
```

**Änderung C — statische Band-Artists aus `_style()` entfernen.**
Anker (Zeilen 287–290), ERSETZEN:

```python
            # Referenzlinien: 50-Hz-Netzbrummen + ANC-Arbeitsband (beide Panels,
            # sonst hinkt der optische Vergleich)
            ax.axhline(50, color="#00e8e8", lw=0.7, ls="--", alpha=0.6)
            ax.axhline(config.FREQ_LOW, color="#00e872", lw=0.7, ls="--", alpha=0.5)
            ax.axhline(config.FREQ_HIGH, color="#00e872", lw=0.7, ls="--", alpha=0.5)
```

DURCH:

```python
            # Referenzlinie 50-Hz-Netzbrummen. Die ANC-Band-Linien sind KEINE
            # statischen Artists mehr — Erweiterung #5 zeichnet sie updatebar
            # nach den _style()-Aufrufen (s. unten).
            ax.axhline(50, color="#00e8e8", lw=0.7, ls="--", alpha=0.6)
```

**Änderung D — statischen Band-Text ersetzen, updatebare Artists anlegen.**
Anker (Zeilen 296–300), ERSETZEN:

```python
        ax_in.text(-TIME_SPAN_S + 0.3, 54, "50 Hz Netz", color="#00e8e8",
                   fontsize=7, alpha=0.8)
        ax_in.text(-TIME_SPAN_S + 0.3, config.FREQ_HIGH + 8,
                   "ANC-Band %s-%s Hz" % (config.FREQ_LOW, config.FREQ_HIGH),
                   color="#00e872", fontsize=7, alpha=0.7)
```

DURCH:

```python
        ax_in.text(-TIME_SPAN_S + 0.3, 54, "50 Hz Netz", color="#00e8e8",
                   fontsize=7, alpha=0.8)

        # Frequenz-Gate (Erweiterung #5): updatebare Band-Linien in BEIDEN
        # Panels (sonst hinkt der optische Vergleich) + EIN Label links.
        # self._band wird hier gelesen — Fenster-Reopen zeigt sofort das
        # aktuelle Band, auch wenn set_band() bei geschlossenem Fenster kam.
        band_lo, band_hi = self._band
        self._band_lines = []
        for ax in (ax_in, ax_out):
            self._band_lines.append(ax.axhline(
                band_lo, color="#00e872", lw=0.9, ls="--", alpha=0.7))
            self._band_lines.append(ax.axhline(
                band_hi, color="#00e872", lw=0.9, ls="--", alpha=0.7))
        self._band_label = ax_in.text(
            -TIME_SPAN_S + 0.3, min(band_hi + 8.0, FREQ_MAX - 10.0),
            "ANC-Band %.0f-%.0f Hz" % (band_lo, band_hi),
            color="#00e872", fontsize=7, alpha=0.7)
        self._band_dirty.clear()   # frisch gezeichnet — kein pending Update
```

⚠️ Achtung Artist-Reihenfolge: `self._band_lines` = `[lo_in, hi_in, lo_out, hi_out]`
— gerade Indizes sind IMMER die Low-Linie (das Update in Änderung E verlässt
sich darauf).

**Änderung E — Update im `_tick()`.** Anker: in `_tick()` direkt VOR dem
Auto-Notch-Drain-Block (`# Auto-Notch (Erweiterung #4): ...`, Zeile 594) einfügen:

```python
        # Frequenz-Gate (Erweiterung #5): Band-Linien nachziehen
        if self._band_dirty.is_set():
            self._band_dirty.clear()
            lo, hi = self._band
            for i, ln in enumerate(self._band_lines):
                y = lo if i % 2 == 0 else hi
                ln.set_ydata([y, y])
            self._band_label.set_position(
                (-TIME_SPAN_S + 0.3, min(hi + 8.0, FREQ_MAX - 10.0)))
            self._band_label.set_text("ANC-Band %.0f-%.0f Hz" % (lo, hi))
            self._canvas.draw_idle()
```

---

### 2.3 main.py — Slider, Debounce, Verdrahtung

**Änderung A — Modul-State.** Anker: direkt NACH
`_gate_dbfs: float = float(config.GATE_THRESHOLD_DBFS)  # ...` (Zeile 55) einfügen:

```python
# Frequenz-Gate (Erweiterung #5): aktives ANC-Band + Debounce-Zustand.
# Butterworth erst neu rechnen, wenn der Slider _BAND_DEBOUNCE_S ruhig ist —
# sonst wird der Bandpass beim Ziehen permanent neu eingeschwungen (Pumpen).
_freq_low:  float = float(config.FREQ_LOW)
_freq_high: float = float(config.FREQ_HIGH)
_band_pending: bool = False
_band_last_change: float = 0.0
_BAND_DEBOUNCE_S = 0.4
_BAND_MIN_GAP_HZ = 20.0
```

**Änderung B — Layout.** `make_layout`-Signatur (Zeile 220–222) ERSETZEN:

```python
def make_layout(input_list, output_list,
                default_input=None, default_output=None,
                default_gain=1, default_wide=False):
```

DURCH:

```python
def make_layout(input_list, output_list,
                default_input=None, default_output=None,
                default_gain=1, default_wide=False,
                default_flow=None, default_fhigh=None):
```

Direkt nach der `_def_out`-Zeile (Zeile 229) einfügen:

```python
    _flow  = int(default_flow  if default_flow  is not None else config.FREQ_LOW)
    _fhigh = int(default_fhigh if default_fhigh is not None else config.FREQ_HIGH)
```

Die Modus-Zeile (Zeilen 255–259) ERSETZEN — Radios bekommen Keys-Events und
werden Presets:

```python
        [sg.Text("Modus", size=(8, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Radio("Bass-ANC  20-200 Hz", "MODE", default=not default_wide, key="-BASS-",
                  font=F, background_color=_BG, enable_events=True),
         sg.Radio("Breitband  20-500 Hz", "MODE", default=default_wide, key="-WIDE-",
                  font=F, background_color=_BG, enable_events=True)],
```

Direkt NACH der Mic-Gain-Zeile (nach Zeile 265, vor „Voreinst.") einfügen:

```python
        [sg.Text("Band unten", size=(8, 1), font=FH, text_color=_DIM, background_color=_BG),
         sg.Slider(range=(20, 480), default_value=_flow, resolution=5,
                   orientation="h", key="-FREQ-LOW-", size=(30, 14),
                   enable_events=True, font=FH, background_color=_BG),
         sg.Text(f"{_flow} Hz", key="-FREQ-LOW-LBL-", size=(7, 1), font=FB,
                 text_color=_GRN, background_color=_BG)],
        [sg.Text("Band oben", size=(8, 1), font=FH, text_color=_DIM, background_color=_BG),
         sg.Slider(range=(40, 500), default_value=_fhigh, resolution=5,
                   orientation="h", key="-FREQ-HIGH-", size=(30, 14),
                   enable_events=True, font=FH, background_color=_BG),
         sg.Text(f"{_fhigh} Hz", key="-FREQ-HIGH-LBL-", size=(7, 1), font=FB,
                 text_color=_GRN, background_color=_BG)],
```

**Änderung C — Globals + Settings in `main()`.**

Anker (Zeile 477) ERSETZEN:

```python
    global _rec_buffer, _rec_busy, _mic_gain, _mic_check_active, _gate_dbfs
```

DURCH:

```python
    global _rec_buffer, _rec_busy, _mic_gain, _mic_check_active, _gate_dbfs
    global _freq_low, _freq_high, _band_pending, _band_last_change
```

Anker (Zeilen 497–499) — nach `_saved_wide` einfügen und Startwerte übernehmen:

```python
    _saved_gain    = int(_settings.get("mic_gain", 1))
    _saved_wide    = bool(_settings.get("mode_wide", False))
    _mic_gain      = float(_saved_gain)
    # Frequenz-Gate (Erweiterung #5): letztes Band aus settings.json
    _freq_low  = float(_settings.get("freq_low",  config.FREQ_LOW))
    _freq_high = float(_settings.get("freq_high", config.FREQ_HIGH))
    if _freq_low > _freq_high - _BAND_MIN_GAP_HZ:      # korrupte Settings abfangen
        _freq_low, _freq_high = float(config.FREQ_LOW), float(config.FREQ_HIGH)
```

`sg.Window(...)`-Aufruf (Zeilen 501–507): `make_layout(...)` um die zwei
Parameter erweitern:

```python
        make_layout(input_list, output_list,
                    default_input=_def_in, default_output=_def_out,
                    default_gain=_saved_gain, default_wide=_saved_wide,
                    default_flow=_freq_low, default_fhigh=_freq_high),
```

**Änderung D — UI-Helper in `main()`.** Anker: direkt NACH der Definition von
`_append_log` (nach Zeile 481) einfügen:

```python
    def _set_band_ui(window, lo, hi):
        """Slider + Labels auf (lo, hi) setzen und Anwendung debounced anstossen.
        NUR aus dem GUI-MAIN-Thread aufrufen."""
        global _freq_low, _freq_high, _band_pending, _band_last_change
        _freq_low, _freq_high = float(lo), float(hi)
        window["-FREQ-LOW-"].update(value=int(lo))
        window["-FREQ-HIGH-"].update(value=int(hi))
        window["-FREQ-LOW-LBL-"].update(f"{lo:.0f} Hz")
        window["-FREQ-HIGH-LBL-"].update(f"{hi:.0f} Hz")
        _band_pending = True
        _band_last_change = time.monotonic()
```

**Änderung E — Debounce-Apply am Loop-Anfang.** Anker: direkt NACH
`event, values = window.read(timeout=500)` (Zeile 564) einfügen:

```python
        # ── Frequenz-Gate (Erweiterung #5): debounced anwenden ────────────
        # Laeuft bei JEDEM Loop-Durchlauf (spaetestens alle 250 ms via
        # -METER-). Butterworth + zi werden erst neu gebaut, wenn der
        # Slider _BAND_DEBOUNCE_S ruhig war — s. Modul-Kommentar oben.
        if _band_pending and (time.monotonic() - _band_last_change) >= _BAND_DEBOUNCE_S:
            _band_pending = False
            if anc_filter is not None:
                try:
                    anc_filter.set_band(_freq_low, _freq_high)   # lock-freier Slot-Swap
                except ValueError as ve:
                    sg.popup_error(f"Ungueltiges Frequenzband:\n{ve}", title="Fehler",
                                   background_color=_SURF, text_color=_TEXT)
            if spectrogram is not None:
                spectrogram.set_band(_freq_low, _freq_high)      # Gate-Zone nachziehen
            _append_log(window, f"ANC-Band: {_freq_low:.0f}-{_freq_high:.0f} Hz")
```

**Änderung F — Slider- und Preset-Events.** Anker: direkt VOR dem
`# ── MIC-GAIN ──`-Block (Zeile 780) einfügen:

```python
        # ── FREQUENZ-GATE (Erweiterung #5) ────────────────────────────────
        elif event in ("-FREQ-LOW-", "-FREQ-HIGH-"):
            lo = float(values["-FREQ-LOW-"])
            hi = float(values["-FREQ-HIGH-"])
            # Validierung LOW < HIGH: der bewegte Slider schiebt den anderen
            # vor sich her (Mindestabstand _BAND_MIN_GAP_HZ) — kein Popup,
            # kein ungueltiger Zustand moeglich.
            if lo > hi - _BAND_MIN_GAP_HZ:
                if event == "-FREQ-LOW-":
                    hi = min(500.0, lo + _BAND_MIN_GAP_HZ)
                else:
                    lo = max(20.0, hi - _BAND_MIN_GAP_HZ)
            _set_band_ui(window, lo, hi)

        elif event == "-BASS-":      # Preset: klassisches Bass-Band
            _set_band_ui(window, 20.0, 200.0)

        elif event == "-WIDE-":      # Preset: Breitband (Slider-/Anzeige-Maximum)
            _set_band_ui(window, 20.0, 500.0)
```

**Änderung G — START nutzt die Slider-Werte.** Anker (Zeile 590), ERSETZEN:

```python
                freq_high = 800 if values["-WIDE-"] else config.FREQ_HIGH
```

DURCH:

```python
                # Frequenz-Gate (Erweiterung #5): Band kommt aus den Slidern
                # (validierte Modul-Globals, nicht values[] — die Radios sind
                # nur noch Presets, die die Slider setzen).
                freq_low, freq_high = _freq_low, _freq_high
```

Und im `FxLMSFilter(...)`-Konstruktoraufruf (Zeilen 608–613) die Zeile

```python
                    freq_low=config.FREQ_LOW, freq_high=freq_high,
```

ERSETZEN durch:

```python
                    freq_low=freq_low, freq_high=freq_high,
```

**Änderung H — Spektrogramm beim Öffnen synchronisieren.**
Anker: `elif event == "Spektrogramm oeffnen":`-Block (Zeilen 965–969), ERSETZEN:

```python
        elif event == "Spektrogramm oeffnen":
            if spectrogram is None:
                spectrogram = SpectrogramWindow(on_notch_change=_on_notch_change,
                                                on_auto_suggest=_on_auto_suggest)
            spectrogram.start()     # idempotent — laeuft es, passiert nichts
```

DURCH:

```python
        elif event == "Spektrogramm oeffnen":
            if spectrogram is None:
                spectrogram = SpectrogramWindow(on_notch_change=_on_notch_change,
                                                on_auto_suggest=_on_auto_suggest)
            # Frequenz-Gate (Erweiterung #5): aktuelles Band VOR start()
            # setzen — _run() liest self._band beim Artist-Aufbau.
            spectrogram.set_band(_freq_low, _freq_high)
            spectrogram.start()     # idempotent — laeuft es, passiert nichts
```

**Änderung I — Persistenz beim Schließen.** Anker: `save_settings({...})`-Block
(Zeilen 569–576), im Dict zwei Keys ergänzen:

```python
                save_settings({
                    "input_device_index":  device_index_from_selection(
                                               values.get("-INPUT-", "")),
                    "output_device_index": device_index_from_selection(
                                               values.get("-OUTPUT-", "")),
                    "mic_gain":            int(_mic_gain),
                    "mode_wide":           bool(values.get("-WIDE-", False)),
                    "freq_low":            float(_freq_low),
                    "freq_high":           float(_freq_high),
                })
```

---

## 3. Einfügepunkte — Kurzübersicht

| Datei | Anker | Aktion |
|---|---|---|
| anc_engine.py | `nyq  = self.sample_rate / 2.0` … `self.zi  = signal.sosfilt_zi(self.sos)` (Z. 115–120) | ersetzen: Slot + freq-Attribute |
| anc_engine.py | vor `# ── Lifecycle ──` (Z. 183) | einfügen: `_build_band_slot()`, `set_band()` |
| anc_engine.py | `self.zi = signal.sosfilt_zi(self.sos)` in `reset()` (Z. 193) und `reset_weights()` (Z. 221) | jeweils ersetzen durch Slot-Rebuild |
| anc_engine.py | `x_f, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)` (Z. 290) | ersetzen: Slot greifen |
| spectrogram.py | nach `self._declined = {}` (Z. 137) | einfügen: `_band`-State |
| spectrogram.py | nach `suggestion_result()` (Z. 224) | einfügen: `set_band()` |
| spectrogram.py | `ax.axhline(config.FREQ_LOW...` / `FREQ_HIGH...` in `_style` (Z. 289–290) | löschen |
| spectrogram.py | statischer `"ANC-Band %s-%s Hz"`-Text (Z. 298–300) | ersetzen: updatebare Artists |
| spectrogram.py | in `_tick()` vor Auto-Notch-Drain (Z. 594) | einfügen: Band-Update |
| main.py | nach `_gate_dbfs` (Z. 55) | einfügen: Band-Globals |
| main.py | `make_layout`-Signatur + Modus-Zeile + nach Mic-Gain-Zeile | Slider-Rows |
| main.py | `global`-Zeile in `main()` (Z. 477), Settings-Block (Z. 497 ff.), `sg.Window`-Aufruf | verdrahten |
| main.py | nach `_append_log`-Def (Z. 481) | einfügen: `_set_band_ui()` |
| main.py | nach `window.read(timeout=500)` (Z. 564) | einfügen: Debounce-Apply |
| main.py | vor `# ── MIC-GAIN ──` (Z. 780) | einfügen: Slider-/Preset-Events |
| main.py | START (Z. 590 + 611), Spektrogramm-öffnen (Z. 965), save_settings (Z. 569) | anpassen |

---

## 4. Pitfalls

1. **Thread-Safety Filter-Update.** NIE `self.sos` und `self.zi` als getrennte
   Attribute aus dem GUI-Thread zuweisen — zwischen den beiden Assignments könnte
   der Audio-Callback laufen. Nur der Slot-Swap (`self._bp_slot = [neu_sos, neu_zi]`,
   EIN Assignment) ist sicher. `run()` muss die Slot-Referenz **einmal** greifen
   und zi in **denselben** Slot zurückschreiben (Änderung 2.1-E) — genau das
   NotchBank-Muster.
2. **`set_band()` nie aus dem Audio-Callback oder Plot-Thread rufen.** `butter()`
   ist zu teuer für den Callback; und der Debounce-Mechanismus lebt im GUI-Thread.
   Analog gilt: `spectrogram.set_band()` ist NUR für den GUI-Main-Thread gedacht
   (macht selbst nur Tuple-Assignment + Event — die Artists fasst der Plot-Thread an).
3. **Slider-Debouncing ist Pflicht, nicht Optimierung.** FreeSimpleGUI feuert beim
   Ziehen dutzende Events/s. Ohne Debounce wird `zi` bei jedem Tick genullt →
   der Bandpass ist während des Ziehens dauerhaft im Einschwingzustand → hörbares
   Pumpen im Anti-Signal. 400 ms Ruhe abwarten (Änderung 2.3-E).
4. **FREQ_LOW > FREQ_HIGH.** Zwei Verteidigungslinien: (a) GUI schiebt den jeweils
   anderen Slider mit Mindestabstand 20 Hz mit (kein ungültiger Zustand erreichbar),
   (b) `set_band()` wirft trotzdem `ValueError` und `_build_band_slot()` clippt
   hart — falls der Aufruf je aus anderem Code kommt. Zusätzlich werden korrupte
   `settings.json`-Werte beim Laden auf die config-Defaults zurückgesetzt.
5. **Doppelte Band-Linien im Spektrogramm.** Die alten statischen `axhline`s in
   `_style()` und der statische Text MÜSSEN raus (Änderungen 2.2-C/D), sonst liegen
   alte und neue Linien übereinander und die alten bewegen sich nie.
6. **Artist-Lebensdauer beim Fenster-Reopen.** `_run()` baut Figure/Achsen bei jedem
   Öffnen neu → `_band_lines`/`_band_label` dort IMMER neu anlegen und aus
   `self._band` initialisieren; `_band_dirty` danach clearen. Ein `set_band()` bei
   geschlossenem Fenster ist damit automatisch abgedeckt.
7. **Kurzer Einschwing-Transient nach Bandwechsel.** Neues `zi = sosfilt_zi(sos)`
   heißt: der Bandpass schwingt ~1 Filterlänge neu ein. Bei laufendem lautem Signal
   kann das einen kurzen Pegelsprung im Anti-Signal geben. Akzeptiert (identisch zum
   Verhalten von `reset()`); falls es stört: vor dem Swap `self._out_gain = 0.0;
   self._hold_blocks = self._HOLD_N` setzen — dann blendet der vorhandene
   Transient-Mute-Mechanismus sauber ein.
8. **Verhaltensänderung Breitband-Preset: 800 → 500 Hz** (s. 1.6). Bewusst — bei
   Bedarf Slider-Range und `spectrogram.FREQ_MAX` gemeinsam anheben.
9. **`mode_wide` in settings.json** wird weiter gespeichert (Radio-Zustand), steuert
   aber nichts mehr direkt — das Band kommt aus `freq_low`/`freq_high`. Nicht
   entfernen (Abwärtskompatibilität alter settings.json).
10. **Divergenz-Reset während pending Band-Change.** `reset_weights()` baut den Slot
    mit `self.freq_low/high` neu — die sind bei `set_band()` VOR dem Slot-Swap
    gesetzt, es kann also nie ein veraltetes Band wiederhergestellt werden.

---

## 5. Testanweisung

**Vorbereitung:** `cd anc_projekt && python main.py` (MME-Geräte 1/3 wie gehabt).

1. **Statik / Persistenz**
   - GUI zeigt zwei neue Slider „Band unten/oben" mit 20 / 200 Hz (bzw. letzten Werten).
   - Slider auf 40 / 300 stellen, App schließen, neu starten → Slider stehen auf 40 / 300
     (`settings.json` enthält `"freq_low": 40.0, "freq_high": 300.0`).
2. **Validierung**
   - „Band unten" über „Band oben" hinausziehen → oberer Slider wird mitgeschoben,
     Abstand bleibt ≥ 20 Hz. Umgekehrt genauso. Kein Popup, kein Crash.
3. **Live-Update ohne Neustart**
   - START drücken, Testsignal abspielen (z.B. Handy-App mit 150-Hz-Sinus nahe am Mikrofon).
   - Konvergenz-% steigt (Signal liegt im Band 20–200 Hz).
   - „Band oben" auf 100 Hz ziehen → nach ~0,5 s erscheint im Event-Log
     „ANC-Band: 20-100 Hz"; das 150-Hz-Signal wird nicht mehr invertiert
     (Ausgangs-Panel im Spektrogramm bei 150 Hz dunkel), KEIN Knacken, KEIN Neustart,
     Konvergenz-Anzeige bricht nicht auf 0 % ein.
   - „Band oben" zurück auf 200 Hz → 150 Hz wird wieder erfasst.
4. **Spektrogramm-Gate-Zone**
   - Spektrogramm öffnen → zwei grüne gestrichelte Linien bei den aktuellen
     Slider-Werten in BEIDEN Panels, Label „ANC-Band 20-200 Hz" links.
   - Slider bewegen → Linien und Label folgen nach ~0,5 s in beiden Panels.
   - Spektrogramm schließen, Band ändern, wieder öffnen → Linien stehen sofort
     auf dem neuen Band.
5. **Presets**
   - Radio „Breitband" klicken → Slider springen auf 20 / 500, Log-Eintrag,
     Gate-Zone folgt. „Bass-ANC" → 20 / 200.
6. **Regression**
   - Notch setzen (Klick ins linke Panel) → funktioniert unverändert.
   - STOP → START → Band bleibt erhalten, Spektrogramm-Reset leert nur die Daten,
     Band-Linien bleiben.
   - Divergenz provozieren (Mikro an die Box) → Auto-Reset wie bisher, danach gilt
     weiterhin das eingestellte Band.
   - `anc_log.csv` wird weiter minütlich geschrieben; kein Attribut-Fehler
     (grep nach `\.sos`/`\.zi` außerhalb anc_engine.py muss leer sein).
