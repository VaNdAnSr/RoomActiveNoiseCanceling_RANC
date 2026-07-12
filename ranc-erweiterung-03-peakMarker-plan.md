# RANC Erweiterung #3 — Peak-Marker im Spektrogramm

**Ziel:** Im linken Panel („Eingang") werden die 3 dominantesten Frequenzen als beschriftete, gestrichelte gelbe Horizontallinien markiert — live, gemittelt über ~2 s, aktualisiert ca. 1×/Sekunde.

**Betroffene Datei:** nur `anc_projekt/spectrogram.py`. Keine Änderungen an `config.py`, `main.py` oder `anc_engine.py`.

---

## 1. Architektur-Entscheidungen

### 1.1 Rolling Average: Z-Matrix-Spalten (KEIN separater Accumulator)

**Entscheidung: Mittelung direkt über die letzten Spalten von `self._Z_in`.**

```python
avg_db = self._Z_in[:, -PEAK_AVG_COLS:].mean(axis=1)
```

Begründung:

- **Kein neuer Zustand.** Ein separater Energie-Accumulator (linear, EMA o.ä.) bräuchte eigenen Buffer, eigene Reset-Logik (`_reset_evt`-Branch), eigene Behandlung beim Fenster-Reopen — und müsste zeitlich exakt mit der Z-Matrix synchron bleiben. Die Z-Matrix hat all das schon: sie wird pro Tick in-place gescrollt und beim Reset auf `DB_MIN` gesetzt.
- **Reset-sicher gratis.** Nach `reset()` steht `Z_in` komplett auf `DB_MIN` (−90) → alle gemittelten Werte fallen unter die Anzeige-Schwelle `PEAK_MIN_DB` → Marker verschwinden automatisch.
- **dB-Mittelung ist hier sogar erwünscht.** Der Mittelwert im log-Bereich entspricht dem geometrischen Mittel der Amplituden — kurze Transienten (Klopfen, einzelne Spalte hell) werden dadurch stärker abgestraft als im linearen Mittel. Genau richtig: wir wollen *persistente* Störfrequenzen (Netzbrumm, Maschinenbass), keine Einmal-Events.
- **Kosten vernachlässigbar:** ~89 Frequenz-Bins × 17 Spalten = ~1500 floats mitteln, 1×/Sekunde. Mikrosekunden.

Zeitfenster: `HOP_S ≈ 5120/44100 ≈ 116 ms` → `PEAK_AVG_COLS = round(2.0 / HOP_S) = 17` Spalten ≈ 1,97 s. Passt.

Frequenzauflösung: `df = 44100/8192 ≈ 5,38 Hz` → Mindestabstand 10 Hz ≈ 2 Bins.

### 1.2 Artist-Management: Feste Slots (KEIN clear + redraw)

**Entscheidung: 3 Line- + 3 Text-Artists werden EINMAL in `_run()` erzeugt und danach nur noch via `set_ydata` / `set_position` / `set_text` / `set_visible` recycelt.**

Begründung:

- **`ax.lines`/`ax.texts` clearen ist hier verboten:** Auf `ax_in` liegen bereits die Referenzlinien (50 Hz Netz, ANC-Band 20/200 Hz), deren Text-Labels UND die roten Notch-Linien + Notch-Labels. Pauschales Clearen würde die alle mitreißen; selektives Filtern („welche Line gehört wem?") ist fehleranfällige Buchhaltung.
- **Kein Artist-Leak möglich:** Bei „jede Sekunde neu erzeugen" müsste jedes `remove()` garantiert vor jedem neuen `axhline()` laufen — ein vergessener Pfad (Exception, Reset, Race beim Fenster-Schließen) und die Achse sammelt Artists an, Rendering wird stetig langsamer. Feste Slots können strukturell nicht leaken.
- **Billiger:** `set_*` auf bestehenden Artists triggert kein Layout-Recompute; `draw_idle()` läuft ohnehin schon jeden Update-Tick — die Marker fahren einfach huckepack mit, **kein zusätzlicher draw-Call**.
- **Fenster-Reopen ist trivial:** `_run()` baut Figure/Achsen bei jedem Öffnen neu → die Slots werden dort einfach mit-erzeugt. Anders als die Notch-Frequenzen brauchen Peaks keine Persistenz — sie werden jede Sekunde frisch aus `Z_in` berechnet.

### 1.3 Weitere Festlegungen

| Punkt | Entscheidung |
|---|---|
| Update-Takt | Zähler `_peak_tick` in `_tick()`, nur hochgezählt wenn `updated` (neue Daten); bei ≥ 10 → `_update_peaks()` + Reset. Ergibt ~1,2 s Intervall. |
| Notch-Ausschluss | Bins mit \|f − Notch\| ≤ 8 Hz werden vor der Peak-Suche auf `−inf` gesetzt (Konstante `PEAK_NOTCH_EXCL_HZ = NOTCH_TOL_HZ`). |
| Mindestabstand | Greedy: `argmax` → Peak nehmen → ±10 Hz um den Peak auf `−inf` → nächster `argmax`. 3 Iterationen. |
| Stille/leeres Bild | Schwelle `PEAK_MIN_DB = −85` dBFS (5 dB über Farbskalen-Boden). Darunter: Slot unsichtbar. Verhindert Marker auf Rauschboden/frischem Reset. |
| Label-Position | **Rechts** (`x = −0.5 s`, `ha="right"`) — die Notch-Labels sitzen links (`−TIME_SPAN_S + 0.3`), so gibt es strukturell keine Kollision. |
| Optik | `#ffe08a` (warmes Hellgelb), `lw=0.9`, Strichmuster `(0, (4, 3))`, `alpha=0.85` — klar unterscheidbar von rot-durchgezogenen Notches und den dünnen türkis/grünen Referenzlinien. |
| Klick auf Peak | Bonus-UX ohne Extra-Code: Klick nahe der gelben Linie setzt (bestehende Logik) einen Notch dort → beim nächsten Peak-Update fällt der Peak unter den Notch-Ausschluss und der gelbe Marker verschwindet. Zusätzlich rufen wir `_update_peaks()` direkt im Klick-Handler auf, damit das sofort passiert statt erst ~1 s später. |

---

## 2. Vollständiger Code (copy-paste-ready)

### Änderung A — Konstanten-Block

**Anker:** direkt nach Zeile 69 (`_NOTCH_COLOR = "#ff3050"`), vor dem Kommentar `# Farben passend zum bestehenden Visualizer` (Zeile 71).

```python
# ── Peak-Marker (Erweiterung #3) ──────────────────────────────────────
PEAK_COUNT          = 3                              # max. markierte Peaks
PEAK_AVG_S          = 2.0                            # Mittelungsfenster (s)
PEAK_AVG_COLS       = max(1, int(round(PEAK_AVG_S / HOP_S)))   # ~17 Spalten
PEAK_UPDATE_TICKS   = 10                             # nur jeden 10. Daten-Tick (~1 s)
PEAK_MIN_DIST_HZ    = 10.0                           # Mindestabstand zwischen Peaks
PEAK_NOTCH_EXCL_HZ  = NOTCH_TOL_HZ                   # ±8 Hz um Notches: nicht markieren
PEAK_MIN_DB         = -85.0                          # unter dieser Schwelle: kein Marker
PEAK_LABEL_GAP_HZ   = 14.0                           # min. vertikaler Label-Abstand
_PEAK_COLOR         = "#ffe08a"                      # hellgelb — Kontrast zu Notch-Rot
```

### Änderung B — `__init__`: Zähler + leere Slot-Listen

**Anker:** Zeile 101, direkt nach `self._notch_artists = {}`.

```python
        # Peak-Marker (Erweiterung #3): Artist-Slots werden in _run() erzeugt
        # (Figure existiert erst dort); der Tick-Zaehler lebt hier.
        self._peak_tick = 0
        self._peak_lines = []
        self._peak_texts = []
```

### Änderung C — `_run()`: `f_bins` als Instanz-Attribut

**Anker:** Zeile 178, direkt nach `df = f_bins[1] - f_bins[0]`.

```python
        self._f_bins = f_bins        # Peak-Marker braucht die Frequenzachse
```

### Änderung D — `_run()`: Feste Artist-Slots erzeugen

**Anker:** nach dem Notch-Redraw-Loop (Zeilen 256–258), VOR `self._canvas.mpl_connect(...)` (Zeile 262).

```python
        # Peak-Marker (Erweiterung #3): 3 feste Line+Text-Slots, unsichtbar
        # angelegt — danach NIE neue Artists, nur set_ydata/set_text/set_visible.
        self._peak_lines = []
        self._peak_texts = []
        for _ in range(PEAK_COUNT):
            ln = ax_in.axhline(0.0, color=_PEAK_COLOR, lw=0.9,
                               ls=(0, (4, 3)), alpha=0.85, visible=False)
            tx = ax_in.text(-0.5, 0.0, "", color=_PEAK_COLOR, fontsize=7,
                            ha="right", va="bottom", alpha=0.9, visible=False)
            self._peak_lines.append(ln)
            self._peak_texts.append(tx)
        self._peak_tick = 0
```

### Änderung E — neue Methode `_update_peaks()`

**Anker:** nach `_on_click()` (endet Zeile 335), vor `_column()` (Zeile 337).

```python
    # ── Peak-Marker (Erweiterung #3) — alles im Plot-Thread ──────────
    def _update_peaks(self):
        """Die PEAK_COUNT dominantesten Frequenzen im EINGANG markieren.
        Mittelung ueber die letzten PEAK_AVG_COLS Spalten von Z_in (~2 s).
        Recycelt die festen Artist-Slots — erzeugt NIE neue Artists."""
        avg_db = self._Z_in[:, -PEAK_AVG_COLS:].mean(axis=1)

        # Bins nahe aktiver Notches ausschliessen (sonst gelbe Linie
        # redundant ueber der roten Notch-Linie)
        work = avg_db.copy()
        for nf in self._notch_freqs:
            work[np.abs(self._f_bins - nf) <= PEAK_NOTCH_EXCL_HZ] = -np.inf

        # Greedy-Peak-Suche mit Mindestabstand
        peaks = []                                   # [(freq_hz, db), ...]
        for _ in range(PEAK_COUNT):
            idx = int(np.argmax(work))
            if not np.isfinite(work[idx]) or work[idx] < PEAK_MIN_DB:
                break                                # Rest ist Rauschboden
            fpk = float(self._f_bins[idx])
            peaks.append((fpk, float(avg_db[idx])))
            work[np.abs(self._f_bins - fpk) < PEAK_MIN_DIST_HZ] = -np.inf

        # Label-Y-Positionen entzerren (aufsteigend sortieren, hochschieben,
        # oben deckeln, ggf. zurueckschieben) — verhindert Label-Overlap
        peaks.sort(key=lambda p: p[0])
        ys = [f + 4.0 for f, _ in peaks]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + PEAK_LABEL_GAP_HZ)
        if ys:
            ys[-1] = min(ys[-1], FREQ_MAX - 10.0)
            for i in range(len(ys) - 2, -1, -1):
                ys[i] = min(ys[i], ys[i + 1] - PEAK_LABEL_GAP_HZ)

        # Feste Slots befuellen; ungenutzte verstecken
        for i in range(PEAK_COUNT):
            ln, tx = self._peak_lines[i], self._peak_texts[i]
            if i < len(peaks):
                f, db = peaks[i]
                ln.set_ydata([f, f])
                tx.set_position((-0.5, ys[i]))
                tx.set_text("%.0f Hz / %.0f dB" % (f, db))
                ln.set_visible(True)
                tx.set_visible(True)
            else:
                ln.set_visible(False)
                tx.set_visible(False)
```

### Änderung F — `_on_click()`: sofortiges Peak-Refresh

**Anker:** Zeile 334, VOR `self._canvas.draw_idle()`.

```python
        self._update_peaks()      # Notch geaendert -> Peak-Ausschluss sofort anwenden
```

### Änderung G — `_tick()`: Reset-Branch

**Anker:** im `_reset_evt`-Branch, nach Zeile 359 (`self._ring_out[:] = 0.0`), vor der Queue-Leerung.

```python
            self._peak_tick = 0
            for ln, tx in zip(self._peak_lines, self._peak_texts):
                ln.set_visible(False)
                tx.set_visible(False)
```

### Änderung H — `_tick()`: Update-Takt

**Anker:** Zeilen 387–390, den bestehenden `if updated:`-Block ersetzen durch:

```python
        if updated:
            self._peak_tick += 1
            if self._peak_tick >= PEAK_UPDATE_TICKS:
                self._peak_tick = 0
                self._update_peaks()
            self._quad_in.set_array(self._Z_in.ravel())
            self._quad_out.set_array(self._Z_out.ravel())
            self._canvas.draw_idle()
```

*(Änderung gegenüber Bestand: nur die drei neuen Zeilen am Blockanfang — `set_array`/`draw_idle` bleiben identisch. Wichtig: `_update_peaks()` VOR `draw_idle()`, damit die neuen Marker im selben Frame landen.)*

### Optional — Docstring-Ergänzung (Zeile 14, nach dem Lesart-Absatz)

```
Peak-Marker (Erweiterung #3): Im linken Panel werden die 3 dominantesten
Frequenzen (Mittel ueber ~2 s) als gelbe gestrichelte Linien mit
"NN Hz / -NN dB"-Label rechts markiert. Peaks nahe aktiver Notches
(+-8 Hz) werden uebersprungen.
```

---

## 3. Einfügepunkte — Übersicht (Zeilennummern Stand jetzt)

| # | Ort | Anker (aktuelle Zeile) |
|---|-----|------------------------|
| A | Modul-Konstanten | nach Z. 69 `_NOTCH_COLOR = "#ff3050"` |
| B | `__init__` | nach Z. 101 `self._notch_artists = {}` |
| C | `_run()` | nach Z. 178 `df = f_bins[1] - f_bins[0]` |
| D | `_run()` | nach Z. 258 (Ende Notch-Redraw-Loop), vor Z. 262 `mpl_connect` |
| E | neue Methode | zwischen Z. 335 (`_notify_notch_change()`-Aufruf, Ende `_on_click`) und Z. 337 (`def _column`) |
| F | `_on_click()` | vor Z. 334 `self._canvas.draw_idle()` |
| G | `_tick()` Reset-Branch | nach Z. 359 `self._ring_out[:] = 0.0` |
| H | `_tick()` Update-Branch | Z. 387–390 ersetzen (siehe oben) |

Zeilennummern verschieben sich beim Einfügen von oben nach unten — daher **in Reihenfolge A→H einfügen** oder die Text-Anker statt der Nummern verwenden.

---

## 4. Pitfalls

1. **Artist-Leak.** Der klassische Fehler wäre, in `_update_peaks()` jedes Mal `axhline()`/`text()` neu zu erzeugen und die alten zu `remove()`n. Ein einziger übersprungener Remove-Pfad (Exception, Reset, Fenster-Race) und die Achse akkumuliert Artists → Rendern wird über Minuten immer langsamer. Die festen Slots eliminieren das strukturell. **Niemals** `ax_in.lines.clear()` o.ä. — dort liegen auch die 50-Hz-/ANC-Band-Referenzlinien und die Notch-Linien.

2. **Label-Overlap mit Notch-Labels.** Notch-Labels sitzen links (`x = −TIME_SPAN_S + 0.3`), Peak-Labels rechts (`x = −0.5`, `ha="right"`) — räumlich getrennt, keine Kollision möglich. Overlap *zwischen* Peak-Labels (zwei Peaks 10–13 Hz auseinander) wird durch den Entzerr-Pass (`PEAK_LABEL_GAP_HZ = 14`) mit Hoch-/Zurückschieben gelöst.

3. **Performance.** `_update_peaks()` kostet ~89 Bins × 17 Spalten Mittelwert + 3× argmax — Mikrosekunden, und das nur jeden 10. Daten-Tick. Entscheidend: **kein zusätzlicher `draw_idle()`** — die Marker werden vor dem ohnehin stattfindenden Draw des Update-Ticks gesetzt. Würde man jeden Tick aktualisieren, flackerten die Labels außerdem zwischen benachbarten Bins (df = 5,38 Hz); das 2-s-Mittel + 1-s-Takt stabilisiert die Anzeige.

4. **Fenster-Reopen.** `_run()` erzeugt Figure und Achsen bei jedem Öffnen neu → die Slot-Listen MÜSSEN dort neu befüllt werden (Änderung D überschreibt `self._peak_lines/_texts` komplett — alte Artists hängen an der zerstörten Figure und werden per GC entsorgt). Kein Persistenz-Code nötig, Peaks sind in ≤ ~1,2 s wieder da.

5. **Stille / frischer Start.** Ohne `PEAK_MIN_DB`-Schwelle würde `argmax` auf dem −90-dB-Boden drei willkürliche Bins markieren. Schwelle −85 dB = 5 dB über dem Farbskalen-Minimum verhindert Geister-Marker bei Stille, direkt nach START und nach `reset()`.

6. **`−inf` in `work`.** Das Ausmaskieren via `−inf` statt Bin-Löschen hält die Indizes stabil (`f_bins[idx]` bleibt gültig). `np.argmax` auf einem Array, das komplett `−inf` ist, liefert Index 0 — deshalb der `np.isfinite`-Check vor der Übernahme.

7. **Threading.** `_update_peaks()` liest `self._Z_in`, `self._f_bins`, `self._notch_freqs` und fasst Artists an — alles Plot-Thread-Territorium. Aufrufe existieren nur in `_tick()` und `_on_click()`, beide laufen im Plot-Thread. **Nicht** aus `feed()`/`feed_output()` oder dem GUI-Main-Thread aufrufen.

8. **Reihenfolge in `_tick()`.** `_update_peaks()` muss vor `draw_idle()` stehen, sonst erscheinen die Marker erst einen Frame (100 ms) später — kosmetisch, aber unnötig.

---

## 5. Testanweisung

**Vorbereitung:** Ton-Generator bereithalten (Handy-App oder z.B. `https://www.szynalski.com/tone-generator/` am zweiten Gerät — NICHT auf dem RANC-Ausgang abspielen, Feedback-Regel!).

1. **Start:** `cd anc_projekt && python main.py` → START → Spektrogramm-Fenster öffnen.
2. **Stille-Check:** Ohne Signal dürfen KEINE gelben Linien erscheinen (Rauschboden < −85 dB).
3. **Einzelton:** 50-Hz-Ton abspielen. Nach ~2–3 s muss links eine gelbe gestrichelte Linie bei ~50 Hz mit Label „50 Hz / −NN dB" rechts erscheinen. Label-Wert grob mit der Farbskala der hellen Spektrogramm-Linie abgleichen.
4. **Drei Töne:** Nacheinander 50 + 120 + 300 Hz (zwei Geräte oder Zweiton-App). Erwartung: bis zu 3 Marker, korrekte Frequenzen, Labels überlappen nicht.
5. **Mindestabstand:** Ton langsam von 45 auf 55 Hz sweepen — es darf immer nur EIN Marker im 45–55-Hz-Bereich stehen, nie zwei Linien < 10 Hz auseinander.
6. **Notch-Ausschluss:** Auf den 50-Hz-Peak-Marker klicken → rote Notch-Linie erscheint, der gelbe Marker bei 50 Hz verschwindet SOFORT (nicht erst nach 1 s). Notch per zweitem Klick entfernen → gelber Marker kommt binnen ~1,2 s zurück.
7. **Reset:** STOP → START. Marker müssen sofort verschwinden und erst nach neuem Signal + ~2 s Mittelung wiederkommen.
8. **Fenster-Reopen:** Spektrogramm schließen und neu öffnen → keine Exceptions, Marker erscheinen nach ~1–2 s wieder.
9. **Langzeit/Leak:** 10 Minuten laufen lassen, Task-Manager: Python-RAM darf nicht kontinuierlich wachsen; `len(spec._ax_in.lines)` bleibt konstant (3 Referenz + ≤3 Notch + 3 Peak = max. 9).
10. **Update-Takt:** Labels dürfen sichtbar nur ~1×/Sekunde umspringen, nicht bei jedem 100-ms-Tick flackern.
