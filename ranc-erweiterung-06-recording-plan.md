# RANC Erweiterung #6 — Session-Recording (Spektrogramm als PNG)

Stand: 2026-07-13 · Basis: `anc_projekt/spectrogram.py`, `anc_projekt/main.py`, `anc_projekt/config.py`

---

## 1. Architektur-Entscheidungen (begründet)

| Frage | Entscheidung | Begründung |
|---|---|---|
| **Button-Ort** | **Tk-Button im Spektrogramm-Fenster** (primär) + kleiner Trigger-Button im Haupt-GUI (sekundär, via Event) | `Figure`/`Canvas` leben ausschließlich im Plot-Thread. Ein Tk-Button-Callback feuert im `mainloop()` **desselben** Threads → `savefig()` läuft garantiert im richtigen Thread, ohne Lock, ohne Race mit `draw_idle()`. Der Haupt-GUI-Button setzt nur ein `threading.Event` (`_save_req`), das `_tick()` im Plot-Thread drainiert — exakt dasselbe Muster wie `_notch_add_q` (Erweiterung #4) und `_band_dirty` (Erweiterung #5). |
| **savefig vs. Screenshot** | `fig.savefig()` | Rendert die Figure frisch mit eigenem Agg-Renderer in beliebiger DPI — unabhängig von Fenstergröße/Verdeckung/Skalierung. Ein Canvas-Screenshot wäre auf Bildschirmauflösung begrenzt und bricht, wenn das Fenster minimiert/verdeckt ist. |
| **Fixer Pfad vs. Dialog** | **Fixes Verzeichnis** `C:\Users\mathi\Projekte\RANC\recordings\` (aus `config.RECORDINGS_DIR`) | Ein `tkinter.filedialog` würde zwar im Plot-Thread funktionieren (er besitzt eine Tk-Root), **blockiert aber den `after()`-Loop** solange der Dialog offen ist → Queue läuft voll, Zeitscheiben werden verworfen, Spektrogramm friert ein. `sg.popup_get_file()` ist komplett tabu (falscher Thread/falsche Tk-Root). Ein-Klick-Save in ein festes Verzeichnis passt außerdem zum "Session-Recording"-Workflow (viele Dateien, kein Dialog-Klickmarathon). |
| **DPI** | **150** (`config.SPECTRO_SAVE_DPI`) | Figure ist 12.5 × 4.6 Zoll → **1875 × 690 px** bei 150 DPI. Das Spektrogramm ist ein QuadMesh-Raster (~258 × 89 Zellen) — mehr DPI macht nur die Achsenbeschriftung schärfer und die Datei doppelt so groß, nicht die Daten. |
| **Daueraufnahme** | **Ja, als Tk-Checkbutton** "Auto-Save alle 5 min" im Spektrogramm-Fenster | Trivial umsetzbar: `_tick()` läuft ohnehin alle 100 ms im Plot-Thread → `time.monotonic()`-Vergleich gegen `AUTO_SAVE_INTERVAL_S`. Kein zusätzlicher Timer, kein zusätzlicher Thread. Der An/Aus-Zustand lebt als `self._autosave_enabled` in der Instanz und überlebt Fenster-Schließen/Neuöffnen (wie `_notch_freqs`). |
| **GUI-Feedback** | Doppelt: grünes Status-Label im Spektrogramm-Fenster **und** `on_saved`-Callback → `write_event_value("-SPECTRO-SAVED-")` → Status-Zeile + Event-Log im Hauptfenster | Gleiche Callback-Disziplin wie `on_auto_suggest`: im Plot-Thread nur `write_event_value()`, nie `sg.popup`. |
| **Dateiname** | `ranc_spektrogramm_YYYY-MM-DD_HH-MM-SS.png`, bei Kollision `_1`, `_2`, … Suffix | Manueller Save + Auto-Save in derselben Sekunde dürfen sich nicht überschreiben. |

---

## 2. Vollständiger Code

### 2.1 `config.py` — ans Dateiende anhängen

```python
# ── Session-Recording (Erweiterung #6) ────────────────────────────────
# PNG-Export des Spektrogramms. RECORDINGS_DIR liegt NEBEN anc_projekt
# (C:\Users\mathi\Projekte\RANC\recordings) — wird beim Speichern
# automatisch angelegt.
RECORDINGS_DIR       = os.path.join(os.path.dirname(_DIR), "recordings")
SPECTRO_SAVE_DPI     = 150     # 12.5 x 4.6 Zoll Figure -> 1875 x 690 px
AUTO_SAVE_INTERVAL_S = 300.0   # Daueraufnahme: alle 5 Minuten
```

### 2.2 `spectrogram.py`

**(a) Imports erweitern** — der Import-Block oben (Zeilen 38–47) bekommt `os` und `datetime`:

```python
import os
import queue
import threading
import time
import tkinter as tk
from datetime import datetime

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import config
```

**(b) Konstruktor-Signatur** (Zeile 105) ändern:

```python
    def __init__(self, on_notch_change=None, on_auto_suggest=None, on_saved=None):
```

**(c) `__init__` — Zustandsfelder anhängen.** Direkt nach dem `_band_label = None`-Block (Zeile 146, Ende von `__init__`) einfügen:

```python
        # Session-Recording (Erweiterung #6): PNG-Export.
        # on_saved(msg, ok) laeuft im PLOT-Thread — der Callback darf NUR
        # window.write_event_value() aufrufen, nie sg.popup!
        # savefig() laeuft AUSSCHLIESSLICH im Plot-Thread (Button-Callback
        # und _tick teilen sich den mainloop -> kein Race mit draw_idle).
        self.on_saved = on_saved
        self._save_req = threading.Event()   # GUI-MAIN-Thread -> Plot-Thread
        self._autosave_enabled = False       # ueberlebt Fenster-Reopen
        self._last_autosave = 0.0            # time.monotonic()
```

**(d) `request_save()` — öffentliche Methode.** Direkt nach `set_band()` (nach Zeile 240, vor `_add_notch_direct`) einfügen:

```python
    def request_save(self):
        """PNG-Export vom GUI-MAIN-Thread anstossen (Hauptfenster-Button).
        Threadsicher: nur Event setzen — savefig() laeuft ausschliesslich
        im Plot-Thread (_tick drainiert). -> False wenn Fenster geschlossen."""
        if not self._running:
            return False
        self._save_req.set()
        return True
```

**(e) `_run()` — Figure als Instanzattribut + stale Request verwerfen.**

Erstens, ganz am Anfang von `_run()` (direkt nach Zeile 253, vor der `freqs = ...`-Zeile):

```python
        self._save_req.clear()   # stale Request aus geschlossener Session verwerfen
```

Zweitens, `fig` ist bisher **lokal** — direkt nach der Figure-Erzeugung (nach Zeile 283, `constrained_layout=True)`) einfügen:

```python
        self._fig = fig          # Erweiterung #6: savefig braucht die Referenz
```

**(f) `_run()` — Button-Leiste.** Den bisherigen Canvas-Block (Zeilen 346–347):

```python
        self._canvas = FigureCanvasTkAgg(fig, master=self._root)
        self._canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
```

ersetzen durch:

```python
        # Session-Recording (Erweiterung #6): Button-Leiste UNTER dem Plot.
        # Die Leiste ZUERST packen (side=BOTTOM) — sonst quetscht der
        # expandierende Canvas sie beim Fenster-Verkleinern weg.
        bar = tk.Frame(self._root, bg=_BG_FIG)
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        tk.Button(
            bar, text="Als PNG speichern", command=self._save_png,
            bg="#2a2a45", fg="white",
            activebackground="#3a3a5a", activeforeground="white",
            relief=tk.FLAT, padx=10, pady=3,
        ).pack(side=tk.LEFT, padx=8, pady=4)
        # BooleanVar MUSS mit master=self._root erzeugt werden (eigene
        # Tk-Root in diesem Thread!) und wird bei jedem Reopen aus dem
        # persistenten self._autosave_enabled initialisiert.
        self._autosave_var = tk.BooleanVar(master=self._root,
                                           value=self._autosave_enabled)
        tk.Checkbutton(
            bar, text="Auto-Save alle 5 min",
            variable=self._autosave_var, command=self._on_autosave_toggle,
            bg=_BG_FIG, fg="white", selectcolor=_BG_AX,
            activebackground=_BG_FIG, activeforeground="white",
        ).pack(side=tk.LEFT, padx=4)
        self._save_label = tk.Label(bar, text="", bg=_BG_FIG, fg="#00e872",
                                    font=("Segoe UI", 8))
        self._save_label.pack(side=tk.LEFT, padx=10)

        self._canvas = FigureCanvasTkAgg(fig, master=self._root)
        self._canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
```

**(g) Save-Methoden.** Direkt nach `_on_close()` (nach Zeile 392) einfügen:

```python
    # ── Session-Recording (Erweiterung #6) — alles im Plot-Thread ────────
    def _on_autosave_toggle(self):
        """Checkbutton-Callback (Plot-Thread)."""
        self._autosave_enabled = bool(self._autosave_var.get())
        if self._autosave_enabled:
            # Intervall ab JETZT zaehlen — kein Sofort-Save beim Anhaken
            self._last_autosave = time.monotonic()

    def _save_png(self, auto=False):
        """Figure als PNG speichern. NUR im Plot-Thread aufrufen!
        Laeuft im selben mainloop wie _tick/draw_idle -> kein Renderer-Race,
        die Z-Arrays sind waehrend des Renderns garantiert konsistent."""
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = os.path.join(config.RECORDINGS_DIR, f"ranc_spektrogramm_{ts}.png")
        try:
            os.makedirs(config.RECORDINGS_DIR, exist_ok=True)
            n = 1
            while os.path.exists(path):     # Kollision in derselben Sekunde
                path = os.path.join(config.RECORDINGS_DIR,
                                    f"ranc_spektrogramm_{ts}_{n}.png")
                n += 1
            # facecolor EXPLIZIT setzen: aeltere matplotlib-Versionen nehmen
            # sonst rcParams['savefig.facecolor'] (= weiss) statt der Figure.
            # KEIN bbox_inches="tight" — das wuerde das nach dem ersten Draw
            # eingefrorene constrained_layout erneut anfassen.
            self._fig.savefig(path, dpi=config.SPECTRO_SAVE_DPI,
                              facecolor=self._fig.get_facecolor())
            msg = os.path.basename(path)
            self._save_label.config(
                text=("Auto-Save: " if auto else "Gespeichert: ") + msg,
                fg="#00e872")
            ok = True
        except Exception as ex:
            msg = str(ex)
            try:
                self._save_label.config(text="Fehler: %s" % ex, fg="#ff3050")
            except tk.TclError:
                pass
            ok = False
        if self.on_saved is not None:
            try:
                self.on_saved(msg, ok)
            except Exception:
                pass   # Callback-Fehler duerfen den Plot-Thread nie killen
```

**(h) `_tick()` — Request- und Auto-Save-Check.** Direkt nach dem Band-Update-Block (nach Zeile 633, `self._canvas.draw_idle()` des `_band_dirty`-Blocks) und **vor** dem Auto-Notch-Drain einfügen:

```python
        # Session-Recording (Erweiterung #6): Requests vom Hauptfenster
        # + Daueraufnahme. Beides hier — im Plot-Thread, nirgendwo sonst.
        if self._save_req.is_set():
            self._save_req.clear()
            self._save_png()
        if self._autosave_enabled and \
                time.monotonic() - self._last_autosave >= config.AUTO_SAVE_INTERVAL_S:
            self._last_autosave = time.monotonic()
            self._save_png(auto=True)
```

### 2.3 `main.py`

**(a) Callback definieren.** Direkt nach `_on_auto_suggest` (nach Zeile 563) einfügen:

```python
    def _on_spectro_saved(msg, ok):
        """Laeuft im PLOT-Thread des Spektrogramms, NICHT im GUI-Thread!
        Nur Event weiterreichen — sg.popup ist hier VERBOTEN."""
        window.write_event_value("-SPECTRO-SAVED-", (msg, ok))
```

**(b) Konstruktor-Aufruf erweitern.** Im Handler `Spektrogramm oeffnen` (Zeilen 1050–1052):

```python
            if spectrogram is None:
                spectrogram = SpectrogramWindow(on_notch_change=_on_notch_change,
                                                on_auto_suggest=_on_auto_suggest,
                                                on_saved=_on_spectro_saved)
```

**(c) Haupt-GUI-Button.** In `make_layout()`, Bottom-Actions-Zeile (Zeilen 365–373), zwischen "Spektrogramm" und "Muster verwalten" einfügen:

```python
         sg.Button("PNG speichern", key="-SPECTRO-PNG-", size=(13, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((0, 4), (0, 6))),
```

(Der bestehende "Spektrogramm"-Button behält sein `pad=((0, 4), (0, 6))`, "Muster verwalten" bleibt unverändert.)

**(d) Event-Handler.** Im Event-Loop, direkt nach dem `Spektrogramm oeffnen`-Block (nach Zeile 1056) einfügen:

```python
        # ── SPEKTROGRAMM ALS PNG (Erweiterung #6) ─────────────────────────────
        elif event == "-SPECTRO-PNG-":
            # request_save() setzt nur ein Event — savefig laeuft im
            # Plot-Thread. False = Fenster nicht offen.
            if spectrogram is None or not spectrogram.request_save():
                sg.popup_error(
                    "Spektrogramm-Fenster ist nicht geöffnet.\n"
                    "Bitte zuerst 'Spektrogramm' klicken.",
                    title="Fehler", background_color=_SURF, text_color=_TEXT)

        elif event == "-SPECTRO-SAVED-":
            msg, ok = values[event]
            if ok:
                window["-STATUS-"].update(f"Gespeichert: {msg}", text_color=_TEXT)
                _append_log(window, f"Spektrogramm-PNG gespeichert: {msg}")
            else:
                window["-STATUS-"].update("PNG-Export fehlgeschlagen",
                                          text_color="#ff9900")
                _append_log(window, f"PNG-Export fehlgeschlagen: {msg}")
```

---

## 3. Exakte Einfügepunkte (Zusammenfassung)

| Datei | Anker (Zeile, Stand heute) | Aktion |
|---|---|---|
| `config.py` | Dateiende (nach Zeile 90) | Block 2.1 anhängen |
| `spectrogram.py` | Zeile 38–47 (Imports) | `import os` + `from datetime import datetime` ergänzen |
| `spectrogram.py` | Zeile 105 (`def __init__`) | Parameter `on_saved=None` |
| `spectrogram.py` | Zeile 146 (Ende `__init__`, nach `self._band_label = None`) | Block 2.2(c) |
| `spectrogram.py` | nach Zeile 240 (`set_band` Ende) | `request_save()` 2.2(d) |
| `spectrogram.py` | Zeile 254 (Anfang `_run`, vor `freqs = ...`) | `self._save_req.clear()` |
| `spectrogram.py` | nach Zeile 283 (`constrained_layout=True)`) | `self._fig = fig` |
| `spectrogram.py` | Zeilen 346–347 (Canvas-Pack) | ersetzen durch 2.2(f) |
| `spectrogram.py` | nach Zeile 392 (`_on_close` Ende) | Methoden 2.2(g) |
| `spectrogram.py` | in `_tick()`, nach dem `_band_dirty`-Block (Zeile 633), vor dem `_notch_add_q`-Drain | Block 2.2(h) |
| `main.py` | nach Zeile 563 (`_on_auto_suggest` Ende) | Callback 2.3(a) |
| `main.py` | Zeilen 1050–1052 (SpectrogramWindow-Konstruktor) | `on_saved=` ergänzen |
| `main.py` | Zeilen 365–373 (Bottom-Actions-Layout) | Button 2.3(c) |
| `main.py` | nach Zeile 1056 (`spectrogram.start()`) | Handler 2.3(d) |

---

## 4. Pitfalls

1. **Thread-Safety von `savefig()`:** Die Figure gehört dem Plot-Thread. `savefig()` darf **nie** aus dem GUI-Main-Thread oder einem Worker aufgerufen werden — gleichzeitiges Rendern (draw_idle im Plot-Thread + savefig woanders) korrumpiert den Agg-Renderer bzw. wirft `RuntimeError: main thread is not in main loop`. Deshalb: Haupt-GUI setzt nur `_save_req` (Event), `_tick()` führt aus. Der Tk-Button-Callback läuft ohnehin im richtigen mainloop.
2. **`savefig` während `draw_idle`:** Kein Problem — beide laufen im selben Thread sequenziell. `draw_idle()` *plant* nur ein Redraw; solange `_save_png()` im selben mainloop-Callback-Kontext läuft, kann kein Draw parallel laufen. Genau darum ist das Event-Muster Pflicht.
3. **`fig` ist bisher lokal in `_run()`** — ohne `self._fig = fig` gibt es nichts zu speichern. Nicht vergessen (Punkt 2.2(e)).
4. **Verzeichnis anlegen:** `os.makedirs(RECORDINGS_DIR, exist_ok=True)` bei **jedem** Save, nicht nur beim Start — der Nutzer könnte den Ordner zwischendurch löschen.
5. **`facecolor` explizit übergeben:** Ältere matplotlib-Versionen nutzen `rcParams['savefig.facecolor']` (weiß) statt der Figure-Farbe → weißer Rand um dunkles Spektrogramm. `facecolor=self._fig.get_facecolor()` fixt das versionsunabhängig.
6. **Kein `bbox_inches="tight"`:** Das Layout wurde nach dem ersten Draw eingefroren (`set_layout_engine("none")`). `tight` würde eine neue Layout-Berechnung anstoßen und kann die Colorbar-Geometrie verschieben.
7. **Pack-Reihenfolge:** Button-Leiste mit `side=tk.BOTTOM` **vor** dem Canvas packen, sonst verschwindet sie beim Fenster-Verkleinern (expandierender Canvas frisst den Platz).
8. **`tk.BooleanVar` braucht `master=self._root`:** Der Plot-Thread hat eine eigene Tk-Root; ohne master greift die Var auf die Default-Root des Hauptthreads (FreeSimpleGUI) zu → `RuntimeError`. Zustand persistent in `self._autosave_enabled` halten, Var bei jedem Reopen daraus initialisieren.
9. **Stale `_save_req` nach Fenster-Schließen:** `request_save()` in der Millisekunde des Schließens gesetzt → beim Reopen würde sofort gespeichert. `self._save_req.clear()` am Anfang von `_run()` löst das.
10. **Dateinamen-Kollision:** Manueller Klick + Auto-Save in derselben Sekunde → Suffix-Schleife `_1`, `_2` statt Überschreiben.
11. **Callback-Disziplin:** `on_saved` läuft im Plot-Thread — im Hauptprogramm nur `write_event_value()`, kein `sg.popup`, kein direktes Widget-Update (gleiche Regel wie bei `on_auto_suggest`).
12. **Emoji in Achsentiteln:** "Eingang 🎤 / Ausgang 🔊" können im PNG als Tofu-Kästchen rendern, falls der Agg-Font-Fallback anders greift als am Bildschirm — rein kosmetisch, kein Handlungsbedarf.
13. **Uhr vs. Monotonic:** Dateiname aus `datetime.now()` (Wanduhr, lesbar), Auto-Save-Intervall aus `time.monotonic()` (immun gegen Uhr-Umstellung).

---

## 5. Testanweisung

1. **Manueller Save (Spektrogramm-Fenster):**
   `python main.py` → START → "Spektrogramm" öffnen → ~10 s laufen lassen → "Als PNG speichern" klicken.
   Erwartet: grünes Label „Gespeichert: ranc_spektrogramm_2026-07-13_HH-MM-SS.png" im Spektrogramm-Fenster **und** dieselbe Meldung in Status-Zeile + Event-Log des Hauptfensters. Datei existiert unter `C:\Users\mathi\Projekte\RANC\recordings\`, dunkler Hintergrund, beide Panels + Colorbar sichtbar, ~1875×690 px (Eigenschaften prüfen).
2. **Save vom Hauptfenster:** „PNG speichern" im Haupt-GUI klicken (Spektrogramm offen) → gleiche Datei-/Feedback-Kette. Danach Spektrogramm-Fenster schließen, erneut „PNG speichern" → deutsches Popup „Fenster ist nicht geöffnet", **kein** Crash, keine Datei.
3. **Kollision:** Zweimal schnell hintereinander (<1 s) speichern → zwei Dateien, zweite mit `_1`-Suffix.
4. **Verzeichnis weg:** `recordings\`-Ordner löschen, erneut speichern → Ordner wird neu angelegt, Save gelingt.
5. **Auto-Save:** Checkbox „Auto-Save alle 5 min" anhaken → darf **nicht** sofort speichern. Für den Test in `config.py` temporär `AUTO_SAVE_INTERVAL_S = 10.0` setzen → alle ~10 s eine neue Datei mit Label „Auto-Save: …". Checkbox abhaken → stoppt. Danach Wert zurück auf `300.0`.
6. **Reopen-Persistenz:** Auto-Save anhaken, Spektrogramm-Fenster schließen, wieder öffnen → Checkbox ist noch angehakt (Zustand aus `self._autosave_enabled`).
7. **Läuft weiter unter Last:** Während aktivem ANC + Auto-Save 2–3 min beobachten: Spektrogramm scrollt flüssig weiter, keine Aussetzer im Audio (savefig dauert ~100–300 ms im Plot-Thread — der Audio-Callback ist davon entkoppelt, nur die Anzeige pausiert einen Tick; verworfene Queue-Paare sind by design unkritisch).
8. **STOP/START-Zyklus:** STOP → START → speichern → funktioniert weiterhin (Reset leert nur die Z-Arrays, `_fig` bleibt gültig solange das Fenster offen ist).
