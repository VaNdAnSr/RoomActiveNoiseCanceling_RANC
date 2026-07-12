# Implementierungsplan: Echtzeit-Spektrogramm für RANC

**Erstellt:** 2026-07-08 (ersetzt den älteren Subplot-Plan — Vorgabe ist: **separates Fenster, eigener Thread**)

**Ziel:** Separates Spektrogramm-Fenster (20–500 Hz, letzte 30 s, scrollend, plasma-Colormap) neben dem FreeSimpleGUI-Hauptfenster. Audio-Callback wird nie geblockt, Datenübergabe via `queue.Queue`, Rendering via `pcolormesh`.

**Stand der analysierten Dateien:** 2026-07-08. Zeilennummern beziehen sich auf `main.py` mit 1015 Zeilen. Falls sich die Datei zwischenzeitlich geändert hat, gelten die zitierten Code-Anker, nicht die Nummern.

---

## 1. Code-Analyse (Ist-Zustand)

### Datenfluss Audio → Anzeige

```
sounddevice-Thread (audio_io.py, Duplex-Stream)
    └─> audio_callback(x_block)          main.py Zeile 147–177
            ├─> anc_filter.run(x_block)          → Anti-Signal y
            ├─> RMS-Berechnung, Trittschall-Zähler
            ├─> pattern_learner.feed(...)        (FFT dort in eigenem Worker-Thread!)
            ├─> visualizer.update_data(x_block, y, lat, att)   Zeile 172–175
            └─> return y
```

### visualizer.py

- `Visualizer.update_data()` wird **im Audio-Callback** aufgerufen: hängt den Block an einen 4096-Sample-Ring-Buffer (`np.concatenate(...)[-_FFT_N:]`) unter `threading.Lock` — bewusst **kein FFT im Callback**.
- `Visualizer.start()` startet einen Daemon-Thread `_run_plot`, der **pyplot** (`plt.subplots`, `plt.show()`) mit `FuncAnimation` (100 ms Intervall, blit) nutzt. FFT passiert erst in `_animate` im Plot-Thread.
- Das funktioniert, weil TkAgg beim `plt.show()` im Plot-Thread eine eigene Tk-Root erzeugt und **nur dieser eine Thread** pyplot anfasst.
- Zeigt eine Momentaufnahme (Frequenz vs. Pegel), **keine Zeitachse** — genau die Lücke, die das Spektrogramm schließt.

### main.py (relevante Stellen)

| Zeile | Inhalt |
|---|---|
| 26 | `from visualizer import Visualizer` |
| 32–36 | Globale Modul-Referenzen (`audio_io`, `anc_filter`, `visualizer`, …) |
| 147–177 | `audio_callback` — läuft im sounddevice-Thread, hier ist FFT/GUI verboten |
| 172–175 | Visualizer-Feed: `visualizer.update_data(x_block, y, lat, att)` |
| 322–327 | Bottom-Actions-Row mit Buttons „Spektrum-Fenster" und „Muster verwalten" |
| 453–455 | `global`-Deklarationen in `main()` |
| 573–582 | START: Filter-Erzeugung, `_db_history.clear()` / `_rms_history.clear()` |
| 588–589 | START: `if visualizer is None: visualizer = Visualizer()` |
| 921–924 | Event „Spektrum-Fenster oeffnen" → `visualizer.start()` |
| 997–1010 | Cleanup beim Fenster-Schließen (`visualizer.stop()` Zeile 1005–1006) |

### config.py (relevante Konstanten)

- `SAMPLE_RATE = 44100`
- `BLOCK_SIZE = 512` → 11,61 ms pro Block; 10 Blöcke = 5120 Samples = **116,1 ms** pro Spektrogramm-Spalte
- `FREQ_LOW = 20`, `FREQ_HIGH = 200` (ANC-Band, im Plot markieren)
- MME-Latenz real ~50–100 ms (`STREAM_LATENCY = 0.1`) — das Spektrogramm zeigt das Signal also ~0,1 s „verspätet"; für Visualisierung irrelevant.

---

## 2. Architektur-Entscheidungen

### 2.1 Separates Fenster mit eigenem Tk-Root — NICHT pyplot

Der bestehende Visualizer nutzt `plt.subplots()`/`plt.show()` in einem Daemon-Thread. Das geht **einmal** gut, weil nur dieser Thread pyplot berührt. Ein **zweites** pyplot-Fenster in einem **weiteren** Thread würde den globalen pyplot-Zustand (`Gcf`-Figure-Manager, „current figure") aus zwei Threads gleichzeitig manipulieren → sporadische `TclError`/Crashes, besonders unter Windows/TkAgg.

**Entscheidung:** Das Spektrogramm nutzt die **objektorientierte matplotlib-API ohne pyplot**:
- `matplotlib.figure.Figure` (kein `plt.figure`)
- `FigureCanvasTkAgg` eingebettet in eine **eigene `tk.Tk()`-Root**, erzeugt und ausschließlich benutzt im Spektrogramm-Thread
- Update-Loop via `root.after(100, tick)` statt `FuncAnimation` (FuncAnimation hängt an der pyplot-Event-Infrastruktur; `after` ist der native Tk-Weg)

Tkinter erlaubt mehrere Tcl-Interpreter — einen pro Thread — solange **jedes Tk-Objekt nur von seinem Erzeuger-Thread berührt wird**. FreeSimpleGUI (Main-Thread), Visualizer-pyplot (Thread 2) und Spektrogramm (Thread 3) koexistieren so sauber.

### 2.2 Warum `queue.Queue`

- Der Audio-Callback darf nie blockieren und nie FFT rechnen (Projekt-Constraint, siehe BUG-02-Fix-Kommentar in main.py Zeile 155–156).
- `queue.Queue.put_nowait()` blockiert nie und wirft bei voller Queue `queue.Full` → wir **verwerfen** dann still. Ein verworfenes 116-ms-Segment ist im Spektrogramm praktisch unsichtbar; ein blockierter Callback wäre ein Audio-Dropout.
- Single-Producer (Audio-Thread) / Single-Consumer (Plot-Thread) — exakt der Anwendungsfall von `queue.Queue`.
- Der Visualizer nutzt Lock+Ring-Buffer (Übergabe „neuester Stand"). Fürs Spektrogramm brauchen wir aber **jede** Spalte lückenlos in Reihenfolge → Queue ist das richtige Primitiv.

### 2.3 Warum Bündelung: 10 Blöcke pro Spalte

- 512 Samples/Block × 10 = 5120 Samples = 116 ms pro Spalte → 30 s ergeben **258 Spalten**. Angenehme Zeitauflösung: ein Trittschall-Impuls (~100–300 ms) belegt 1–3 Spalten = sichtbarer vertikaler Streifen.
- Ein `put_nowait` pro 116 ms statt pro 11,6 ms → Faktor 10 weniger Queue-Traffic und Lock-Kontention im Audio-Thread.
- Die Bündelung passiert im Callback über einen **vorallokierten** 5120-Sample-Puffer mit Schreibindex — kein `np.concatenate`, keine Allokation pro Block, nur ein Slice-Copy (Mikrosekunden).

### 2.4 Warum `pcolormesh` (und wie es schnell bleibt)

- `imshow` mit `extent` re-rastert bei jedem Draw das komplette Bild inkl. Interpolation und ist bei häufigen Updates im Tk-Embedding messbar langsamer.
- `pcolormesh` mit `shading="flat"` erzeugt **einmal** ein QuadMesh (89 Frequenz-Zeilen × 258 Zeit-Spalten ≈ 23.000 Quads — trivial für Agg). Danach wird es **nie neu erzeugt**, sondern nur `quad.set_array(Z.ravel())` + `canvas.draw_idle()` aufgerufen. Das ist das kanonische schnelle Update-Pattern.
- Scrollen = `Z[:, :-1] = Z[:, 1:]; Z[:, -1] = neue_spalte` (in-place, keine Allokation, kein `np.roll`).

### 2.5 FFT-Parameter

- `FFT_N = 8192` bei 44100 Hz → **5,38 Hz/Bin**, Fensterlänge 186 ms.
  - 50-Hz-Netzbrummen liegt sauber in Bin 9 (48,4 Hz) / Bin 10 (53,8 Hz) → scharfe helle horizontale Linie.
  - 4096 (wie im Visualizer) hätte 10,8 Hz/Bin — 50 Hz würde zwischen 43 und 54 Hz verschmieren.
  - Hop (5120) < FFT_N (8192) → **überlappende Fenster**, kein Sample fällt in eine Lücke; Transienten (Trittschall) erscheinen garantiert.
  - Trade-off: das 186-ms-Fenster verschmiert Transienten leicht über ~2 Spalten — für „vertikaler Streifen sichtbar" genau richtig.
- Hann-Fenster, Amplituden-Normierung `sum(win)/2` → dBFS-Werte konsistent mit `visualizer._dbfs` (dort `n/2`; die Hann-Korrektur ist die sauberere Variante).
- Frequenz-Maske 20–500 Hz → Bins 4–92 → **89 Zeilen**.
- Farbskala: `vmin=-90, vmax=-20 dBFS`, Colormap **plasma**. (Rauschboden laut config bei ca. −65…−75 dBFS → dunkelviolett; Brummen/Trittschall bei −40…−60 → orange/gelb. Gute Spreizung.)

### 2.6 Rohdaten (x_block) statt ANC-Ausgang

Gefüttert wird das **Eingangssignal nach Mic-Gain** (`x_block` im Callback) — man will sehen, *was* an Störschall ankommt (Brummen, Trittschall), nicht das Anti-Signal. Ein zweites Spektrogramm für den Ausgang wäre später trivial (zweite Instanz, `feed(y)`).

---

## 3. Neue Datei `anc_projekt/spectrogram.py` — vollständiger Code

```python
"""Echtzeit-Spektrogramm fuer RANC.

Separates Fenster (eigener Daemon-Thread, eigene tk.Tk-Root) neben dem
FreeSimpleGUI-Hauptfenster. Zeigt 20-500 Hz ueber die letzten 30 Sekunden,
scrollend nach links. Farbcodierung: Pegel in dBFS (plasma).

Thread-Modell:
  sounddevice-Thread
      -> feed(block): Samples in vorallokierten Puffer kopieren; alle
         BLOCKS_PER_COLUMN Bloecke EIN put_nowait() auf die Queue.
         Nie blockierend — bei voller Queue wird das Segment verworfen.
  Plot-Thread (daemon)
      -> eigene tk.Tk-Root + FigureCanvasTkAgg; root.after()-Loop
         drainiert die Queue, berechnet FFT-Spalten, scrollt das
         Z-Array in-place und ruft quad.set_array() + draw_idle().

WICHTIG: KEIN pyplot (matplotlib.pyplot) in dieser Datei. pyplot haelt
globalen Zustand (Gcf) und ist nicht threadsicher. Der bestehende
Visualizer nutzt pyplot bereits in einem eigenen Thread — ein zweites
pyplot-Fenster in einem weiteren Thread wuerde crashen. Deshalb hier
explizites Tk-Embedding ueber die objektorientierte matplotlib-API.
"""

import queue
import threading
import tkinter as tk

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import config

# ── Parameter ─────────────────────────────────────────────────────────
FREQ_MIN = 20.0          # Hz, untere Anzeigegrenze
FREQ_MAX = 500.0         # Hz, obere Anzeigegrenze (Trittschall + Brummen)
TIME_SPAN_S = 30.0       # Sekunden Historie

BLOCKS_PER_COLUMN = 10   # Buendelung: 10 Audio-Bloecke -> 1 Spalte
HOP = BLOCKS_PER_COLUMN * config.BLOCK_SIZE          # 5120 Samples ~ 116 ms
HOP_S = HOP / config.SAMPLE_RATE
N_COLS = int(round(TIME_SPAN_S / HOP_S))             # ~258 Spalten

# FFT_N > HOP -> ueberlappende Fenster, kein Sample faellt in eine Luecke.
# 8192 @ 44100 Hz = 5.38 Hz/Bin -> 50-Hz-Brummen wird als scharfe Linie
# aufgeloest (4096 waere mit 10.8 Hz/Bin zu grob).
FFT_N = 8192

DB_MIN, DB_MAX = -90.0, -20.0   # dBFS-Farbskala (plasma)
UPDATE_MS = 100                  # Tk-after-Intervall des Plot-Threads
QUEUE_MAX = 32                   # ~3.7 s Puffer; danach wird verworfen

# Farben passend zum bestehenden Visualizer
_BG_FIG = "#1a1a2e"
_BG_AX = "#16213e"


class SpectrogramWindow:
    """Scrollendes Echtzeit-Spektrogramm in eigenem Fenster/Thread."""

    def __init__(self):
        self._q = queue.Queue(maxsize=QUEUE_MAX)
        # Vorallokierter Sammel-Puffer fuer den Audio-Thread (kein
        # np.concatenate im Callback). Nur der Audio-Thread schreibt hier.
        self._acc = np.zeros(HOP, dtype=np.float32)
        self._acc_idx = 0
        self._running = False
        self._thread = None
        self._reset_evt = threading.Event()

    # ── Producer-Seite: laeuft im sounddevice-Thread ──────────────────
    def feed(self, block):
        """Audio-Block entgegennehmen. NIE blockierend, KEIN FFT hier.

        Kosten pro Aufruf: ein Slice-Copy von len(block) floats;
        alle BLOCKS_PER_COLUMN Aufrufe zusaetzlich ein .copy() von
        HOP floats + put_nowait. Alles im Mikrosekunden-Bereich.
        """
        if not self._running:
            return
        block = np.asarray(block, dtype=np.float32)
        n = len(block)
        if n > HOP:                    # defensiv; bei BLOCK_SIZE<=HOP nie
            block = block[-HOP:]
            n = HOP
        idx = self._acc_idx
        end = idx + n
        if end >= HOP:
            take = HOP - idx
            self._acc[idx:] = block[:take]
            try:
                # .copy() ist Pflicht: _acc wird sofort weiter beschrieben.
                self._q.put_nowait(self._acc.copy())
            except queue.Full:
                pass                   # Segment verwerfen — nie blockieren
            rest = n - take
            self._acc[:rest] = block[take:]
            self._acc_idx = rest
        else:
            self._acc[idx:end] = block
            self._acc_idx = end

    # ── Steuerung: laeuft im GUI-Main-Thread ──────────────────────────
    def start(self):
        """Fenster oeffnen (idempotent — laeuft es schon, passiert nichts)."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        """Fenster schliessen. Nur Flag setzen — die Tk-Root darf
        ausschliesslich vom Plot-Thread selbst zerstoert werden."""
        self._running = False

    def reset(self):
        """Anzeige leeren (z.B. bei neuem START). Threadsicher."""
        self._reset_evt.set()

    # ── Consumer-Seite: eigener Daemon-Thread ─────────────────────────
    def _run(self):
        # Frequenzachse / Maske
        freqs = np.fft.rfftfreq(FFT_N, d=1.0 / config.SAMPLE_RATE)
        mask = (freqs >= FREQ_MIN) & (freqs <= FREQ_MAX)
        f_bins = freqs[mask]
        n_freq = len(f_bins)
        df = f_bins[1] - f_bins[0]

        self._win = np.hanning(FFT_N)
        self._win_scale = np.sum(self._win) / 2.0   # Hann-Amplitudenkorrektur
        self._mask = mask
        self._ring = np.zeros(FFT_N, dtype=np.float32)
        self._Z = np.full((n_freq, N_COLS), DB_MIN)

        # Kanten-Arrays fuer shading="flat": jeweils N+1 Kanten
        x_edges = np.linspace(-N_COLS * HOP_S, 0.0, N_COLS + 1)
        y_edges = np.concatenate([f_bins - df / 2.0, [f_bins[-1] + df / 2.0]])

        # ── Tk + Figure (alles NUR in diesem Thread anfassen!) ────────
        self._root = tk.Tk()
        self._root.title("RANC — Spektrogramm 20–500 Hz (30 s)")
        self._root.configure(bg=_BG_FIG)
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

        fig = Figure(figsize=(9.0, 4.5), dpi=100, facecolor=_BG_FIG)
        ax = fig.add_subplot(111)
        ax.set_facecolor(_BG_AX)
        ax.set_xlabel("Zeit (s)", color="white")
        ax.set_ylabel("Frequenz (Hz)", color="white")
        ax.set_title("Eingangssignal — Spektrogramm", color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")
        ax.set_xlim(-TIME_SPAN_S, 0)
        ax.set_ylim(FREQ_MIN, FREQ_MAX)
        ax.set_xticks([-30, -20, -10, 0])
        ax.set_xticklabels(["-30 s", "-20 s", "-10 s", "jetzt"])

        # Das QuadMesh wird EINMAL erzeugt und danach nur noch per
        # set_array() aktualisiert — nie neu erzeugen (Performance!).
        self._quad = ax.pcolormesh(
            x_edges, y_edges, self._Z,
            cmap="plasma", vmin=DB_MIN, vmax=DB_MAX, shading="flat",
        )
        cbar = fig.colorbar(self._quad, ax=ax, pad=0.01)
        cbar.set_label("Pegel (dBFS)", color="white")
        cbar.ax.tick_params(colors="white")
        cbar.outline.set_edgecolor("#444")

        # Referenzlinien: 50-Hz-Netzbrummen + ANC-Arbeitsband
        ax.axhline(50, color="#00e8e8", lw=0.7, ls="--", alpha=0.6)
        ax.text(-TIME_SPAN_S + 0.3, 54, "50 Hz Netz", color="#00e8e8",
                fontsize=7, alpha=0.8)
        ax.axhline(config.FREQ_LOW, color="#00e872", lw=0.7, ls="--", alpha=0.5)
        ax.axhline(config.FREQ_HIGH, color="#00e872", lw=0.7, ls="--", alpha=0.5)
        ax.text(-TIME_SPAN_S + 0.3, config.FREQ_HIGH + 8,
                f"ANC-Band {config.FREQ_LOW}–{config.FREQ_HIGH} Hz",
                color="#00e872", fontsize=7, alpha=0.7)

        fig.tight_layout()

        self._canvas = FigureCanvasTkAgg(fig, master=self._root)
        self._canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._canvas.draw()

        self._root.after(UPDATE_MS, self._tick)
        self._root.mainloop()           # blockiert bis _on_close/stop
        self._running = False

    def _on_close(self):
        """WM_DELETE_WINDOW — laeuft im Plot-Thread, darf destroy() rufen."""
        self._running = False
        try:
            self._root.destroy()
        except tk.TclError:
            pass

    def _column(self):
        """Eine Spektrogramm-Spalte aus dem aktuellen Ring berechnen."""
        spec = np.abs(np.fft.rfft(self._ring * self._win))[self._mask]
        with np.errstate(divide="ignore"):
            db = 20.0 * np.log10(spec / self._win_scale + 1e-12)
        return np.clip(db, DB_MIN, DB_MAX)

    def _tick(self):
        """after()-Loop im Plot-Thread: Queue drainieren, Z scrollen, zeichnen."""
        if not self._running:
            try:
                self._root.destroy()    # stop() wurde von aussen gerufen
            except tk.TclError:
                pass
            return

        if self._reset_evt.is_set():
            self._reset_evt.clear()
            self._Z[:] = DB_MIN
            self._ring[:] = 0.0
            while True:                 # Queue leeren
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
            self._quad.set_array(self._Z.ravel())
            self._canvas.draw_idle()

        updated = False
        while True:
            try:
                chunk = self._q.get_nowait()     # genau HOP Samples
            except queue.Empty:
                break
            # Ring-Buffer in-place scrollen (ueberlappende FFT-Fenster)
            self._ring[:-HOP] = self._ring[HOP:]
            self._ring[-HOP:] = chunk
            # Spektrogramm-Matrix in-place nach links scrollen
            self._Z[:, :-1] = self._Z[:, 1:]
            self._Z[:, -1] = self._column()
            updated = True

        if updated:
            self._quad.set_array(self._Z.ravel())
            self._canvas.draw_idle()

        self._root.after(UPDATE_MS, self._tick)
```

**Hinweise zum Code:**
- `set_array(self._Z.ravel())` funktioniert für `shading="flat"` in allen matplotlib-Versionen ≥3.1 (ab 3.5 ginge auch 2D direkt — `.ravel()` ist die kompatible Variante).
- Es wird bewusst **kein** `matplotlib.use("TkAgg")` gesetzt — die OO-API mit `FigureCanvasTkAgg` ist davon unabhängig und kollidiert nicht mit dem Backend, das der pyplot-Visualizer wählt.
- `feed()` braucht keinen Lock: Single-Producer auf `_acc`, die Queue selbst ist threadsicher.
- Bei einem Queue-Überlauf (Fenster-Drag etc.) entsteht eine kleine Zeitlücke im Bild — bewusst akzeptiert, Callback-Sicherheit geht vor.

---

## 4. Änderungen in `main.py` — exakte Codeblöcke

### 4.1 Import (nach Zeile 26)

Anker: `from visualizer import Visualizer`

```python
from visualizer import Visualizer
from spectrogram import SpectrogramWindow      # NEU
```

### 4.2 Globale Referenz (nach Zeile 34)

Anker: `visualizer: Visualizer = None`

```python
visualizer: Visualizer = None
spectrogram: SpectrogramWindow = None          # NEU
pattern_db: PatternDB = None
```

### 4.3 Audio-Callback füttern (nach Zeile 175, vor dem `return` in Zeile 177)

Anker: der bestehende Visualizer-Block in `audio_callback`:

```python
    if visualizer is not None:
        status = anc_filter.get_status()
        lat = audio_io.latency_ms if audio_io else 0.0
        visualizer.update_data(x_block, y, lat, status["attenuation_db"])

    # NEU: Spektrogramm fuettern — feed() blockiert nie, kein FFT hier
    if spectrogram is not None:
        spectrogram.feed(x_block)

    return y.astype(np.float32)
```

Kein `global spectrogram` in `audio_callback` zwingend nötig (nur Lesezugriff), aber der Konsistenz halber — die Funktion deklariert bereits `global visualizer` — Zeile 148 erweitern:

```python
    global anc_filter, visualizer, spectrogram, pattern_learner, _trittschall_count, _prev_rms
```

### 4.4 `global`-Deklaration in `main()` (Zeile 453)

Anker: `global audio_io, anc_filter, visualizer, pattern_db, pattern_learner`

```python
    global audio_io, anc_filter, visualizer, spectrogram, pattern_db, pattern_learner
```

### 4.5 Neuer Button (Zeile 322–327, Bottom-Actions-Row in `make_layout`)

Anker: Button `"Spektrum-Fenster"`. Die Row um einen dritten Button erweitern:

```python
        [sg.Button("Spektrum-Fenster", key="Spektrum-Fenster oeffnen", size=(17, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((4, 4), (0, 6))),
         sg.Button("Spektrogramm", key="Spektrogramm oeffnen", size=(13, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((0, 4), (0, 6))),
         sg.Button("Muster verwalten", key="Muster verwalten", size=(16, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((0, 0), (0, 6)))],
```

### 4.6 Event-Handler (nach Zeile 924, direkt nach dem Spektrum-Handler)

Anker: `elif event == "Spektrum-Fenster oeffnen":` … `visualizer.start()`

```python
        # ── SPEKTROGRAMM ──────────────────────────────────────────────
        elif event == "Spektrogramm oeffnen":
            if spectrogram is None:
                spectrogram = SpectrogramWindow()
            spectrogram.start()     # idempotent — laeuft es, passiert nichts
```

Nach dem Schließen des Spektrogramm-Fensters (X-Button) setzt der Plot-Thread `_running = False`; ein erneuter Klick startet über dieselbe Instanz einen frischen Thread. **Kein** `spectrogram = None` beim Schließen nötig.

### 4.7 Reset bei START (nach Zeile 582)

Anker: `_rms_history.clear()` im START-Handler:

```python
                _trittschall_count = 0
                _db_history.clear()
                _rms_history.clear()
                if spectrogram is not None:          # NEU: Anzeige leeren
                    spectrogram.reset()
```

### 4.8 Cleanup (Zeile 1005–1006)

Anker: `if visualizer:` im Cleanup-Block am Ende von `main()`:

```python
        if visualizer:
            visualizer.stop()
        if spectrogram:                              # NEU
            spectrogram.stop()
```

Das war's — **8 minimale Einfügungen**; außer den zwei erweiterten `global`-Zeilen und der Button-Row wird keine bestehende Zeile verändert oder gelöscht.

---

## 5. Änderungen in `visualizer.py`

**Keine.** Das Spektrogramm ist vollständig entkoppelt:
- eigene Datenzuführung (Queue statt Lock/Ring),
- eigenes Fenster (Tk-Embedding statt pyplot),
- eigener Thread.

Optional (nicht Teil dieser Aufgabe): Der Visualizer könnte langfristig ebenfalls auf die pyplot-freie OO-API umgestellt werden, um die letzte theoretische pyplot-Thread-Schwäche zu eliminieren. Für diese Aufgabe gilt: **nicht anfassen** (minimaler Eingriff).

---

## 6. Pitfalls & Lösungen

| # | Pitfall | Lösung im Plan |
|---|---|---|
| 1 | **matplotlib/pyplot ist nicht threadsicher.** Ein zweites pyplot-Fenster in einem zweiten Thread → `Gcf`-Race, `RuntimeError: main thread is not in main loop`, sporadische Crashes unter Windows/TkAgg. | Spektrogramm nutzt die OO-API (`Figure` + `FigureCanvasTkAgg`) mit eigener `tk.Tk()`-Root — null pyplot-Berührung. |
| 2 | **Tkinter: Objekte nur im Erzeuger-Thread anfassen.** `root.destroy()` aus dem Main-Thread crasht mit `RuntimeError`/`TclError`. | `stop()` setzt nur `_running = False`; der `_tick`-Loop im Plot-Thread ruft selbst `destroy()`. Fenster-X läuft über `WM_DELETE_WINDOW` ohnehin im Plot-Thread. |
| 3 | **GIL / FFT-Last:** Eine rfft(8192) kostet ~50–100 µs; der Plot-Thread hält den GIL nur kurz, numpy gibt ihn bei größeren Operationen zudem frei. Kritisch wäre nur FFT **im** Callback. | FFT ausschließlich im Plot-Thread (Muster identisch zu `pattern_learner._fp_worker` und `visualizer._animate`). `feed()` macht nur Slice-Copies. |
| 4 | **Queue voll → Callback darf nicht warten.** `put()` ohne `_nowait` würde blockieren, wenn der Plot-Thread hängt — z.B. weil der Tk-Mainloop unter Windows beim Fenster-Drag/Resize pausiert! | `put_nowait()` + `except queue.Full: pass`. QUEUE_MAX=32 (~3,7 s) überbrückt normale Drags; Überlauf verwirft still. |
| 5 | **Allokationen im Audio-Callback** (`np.concatenate` etc.) erzeugen GC-Druck und Timing-Jitter. | Vorallokierter `_acc`-Puffer mit Schreibindex; einzige Allokation ist `_acc.copy()` alle 116 ms. |
| 6 | **`x_block`-Speicher kann von sounddevice wiederverwendet werden** — wer eine Referenz behält, sieht später überschriebene Daten. | `feed()` kopiert sofort in `_acc` (Slice-Copy). In die Queue geht `_acc.copy()`, nie eine Referenz auf Callback-Speicher. |
| 7 | **pcolormesh-Update-Pattern:** `ax.pcolormesh(...)` bei jedem Frame neu aufzurufen leakt Artists und wird nach Sekunden unbenutzbar langsam. | QuadMesh einmal erzeugen, dann nur `quad.set_array(Z.ravel())`. `shading="flat"` verlangt Kanten-Arrays der Länge N+1 — `x_edges`/`y_edges` sind entsprechend gebaut. |
| 8 | **`draw()` vs. `draw_idle()`:** `draw()` rendert synchron bei jedem Aufruf, auch wenn mehrere Spalten im selben Tick ankommen. | `draw_idle()` koalesziert Renderaufträge im Tk-Event-Loop — maximal ein Render pro Tick, egal wie viele Spalten drainiert wurden. |
| 9 | **MME-Latenz (~50–100 ms):** Das Spektrogramm zeigt Ereignisse minimal verzögert relativ zum Ohr. | Akzeptiert — reine Visualisierung, keine Kompensation nötig. |
| 10 | **Hop > FFT-Fenster** hätte blinde Lücken (kurze Transienten könnten unsichtbar bleiben). | FFT_N (8192) > HOP (5120) → Fenster überlappen 37,5 %, jedes Sample landet in mindestens einem FFT-Fenster. |
| 11 | **Fenster schließen + neu öffnen:** alter Thread ist tot, alte Tk-Root zerstört. | `start()` prüft `_running` und startet einen frischen Thread; `_run()` baut Root, Figure, `_Z`, `_ring` komplett neu auf. Queue/`_acc` überleben harmlos. |
| 12 | **Log-Skala-Falle:** `ax.set_yscale("log")` + pcolormesh mit linearen Bin-Kanten ergibt extrem ungleiche Quad-Höhen und verzerrte Optik. | Lineare Y-Achse — 20–500 Hz ist nur Faktor 25, linear völlig lesbar; 50-Hz-Linie und ANC-Band sind markiert. |
| 13 | **Reset-Race bei START:** Der Main-Thread darf `_Z`/`_ring` nicht direkt anfassen (gehören dem Plot-Thread). | `reset()` setzt nur ein `threading.Event`; der Plot-Thread führt das Leeren selbst in `_tick()` aus. |
| 14 | **BLOCK_SIZE-Änderung in config.py:** HOP/N_COLS hängen davon ab. | Alle Größen werden beim Import aus `config.BLOCK_SIZE`/`config.SAMPLE_RATE` berechnet — nichts hart codiert. `feed()` verkraftet zudem variable Blockgrößen. |

---

## 7. Testanweisung

### 7.1 Statischer Check

```powershell
cd C:\Users\mathi\Projekte\RANC\anc_projekt
python -c "import spectrogram; print(spectrogram.HOP, spectrogram.N_COLS)"
```
Erwartet: `5120 258` (bei BLOCK_SIZE=512). Kein Import-Fehler.

### 7.2 Fenster ohne Audio

1. `python main.py` starten.
2. Button **Spektrogramm** klicken → Fenster öffnet sich, komplett dunkelviolett (alles −90 dBFS). Achsen: X „-30 s … jetzt", Y „20–500 Hz", Colorbar „Pegel (dBFS)", gestrichelte Linien bei 50 Hz (cyan) und 20/200 Hz (grün).
3. Hauptfenster muss weiterhin voll bedienbar sein (Buttons, Slider) — kein Freeze.

### 7.3 Live-Signal

1. **START** drücken (MME-Geräte 1/3 wie gehabt).
2. **50-Hz-Test** — der eingebaute Ton-Test spielt 440 Hz (außerhalb der Anzeige); 50 Hz separat abspielen:
   ```powershell
   python -c "import numpy as np, sounddevice as sd; t=np.linspace(0,5,44100*5,False); sd.play((0.3*np.sin(2*np.pi*50*t)).astype('float32'),44100,device=3); sd.wait()"
   ```
   Erwartung: **helle horizontale Linie exakt auf der 50-Hz-Markierung**, die von rechts hereinwächst. Liegt die Linie sichtbar daneben → Frequenzachse/Bin-Maske falsch.
3. **Trittschall-Test:** Auf den Boden stampfen / mit der Faust neben dem Mikro auf den Tisch klopfen. Erwartung: **kurzer vertikaler heller Streifen** im Bassbereich (20–150 Hz), 1–3 Spalten breit.
4. **Scroll-Geschwindigkeit:** Ein markantes Ereignis (Klopfer) muss in **30 Sekunden** vom rechten zum linken Rand wandern (mit Stoppuhr prüfen). Deutlich schneller/langsamer → HOP/N_COLS-Rechnung prüfen.
5. **Netzbrummen-Realtest:** Mic-Gain auf 8–10x, Mikrofonkabel berühren oder ein Netzteil annähern → dauerhafte 50-Hz-Linie, ggf. Harmonische bei 100/150/250 Hz (sichtbar, da Anzeige bis 500 Hz reicht).

### 7.4 Stabilität / Nebenwirkungen

1. **Kein Audio-Dropout:** Während das Spektrogramm läuft, im Hauptfenster die Latenz-Anzeige beobachten — darf nicht ansteigen; kein Knacken auf der Ortizan-Box.
2. **Fenster-Drag:** Spektrogramm-Fenster 5 s mit der Maus greifen und festhalten → ANC läuft hörbar weiter; nach Loslassen füllt sich das Spektrogramm ohne Crash weiter (Queue puffert ~3,7 s; ein kleiner Zeitsprung im Bild ist OK).
3. **Schließen/Wiederöffnen:** Spektrogramm-X klicken → Fenster zu, Haupt-GUI läuft weiter. Button erneut klicken → frisches, leeres Spektrogramm.
4. **STOP → START:** Anzeige wird bei START geleert (`reset()`), danach kommen neue Daten.
5. **Beide matplotlib-Fenster parallel:** „Spektrum-Fenster" UND „Spektrogramm" gleichzeitig öffnen, 2 Minuten laufen lassen → keine `TclError`/`RuntimeError` in der Konsole.
6. **Programm-Ende:** Hauptfenster schließen → Prozess terminiert vollständig (alle Threads sind Daemons), kein Zombie-Python im Task-Manager.
7. **CPU:** Task-Manager — das Spektrogramm darf nur wenige Prozent zusätzlich kosten (ein 89×258-QuadMesh-Redraw alle ~116 ms ist billig).

### 7.5 Erwartete Kennwerte (Referenz)

| Größe | Wert |
|---|---|
| Spaltenrate | 1 Spalte / 116,1 ms (≈ 8,6 Spalten/s) |
| Spalten gesamt | 258 (= 29,96 s ≈ 30 s) |
| Frequenzauflösung | 5,38 Hz/Bin, 89 Bins (21,5–495,2 Hz) |
| FFT-Fenster | 8192 Samples = 185,8 ms, Hann, Überlappung 37,5 % |
| Farbskala | −90 … −20 dBFS, plasma |
| Queue-Kapazität | 32 Segmente ≈ 3,7 s |
