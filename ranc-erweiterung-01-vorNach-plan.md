# Implementierungsplan: RANC-Spektrogramm Erweiterung #1 — Vor/Nach-Vergleich

**Erstellt:** 2026-07-12 (baut auf `ranc-spektrogramm-plan.md` vom 2026-07-08 auf)

**Ziel:** Das bestehende Spektrogramm-Fenster (`spectrogram.py`) wird auf **zwei Panels** erweitert:
- **Links „Eingang 🎤":** Mikrofon-Signal `x_block` — unverändert zum bisherigen Verhalten
- **Rechts „Ausgang 🔊":** Anti-Signal `y` (das, was die Ortizan-Box ausgibt)

**Stand der analysierten Dateien:** 2026-07-12. `main.py` hat 1035 Zeilen und ist **bereits vollständig fürs Spektrogramm verdrahtet** (Import Z. 27, Global Z. 36, Callback-Feed Z. 179–181, Button Z. 331–333, Event-Handler Z. 937–941, Reset Z. 592–593, Cleanup Z. 1024–1025). Für diese Erweiterung ist in `main.py` **genau eine neue Zeile** nötig. Die eigentliche Arbeit ist ein Umbau von `spectrogram.py`.

---

## 0. Ehrliche Physik-Anmerkung (WICHTIG, vor dem Bauen lesen)

Die Erwartung *„die helle Linie links sollte rechts schwächer/weg sein"* stimmt für das Anti-Signal **nicht**:

- Das rechte Panel zeigt das **Anti-Signal** `y` — also das, was RANC *dagegensetzt*. Ein konvergierter Filter erzeugt bei 50 Hz Eingang ein **50-Hz-Anti-Signal mit ähnlicher Amplitude, invertierter Phase**. Ein Spektrogramm zeigt nur Beträge, keine Phase → **eine helle Linie links erzeugt bei funktionierendem RANC eine helle Linie rechts auf derselben Frequenz.**
- Korrekte Lesart des Vergleichs:
  - **Linie links UND rechts auf gleicher Frequenz** → RANC hat die Frequenz erfasst und arbeitet dagegen ✅
  - **Linie links, rechts dunkel** → Gate zu, Frequenz außerhalb ANC-Band, oder Filter (noch) nicht konvergiert ⚠
  - **Rechts heller als links** → Verdacht auf Divergenz/Rückkopplung (die Engine resettet sich dann selbst, `DIVERGENCE_RATIO`)
- Die Erwartung „Linie verschwindet rechts" würde nur für ein **Residual-/Fehlersignal** gelten — das erfordert ein Fehler-Mikrofon, das es nicht gibt (siehe CLAUDE.md: *„Ohne Fehler-Mikrofon ist echte Dämpfungsmessung nicht möglich"*).

Gebaut wird trotzdem exakt wie beauftragt (Ausgang = `y_block`), denn der Vergleich ist auch so hochgradig nützlich: Man sieht **welche** Frequenzen RANC aktiv bekämpft und welche es ignoriert. Die Panel-Titel und diese Lesart gehören in die Testanweisung (Abschnitt 5), damit ein dunkles rechtes Panel nicht fälschlich als „Bug" gilt.

---

## 1. Architektur-Entscheidungen

### 1.1 EIN Fenster mit zwei Subplots — nicht zwei Fenster

**Entscheidung: ein Fenster, eine `Figure`, zwei `Axes` (`add_subplot(1,2,…)`), eine gemeinsame Colorbar.**

Begründung gegen zwei separate `SpectrogramWindow`-Instanzen:

| Kriterium | 1 Fenster / 2 Subplots | 2 separate Fenster |
|---|---|---|
| Threads | 1 Plot-Thread, 1 Tk-Root | 2 Plot-Threads, 2 Tk-Roots — Tkinter-Multi-Interpreter über mehrere Threads ist unter Windows die fragilste Konstellation im ganzen Projekt (plus der pyplot-Visualizer als dritter Tk-Thread) |
| Gemeinsame Farbskala | **garantiert** — beide QuadMeshes bekommen dasselbe `vmin`/`vmax`, EINE Colorbar für beide Achsen | nur per Konvention; zwei Colorbars suggerieren zwei Skalen |
| Zeitachsen-Sync | beide Panels werden aus **demselben Queue-Eintrag** im **selben Tick** gescrollt — pixelgenau synchron | zwei unabhängige Queues mit unabhängigem Drop-Verhalten → Panels driften bei Queue-Überlauf sichtbar auseinander |
| Render-Kosten | **1×** `draw_idle()` pro Tick (rendert beide Panels) | 2× kompletter Figure-Redraw alle 100 ms |
| Bedienung | ein Fenster nebeneinander = direkter Blickvergleich | Fenster-Jonglage, Nutzer muss selbst ausrichten |
| Code | Umbau einer Klasse | Klasse fast unverändert, aber Sync-/Skala-Probleme wandern in main.py |

Die im ursprünglichen Plan (Abschnitt 2.6) erwähnte Option „zweite Instanz, `feed(y)`" wäre nur *scheinbar* einfacher — sie verletzt beide harten Anforderungen dieser Erweiterung (gemeinsame Farbskala, fairer synchroner Vergleich).

### 1.2 EINE gemeinsame Queue mit Paaren — keine zweite Queue

**Entscheidung: eine `queue.Queue`, Einträge sind Tupel `(eingangs_segment, ausgangs_segment)`.**

- `x_block` und `y` entstehen im **selben** Audio-Callback und sind **immer gleich lang** (`y = anc_filter.run(x_block)`). Die beiden Akkumulator-Puffer laufen daher im Gleichschritt und werden im selben Callback voll.
- **Atomarer Enqueue:** `feed(x)` akkumuliert nur und *parkt* sein fertiges Segment; `feed_output(y)` schnürt das Paar und macht **einen** `put_nowait((in, out))`. Bei voller Queue wird **das Paar** verworfen → beide Panels verlieren exakt dieselbe Zeitscheibe, nie nur eines.
- Zwei getrennte Queues hätten genau diese Lücke: Der Consumer könnte zwischen den beiden `put`-Aufrufen drainieren, oder nur eine Queue läuft über → die Panels zeigen unterschiedliche Zeitfenster und der Vergleich lügt.
- Voraussetzung (in main.py ohnehin gegeben): `feed(x_block)` wird **vor** `feed_output(y)` aufgerufen.
- Randfall „Fenster wird geöffnet, während Audio läuft": `_running` kann zwischen `feed` und `feed_output` desselben Callbacks umschalten → die Indizes der beiden Puffer sind dann dauerhaft um **einen Block (512 Samples = 11,6 ms)** versetzt. Das ist < 1/10 Spalte (116 ms) und optisch unsichtbar; der Code fängt den Moment des ersten Übergangs mit einem Stille-Platzhalter ab (kein Crash, keine Drift darüber hinaus).

### 1.3 Was gleich bleibt

Threading-Modell, FFT-Parameter (`FFT_N=8192`, Hann, 5,38 Hz/Bin), HOP/N_COLS-Rechnung, `pcolormesh`+`set_array`-Pattern, kein pyplot, `put_nowait`-Regel, Tk-Objekte nur im Plot-Thread — alles unverändert aus dem ursprünglichen Plan übernommen. Neu sind nur: zweiter Akkumulator, Paar-Queue, zweites Panel, gemeinsame Colorbar, `constrained_layout`.

---

## 2. Neue `anc_projekt/spectrogram.py` — vollständiger Code (Datei komplett ersetzen)

```python
"""Echtzeit-Spektrogramm fuer RANC — Vor/Nach-Vergleich (Erweiterung #1).

Separates Fenster (eigener Daemon-Thread, eigene tk.Tk-Root) neben dem
FreeSimpleGUI-Hauptfenster. ZWEI Panels, 20-500 Hz, letzte 30 s, scrollend:
  links  "Eingang  [Mikrofon]": x_block  — was an Stoerschall ankommt
  rechts "Ausgang  [Box]":      y_block  — Anti-Signal, das RANC ausgibt
GEMEINSAME dB-Farbskala (identisches vmin/vmax, eine Colorbar) fuer
fairen Vergleich.

Lesart: Eine helle Linie LINKS, die RECHTS auf gleicher Frequenz ebenfalls
hell ist, bedeutet: RANC hat die Frequenz erfasst und arbeitet aktiv
dagegen (das Anti-Signal ENTHAELT die Zielfrequenz, invertierte Phase ist
im Betragsspektrum unsichtbar). Rechts dunkel = Gate zu / ausserhalb
ANC-Band / nicht konvergiert.

Thread-Modell:
  sounddevice-Thread
      -> feed(x_block):        Eingang in vorallokierten Puffer kopieren,
                               fertiges Segment wird nur GEPARKT.
      -> feed_output(y_block): Ausgang akkumulieren; wenn HOP voll, EIN
                               put_nowait() mit dem PAAR (in, out).
                               Nie blockierend — volle Queue verwirft das
                               Paar (beide Panels verlieren dieselbe
                               Zeitscheibe, nie nur eines).
  Plot-Thread (daemon)
      -> eigene tk.Tk-Root + FigureCanvasTkAgg; root.after()-Loop
         drainiert die Queue, berechnet je Paar ZWEI FFT-Spalten,
         scrollt beide Z-Arrays in-place, EIN draw_idle() pro Tick.

WICHTIG:
- feed() MUSS im Audio-Callback VOR feed_output() aufgerufen werden
  (main.py tut das; feed_output schnuert das Paar).
- KEIN pyplot (matplotlib.pyplot) in dieser Datei. pyplot haelt globalen
  Zustand (Gcf) und ist nicht threadsicher — der Visualizer nutzt pyplot
  bereits in einem eigenen Thread. Hier ausschliesslich die OO-API.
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
FFT_N = 8192

# GEMEINSAME Farbskala fuer BEIDE Panels — nie pro Panel autoskalieren!
DB_MIN, DB_MAX = -90.0, -20.0   # dBFS (plasma)
UPDATE_MS = 100                  # Tk-after-Intervall des Plot-Threads
QUEUE_MAX = 32                   # ~3.7 s Puffer; danach werden Paare verworfen

# Farben passend zum bestehenden Visualizer
_BG_FIG = "#1a1a2e"
_BG_AX = "#16213e"

# Platzhalter fuer den (harmlosen) Randfall, dass feed_output() ein Segment
# fertigstellt, bevor feed() je eines geliefert hat (Fenster mid-Stream
# geoeffnet). Wird nur gelesen, nie beschrieben -> darf geteilt werden.
_SILENCE = np.zeros(HOP, dtype=np.float32)


class SpectrogramWindow:
    """Scrollendes Vor/Nach-Spektrogramm (2 Panels) in eigenem Fenster/Thread."""

    def __init__(self):
        self._q = queue.Queue(maxsize=QUEUE_MAX)
        # Vorallokierte Sammel-Puffer (kein np.concatenate im Callback).
        # Nur der Audio-Thread schreibt hier.
        self._acc_in = np.zeros(HOP, dtype=np.float32)
        self._acc_out = np.zeros(HOP, dtype=np.float32)
        self._in_idx = 0
        self._out_idx = 0
        self._in_ready = None    # geparktes Eingangs-Segment (wartet aufs Paar)
        self._running = False
        self._thread = None
        self._reset_evt = threading.Event()

    # ── Producer-Seite: laeuft im sounddevice-Thread ──────────────────
    @staticmethod
    def _accumulate(acc, idx, block):
        """block ab idx in acc schreiben. -> (neuer_idx, fertiges_segment|None).

        Kosten: ein Slice-Copy; beim Umbruch zusaetzlich ein acc.copy()
        (Pflicht — acc wird sofort weiter beschrieben). Mikrosekunden.
        """
        n = len(block)
        end = idx + n
        if end < HOP:
            acc[idx:end] = block
            return end, None
        take = HOP - idx
        acc[idx:] = block[:take]
        seg = acc.copy()
        rest = n - take
        acc[:rest] = block[take:]
        return rest, seg

    def feed(self, block):
        """Eingangssignal (x_block). NIE blockierend, KEIN FFT, KEIN Enqueue —
        das fertige Segment wird geparkt, bis feed_output() das Paar schnuert."""
        if not self._running:
            return
        block = np.asarray(block, dtype=np.float32)
        if len(block) > HOP:                 # defensiv; bei BLOCK_SIZE<=HOP nie
            block = block[-HOP:]
        self._in_idx, seg = self._accumulate(self._acc_in, self._in_idx, block)
        if seg is not None:
            self._in_ready = seg

    def feed_output(self, block):
        """Anti-Signal (y_block). Schnuert das Paar (in, out) und enqueued es
        ATOMAR — beide Panels bekommen garantiert denselben Zeitabschnitt.
        Muss im Callback NACH feed() aufgerufen werden."""
        if not self._running:
            return
        block = np.asarray(block, dtype=np.float32)
        if len(block) > HOP:
            block = block[-HOP:]
        self._out_idx, seg = self._accumulate(self._acc_out, self._out_idx, block)
        if seg is not None:
            xin = self._in_ready if self._in_ready is not None else _SILENCE
            self._in_ready = None
            try:
                self._q.put_nowait((xin, seg))
            except queue.Full:
                pass                         # Paar verwerfen — nie blockieren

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
        """BEIDE Anzeigen leeren (z.B. bei neuem START). Threadsicher."""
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
        self._ring_in = np.zeros(FFT_N, dtype=np.float32)
        self._ring_out = np.zeros(FFT_N, dtype=np.float32)
        self._Z_in = np.full((n_freq, N_COLS), DB_MIN)
        self._Z_out = np.full((n_freq, N_COLS), DB_MIN)

        # Kanten-Arrays fuer shading="flat": jeweils N+1 Kanten
        x_edges = np.linspace(-N_COLS * HOP_S, 0.0, N_COLS + 1)
        y_edges = np.concatenate([f_bins - df / 2.0, [f_bins[-1] + df / 2.0]])

        # ── Tk + Figure (alles NUR in diesem Thread anfassen!) ────────
        self._root = tk.Tk()
        self._root.title("RANC — Spektrogramm Vor/Nach 20–500 Hz (30 s)")
        self._root.configure(bg=_BG_FIG)
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

        # constrained_layout statt tight_layout: tight_layout kann keine
        # Colorbar, die an MEHRERE Achsen gebunden ist.
        fig = Figure(figsize=(12.5, 4.6), dpi=100, facecolor=_BG_FIG,
                     constrained_layout=True)
        ax_in = fig.add_subplot(1, 2, 1)
        ax_out = fig.add_subplot(1, 2, 2, sharey=ax_in)

        def _style(ax, title):
            ax.set_facecolor(_BG_AX)
            ax.set_xlabel("Zeit (s)", color="white")
            # Font-Fallback fuer die Emoji-Glyphen (Windows: Segoe UI Emoji).
            # Rendert matplotlib ein Tofu-Kaestchen, Emoji einfach weglassen.
            ax.set_title(title, color="white",
                         fontfamily=["DejaVu Sans", "Segoe UI Emoji"])
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#444")
            ax.set_xlim(-TIME_SPAN_S, 0)
            ax.set_ylim(FREQ_MIN, FREQ_MAX)
            ax.set_xticks([-30, -20, -10, 0])
            ax.set_xticklabels(["-30 s", "-20 s", "-10 s", "jetzt"])
            # Referenzlinien: 50-Hz-Netzbrummen + ANC-Arbeitsband (beide Panels,
            # sonst hinkt der optische Vergleich)
            ax.axhline(50, color="#00e8e8", lw=0.7, ls="--", alpha=0.6)
            ax.axhline(config.FREQ_LOW, color="#00e872", lw=0.7, ls="--", alpha=0.5)
            ax.axhline(config.FREQ_HIGH, color="#00e872", lw=0.7, ls="--", alpha=0.5)

        _style(ax_in, "Eingang \U0001F3A4")    # 🎤
        _style(ax_out, "Ausgang \U0001F50A")   # 🔊
        ax_in.set_ylabel("Frequenz (Hz)", color="white")
        ax_out.tick_params(labelleft=False)    # geteilte Y-Achse, Labels nur links
        ax_in.text(-TIME_SPAN_S + 0.3, 54, "50 Hz Netz", color="#00e8e8",
                   fontsize=7, alpha=0.8)
        ax_in.text(-TIME_SPAN_S + 0.3, config.FREQ_HIGH + 8,
                   f"ANC-Band {config.FREQ_LOW}–{config.FREQ_HIGH} Hz",
                   color="#00e872", fontsize=7, alpha=0.7)

        # QuadMeshes EINMAL erzeugen, danach nur noch set_array() (Performance!).
        # GEMEINSAME Farbskala: identisches vmin/vmax fuer beide Panels.
        self._quad_in = ax_in.pcolormesh(
            x_edges, y_edges, self._Z_in,
            cmap="plasma", vmin=DB_MIN, vmax=DB_MAX, shading="flat")
        self._quad_out = ax_out.pcolormesh(
            x_edges, y_edges, self._Z_out,
            cmap="plasma", vmin=DB_MIN, vmax=DB_MAX, shading="flat")

        # EINE Colorbar fuer BEIDE Achsen — macht die gemeinsame Skala explizit.
        cbar = fig.colorbar(self._quad_out, ax=[ax_in, ax_out], pad=0.015)
        cbar.set_label("Pegel (dBFS)", color="white")
        cbar.ax.tick_params(colors="white")
        cbar.outline.set_edgecolor("#444")

        self._canvas = FigureCanvasTkAgg(fig, master=self._root)
        self._canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._canvas.draw()

        # Layout nach dem ersten Draw einfrieren: constrained_layout wuerde
        # sonst bei JEDEM draw_idle (alle 100 ms) neu rechnen — unnoetige CPU.
        try:
            fig.set_layout_engine("none")          # matplotlib >= 3.6
        except AttributeError:
            fig.set_constrained_layout(False)      # aeltere Versionen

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

    def _column(self, ring):
        """Eine Spektrogramm-Spalte aus dem uebergebenen Ring berechnen."""
        spec = np.abs(np.fft.rfft(ring * self._win))[self._mask]
        with np.errstate(divide="ignore"):
            db = 20.0 * np.log10(spec / self._win_scale + 1e-12)
        return np.clip(db, DB_MIN, DB_MAX)

    def _tick(self):
        """after()-Loop im Plot-Thread: Queue drainieren, BEIDE Z scrollen,
        EIN draw_idle() — egal wie viele Paare drainiert wurden."""
        if not self._running:
            try:
                self._root.destroy()    # stop() wurde von aussen gerufen
            except tk.TclError:
                pass
            return

        if self._reset_evt.is_set():
            self._reset_evt.clear()
            self._Z_in[:] = DB_MIN
            self._Z_out[:] = DB_MIN
            self._ring_in[:] = 0.0
            self._ring_out[:] = 0.0
            while True:                 # Queue leeren
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
            self._quad_in.set_array(self._Z_in.ravel())
            self._quad_out.set_array(self._Z_out.ravel())
            self._canvas.draw_idle()

        updated = False
        while True:
            try:
                chunk_in, chunk_out = self._q.get_nowait()   # Paar, je HOP Samples
            except queue.Empty:
                break
            # Beide Ring-Buffer in-place scrollen (ueberlappende FFT-Fenster)
            self._ring_in[:-HOP] = self._ring_in[HOP:]
            self._ring_in[-HOP:] = chunk_in
            self._ring_out[:-HOP] = self._ring_out[HOP:]
            self._ring_out[-HOP:] = chunk_out
            # Beide Spektrogramm-Matrizen in-place nach links scrollen
            self._Z_in[:, :-1] = self._Z_in[:, 1:]
            self._Z_in[:, -1] = self._column(self._ring_in)
            self._Z_out[:, :-1] = self._Z_out[:, 1:]
            self._Z_out[:, -1] = self._column(self._ring_out)
            updated = True

        if updated:
            self._quad_in.set_array(self._Z_in.ravel())
            self._quad_out.set_array(self._Z_out.ravel())
            self._canvas.draw_idle()

        self._root.after(UPDATE_MS, self._tick)
```

**Hinweise zum Code:**
- Die öffentliche API bleibt abwärtskompatibel: `feed()`, `start()`, `stop()`, `reset()` unverändert; neu ist nur `feed_output()`. Wird `feed_output()` nie aufgerufen (theoretischer Standalone-Betrieb), bleibt allerdings auch das linke Panel stehen, weil der Enqueue jetzt in `feed_output()` liegt — in RANC ist das irrelevant, da main.py beide Aufrufe direkt nacheinander macht.
- FFT-Last verdoppelt sich auf **2× rfft(8192) pro 116 ms** (~0,2 ms CPU) — weiterhin ausschließlich im Plot-Thread, vernachlässigbar.
- Queue-Speicher: 32 Paare × 2 × 5120 × 4 B ≈ 1,3 MB — unkritisch.

---

## 3. Änderungen in `main.py` — exakt EINE neue Zeile

Alles andere (Import Z. 27, Global Z. 36, `global`-Deklarationen Z. 150/462, Button Z. 331–333, Event-Handler Z. 937–941, `reset()` bei START Z. 592–593, Cleanup Z. 1024–1025) ist aus der Basis-Implementierung **bereits vorhanden und bleibt unverändert**.

### 3.1 Audio-Callback: `feed_output(y)` ergänzen (Zeilen 179–181)

Anker in `audio_callback()` — aktueller Stand:

```python
    # NEU: Spektrogramm fuettern — feed() blockiert nie, kein FFT hier
    if spectrogram is not None:
        spectrogram.feed(x_block)

    return y.astype(np.float32)
```

Ersetzen durch:

```python
    # Spektrogramm fuettern — feed()/feed_output() blockieren nie, kein FFT hier.
    # Reihenfolge wichtig: feed(x) VOR feed_output(y) — feed_output schnuert
    # das (Eingang, Ausgang)-Paar und enqueued es atomar.
    if spectrogram is not None:
        spectrogram.feed(x_block)
        spectrogram.feed_output(y)

    return y.astype(np.float32)
```

`y` stammt aus Zeile 160 (`y = anc_filter.run(x_block)`) und hat garantiert dieselbe Länge wie `x_block`; `feed_output()` konvertiert selbst nach float32. Es wird bewusst `y` (vor dem `astype` im return) gefüttert — inhaltlich identisch, kein zusätzliches Array.

Das war's. Keine weiteren main.py-Änderungen.

---

## 4. Pitfalls spezifisch für den Vor/Nach-Fall

| # | Pitfall | Lösung im Plan |
|---|---|---|
| 1 | **Gemeinsame Farbskala:** Zwei Colorbars oder gar Autoscaling (`pcolormesh` ohne vmin/vmax) würden pro Panel unterschiedliche Mappings erzeugen — „rechts schwächer" wäre dann ein Artefakt der Skala, nicht des Signals. | Beide QuadMeshes mit **denselben Konstanten** `DB_MIN`/`DB_MAX`; **eine** Colorbar via `fig.colorbar(quad, ax=[ax_in, ax_out])`. Nie `set_clim` nur auf einem Panel aufrufen. |
| 2 | **Sync der beiden Feeds:** Getrennte Queues können asymmetrisch überlaufen (Consumer drainiert zwischen den beiden `put`s) → Panels zeigen verschiedene Zeitfenster. | Eine Queue mit **Paar-Tupeln**; Enqueue ausschließlich in `feed_output()`; Drop verwirft immer das ganze Paar. Reihenfolge-Kontrakt `feed()` → `feed_output()` ist in main.py trivially erfüllt (direkt aufeinanderfolgende Zeilen im selben Callback). |
| 3 | **`tight_layout` + Multi-Axes-Colorbar:** `fig.tight_layout()` (wie im Ein-Panel-Code) kann eine an zwei Achsen gebundene Colorbar nicht layouten → Überlappung/Warnung. | `Figure(..., constrained_layout=True)`. Da constrained layout bei **jedem** Draw neu rechnet (alle 100 ms unnötige CPU), wird es nach dem ersten `canvas.draw()` eingefroren (`set_layout_engine("none")`, Fallback `set_constrained_layout(False)`). |
| 4 | **Zwei-Subplot-Update-Performance:** Verdopplung der Quads (~46 000) und zwei `set_array`-Aufrufe. Falsch wäre: zwei `draw_idle()` (je Panel) oder gar Figure-Rebuild. | Weiterhin **ein** `draw_idle()` pro Tick — Agg rendert beide Panels in einem Durchgang. QuadMeshes werden nie neu erzeugt. Gemessen bleibt das im einstelligen ms-Bereich pro Frame. |
| 5 | **Fehlinterpretation des rechten Panels** (siehe Abschnitt 0): „Linie rechts weg = RANC unterdrückt" ist falsch herum — rechts ist das Anti-Signal, nicht das Residuum. | Titel sagen ehrlich „Eingang/Ausgang" (nicht „Vorher/Nachher-Dämpfung"); Lesart im Docstring + Testanweisung dokumentiert. Für echtes Residuum bräuchte es ein Fehler-Mikrofon. |
| 6 | **Gate-Effekt:** Unterhalb `GATE_THRESHOLD_DBFS` liefert die Engine `y ≈ 0` → rechtes Panel schlagartig dunkel, obwohl links Signal sichtbar ist. Sieht aus wie ein Feed-Bug. | Erwartetes Verhalten, in der Testanweisung als Testfall aufgeführt (5.3 Schritt 4). |
| 7 | **Emoji in matplotlib-Titeln:** DejaVu Sans (mpl-Default) hat keine Emoji-Glyphen → Tofu-Kästchen. | `fontfamily=["DejaVu Sans", "Segoe UI Emoji"]` (Font-Fallback, mpl ≥ 3.7 rendert gemischt; Windows 11 hat Segoe UI Emoji immer). Erscheint trotzdem ein Kästchen: Emoji aus den zwei `_style(...)`-Aufrufen entfernen — kein weiterer Codepfad betroffen. |
| 8 | **Mid-Stream-Öffnen:** `_running` wird zwischen `feed` und `feed_output` desselben Callbacks True → Puffer-Indizes dauerhaft um 1 Block (11,6 ms) versetzt; erster Ausgangs-Push hat kein geparktes Eingangs-Segment. | `_SILENCE`-Platzhalter für den ersten Push; konstanter Versatz ≤ 1 Block = < 1/10 Spaltenbreite → unsichtbar, driftet nicht. |
| 9 | **Reset nur halb:** `reset()` das nur ein Panel leert, erzeugt scheinbare Historien-Unterschiede. | `_tick()` leert bei Reset **beide** Z-Arrays, **beide** Ringe und die (Paar-)Queue in einem Zug. |
| 10 | **`y`-Referenz aus dem Callback behalten:** Der von `anc_filter.run()` gelieferte Speicher könnte wiederverwendet werden. | Wie beim Eingang: `feed_output()` kopiert sofort in `_acc_out` (Slice-Copy); in die Queue geht nur `acc.copy()`, nie die Callback-Referenz. |
| 11 | **Fensterbreite:** 12,5" × 100 dpi = 1250 px + Tk-Rahmen — auf kleinen Displays zu breit. | Bei Bedarf `figsize=(11.0, 4.2)` — reine Konstante, keine Logikänderung. |

---

## 5. Testanweisung

### 5.1 Statischer Check

```powershell
cd C:\Users\mathi\Projekte\RANC\anc_projekt
python -c "import spectrogram; print(spectrogram.HOP, spectrogram.N_COLS)"
python -c "from spectrogram import SpectrogramWindow; s=SpectrogramWindow(); assert hasattr(s,'feed_output'); print('OK')"
```
Erwartet: `5120 258` und `OK`, keine Import-Fehler.

### 5.2 Fenster ohne Audio

1. `python main.py` starten, Button **Spektrogramm** klicken.
2. Erwartung: **ein** Fenster, **zwei** Panels nebeneinander, Titel „Eingang 🎤" / „Ausgang 🔊" (bzw. ohne Emoji, falls Tofu — siehe Pitfall 7), **eine** Colorbar rechts, geteilte Y-Achse (Labels nur links), Referenzlinien 50 Hz + ANC-Band **in beiden Panels**, beide komplett dunkelviolett.
3. Haupt-GUI bleibt voll bedienbar, kein Freeze.

### 5.3 Live-Signal (Kernfälle des Vor/Nach-Vergleichs)

1. **START** (MME-Geräte 1/3 wie gehabt), Mic-Gain 8x.
2. **Sync-Test (wichtigster neuer Test):** Kräftig neben dem Mikro auf den Tisch klopfen. Erwartung: vertikaler heller Streifen erscheint **in beiden Panels in derselben Spalte** (gleiche X-Position, pixelgenau). Versetzt er sich sichtbar → Paar-Queue/Reihenfolge `feed`→`feed_output` prüfen.
3. **50-Hz-Dauerton** über externe Quelle (Handy-Lautsprecher o.ä., NICHT über Device 3, sonst Feedback-Schleife mit dem Anti-Signal):
   ```powershell
   python -c "import numpy as np, sounddevice as sd; t=np.linspace(0,10,441000,False); sd.play((0.3*np.sin(2*np.pi*50*t)).astype('float32'),44100); sd.wait()"
   ```
   Erwartung links: helle 50-Hz-Linie. Erwartung rechts: nach der Lernphase erscheint **ebenfalls eine 50-Hz-Linie** — das ist das Anti-Signal und heißt „RANC arbeitet dagegen" (siehe Abschnitt 0, KEIN Bug). Konvergenz-Anzeige im Hauptfenster sollte parallel steigen.
4. **Gate-Test:** Raum still werden lassen (Eingang unter Gate-Schwelle, Hauptfenster-Volume-Graph unter der Gate-Linie). Erwartung: links Restrauschen sichtbar, **rechts wird dunkel** (Engine gibt y≈0 aus). Erwartetes Verhalten, kein Feed-Bug.
5. **Band-Test:** 440-Hz-Ton-Test-Button drücken → links außerhalb der Anzeige (>500 Hz nicht sichtbar), rechts darf **nichts** erscheinen (440 Hz liegt außerhalb des 20–200-Hz-Bandpasses der Engine). Alternativ 300 Hz abspielen: links sichtbar, rechts dunkel — Frequenz außerhalb ANC-Band wird ignoriert. Genau dafür ist der Vergleich da.
6. **Farbskalen-Fairness:** Gleiches Signal (Klopfer) muss in beiden Panels bei gleichem dBFS-Pegel die **gleiche Farbe** ergeben (eine Colorbar, gleiche vmin/vmax).

### 5.4 Stabilität / Nebenwirkungen

1. **Kein Audio-Dropout:** Latenz-Anzeige im Hauptfenster darf nicht ansteigen, kein Knacken auf der Ortizan-Box.
2. **Fenster-Drag 5 s:** ANC läuft hörbar weiter; danach füllen sich **beide** Panels synchron weiter (kleiner gemeinsamer Zeitsprung OK — Paare wurden gemeinsam verworfen).
3. **STOP → START:** `reset()` leert **beide** Panels gleichzeitig.
4. **Schließen/Wiederöffnen:** X-Button → Fenster zu, Haupt-GUI läuft; erneut öffnen → frisches, leeres Doppel-Panel.
5. **Alle drei Fenster parallel** (Haupt-GUI + Spektrum-Fenster + Spektrogramm) 2 Minuten: keine `TclError`/`RuntimeError` in der Konsole.
6. **CPU:** Task-Manager — Mehrverbrauch gegenüber Ein-Panel-Version wenige Prozentpunkte (2. FFT + doppeltes QuadMesh, ein gemeinsamer Redraw).
7. **Programm-Ende:** Hauptfenster schließen → Prozess terminiert vollständig, kein Zombie-Python.

### 5.5 Erwartete Kennwerte

| Größe | Wert |
|---|---|
| Spaltenrate | 1 Paar-Spalte / 116,1 ms (beide Panels synchron) |
| Spalten gesamt | 258 ≈ 30 s |
| FFT pro Spalte | 2 × rfft(8192) ≈ 0,2 ms (Plot-Thread) |
| Farbskala | −90 … −20 dBFS, plasma, EINE Colorbar für beide Panels |
| Queue | 32 Paare ≈ 3,7 s ≈ 1,3 MB |
| Max. Panel-Versatz | ≤ 1 Block = 11,6 ms (nur bei Mid-Stream-Öffnen; < 1/10 Spalte) |
| main.py-Diff | +1 Zeile (`spectrogram.feed_output(y)`), +Kommentar |
