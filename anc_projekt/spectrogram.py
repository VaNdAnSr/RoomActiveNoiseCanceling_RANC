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

# ── Parameter ─────────────────────────────────────────────────────────
FREQ_MIN = 20.0          # Hz, untere Anzeigegrenze
FREQ_MAX = 500.0         # Hz, obere Anzeigegrenze — Fokus auf ANC-relevanten Bereich (20-500 Hz)
TIME_SPAN_S = 30.0       # Sekunden Historie

BLOCKS_PER_COLUMN = 10   # Buendelung: 10 Audio-Bloecke -> 1 Spalte
HOP = BLOCKS_PER_COLUMN * config.BLOCK_SIZE          # 5120 Samples ~ 116 ms
HOP_S = HOP / config.SAMPLE_RATE
N_COLS = int(round(TIME_SPAN_S / HOP_S))             # ~258 Spalten

# FFT_N > HOP -> ueberlappende Fenster, kein Sample faellt in eine Luecke.
FFT_N = 16384   # 8192 → 16384: 2x bessere Freq-Aufloesung (2.69 Hz/Bin statt 5.38)
                # fuer den 20-200 Hz ANC-Bereich: ~67 Bins statt ~33 — deutlich detaillierter

# GEMEINSAME Farbskala fuer BEIDE Panels — nie pro Panel autoskalieren!
DB_MIN, DB_MAX = -90.0, -20.0   # dBFS (plasma)
UPDATE_MS = 100                  # Tk-after-Intervall des Plot-Threads
QUEUE_MAX = 32                   # ~3.7 s Puffer; danach werden Paare verworfen

# ── Notch-Filter (Erweiterung #2) ─────────────────────────────────────
NOTCH_MAX    = 3       # max. gleichzeitige Notches (aeltester fliegt raus)
NOTCH_TOL_HZ = 8.0     # Klick-Toleranz: Klick nahe einer Linie = Entfernen
_NOTCH_COLOR = "#ff3050"

# ── Peak-Marker (Erweiterung #3) ──────────────────────────────────────
PEAK_COUNT          = 3                              # max. markierte Peaks
PEAK_AVG_S          = 2.0                            # Mittelungsfenster (s)
PEAK_AVG_COLS       = max(1, int(round(PEAK_AVG_S / HOP_S)))   # ~17 Spalten
PEAK_UPDATE_TICKS   = 10                             # nur jeden 10. Daten-Tick (~1 s)
PEAK_MIN_DIST_HZ    = 10.0                           # Mindestabstand zwischen Peaks
PEAK_NOTCH_EXCL_HZ  = NOTCH_TOL_HZ                  # +-8 Hz um Notches: nicht markieren
PEAK_MIN_DB         = -85.0                          # unter dieser Schwelle: kein Marker
PEAK_LABEL_GAP_HZ   = 14.0                           # min. vertikaler Label-Abstand
_PEAK_COLOR         = "#ffe08a"                      # hellgelb -- Kontrast zu Notch-Rot

# ── Auto-Notch-Vorschlag (Erweiterung #4) ─────────────────────────────
PERSIST_TOP_N          = 5       # Frequenz muss unter den Top-5 Peaks der Spalte sein
PERSIST_FRAC           = 0.80    # ... in mind. 80 % der letzten 30 s (aller N_COLS Spalten)
PERSIST_MIN_DB_ABOVE   = 6.0     # ... und mind. 6 dB ueber dem Spalten-Median (Rauschboden)
SUGGEST_COOLDOWN_S     = 30.0    # max. 1 Vorschlag alle 30 s (kein Spam)
SUGGEST_DECLINE_MUTE_S = 300.0   # abgelehnte Frequenz 5 min nicht erneut vorschlagen
SUGGEST_PENDING_MAX_S  = 120.0   # Failsafe: haengendes Pending-Flag nach 2 min loesen
SUGGEST_TOL_HZ         = NOTCH_TOL_HZ   # Mindestabstand zu Notches / abgelehnten Freqs

# ── Adaptive Notch (Erweiterung #7) ───────────────────────────────────
# Checkbox im Hauptfenster: persistente Linien (Erkennung aus Erw. #4)
# werden OHNE Popup automatisch genotcht, driftende Linien nachgefuehrt,
# verschwundene nach Hysterese freigegeben. Aller Zustand + Logik lebt
# im Plot-Thread; der Toggle ist ein GIL-atomares bool.
ADAPT_ASSOC_HZ     = NOTCH_TOL_HZ  # Kandidat<->Notch: "noch dieselbe Linie"
ADAPT_RETUNE_HZ    = 1.0    # Drift-Schwelle fuers Nachfuehren. BEWUSST NICHT
                            # NOTCH_TOL_HZ (8 Hz): der iirnotch (Q=30) hat bei
                            # 50 Hz nur ~1.7 Hz Bandbreite — 8 Hz Drift laege
                            # laengst ausserhalb des Notches.
ADAPT_RETUNE_TICKS = 3      # Drift muss ~3 Checks (~3 s) stabil sein — kein
                            # Nachjittern auf Parabel-Interpolations-Rauschen
ADAPT_HOLD_S       = 15.0   # Hysterese: Linie muss >= 15 s nicht mehr
                            # persistent sein, bevor der Notch faellt
_ADAPT_COLOR       = "#ff9030"   # orange — adaptive Notches vs. manuelle (rot)

# ── Lernmodus (Erweiterung #8) ────────────────────────────────────────
# Button im Hauptfenster: Gegenschall stumm (Mute passiert in main.py),
# hier laeuft NUR die Analyse — Kandidaten aus _persistent_candidates()
# werden ueber die gesamte Lerndauer in Frequenz-Cluster akkumuliert,
# am Ende ersetzen die Top-NOTCH_MAX (nach Lautstaerke) den Notch-Satz.
# Zustand + Logik leben im Plot-Thread; GUI-Thread setzt nur Events.

# Farben passend zum bestehenden Visualizer
_BG_FIG = "#1a1a2e"
_BG_AX = "#16213e"

# Platzhalter fuer den (harmlosen) Randfall, dass feed_output() ein Segment
# fertigstellt, bevor feed() je eines geliefert hat (Fenster mid-Stream
# geoeffnet). Wird nur gelesen, nie beschrieben -> darf geteilt werden.
_SILENCE = np.zeros(HOP, dtype=np.float32)


class SpectrogramWindow:
    """Scrollendes Vor/Nach-Spektrogramm (2 Panels) in eigenem Fenster/Thread."""

    def __init__(self, on_notch_change=None, on_auto_suggest=None, on_saved=None,
                 on_learn_progress=None, on_learn_done=None,
                 initial_notches=None):
        self._initial_notches = list(initial_notches or [])  # #11: Persistenz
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
        # Notch-Filter (Erweiterung #2): Frequenzliste lebt in der Instanz —
        # ueberlebt Fenster-Schliessen/Neuoeffnen und STOP/START.
        # Geschrieben wird sie NUR im Plot-Thread (Klick-Handler).
        self.on_notch_change = on_notch_change  # callback(list[float]) — laeuft im Plot-Thread!
        self._notch_freqs = []                  # Insertion-Reihenfolge = Alter
        self._notch_artists = {}                # freq -> [line_in, line_out, text]
        # Peak-Marker (Erweiterung #3): Artist-Slots werden in _run() erzeugt
        # (Figure existiert erst dort); der Tick-Zaehler lebt hier.
        self._peak_tick = 0
        self._peak_lines = []
        self._peak_texts = []
        # Auto-Notch-Vorschlag (Erweiterung #4).
        # on_auto_suggest(freq_hz, seconds) laeuft im PLOT-Thread — der
        # Callback darf NUR window.write_event_value() aufrufen, nie sg.popup!
        self.on_auto_suggest = on_auto_suggest
        self._notch_add_q = queue.Queue()   # GUI-Thread -> Plot-Thread: "Ja"-Notches
        self._data_cols = 0                 # echte Daten-Spalten seit Reset (Guard)
        self._last_suggest_t = -1e9         # monotonic des letzten Vorschlags
        self._suggest_pending = False       # Popup offen -> keine neue Meldung
        self._suggest_pending_t = 0.0
        self._declined = {}                 # freq -> monotonic der Ablehnung
        # Adaptive Notch (Erweiterung #7). _adaptive schreibt NUR der
        # GUI-MAIN-Thread (set_adaptive: bool-Assignment, GIL-atomar),
        # der Plot-Thread liest es 1x pro Persistenz-Check.
        # _adaptive_tracks schreibt AUSSCHLIESSLICH der Plot-Thread —
        # nur adaptiv gesetzte Notches stehen drin, manuelle NIE.
        self._adaptive = False
        self._adaptive_was_on = False    # AUS->AN-Flanke (nur Plot-Thread)
        self._adaptive_tracks = {}       # freq -> {"last_seen": float, "drift_n": int}
        # Frequenz-Gate (Erweiterung #5): aktives ANC-Band. set_band() laeuft
        # im GUI-MAIN-Thread und macht NUR ein Tuple-Assignment (GIL-atomar)
        # + Event; die Linien-Artists fasst ausschliesslich der Plot-Thread
        # an (_run() beim Aufbau, _tick() beim Update).
        self._band = (float(config.FREQ_LOW), float(config.FREQ_HIGH))
        self._band_dirty = threading.Event()
        self._band_lines = []      # [lo_in, hi_in, lo_out, hi_out] — gerade Indizes = low
        self._band_label = None

        # Session-Recording (Erweiterung #6): PNG-Export.
        # on_saved(msg, ok) laeuft im PLOT-Thread — der Callback darf NUR
        # window.write_event_value() aufrufen, nie sg.popup!
        # savefig() laeuft AUSSCHLIESSLICH im Plot-Thread (Button-Callback
        # und _tick teilen sich den mainloop -> kein Race mit draw_idle).
        self.on_saved = on_saved
        self._save_req = threading.Event()   # GUI-MAIN-Thread -> Plot-Thread
        self._autosave_enabled = False       # ueberlebt Fenster-Reopen
        self._last_autosave = 0.0            # time.monotonic()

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

    def suggestion_result(self, freq, accepted):
        """Antwort des Nutzers auf einen Auto-Notch-Vorschlag (Erweiterung #4).
        Laeuft im GUI-MAIN-Thread. Threadsicher:
          - accepted: Frequenz via Queue an den Plot-Thread (der als einziger
            _notch_freqs/Artists anfassen darf). Ist das Fenster geschlossen
            (kein Plot-Thread), wird die Liste direkt mutiert — racefrei,
            weil dann niemand sonst schreibt; _run() zeichnet beim Reopen neu.
          - declined: nur Dict-Write (GIL-atomar), Plot-Thread liest.
        """
        self._suggest_pending = False
        f = round(float(freq), 1)
        if accepted:
            if self._running:
                self._notch_add_q.put(f)
            else:
                self._add_notch_direct(f)
        else:
            self._declined[f] = time.monotonic()

    def set_adaptive(self, enabled):
        """Erweiterung #7: Adaptive-Notch-Modus an/aus (GUI-MAIN-Thread).
        Threadsicher ohne Lock: bool-Assignment ist GIL-atomar; der
        Plot-Thread pollt das Flag ~1x/s. AUS stoppt nur die Automatik —
        bereits gesetzte adaptive Notches BLEIBEN (Entfernen per Klick)."""
        self._adaptive = bool(enabled)

    def is_open(self):
        """True solange der Plot-Thread laeuft (Fenster offen)."""
        return self._running

    def dismiss_suggestion(self):
        """Erweiterung #7: pending #4-Vorschlag verwerfen OHNE den
        5-min-Decline-Mute (GUI-MAIN-Thread; bool-Write GIL-atomar).
        Noetig fuer die Race: Vorschlag-Event unterwegs, waehrend der
        Nutzer den Adaptiv-Modus einschaltet."""
        self._suggest_pending = False

    def set_band(self, low, high):
        """Erweiterung #5: aktive ANC-Bandgrenzen setzen (GUI-MAIN-Thread).
        Threadsicher ohne Lock: Tuple-Assignment + Event. Ist das Fenster
        geschlossen, zeichnet _run() beim naechsten Oeffnen direkt das
        aktuelle Band (liest self._band beim Artist-Aufbau)."""
        self._band = (float(low), float(high))
        self._band_dirty.set()

    def request_save(self):
        """PNG-Export vom GUI-MAIN-Thread anstossen (Hauptfenster-Button).
        Threadsicher: nur Event setzen — savefig() laeuft ausschliesslich
        im Plot-Thread (_tick drainiert). -> False wenn Fenster geschlossen."""
        if not self._running:
            return False
        self._save_req.set()
        return True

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

    def _add_notch_direct(self, f):
        """NUR aufrufen, wenn der Plot-Thread NICHT laeuft (Fenster zu).
        Keine Artists anfassen — die existieren ohne Fenster nicht."""
        if any(abs(nf - f) <= NOTCH_TOL_HZ for nf in self._notch_freqs):
            return
        if len(self._notch_freqs) >= NOTCH_MAX:
            self._notch_freqs.pop(0)
        self._notch_freqs.append(f)
        self._notify_notch_change("auto")

    # ── Consumer-Seite: eigener Daemon-Thread ─────────────────────────
    def _run(self):
        self._save_req.clear()   # stale Request aus geschlossener Session verwerfen
        # Lernmodus (Erweiterung #8): stale Zustand aus geschlossener
        # Session verwerfen — eine Lernphase ueberlebt das Fenster nicht.
        self._learn_start_evt.clear()
        self._learn_cancel_evt.clear()
        self._learn_running = False
        # Frequenzachse / Maske
        freqs = np.fft.rfftfreq(FFT_N, d=1.0 / config.SAMPLE_RATE)
        mask = (freqs >= FREQ_MIN) & (freqs <= FREQ_MAX)
        f_bins = freqs[mask]
        n_freq = len(f_bins)
        df = f_bins[1] - f_bins[0]
        self._f_bins = f_bins        # Peak-Marker braucht die Frequenzachse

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
        # Review 2026-07-17: Titel aus den Konstanten — war auf "20-500 Hz"
        # hardcodiert, obwohl FREQ_MAX inzwischen 4000 Hz ist.
        self._root.title("RANC — Spektrogramm Vor/Nach %.0f–%.0f Hz (%.0f s)"
                         % (FREQ_MIN, FREQ_MAX, TIME_SPAN_S))
        self._root.configure(bg=_BG_FIG)
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

        # constrained_layout statt tight_layout: tight_layout kann keine
        # Colorbar, die an MEHRERE Achsen gebunden ist.
        fig = Figure(figsize=(14.0, 5.8), dpi=100, facecolor=_BG_FIG,
                     constrained_layout=True)
        self._fig = fig          # Erweiterung #6: savefig braucht die Referenz
        ax_in = fig.add_subplot(1, 2, 1)
        ax_out = fig.add_subplot(1, 2, 2, sharey=ax_in)
        self._ax_in, self._ax_out = ax_in, ax_out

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
            # Logarithmische Y-Achse: gibt dem 20-200 Hz ANC-Band deutlich
            # mehr visuelle Hoehe als eine lineare Skala. set_ylim NACH
            # set_yscale setzen, sonst ignoriert matplotlib die Grenzen.
            ax.set_yscale('log')
            ax.set_ylim(FREQ_MIN, FREQ_MAX)
            ax.set_yticks([20, 30, 50, 80, 100, 150, 200, 300, 500])
            ax.set_yticklabels(['20', '30', '50', '80', '100', '150', '200', '300', '500'],
                               color='white', fontsize=8)
            ax.set_xticks([-30, -20, -10, 0])
            ax.set_xticklabels(["-30 s", "-20 s", "-10 s", "jetzt"])
            # Referenzlinie 50-Hz-Netzbrummen. Die ANC-Band-Linien sind KEINE
            # statischen Artists mehr — Erweiterung #5 zeichnet sie updatebar
            # nach den _style()-Aufrufen (s. unten).
            ax.axhline(50, color="#00e8e8", lw=0.7, ls="--", alpha=0.6)

        _style(ax_in, "Eingang \U0001F3A4")    # Mikrofon-Emoji
        _style(ax_out, "Ausgang \U0001F50A")   # Lautsprecher-Emoji
        ax_in.set_ylabel("Frequenz (Hz)", color="white")
        ax_out.tick_params(labelleft=False)    # geteilte Y-Achse, Labels nur links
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

        # QuadMeshes EINMAL erzeugen, danach nur noch set_array() (Performance!).
        # GEMEINSAME Farbskala: identisches vmin/vmax fuer beide Panels.
        self._quad_in = ax_in.pcolormesh(
            x_edges, y_edges, self._Z_in,
            cmap="plasma", vmin=DB_MIN, vmax=DB_MAX, shading="flat")
        self._quad_out = ax_out.pcolormesh(
            x_edges, y_edges, self._Z_out,
            cmap="plasma", vmin=DB_MIN, vmax=DB_MAX, shading="flat")

        # EINE Colorbar fuer BEIDE Achsen -- gemeinsame Skala explizit machen.
        cbar = fig.colorbar(self._quad_out, ax=[ax_in, ax_out], pad=0.015)
        cbar.set_label("Pegel (dBFS)", color="white")
        cbar.ax.tick_params(colors="white")
        cbar.outline.set_edgecolor("#444")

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

        # Erweiterung #11: gespeicherte Notches VOR dem Artist-Redraw in die
        # Freq-Liste uebernehmen — sonst bekaemen sie beim ersten Oeffnen
        # keine Linien (unsichtbar, aber aktiv). _add_notch_direct ist hier
        # sicher: Plot-Thread, Artists werden erst unten gezeichnet.
        for f in self._initial_notches:
            self._add_notch_direct(f)
        self._initial_notches = []      # nur einmal beim ersten Oeffnen laden

        # Notch-Linien aus frueherer Session neu zeichnen (Fenster-Reopen —
        # _run() erzeugt Figure/Achsen jedes Mal neu, die Freq-Liste bleibt).
        self._notch_artists = {}
        for f in list(self._notch_freqs):
            self._draw_notch(f, adaptive=(f in self._adaptive_tracks))

        # Peak-Marker (Erweiterung #3): 3 feste Line+Text-Slots, unsichtbar
        # angelegt -- danach NIE neue Artists, nur set_ydata/set_text/set_visible.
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
        self._data_cols = 0     # Z frisch alloziert -> Persistenz-Historie leer

        # Klick-Handler: Frequenz im linken Panel anklicken -> Notch togglen.
        # Der mpl-Event feuert im Tk-mainloop DIESES Threads (Plot-Thread).
        self._canvas.mpl_connect("button_press_event", self._on_click)

        self._canvas.draw()

        # Layout nach erstem Draw einfrieren: constrained_layout wuerde
        # sonst bei JEDEM draw_idle (alle 100 ms) neu rechnen -- unnoetige CPU.
        try:
            fig.set_layout_engine("none")          # matplotlib >= 3.6
        except AttributeError:
            fig.set_constrained_layout(False)      # aeltere Versionen

        self._root.after(UPDATE_MS, self._tick)
        try:
            self._root.mainloop()       # blockiert bis _on_close/stop
        except Exception:
            try:
                import traceback as _tb
                _log = os.path.join(os.path.dirname(__file__), "spectro_errors.log")
                with open(_log, "a", encoding="utf-8") as _f:
                    _f.write(f"{datetime.now().isoformat()} [MAINLOOP]\n{_tb.format_exc()}\n")
            except Exception:
                pass
        self._running = False

    def _on_close(self):
        """WM_DELETE_WINDOW -- laeuft im Plot-Thread, darf destroy() rufen."""
        self._running = False
        try:
            self._root.destroy()
        except tk.TclError:
            pass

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

    # ── Notch-Filter: Klick-Interaktion (alles im Plot-Thread) ────────
    def _draw_notch(self, f, adaptive=False):
        color = _ADAPT_COLOR if adaptive else _NOTCH_COLOR
        label = ("Auto-Notch %.0f Hz" if adaptive else "Notch %.0f Hz") % f
        line_in = self._ax_in.axhline(f, color=color, lw=1.4, alpha=0.9)
        line_out = self._ax_out.axhline(f, color=color, lw=1.4,
                                        alpha=0.9, ls="--")
        txt = self._ax_in.text(-TIME_SPAN_S + 0.3, min(f + 6.0, FREQ_MAX - 14.0),
                               label, color=color, fontsize=7, alpha=0.9)
        self._notch_artists[f] = [line_in, line_out, txt]

    def _erase_notch(self, f):
        for art in self._notch_artists.pop(f, []):
            try:
                art.remove()
            except (ValueError, NotImplementedError):
                pass

    def _notify_notch_change(self, source="click"):
        """source (Erw. #13): click | auto | adaptive | learn — wird bis in
        die ranc_events.csv durchgereicht (NOTCH_ADD/REMOVE-Quelle)."""
        if self.on_notch_change is None:
            return
        try:
            self.on_notch_change(list(self._notch_freqs), source)
        except Exception:
            pass   # Callback-Fehler duerfen den Plot-Thread nie killen

    def _on_click(self, ev):
        """matplotlib button_press_event. NUR linkes Panel ("Eingang"),
        nur Linksklick. ev.ydata ist bereits die Frequenz in Hz
        (Daten-Koordinaten) — KEINE Pixel-Umrechnung noetig."""
        if ev.inaxes is not getattr(self, "_ax_in", None):
            return                       # rechtes Panel, Colorbar oder Rand
        if ev.ydata is None or ev.button != 1:
            return
        f = float(np.clip(ev.ydata, FREQ_MIN + 2.0, FREQ_MAX - 2.0))

        # Toggle: Klick nahe einer bestehenden Linie -> Notch entfernen
        hit = next((nf for nf in self._notch_freqs
                    if abs(nf - f) <= NOTCH_TOL_HZ), None)
        if hit is not None:
            self._notch_freqs.remove(hit)
            self._erase_notch(hit)
            # Erweiterung #7: adaptiven Notch manuell entfernt -> Track weg
            # + 5-min-Sperre (_declined), sonst setzt die Automatik ihn
            # beim naechsten Check (~1 s) sofort wieder.
            if self._adaptive_tracks.pop(hit, None) is not None:
                self._declined[hit] = time.monotonic()
        else:
            f = round(f, 1)
            if len(self._notch_freqs) >= NOTCH_MAX:
                oldest = self._notch_freqs.pop(0)    # aeltesten ersetzen
                self._erase_notch(oldest)
            self._notch_freqs.append(f)
            self._draw_notch(f)

        self._update_peaks()      # Notch geaendert -> Peak-Ausschluss sofort anwenden
        self._canvas.draw_idle()
        self._notify_notch_change("click")

    def _apply_notch_add(self, f, adaptive=False):
        """Notch setzen — Erw. #4 (bestaetigter Vorschlag, adaptive=False)
        und Erw. #7 (adaptive=True). NUR im Plot-Thread.
        adaptive=True: verdraengt NIE einen bestehenden (evtl. manuellen)
        Notch — bei vollem Satz passiert nichts; zusaetzlich wird der
        Notch als adaptiver Track registriert (Drift + Hysterese)."""
        f = round(float(np.clip(f, FREQ_MIN + 2.0, FREQ_MAX - 2.0)), 1)
        if any(abs(nf - f) <= NOTCH_TOL_HZ for nf in self._notch_freqs):
            return                          # existiert inzwischen schon
        if len(self._notch_freqs) >= NOTCH_MAX:
            if adaptive:
                return                      # max-3: adaptiv verdraengt NIE
            oldest = self._notch_freqs.pop(0)
            self._erase_notch(oldest)
            self._adaptive_tracks.pop(oldest, None)   # Track ggf. mit raus
        self._notch_freqs.append(f)
        if adaptive:
            self._adaptive_tracks[f] = {"last_seen": time.monotonic(),
                                        "drift_n": 0}
        self._draw_notch(f, adaptive=adaptive)
        self._update_peaks()
        self._canvas.draw_idle()
        self._notify_notch_change("adaptive" if adaptive else "auto")

    # ── Peak-Marker (Erweiterung #3) — alles im Plot-Thread ──────────
    def _update_peaks(self):
        """Die PEAK_COUNT dominantesten Frequenzen im EINGANG markieren.
        Mittelung ueber die letzten PEAK_AVG_COLS Spalten von Z_in (~2 s).
        Recycelt die festen Artist-Slots -- erzeugt NIE neue Artists."""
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
        # oben deckeln, ggf. zurueckschieben) -- verhindert Label-Overlap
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

    # ── Auto-Notch-Vorschlag (Erweiterung #4) — alles im Plot-Thread ─────
    def _refine_freq(self, idx, avg_db):
        """Parabel-Interpolation um den Peak-Bin. FFT-Bins sind ~5.4 Hz
        breit, der Notch (Q=30) bei 50 Hz aber nur ~1.7 Hz — ohne
        Interpolation kann der Notch die echte Linie (z.B. 50.0 Hz zwischen
        Bin 48.4 und 53.8) komplett verfehlen."""
        if idx <= 0 or idx >= len(self._f_bins) - 1:
            return float(self._f_bins[idx])
        l, c, r = float(avg_db[idx - 1]), float(avg_db[idx]), float(avg_db[idx + 1])
        denom = l - 2.0 * c + r
        if abs(denom) < 1e-9:
            return float(self._f_bins[idx])
        delta = float(np.clip(0.5 * (l - r) / denom, -0.5, 0.5))
        df = self._f_bins[1] - self._f_bins[0]
        return float(self._f_bins[idx] + delta * df)

    def _persistent_candidates(self):
        """Gemeinsamer Erkennungskern fuer Erw. #4 (Popup) und #7 (adaptiv).
        NUR im Plot-Thread. -> Liste [(bin_idx, f_verfeinert, frac)],
        lauteste zuerst; [] solange keine vollen 30 s Historie da sind.
        Kosten: Median + Partition ueber ~89x258 floats — << 1 ms, ~1x/s."""
        if self._data_cols < N_COLS:            # noch keine vollen 30 s Daten
            return []
        Z = self._Z_in                           # (n_freq, N_COLS)
        # Kriterium 1: mind. 6 dB ueber dem Median-Rauschboden der Spalte
        med = np.median(Z, axis=0)
        loud = Z >= (med[None, :] + PERSIST_MIN_DB_ABOVE)
        # Kriterium 2: unter den Top-5 Peaks der Spalte
        kth = np.partition(Z, -PERSIST_TOP_N, axis=0)[-PERSIST_TOP_N, :]
        hit = loud & (Z >= kth[None, :])
        # +-1-Bin-Dilatation: stabile Linie darf zwischen Nachbar-Bins
        # (~5.4 Hz) wackeln, ohne die 80%-Persistenz zu reissen.
        hit_d = hit.copy()
        hit_d[1:, :] |= hit[:-1, :]
        hit_d[:-1, :] |= hit[1:, :]
        frac = hit_d.mean(axis=1)                # Persistenz-Anteil je Bin
        cand = np.where(frac >= PERSIST_FRAC)[0]
        if cand.size == 0:
            return []
        avg_db = Z.mean(axis=1)
        cand = cand[np.argsort(avg_db[cand])[::-1]]   # lauteste zuerst
        out = []
        for idx in cand:
            f0 = float(self._f_bins[idx])
            if not (FREQ_MIN + 2.0 <= f0 <= FREQ_MAX - 2.0):
                continue
            out.append((int(idx),
                        round(self._refine_freq(idx, avg_db), 1),
                        float(frac[idx])))
        return out

    def _check_persistent(self, cands):
        """Erweiterung #4: persistente Linie -> Vorschlag an den GUI-Thread
        (max. 1 alle 30 s). Erweiterung #7: laeuft der Adaptiv-Modus, ist
        das Popup KOMPLETT stumm — der adaptive Pfad uebernimmt."""
        if self.on_auto_suggest is None or self._adaptive:
            return
        now = time.monotonic()
        if self._suggest_pending:
            # Failsafe: verlorenes Event darf Vorschlaege nicht ewig blocken
            if now - self._suggest_pending_t > SUGGEST_PENDING_MAX_S:
                self._suggest_pending = False
            return
        if now - self._last_suggest_t < SUGGEST_COOLDOWN_S:
            return
        declined = [f for f, t in self._declined.items()
                    if now - t < SUGGEST_DECLINE_MUTE_S]
        for _idx, f_ref, frac in cands:
            # nur Frequenzen OHNE bestehenden Notch vorschlagen
            if any(abs(nf - f_ref) <= SUGGEST_TOL_HZ for nf in self._notch_freqs):
                continue
            if any(abs(d - f_ref) <= SUGGEST_TOL_HZ for d in declined):
                continue
            seconds = int(round(frac * TIME_SPAN_S))
            self._suggest_pending = True
            self._suggest_pending_t = now
            self._last_suggest_t = now
            try:
                self.on_auto_suggest(f_ref, seconds)
            except Exception:
                self._suggest_pending = False    # Callback-Fehler nie fatal
            return                               # max. 1 Vorschlag pro Check

    # ── Adaptive Notch (Erweiterung #7) — alles im Plot-Thread ───────────
    def _check_adaptive(self, cands):
        """Adaptiver Modus: Tracks refreshen, Drift nachfuehren, Hysterese
        auswerten, neue Linien notchen. cands aus _persistent_candidates()."""
        now = time.monotonic()
        if not self._adaptive:
            self._adaptive_was_on = False
            return
        if not self._adaptive_was_on:
            # AUS->AN-Flanke: Hysterese-Uhr neu aufziehen, sonst fliegen
            # Notches aus einer aelteren Session beim ersten Check sofort.
            self._adaptive_was_on = True
            for tr in self._adaptive_tracks.values():
                tr["last_seen"] = now
                tr["drift_n"] = 0
        if self._data_cols < N_COLS:
            # Historie unvollstaendig (nach START/Reset): cands ist leer,
            # ohne dieses Gate wuerde die Hysterese ALLE adaptiven Notches
            # in der 30-s-Auffuellphase faelschlich entfernen.
            return

        # 0) Verwaiste Tracks (Notch extern entfernt/evicted) entsorgen
        for nf in list(self._adaptive_tracks):
            if nf not in self._notch_freqs:
                del self._adaptive_tracks[nf]

        # 1) Bestehende adaptive Notches: naechstliegenden Kandidaten im
        #    Zuordnungsfenster suchen. IMMER min |df| — die Dilatation kann
        #    Nachbar-Bins derselben Linie als eigene Kandidaten liefern;
        #    "erster Treffer" wuerde daraus Phantom-Drift von ~5 Hz machen.
        claimed = set()
        for nf in list(self._adaptive_tracks):
            tr = self._adaptive_tracks[nf]
            best, best_d = None, ADAPT_ASSOC_HZ + 1.0
            for ci, (_idx, f_ref, _frac) in enumerate(cands):
                d = abs(f_ref - nf)
                if ci not in claimed and d <= ADAPT_ASSOC_HZ and d < best_d:
                    best, best_d = ci, d
            if best is None:
                # Linie aktuell nicht persistent -> Hysterese laeuft
                tr["drift_n"] = 0
                if now - tr["last_seen"] >= ADAPT_HOLD_S:
                    self._adaptive_remove(nf)
                continue
            claimed.add(best)
            tr["last_seen"] = now
            f_ref = cands[best][1]
            if abs(f_ref - nf) > ADAPT_RETUNE_HZ:
                tr["drift_n"] += 1
                if tr["drift_n"] >= ADAPT_RETUNE_TICKS:
                    self._adaptive_retune(nf, f_ref)
            else:
                tr["drift_n"] = 0

        # 2) Neue persistente Linien -> Notch OHNE Popup setzen
        declined = [f for f, t in self._declined.items()
                    if now - t < SUGGEST_DECLINE_MUTE_S]
        for ci, (_idx, f_ref, _frac) in enumerate(cands):
            if ci in claimed:
                continue                     # gehoert zu einem Track
            if len(self._notch_freqs) >= NOTCH_MAX:
                break                        # Satz voll — NIE verdraengen
            if any(abs(nf - f_ref) <= NOTCH_TOL_HZ for nf in self._notch_freqs):
                continue                     # von (manuellem) Notch abgedeckt
            if any(abs(d - f_ref) <= SUGGEST_TOL_HZ for d in declined):
                continue                     # kuerzlich manuell entfernt
            self._apply_notch_add(f_ref, adaptive=True)

    def _adaptive_remove(self, nf):
        """Adaptiven Notch nach abgelaufener Hysterese entfernen."""
        self._adaptive_tracks.pop(nf, None)
        if nf not in self._notch_freqs:
            return
        self._notch_freqs.remove(nf)
        self._erase_notch(nf)
        self._update_peaks()
        self._canvas.draw_idle()
        self._notify_notch_change("adaptive")

    def _adaptive_retune(self, old, new):
        """Adaptiven Notch nachfuehren: Frequenz in-place ersetzen —
        Position in _notch_freqs (= Alter fuer Eviction) bleibt erhalten."""
        new = round(float(np.clip(new, FREQ_MIN + 2.0, FREQ_MAX - 2.0)), 1)
        tr = self._adaptive_tracks.pop(old, None)
        if tr is None or old not in self._notch_freqs:
            return
        if any(abs(nf - new) <= NOTCH_TOL_HZ
               for nf in self._notch_freqs if nf != old):
            # Ziel-Frequenz laege in der Toleranz eines ANDEREN Notches:
            # alten schlicht entfernen — der andere deckt die Linie ab.
            self._notch_freqs.remove(old)
            self._erase_notch(old)
        else:
            self._notch_freqs[self._notch_freqs.index(old)] = new
            self._erase_notch(old)
            self._draw_notch(new, adaptive=True)
            tr["last_seen"] = time.monotonic()
            tr["drift_n"] = 0
            self._adaptive_tracks[new] = tr
        self._update_peaks()
        self._canvas.draw_idle()
        self._notify_notch_change("adaptive")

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
                self._notify_notch_change("learn")
        self._learn_clusters = []
        if self.on_learn_done is not None:
            try:
                self.on_learn_done(list(freqs), bool(cancelled))
            except Exception:
                pass   # Callback-Fehler duerfen den Plot-Thread nie killen

    def _column(self, ring):
        """Eine Spektrogramm-Spalte aus dem uebergebenen Ring berechnen."""
        spec = np.abs(np.fft.rfft(ring * self._win))[self._mask]
        with np.errstate(divide="ignore"):
            db = 20.0 * np.log10(spec / self._win_scale + 1e-12)
        return np.clip(db, DB_MIN, DB_MAX)

    def _tick(self):
        """after()-Loop im Plot-Thread: Queue drainieren, BEIDE Z scrollen,
        EIN draw_idle() -- egal wie viele Paare drainiert wurden."""
        if not self._running:
            try:
                self._root.destroy()    # stop() wurde von aussen gerufen
            except tk.TclError:
                pass
            return

        try:
            if self._reset_evt.is_set():
                self._reset_evt.clear()
                self._Z_in[:] = DB_MIN
                self._Z_out[:] = DB_MIN
                self._ring_in[:] = 0.0
                self._ring_out[:] = 0.0
                self._peak_tick = 0
                self._data_cols = 0     # Persistenz-Historie ist mit Z geleert
                for ln, tx in zip(self._peak_lines, self._peak_texts):
                    ln.set_visible(False)
                    tx.set_visible(False)
                while True:                 # Queue leeren
                    try:
                        self._q.get_nowait()
                    except queue.Empty:
                        break
                self._quad_in.set_array(self._Z_in.ravel())
                self._quad_out.set_array(self._Z_out.ravel())
                self._canvas.draw_idle()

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

            # Session-Recording (Erweiterung #6): Requests vom Hauptfenster
            # + Daueraufnahme. Beides hier — im Plot-Thread, nirgendwo sonst.
            if self._save_req.is_set():
                self._save_req.clear()
                self._save_png()
            if self._autosave_enabled and \
                    time.monotonic() - self._last_autosave >= config.AUTO_SAVE_INTERVAL_S:
                self._last_autosave = time.monotonic()
                self._save_png(auto=True)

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

            # Auto-Notch (Erweiterung #4): vom GUI-Thread bestaetigte Vorschlaege
            while True:
                try:
                    fnew = self._notch_add_q.get_nowait()
                except queue.Empty:
                    break
                self._apply_notch_add(fnew)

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
                self._data_cols = min(N_COLS, self._data_cols + 1)

            if updated:
                self._peak_tick += 1
                if self._peak_tick >= PEAK_UPDATE_TICKS:
                    self._peak_tick = 0
                    self._update_peaks()
                    cands = self._persistent_candidates()
                    if self._learn_running:
                        # Erw. #8: waehrend der Lernphase NUR sammeln —
                        # #4-Popups und #7-Automatik pausieren, sonst wuerde
                        # schon mitten in der Phase genotcht/gefragt.
                        self._learn_accumulate(cands)
                    else:
                        self._check_adaptive(cands)      # Erw. #7 (no-op wenn aus)
                        self._check_persistent(cands)    # Erw. #4 (stumm wenn #7 an)
                self._quad_in.set_array(self._Z_in.ravel())
                self._quad_out.set_array(self._Z_out.ravel())
                self._canvas.draw_idle()

        except Exception:
            # Fehler loggen statt still schlucken — hilft bei "Fenster schliesst sich von selbst"
            try:
                import traceback as _tb
                _log = os.path.join(os.path.dirname(__file__), "spectro_errors.log")
                with open(_log, "a", encoding="utf-8") as _f:
                    _f.write(f"{datetime.now().isoformat()} [TICK]\n{_tb.format_exc()}\n")
            except Exception:
                pass

        finally:
            if self._running:
                try:
                    self._root.after(UPDATE_MS, self._tick)
                except tk.TclError:
                    # Root wurde extern zerstoert (Race mit modal-Dialog o.ae.) —
                    # Flag zuruecksetzen, damit _run() sauber beendet.
                    self._running = False
            if not self._running:
                try:
                    self._root.destroy()
                except tk.TclError:
                    pass
