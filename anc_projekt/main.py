import sys
import argparse
import threading
import collections
import csv
import json
import os
import re
import time
from datetime import datetime

import numpy as np
import sounddevice as sd

try:
    import FreeSimpleGUI as sg
except ImportError:
    try:
        import PySimpleGUI as sg
    except ImportError:
        print("Fehler: Bitte 'pip install FreeSimpleGUI' ausfuehren.")
        sys.exit(1)

import config
from audio_io import AudioIO, list_devices, find_device, list_input_devices, list_output_devices
from anc_engine import FxLMSFilter, NotchBank
from calibration import run_calibration, load_calibration
from visualizer import Visualizer
from spectrogram import SpectrogramWindow
from pattern_db import PatternDB
from pattern_learner import PatternLearner
from step_predictor import StepPredictor, AntiSignalBuffer
import noise_classifier as nc
from event_logger import LOG as event_log
from tonal_anc import TonalSynthesizer
from analytics import Analytics

# ── Global state ──────────────────────────────────────────────────────────────
audio_io: AudioIO = None
anc_filter: FxLMSFilter = None
visualizer: Visualizer = None
spectrogram: SpectrogramWindow = None
pattern_db: PatternDB = None
pattern_learner: PatternLearner = None
analytics: Analytics = None
_trittschall_count = 0
_pg_nuisance_count = 0    # NUISANCE-Erkennungen seit letztem START (Pattern-Gate, Erw. #24)
_prev_rms = 0.0
# BUG-05 fix: flag to prevent timer-chain multiplication on repeated START
_log_timer_active = False
_meter_timer_active = True
# Verlaufsgraphen: 120 Punkte x 250 ms = 30 s Fenster.
# Ring-Buffer (deque) → scrollt endlos, neuester Punkt immer rechts.
_GPTS    = 120     # Datenpunkte pro Graph
_METER_S = 0.25    # Update-Intervall in Sekunden
_db_history: collections.deque = collections.deque(maxlen=_GPTS)
_rms_history: collections.deque = collections.deque(maxlen=_GPTS)
_current_input_rms: float = 0.0
_rec_buffer: np.ndarray = None
_rec_busy: bool = False
_mic_gain: float = 1.0
_mic_check_active: bool = False
_gate_dbfs: float = float(config.GATE_THRESHOLD_DBFS)  # aktive Gate-Schwelle (ggf. adaptiv)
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
# Frequenz-Gate (Erweiterung #5): aktives ANC-Band + Debounce-Zustand.
# Butterworth erst neu rechnen, wenn der Slider _BAND_DEBOUNCE_S ruhig ist —
# sonst wird der Bandpass beim Ziehen permanent neu eingeschwungen (Pumpen).
_freq_low:  float = float(config.FREQ_LOW)
_freq_high: float = float(config.FREQ_HIGH)
_band_pending: bool = False
_band_last_change: float = 0.0
_BAND_DEBOUNCE_S = 0.4
_BAND_MIN_GAP_HZ = 20.0

# ── Watchdog (Erweiterung #12) ────────────────────────────────────────────────
# _watchdog_enabled: von main() gesetzt; _watchdog_loop liest ihn (GIL-atomar).
# _last_callback_ts: audio_callback schreibt time.time() — lock-frei (float-Write atomar).
# _watchdog_restarts: nur im GUI-Thread inkrementiert (WATCHDOG-RESTART-Handler).
_watchdog_enabled: bool = False
_last_callback_ts: float = 0.0
_watchdog_restarts: int = 0

# Notch-Bank (Erweiterung #2): Modulebene — ueberlebt START/STOP, denn
# anc_filter wird bei jedem START neu erzeugt, die Notches sollen bleiben.
_notch_bank = NotchBank()

# Tonale Synthese-ANC (Erweiterung #9): Gegenphasen-Sinusse fuer stationaere
# Toene. Modulebene — ueberlebt START/STOP wie _notch_bank.
# generate() laeuft im Audio-Thread (lock-frei), set_*() im GUI-Thread.
_tonal_synth = TonalSynthesizer(sample_rate=config.SAMPLE_RATE)

# Lernmodus (Erweiterung #8): _learn_muted liest der Audio-Callback
# (GIL-atomares bool) — True = Gegenschall stumm, Filtergewichte laufen
# intern weiter. _learn_ui_active spiegelt den Button/Progressbar-Zustand.
_learn_muted: bool = False
_learn_ui_active: bool = False

# A/B-Wirksamkeitsmessung (Erweiterung #10): Zustand auf Modulebene,
# damit audio_callback (sounddevice-Thread) lock-frei darauf zugreift.
# 3 Zyklen à (2s ANC-AN + 2s ANC-AUS) = 12s Gesamtdauer.
_AB_CYCLES       = 3
_AB_PHASE_BLOCKS = int(2.0 * config.SAMPLE_RATE / config.BLOCK_SIZE)
_ab_running:     bool  = False
_ab_phase:       int   = 0    # 0 = ANC-AN, 1 = ANC-AUS
_ab_cycle:       int   = 0    # abgeschlossene AN+AUS-Paare
_ab_blocks:      int   = 0    # verbleibende Bloecke in aktueller Phase
_ab_sum_on:      float = 0.0  # Summe x^2-Mittel waehrend ANC-AN
_ab_sum_off:     float = 0.0  # Summe x^2-Mittel waehrend ANC-AUS
_ab_n_on:        int   = 0
_ab_n_off:       int   = 0
_ab_done_cb                   = None   # Closure → window.write_event_value

# ── Design tokens ─────────────────────────────────────────────────────────────
_BG    = "#0d0d12"
_SURF  = "#13131c"
_SURF2 = "#1a1a28"
_MUTE  = "#222234"
_BORD  = "#22223a"
_TEXT  = "#c0c0d8"
_DIM   = "#50506a"
_GRN   = "#00e872"
_GATE  = "#0f2818"
_GRID  = "#141420"
_AXIS  = "#282838"
_TICK  = "#353548"

# Graph canvas geometry (120 px hoch fuer feinere Darstellung)
_GW, _GH     = 540, 120
_GX0, _GX1   = -16, _GPTS
_GVY0, _GVY1 = -78,  3   # volume  y-range (bis -78, damit Gate bei -65..-70 sichtbar)
_GAY0, _GAY1 =  -3, 33   # attenuation y-range


def _setup_theme():
    sg.theme_add_new("RANC", {
        "BACKGROUND":    _BG,
        "TEXT":          _TEXT,
        "INPUT":         _SURF2,
        "TEXT_INPUT":    _TEXT,
        "SCROLL":        _SURF2,
        "BUTTON":        (_TEXT, _SURF2),
        "PROGRESS":      (_GRN, _BG),
        "BORDER":        1,
        "SLIDER_DEPTH":  0,
        "PROGRESS_DEPTH": 0,
    })
    sg.theme("RANC")


# ── Settings helpers ──────────────────────────────────────────────────────────
def load_settings():
    try:
        with open(config.SETTINGS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_settings(data):
    try:
        with open(config.SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def find_combo_entry(entries, device_index):
    """Gibt den Combo-Eintrag zurück, dessen Index mit device_index übereinstimmt."""
    if device_index is None:
        return entries[0] if entries else None
    prefix = f"{device_index}:"
    for e in entries:
        if e.startswith(prefix):
            return e
    return entries[0] if entries else None


# ── Device helpers ────────────────────────────────────────────────────────────
def build_input_list():
    try:
        devs = list_input_devices()
        names = [f"{d['index']}: {d['name']} [{d['hostapi']}]" for d in devs]
        return names if names else ["(Kein Eingang gefunden)"]
    except Exception:
        return ["(Fehler beim Lesen der Geraete)"]


def build_output_list():
    try:
        devs = list_output_devices()
        names = [f"{d['index']}: {d['name']} [{d['hostapi']}]" for d in devs]
        return names if names else ["(Kein Ausgang gefunden)"]
    except Exception:
        return ["(Fehler beim Lesen der Geraete)"]


def device_index_from_selection(selection):
    try:
        return int(selection.split(":")[0])
    except Exception:
        return None


# ── Audio callback ────────────────────────────────────────────────────────────
def audio_callback(x_block):
    global anc_filter, visualizer, spectrogram, pattern_learner, _trittschall_count, _prev_rms
    global _current_input_rms, _mic_gain
    global _tpl_blocks, _tpl_capture_left
    global _ab_running, _ab_phase, _ab_cycle, _ab_blocks
    global _ab_sum_on, _ab_sum_off, _ab_n_on, _ab_n_off, _ab_done_cb
    global _last_callback_ts
    _cb_t0 = time.monotonic()          # Analytics: Callback-Dauer messen
    _last_callback_ts = time.time()    # Watchdog-Heartbeat — muss ganz am Anfang stehen
    if anc_filter is None:
        return np.zeros(len(x_block), dtype=np.float32)
    if _mic_gain != 1.0:
        x_block = np.clip(x_block * _mic_gain, -1.0, 1.0)

    # BUG-02 fix: try_match_and_load() moved out of audio callback (FFT verboten hier).
    # Initiales DB-Lookup laeuft jetzt einmalig in einem Startup-Hintergrundthread.

    # Notch-Vorfilterung (Erweiterung #2): angeklickte Frequenzen werden aus
    # der ANC-Verarbeitung entfernt BEVOR Gate/Inverter sie sehen. Lock-frei;
    # ohne aktive Notches wird x_block ohne Kopie durchgereicht.
    x_nf = _notch_bank.process(x_block)
    y = anc_filter.run(x_nf)
    # ECHO-HINWEIS — Latenz ist eine Hardware-Grenze, KEIN Software-Bug:
    # MME-Gesamtlatenz Input→Output ca. 200-230 ms (STREAM_LATENCY=0.1 je Richtung +
    # BLOCK_SIZE/SR = 11.6 ms). Original-Klopfer bei t=0 (Luft direkt hörbar),
    # invertierte Kopie aus der Box erst bei t+~200 ms → klingt wie Echo/Reproduktion.
    # Abhilfe: ASIO-Treiber (<10 ms Latenz). PRED_LATENCY_OFFSET_MS=230.7 ms kompensiert
    # das nur für RHYTHMISCHE Muster (prädiktiver ANC); einzelnes Klopfen = kein Fix.

    # Lernmodus (Erweiterung #8): Gegenschall stumm — Filterzustand
    # (Gewichte, Warmup, zi) laeuft intern normal weiter. Visualizer und
    # Spektrogramm-Ausgangspanel bekommen das gestummte y (ehrliche Anzeige).
    if _learn_muted:
        y = np.zeros(len(x_block), dtype=np.float32)
    # Erweiterung #16: vorgeladenes Anti-Template phasenrichtig einmischen.
    # Im Lernmodus (Erweiterung #8) bleibt auch das Template stumm.
    elif _anti_buf.active():
        y = _anti_buf.mix_into(y.astype(np.float32), time.monotonic())

    # Erweiterung #9: Tonale Synthese-ANC — synthetischen Gegenphasen-Sinus
    # addieren. Im Lernmodus stumm (kein Anti-Signal soll ausgegeben werden).
    # Die A/B-Messung (direkt darunter) setzt y bei AUS-Phase ohnehin auf Null.
    if not _learn_muted:
        try:
            tonal = _tonal_synth.generate(len(x_block), error=x_block)
            y = np.clip(y.astype(np.float32) + tonal, -1.0, 1.0)
        except Exception:
            pass  # silent fallback — Callback darf nie crashen

    # A/B-Wirksamkeitsmessung (Erweiterung #10): Zähler-Statemachine im
    # Callback — kein Thread, kein Lock. x_block-RMS wird in beiden Phasen
    # gesammelt (Mikrofonpegel mit/ohne Gegenschall).
    # Review 2026-07-17: Block VOR die Visualizer-/Spektrogramm-Feeds
    # verschoben — vorher zeigten die Anzeigen in der AUS-Phase 2 s lang
    # ein Anti-Signal, das real gar nicht ausgegeben wurde.
    if _ab_running:
        x2 = float(np.mean(x_block ** 2))
        if _ab_phase == 0:       # ANC-AN: Anti-Signal läuft normal
            _ab_sum_on += x2
            _ab_n_on   += 1
        else:                    # ANC-AUS: Gegenschall stummschalten
            y = np.zeros(len(x_block), dtype=np.float32)
            _ab_sum_off += x2
            _ab_n_off   += 1
        _ab_blocks -= 1
        if _ab_blocks <= 0:
            _ab_phase = 1 - _ab_phase   # 0→1 oder 1→0
            if _ab_phase == 0:          # AUS→AN = Zyklus abgeschlossen
                _ab_cycle += 1
            if _ab_cycle >= _AB_CYCLES:
                _ab_running = False
                rms_on  = np.sqrt(_ab_sum_on  / max(_ab_n_on,  1))
                rms_off = np.sqrt(_ab_sum_off / max(_ab_n_off, 1))
                db_val  = 20.0 * np.log10(max(rms_off, 1e-10) / max(rms_on, 1e-10))
                if _ab_done_cb is not None:
                    _ab_done_cb(db_val)
            else:
                _ab_blocks = _AB_PHASE_BLOCKS

    rms = float(np.sqrt(np.mean(x_block ** 2)))
    _current_input_rms = rms
    if _prev_rms > 1e-6:
        rise_db = 20.0 * np.log10(max(rms / _prev_rms, 1e-10))
        if rise_db > 20.0:
            _trittschall_count += 1
            # Erweiterung #13: IMPACT-Metadaten in die Log-Queue.
            # NUR put_nowait + Block-Kopien — FFT rechnet der GUI-Thread
            # beim Flush. _tpl_preroll enthaelt hier die 2 Bloecke VOR
            # diesem (der aktuelle wird erst weiter unten appended).
            event_log.log_impact(
                20.0 * np.log10(max(rms, 1e-10)),
                [b for b in _tpl_preroll] + [x_block.copy()])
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

    if pattern_learner is not None:
        status = anc_filter.get_status()
        pattern_learner.feed(x_nf, anc_filter.get_weights(), status["attenuation_db"])

    # Analytics: Block-Daten non-blocking einreihen (nur put_nowait — kein I/O hier).
    # Muss VOR dem Visualizer-Feed stehen (rms / y sind hier noch frisch berechnet).
    if analytics is not None:
        try:
            analytics.push_block({
                "timestamp":            time.time(),
                "input_rms":            rms,
                "output_rms":           float(np.sqrt(np.mean(y ** 2))),
                "suppression_db":       anc_filter.attenuation_db,
                "gate_open":            rms > anc_filter.gate_threshold,
                "divergence_flag":      anc_filter.divergence_detected,
                "classifier_label":     (pattern_learner.get_last_classification()[0]
                                         if pattern_learner else ""),
                "callback_duration_ms": (time.monotonic() - _cb_t0) * 1000.0,
                "filter_norm":          anc_filter.get_status()["filter_norm"],
            })
        except Exception:
            pass  # Analytics darf Callback niemals blockieren oder crashen

    if visualizer is not None:
        status = anc_filter.get_status()
        lat = audio_io.latency_ms if audio_io else 0.0
        visualizer.update_data(x_block, y, lat, status["attenuation_db"])

    # Spektrogramm fuettern — feed()/feed_output() blockieren nie, kein FFT hier.
    # Reihenfolge wichtig: feed(x) VOR feed_output(y) — feed_output schnuert
    # das (Eingang, Ausgang)-Paar und enqueued es atomar.
    if spectrogram is not None:
        spectrogram.feed(x_block)
        spectrogram.feed_output(y)

    return y.astype(np.float32)


_last_logged_events = 0   # Modulebene, direkt UEBER def log_status()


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
            if "pattern_gate_open" in head:
                header_needed = False               # aktuelles Format (v3)
            else:
                os.replace(config.LOG_FILE,         # Altformat wegrotieren
                           config.LOG_FILE.replace(".csv", "_alt.csv"))
        except OSError:
            header_needed = False                   # im Zweifel nur anhaengen

    delta = _trittschall_count - _last_logged_events
    if delta < 0:                # Zaehler wurde bei START zurueckgesetzt
        delta = _trittschall_count
    _last_logged_events = _trittschall_count

    # Zusätzliche Metriken: Input-RMS und Gate-Status
    rms_db_now = round(20.0 * np.log10(max(_current_input_rms, 1e-10)), 2)
    gate_now   = int(anc_filter is not None and
                     _current_input_rms > anc_filter.gate_threshold)
    pg_open    = int(anc_filter is not None and anc_filter.pattern_gate_open)

    try:
        with open(config.LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if header_needed:
                f.write("# attenuation_db = Konvergenz-Proxy (Filterkonvergenz"
                        " 0-30), KEIN kalibrierter dB-Daempfungswert\n")
                writer.writerow(["timestamp", "attenuation_db",
                                 "events_delta", "mu",
                                 "input_rms_db", "gate_open", "pattern_gate_open"])
            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                round(status["attenuation_db"], 2),
                delta,
                round(status["mu"], 6),
                rms_db_now,
                gate_now,
                pg_open,
            ])
    except OSError:
        pass                     # Datei gesperrt (Excel) — Eintrag entfaellt


# ── Latenz-Messung (Erweiterung #14) ─────────────────────────────────────────
def _measure_latency(in_idx, out_idx):
    """
    Round-Trip-Latenz messen: Chirp (100-4000 Hz, 50 ms) abspielen,
    500 ms aufnehmen, FFT-Kreuzkorrelation → Peak = Latenz in ms.
    Wirft ValueError wenn kein plausibles Signal (5-500 ms).
    """
    sr = config.SAMPLE_RATE
    n_chirp = int(sr * 0.05)    # 50 ms Chirp
    n_rec   = int(sr * 0.5)     # 500 ms Aufnahmefenster

    # Chirp via Phasenintegral — kein scipy noetig
    f_inst = np.linspace(100.0, 4000.0, n_chirp)
    phase  = 2.0 * np.pi * np.cumsum(f_inst) / sr
    chirp  = (0.3 * np.sin(phase)).astype(np.float32)
    fade_n = min(64, n_chirp // 4)
    chirp[:fade_n]  *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    chirp[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    # Wiedergabe-Puffer: Chirp vorn, Rest Stille (Nachlauf fuer Aufnahme)
    play_buf = np.zeros(n_rec, dtype=np.float32)
    play_buf[:n_chirp] = chirp

    rec_raw = sd.playrec(play_buf, samplerate=sr, channels=1,
                         device=(in_idx, out_idx), dtype="float32")
    sd.wait()
    rec = np.nan_to_num(rec_raw[:, 0], nan=0.0)

    # FFT-Kreuzkorrelation O(N log N)
    n_fft = len(rec) + len(chirp) - 1
    corr  = np.fft.irfft(
        np.fft.rfft(rec, n_fft) * np.conj(np.fft.rfft(chirp, n_fft)),
        n_fft,
    )

    # Plausibles Suchfenster 5-500 ms
    lo = int(0.005 * sr)
    hi = min(n_fft, int(0.500 * sr))
    win_abs    = np.abs(corr[lo:hi])
    peak_idx   = lo + int(np.argmax(win_abs))
    latency_ms = peak_idx / sr * 1000.0

    # Review 2026-07-17: Der reine Bereichs-Check war tot — argmax im
    # Fenster [5, 500] ms liegt IMMER in diesem Bereich. Ohne echtes Echo
    # (Box stumm, Mic ab) lieferte Rauschen eine "gemessene" Zufalls-Latenz,
    # die dann nach config.py geschrieben wurde. Ein echter Chirp-Peak ragt
    # um Groessenordnungen ueber den Korrelations-Rauschboden (Median).
    peak_val  = float(win_abs[peak_idx - lo])
    noise_ref = float(np.median(win_abs)) + 1e-12
    if peak_val < 6.0 * noise_ref:
        raise ValueError(
            f"Kein klares Signal — Korrelations-Peak zu schwach "
            f"(Peak/Rauschboden = {peak_val / noise_ref:.1f}, erwartet > 6). "
            "Lautstaerke pruefen oder Geraete tauschen."
        )
    if not (5.0 <= latency_ms <= 500.0):
        raise ValueError(
            f"Kein klares Signal — gemessene Latenz {latency_ms:.1f} ms "
            "(erwartet 5-500 ms). Lautstaerke pruefen oder Geraete tauschen."
        )
    return latency_ms


# ── Layout ────────────────────────────────────────────────────────────────────
def _sec(title):
    return [sg.Text(title, font=("Segoe UI", 7, "bold"), text_color=_DIM,
                    background_color=_BG, pad=((4, 0), (10, 1)))]


def make_layout(input_list, output_list,
                default_input=None, default_output=None,
                default_gain=1, default_wide=False,
                default_flow=None, default_fhigh=None,
                default_adaptive=False, default_pred=False,
                default_tonal_on=False, default_tonal_freqs="50, 100, 150",
                default_tonal_amp=3, default_watchdog=False):
    F  = ("Segoe UI", 9)
    FB = ("Segoe UI", 9, "bold")
    FH = ("Segoe UI", 8)
    FL = ("Segoe UI", 12, "bold")

    _def_in  = default_input  or (input_list[0]  if input_list  else "")
    _def_out = default_output or (output_list[0] if output_list else "")
    _flow  = int(default_flow  if default_flow  is not None else config.FREQ_LOW)
    _fhigh = int(default_fhigh if default_fhigh is not None else config.FREQ_HIGH)

    return [
        # ── Header ───────────────────────────────────────────────────────────
        [sg.Text("RANC", font=("Segoe UI", 13, "bold"), text_color=_TEXT,
                 background_color=_BG, pad=((6, 0), (8, 0))),
         sg.Text("Aktive Geraeuschdaempfung", font=("Segoe UI", 9),
                 text_color=_DIM, background_color=_BG, pad=((4, 0), (9, 0)))],
        [sg.HorizontalSeparator(color=_BORD, pad=((0, 0), (2, 6)))],

        # ── Audio devices ─────────────────────────────────────────────────────
        _sec("AUDIOGERAETE"),
        [sg.Text("Eingang", size=(8, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Combo(input_list, default_value=_def_in, key="-INPUT-",
                  size=(44, 1), readonly=True, font=F)],
        [sg.Text("Ausgang", size=(8, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Combo(output_list, default_value=_def_out, key="-OUTPUT-",
                  size=(44, 1), readonly=True, font=F)],
        [sg.Button("Ton-Test", key="-TEST-OUT-", button_color=(_TEXT, _MUTE),
                   font=FH, border_width=0, size=(9, 1), pad=((8, 4), (2, 2))),
         sg.Button("Mic-Pegel 5s", key="-TEST-IN-", button_color=(_TEXT, _MUTE),
                   font=FH, border_width=0, size=(12, 1), pad=((0, 8), (2, 2))),
         sg.ProgressBar(100, orientation="h", size=(14, 10), key="-MIC-LEVEL-",
                        bar_color=(_GRN, "#0d0d18"), pad=((0, 4), (2, 2)), visible=False),
         sg.Text("---", key="-MIC-DB-", size=(9, 1), font=FH,
                 text_color=_GRN, background_color=_BG, visible=False)],
        [sg.Text("Modus", size=(8, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Radio("Bass-ANC  20-200 Hz", "MODE", default=not default_wide, key="-BASS-",
                  font=F, background_color=_BG, enable_events=True),
         sg.Radio("Breitband  20-500 Hz", "MODE", default=default_wide, key="-WIDE-",
                  font=F, background_color=_BG, enable_events=True)],
        [sg.Text("Mic-Gain", size=(8, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Slider(range=(1, 20), default_value=default_gain, orientation="h", key="-MIC-GAIN-",
                   size=(30, 14), enable_events=True, font=FH,
                   background_color=_BG),
         sg.Text(f"{default_gain}x", key="-GAIN-LABEL-", size=(4, 1), font=FB,
                 text_color=_GRN, background_color=_BG)],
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
        [sg.Text("Voreinst.", size=(8, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Button("Piezo-Preset", key="-PIEZO-PRESET-", button_color=(_TEXT, _MUTE),
                   font=FH, border_width=0, size=(13, 1), pad=((0, 6), (0, 2))),
         sg.Text("Yellow Fall -> Mic-In  |  Gain 8x", font=FH, text_color=_DIM,
                 background_color=_BG, pad=((0, 0), (0, 2)))],

        [sg.HorizontalSeparator(color=_BORD, pad=((0, 0), (8, 6)))],

        # ── Controls ──────────────────────────────────────────────────────────
        [sg.Button("  START  ", button_color=(_BG, "#00aa44"), size=(11, 1),
                   font=FB, key="START", border_width=0, pad=((4, 4), (0, 2))),
         sg.Button("  STOP  ", button_color=(_BG, "#cc2222"), size=(11, 1),
                   font=FB, key="STOP", border_width=0, pad=((0, 4), (0, 2))),
         sg.Button("KALIBRIERUNG", button_color=(_TEXT, _MUTE), size=(14, 1),
                   font=F, key="KALIBRIERUNG", border_width=0, pad=((0, 4), (0, 2))),
         sg.Button("Latenz messen", button_color=(_TEXT, _MUTE), size=(13, 1),
                   font=F, key="-LATENZ-", border_width=0, pad=((0, 0), (0, 2)))],
        [sg.Button("Aufnehmen (10s)", key="-REC-", size=(15, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((4, 4), (2, 0))),
         sg.Button("Wiedergeben", key="-PLAY-", size=(13, 1), disabled=True,
                   button_color=(_DIM, _MUTE), font=FH, border_width=0,
                   pad=((0, 0), (2, 0)))],
        [sg.Button("Wirksamkeit messen", key="-AB-TEST-", size=(18, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((4, 4), (2, 4)), disabled=True),
         sg.Text("", key="-AB-STATUS-", size=(28, 1), font=FH,
                 text_color=_GRN, background_color=_BG)],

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

        _sec("TONALE ANC"),
        [sg.Checkbox("Tonale ANC aktiv", key="-TONAL-ON-", default=default_tonal_on,
                     enable_events=True, font=F, background_color=_BG,
                     text_color=_DIM)],
        [sg.Text("Frequenzen", size=(8, 1), font=F, text_color=_DIM,
                 background_color=_BG),
         sg.Input(default_tonal_freqs, key="-TONAL-FREQS-", size=(22, 1), font=F,
                  background_color=_SURF2, text_color=_TEXT),
         sg.Button("Setzen", key="-TONAL-SET-", button_color=(_TEXT, _MUTE),
                   font=FH, border_width=0, size=(7, 1), pad=((4, 0), (0, 0))),
         sg.Button("🔍 Auto", key="-TONAL-AUTO-", button_color=(_TEXT, _MUTE),
                   size=(8, 1), font=FH, border_width=0, pad=((4, 0), (0, 0)))],
        [sg.Text("Amplitude", size=(8, 1), font=F, text_color=_DIM,
                 background_color=_BG),
         sg.Slider(range=(0, 10), default_value=default_tonal_amp, resolution=1,
                   orientation="h", key="-TONAL-AMP-", size=(22, 14),
                   enable_events=True, font=FH, background_color=_BG),
         sg.Text(f"{default_tonal_amp / 10:.1f}", key="-TONAL-AMP-LBL-",
                 size=(4, 1), font=FB, text_color=_GRN, background_color=_BG)],
        [sg.Text("LMS:", font=F, size=(4, 1), text_color=_MUTE,
                 background_color=_BG),
         sg.Text("—", key="-TONAL-LMS-STATUS-", font=F, size=(40, 1),
                 text_color="#88cc88", background_color=_BG)],

        _sec("WATCHDOG (Nachtbetrieb)"),
        [sg.Checkbox("Auto-Restart (Watchdog)", key="-WATCHDOG-ON-",
                     default=default_watchdog, enable_events=True,
                     font=F, background_color=_BG, text_color=_DIM),
         sg.Text("inaktiv", key="-WATCHDOG-STATUS-", size=(10, 1), font=FH,
                 text_color=_DIM, background_color=_BG, pad=((8, 0), (0, 0))),
         sg.Text("Neustarts: 0", key="-WATCHDOG-COUNT-", size=(14, 1), font=FH,
                 text_color=_DIM, background_color=_BG)],

        [sg.HorizontalSeparator(color=_BORD, pad=((0, 0), (8, 4)))],

        # ── Live monitoring ───────────────────────────────────────────────────
        _sec("LIVE-MONITORING"),
        [sg.Text("●", key="-DOT-", text_color=_DIM, font=("Segoe UI", 16),
                 background_color=_BG, pad=((4, 6), (0, 2))),
         sg.Text("Bereit", key="-STATUS-", size=(30, 1), font=F,
                 text_color=_DIM, background_color=_BG),
         sg.Text("-- ms", key="-LATENCY-", text_color=_DIM, size=(9, 1),
                 font=FH, background_color=_BG)],

        [sg.Text("LAUTSTAERKE", font=("Segoe UI", 7, "bold"), text_color=_DIM,
                 background_color=_BG, pad=((4, 8), (4, 0))),
         sg.Text("-- dBFS", key="-VOL-", font=FL, text_color=_GRN,
                 background_color=_BG, pad=((0, 0), (4, 0)))],
        [sg.Graph(canvas_size=(_GW, _GH),
                  graph_bottom_left=(_GX0, _GVY0), graph_top_right=(_GX1, _GVY1),
                  background_color="#08080f", key="-GRAPH-VOL-",
                  pad=((4, 0), (2, 8)))],

        [sg.Text("KONVERGENZ", font=("Segoe UI", 7, "bold"), text_color=_DIM,
                 background_color=_BG, pad=((4, 8), (0, 0))),
         sg.Text("-- %", key="-ATT-", font=FL, text_color=_GRN,
                 background_color=_BG),
         sg.Text("", key="-ATT-PHASE-", text_color=_DIM, font=FH,
                 background_color=_BG, pad=((10, 0), (0, 0)))],
        [sg.ProgressBar(30, orientation="h", size=(65, 6), key="-ATT-BAR-",
                        bar_color=(_GRN, "#0d0d18"), pad=((4, 0), (3, 4)))],
        [sg.Graph(canvas_size=(_GW, _GH),
                  graph_bottom_left=(_GX0, _GAY0), graph_top_right=(_GX1, _GAY1),
                  background_color="#08080f", key="-GRAPH-",
                  pad=((4, 0), (2, 4)))],

        [sg.HorizontalSeparator(color=_BORD, pad=((0, 0), (6, 4)))],

        # ── Intelligence ──────────────────────────────────────────────────────
        _sec("SIGNAL-INTELLIGENZ"),
        [sg.Text("Trittschall", size=(12, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Text("0 Ereignisse", key="-TRITT-", font=F, background_color=_BG)],
        [sg.Text("Muster", size=(12, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Text("—", key="-PATTERN-", font=F, background_color=_BG)],
        [sg.Text("Schritt-Muster", size=(12, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Text("—", key="-PRED-", font=F, background_color=_BG),
         sg.Checkbox("Prädiktiv", key="-PRED-ON-", default=default_pred,
                     enable_events=True, font=FH, background_color=_BG,
                     text_color=_DIM, pad=((14, 0), (0, 0)))],
        [sg.Text("Klassifikator", size=(12, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Text("—", key="-CLASSIFIER-", font=F, text_color=_TEXT, background_color=_BG)],
        [sg.Text("Notch-Filter", size=(12, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Text("—", key="-NOTCH-", font=F, text_color=_TEXT, background_color=_BG),
         sg.Checkbox("Adaptiv", key="-ADAPT-NOTCH-", default=default_adaptive,
                     enable_events=True, font=FH, background_color=_BG,
                     text_color=_DIM, pad=((14, 0), (0, 0)))],
        [sg.Multiline("", key="-EVLOG-", size=(65, 4), disabled=True,
                      autoscroll=True, background_color="#08080f",
                      text_color="#404055", font=("Consolas", 8),
                      pad=((4, 0), (6, 0)))],

        [sg.HorizontalSeparator(color=_BORD, pad=((0, 0), (6, 6)))],

        # ── Bottom actions ────────────────────────────────────────────────────
        [sg.Button("Spektrum-Fenster", key="Spektrum-Fenster oeffnen", size=(17, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((4, 4), (0, 6))),
         sg.Button("Spektrogramm", key="Spektrogramm oeffnen", size=(13, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((0, 4), (0, 6))),
         sg.Button("PNG speichern", key="-SPECTRO-PNG-", size=(13, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((0, 4), (0, 6))),
         sg.Button("Muster verwalten", key="Muster verwalten", size=(16, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((0, 4), (0, 6))),
         sg.Button("Protokoll", key="-EXPORT-LOG-", size=(10, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((0, 4), (0, 6))),
         sg.Button("📊 Dashboard", key="-DASHBOARD-", size=(13, 1),
                   button_color=(_TEXT, _MUTE), font=FH, border_width=0,
                   pad=((0, 0), (0, 6)))],
    ]


# ── Pattern manager dialog ────────────────────────────────────────────────────
def show_pattern_manager(db: PatternDB, main_window):
    patterns = db.list_patterns()
    if not patterns:
        sg.popup("Noch keine Muster gespeichert.\n\n"
                 "Muster werden nach 30 s stabiler Daempfung automatisch angelegt.",
                 title="Muster-Datenbank", background_color=_SURF, text_color=_TEXT)
        return

    rows = [[p["name"], f"{p['avg_attenuation']:.1f} dB",
             str(p["match_count"]), p["created_at"][:10]] for p in patterns]
    ids = [p["id"] for p in patterns]

    layout = [
        [sg.Text("Gespeicherte Muster", font=("Segoe UI", 11, "bold"),
                 text_color=_TEXT, background_color=_BG, pad=((4, 0), (8, 6)))],
        [sg.Table(rows, headings=["Name", "Ø Daempfung", "Treffer", "Erstellt"],
                  key="-TABLE-", select_mode=sg.TABLE_SELECT_MODE_BROWSE,
                  auto_size_columns=True, num_rows=min(10, len(rows)),
                  header_background_color=_SURF2, header_text_color=_DIM,
                  background_color=_SURF, text_color=_TEXT,
                  alternating_row_color=_SURF2,
                  font=("Segoe UI", 9), pad=((4, 4), (0, 8)))],
        [sg.Button("Umbenennen", button_color=(_TEXT, _SURF2),
                   font=("Segoe UI", 9), border_width=0, pad=((4, 4), (0, 6))),
         sg.Button("Loeschen", button_color=(_BG, "#cc2222"),
                   font=("Segoe UI", 9), border_width=0, pad=((0, 4), (0, 6))),
         sg.Button("Schliessen", button_color=(_TEXT, _MUTE),
                   font=("Segoe UI", 9), border_width=0, pad=((0, 0), (0, 6)))],
    ]
    win = sg.Window("Muster-Datenbank", layout, modal=True, finalize=True,
                    background_color=_BG)
    while True:
        ev, vals = win.read()
        if ev in (sg.WIN_CLOSED, "Schliessen"):
            break
        sel = vals.get("-TABLE-", [])
        if not sel:
            sg.popup("Bitte zuerst ein Muster auswaehlen.", title="Hinweis",
                     background_color=_SURF, text_color=_TEXT)
            continue
        pid = ids[sel[0]]
        pname = patterns[sel[0]]["name"]
        if ev == "Umbenennen":
            new_name = sg.popup_get_text(f"Neuer Name fuer '{pname}':",
                                          default_text=pname,
                                          background_color=_SURF, text_color=_TEXT)
            if new_name and new_name.strip():
                db.rename_pattern(pid, new_name.strip())
                patterns[sel[0]]["name"] = new_name.strip()
                rows[sel[0]][0] = new_name.strip()
                win["-TABLE-"].update(rows)
        elif ev == "Loeschen":
            if sg.popup_yes_no(f"Muster '{pname}' wirklich loeschen?",
                               title="Bestaetigung",
                               background_color=_SURF, text_color=_TEXT) == "Yes":
                db.delete_pattern(pid)
                rows.pop(sel[0])
                ids.pop(sel[0])
                patterns.pop(sel[0])
                win["-TABLE-"].update(rows)
    win.close()


# ── Watchdog (Erweiterung #12) ────────────────────────────────────────────────
def _watchdog_loop(window):
    """Daemon-Thread: alle 5 s prüfen ob Audio-Callback noch antwortet.
    Kriterium 'tot': letzter Callback-Timestamp > 2 s her.
    Bei 512 Samples / 44100 Hz kommt alle 11.6 ms ein Callback —
    2 s Pause bedeutet eindeutig Stall oder Crash.
    Thread beendet sich selbst wenn _watchdog_enabled auf False fällt."""
    while _watchdog_enabled:
        time.sleep(5)
        if not _watchdog_enabled:
            break
        if (audio_io and audio_io.is_running()
                and (time.time() - _last_callback_ts) > 2.0):
            window.write_event_value("-WATCHDOG-RESTART-", None)
            break   # nur einmal feuern; neuer Thread startet nach Restart


# ── Graph renderers ───────────────────────────────────────────────────────────
def _redraw_vol_graph(window):
    g = window["-GRAPH-VOL-"]
    g.erase()
    g.draw_line((0, _GVY0), (0, _GVY1), color=_AXIS)
    for y, lbl in [(0, "0"), (-20, "-20"), (-40, "-40"), (-60, "-60"), (-75, "-75")]:
        g.draw_line((-2.4, y), (0, y), color=_TICK)
        g.draw_text(lbl, (-3, y), color=_DIM, font=("Segoe UI", 6),
                    text_location=sg.TEXT_LOCATION_RIGHT)
    g.draw_text("dBFS", (-3, 2), color=_TICK, font=("Segoe UI", 6),
                text_location=sg.TEXT_LOCATION_RIGHT)
    g.draw_line((0, _gate_dbfs), (_GPTS - 1, _gate_dbfs), color=_GATE)
    g.draw_line((0, -20), (_GPTS - 1, -20), color=_GRID)
    g.draw_text("-30s",  (2, -71), color=_TICK, font=("Segoe UI", 6))
    g.draw_text("jetzt", (_GPTS - 3, -71), color=_TICK, font=("Segoe UI", 6),
                text_location=sg.TEXT_LOCATION_RIGHT)
    pts = list(_rms_history)
    if len(pts) < 2:
        return
    # Rechtsbuendig zeichnen: neuester Punkt IMMER am rechten Rand ("jetzt"),
    # Kurve waechst von rechts nach links ein und scrollt dann endlos.
    off = _GPTS - len(pts)
    for i in range(1, len(pts)):
        y1 = max(_GVY0 + 0.5, min(_GVY1 - 0.5, pts[i - 1]))
        y2 = max(_GVY0 + 0.5, min(_GVY1 - 0.5, pts[i]))
        g.draw_line((off + i - 1, y1), (off + i, y2),
                    color=_GRN if pts[i] > _gate_dbfs else "#1a6632", width=2)


def _redraw_graph(window):
    g = window["-GRAPH-"]
    g.erase()
    g.draw_line((0, _GAY0), (0, _GAY1), color=_AXIS)
    for y, lbl in [(0, "0"), (10, "33"), (20, "67"), (30, "100")]:
        g.draw_line((-2.4, y), (0, y), color=_TICK)
        g.draw_text(lbl, (-3, y), color=_DIM, font=("Segoe UI", 6),
                    text_location=sg.TEXT_LOCATION_RIGHT)
    g.draw_text("%", (-3, 31), color=_TICK, font=("Segoe UI", 6),
                text_location=sg.TEXT_LOCATION_RIGHT)
    g.draw_line((0,  0), (_GPTS - 1,  0), color=_GRID)
    g.draw_line((0,  8), (_GPTS - 1,  8), color=_GATE)
    g.draw_line((0, 20), (_GPTS - 1, 20), color=_GRID)
    g.draw_text("-30s",  (2, -2), color=_TICK, font=("Segoe UI", 6))
    g.draw_text("jetzt", (_GPTS - 3, -2), color=_TICK, font=("Segoe UI", 6),
                text_location=sg.TEXT_LOCATION_RIGHT)
    pts = list(_db_history)
    if len(pts) < 2:
        return
    off = _GPTS - len(pts)   # rechtsbuendig — siehe _redraw_vol_graph
    for i in range(1, len(pts)):
        y1 = max(_GAY0 + 0.5, min(_GAY1 - 0.5, pts[i - 1]))
        y2 = max(_GAY0 + 0.5, min(_GAY1 - 0.5, pts[i]))
        g.draw_line((off + i - 1, y1), (off + i, y2),
                    color=_GRN if pts[i] >= 8.0 else "#1a6632", width=2)


# ── Tonal Auto-Detect (Feature #17) ──────────────────────────────────────────
def _detect_tonal_freqs(duration_s=2.0, top_n=3):
    """
    Nimmt duration_s Sekunden Mikrofon-Audio auf (sounddevice.rec),
    berechnet FFT, gibt Top-N Peaks im Bereich 20-200 Hz zurück.
    Läuft in separatem Thread — blockiert duration_s Sekunden.
    Returns: (peaks: list[float], error: str)
    """
    import sounddevice as sd
    sr = config.SAMPLE_RATE
    n = int(sr * duration_s)
    try:
        data = sd.rec(n, samplerate=sr, channels=1, dtype='float32',
                      device=config.INPUT_DEVICE, blocking=True)
    except Exception as e:
        return [], str(e)

    audio = data[:, 0]
    window = np.hanning(len(audio))
    spectrum = np.abs(np.fft.rfft(audio * window))
    freqs = np.fft.rfftfreq(len(audio), d=1.0 / sr)

    mask = (freqs >= 20) & (freqs <= 200)
    sub_freqs = freqs[mask]
    sub_spec = spectrum[mask]

    if len(sub_spec) == 0:
        return [], "Kein Signal im 20-200 Hz Bereich"

    sub_spec = sub_spec / (sub_spec.max() + 1e-10)

    peaks = []
    for i in range(1, len(sub_spec) - 1):
        if (sub_spec[i] > sub_spec[i - 1] and
                sub_spec[i] > sub_spec[i + 1] and
                sub_spec[i] > 0.1):
            peaks.append((sub_spec[i], sub_freqs[i]))

    peaks.sort(reverse=True)
    top_peaks = [round(f, 1) for _, f in peaks[:top_n]]
    return sorted(top_peaks), ""


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    global audio_io, anc_filter, visualizer, spectrogram, pattern_db, pattern_learner, analytics
    global _trittschall_count, _pg_nuisance_count, _log_timer_active, _meter_timer_active, _db_history, _rms_history
    global _last_logged_events
    global _rec_buffer, _rec_busy, _mic_gain, _mic_check_active, _gate_dbfs
    global _freq_low, _freq_high, _band_pending, _band_last_change
    global _learn_muted, _learn_ui_active
    global step_predictor, _pred_enabled
    global _ab_running, _ab_phase, _ab_cycle, _ab_blocks
    global _ab_sum_on, _ab_sum_off, _ab_n_on, _ab_n_off, _ab_done_cb
    global _watchdog_enabled, _watchdog_restarts, _last_callback_ts

    # ── Erweiterung #21: Nachtbetrieb-Modus ──────────────────────────────────
    # parse_known_args() ignoriert unbekannte Argumente (kein Konflikt mit
    # anderen CLI-Tools). --nacht: Auto-START, kein Spektrogramm, Watchdog an.
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--nacht", action="store_true", help="Nachtbetrieb-Modus")
    _args, _ = _ap.parse_known_args()
    nacht_mode = _args.nacht

    def _append_log(window, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        window["-EVLOG-"].update(f"[{ts}] {msg}\n", append=True)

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

    _setup_theme()
    input_list  = build_input_list()
    output_list = build_output_list()

    # ── Settings laden ─────────────────────────────────────────────────────────
    _settings      = load_settings()
    # Default: WASAPI-Geraete aus config (INPUT/OUTPUT_DEVICE = 12/10),
    # falls noch keine Auswahl in settings.json gespeichert ist.
    _def_in        = find_combo_entry(input_list,
                                      _settings.get("input_device_index",
                                                    config.INPUT_DEVICE))
    _def_out       = find_combo_entry(output_list,
                                      _settings.get("output_device_index",
                                                    config.OUTPUT_DEVICE))
    _saved_gain    = int(_settings.get("mic_gain", 1))
    _saved_wide    = bool(_settings.get("mode_wide", False))
    _saved_adaptive = bool(_settings.get("adaptive_notch", False))
    _pred_saved    = bool(_settings.get("predictive", False))
    _pred_enabled  = _pred_saved
    _saved_notches    = [float(f) for f in _settings.get("notch_freqs", [])
                         if 1.0 <= float(f) <= config.SAMPLE_RATE / 2.0 - 1.0]  # #11
    # #11-Fix: gespeicherte Notches SOFORT in der NotchBank aktivieren —
    # vorher wurden sie erst beim Oeffnen des Spektrogramm-Fensters wirksam
    # (Audio lief bis dahin ungefiltert trotz "Persistenz").
    if _saved_notches:
        _notch_bank.set_freqs(_saved_notches)
    _saved_tonal_on   = bool(_settings.get("tonal_on", False))
    _saved_tonal_freqs = str(_settings.get("tonal_freqs", "50, 100, 150"))
    _saved_tonal_amp  = int(_settings.get("tonal_amp", 3))
    _saved_watchdog   = True if nacht_mode else bool(_settings.get("watchdog_on", False))
    _mic_gain         = float(_saved_gain)
    # Frequenz-Gate (Erweiterung #5): letztes Band aus settings.json
    _freq_low  = float(_settings.get("freq_low",  config.FREQ_LOW))
    _freq_high = float(_settings.get("freq_high", config.FREQ_HIGH))
    if _freq_low > _freq_high - _BAND_MIN_GAP_HZ:      # korrupte Settings abfangen
        _freq_low, _freq_high = float(config.FREQ_LOW), float(config.FREQ_HIGH)

    # Erweiterung #9: Tonale ANC aus Settings wiederherstellen
    _tonal_synth.set_enabled(_saved_tonal_on)
    _tonal_synth.set_amplitude(_saved_tonal_amp / 10.0)
    try:
        _init_tonal_freqs = [float(x.strip()) for x in _saved_tonal_freqs.split(",")
                             if x.strip()]
        _tonal_synth.set_freqs(_init_tonal_freqs)
    except Exception:
        pass   # ungueltige gespeicherte Frequenzen → leer lassen

    window = sg.Window(
        "RANC  —  Aktive Geraeuschdaempfung [NACHT]"
        if nacht_mode else "RANC  —  Aktive Geraeuschdaempfung",
        make_layout(input_list, output_list,
                    default_input=_def_in, default_output=_def_out,
                    default_gain=_saved_gain, default_wide=_saved_wide,
                    default_flow=_freq_low, default_fhigh=_freq_high,
                    default_adaptive=_saved_adaptive, default_pred=_pred_saved,
                    default_tonal_on=_saved_tonal_on,
                    default_tonal_freqs=_saved_tonal_freqs,
                    default_tonal_amp=_saved_tonal_amp,
                    default_watchdog=_saved_watchdog),
        finalize=True, resizable=False, background_color=_BG,
    )

    # ── Erweiterung #21: Nachtbetrieb-Aktivierung ────────────────────────────
    if nacht_mode:
        # Alle Popups im Nachtmodus in den Event-Log umleiten statt aufpoppen.
        def _nacht_popup(*a, **kw):
            _append_log(window,
                        "[NACHT] " + str(a[0])[:120] if a else "[popup]")
        sg.popup        = _nacht_popup
        sg.popup_error  = _nacht_popup
        sg.popup_yes_no = lambda *a, **kw: "No"
        sg.popup_get_text = lambda *a, **kw: None

        # Spektrogramm-Button im Nachtmodus deaktivieren (kein Tk-Fenster).
        window["Spektrogramm oeffnen"].update(disabled=True)

        # Auto-START nach 2 s: Audio-Loop anlaufen lassen, ohne dass jemand
        # auf START klicken muss.
        def _auto_start():
            time.sleep(2.0)
            window.write_event_value("START", None)
        threading.Thread(target=_auto_start, daemon=True).start()
        _append_log(window, "Nachtbetrieb aktiv — Auto-START in 2 s, "
                            "Spektrogramm und Popups deaktiviert")

    # A/B-Wirksamkeitsmessung (Erweiterung #10): Callback-Closure registrieren.
    # audio_callback (sounddevice-Thread) ruft _ab_done_cb(db_val) auf —
    # identisches Muster wie on_pattern_matched etc.
    def _on_ab_done(db_val):
        window.write_event_value("-AB-RESULT-", db_val)
    _ab_done_cb = _on_ab_done

    # Adaptive Notch (Erweiterung #7): Toggle-Zustand im GUI-Thread spiegeln.
    # spectrogram kann beim Toggle noch None sein (Fenster nie geoeffnet) —
    # der Wunsch-Zustand muss das spaetere Oeffnen ueberleben.
    _adaptive_on = _saved_adaptive

    def _on_notch_change(freqs, source="click"):
        """Laeuft im PLOT-Thread des Spektrogramms, NICHT im GUI-Thread!
        NotchBank.set_freqs ist lock-frei (Slot-Swap); das GUI-Label darf
        aus fremden Threads NUR via write_event_value aktualisiert werden.
        source (Erw. #13): click | auto | adaptive | learn."""
        nonlocal _last_notch_freqs
        _notch_bank.set_freqs(freqs)
        _last_notch_freqs = list(freqs)          # #11: fuer Persistenz beim Schliessen
        window.write_event_value("-NOTCH-CHANGED-", (list(freqs), source))

    def _on_auto_suggest(freq, seconds):
        """Laeuft im PLOT-Thread des Spektrogramms, NICHT im GUI-Thread!
        sg.popup_yes_no() ist hier VERBOTEN (falscher Thread / kein Tk-Kontext
        des Hauptfensters) — nur Event an den Haupt-GUI-Thread weiterreichen."""
        window.write_event_value("-AUTO-NOTCH-", (freq, seconds))

    def _on_spectro_saved(msg, ok):
        """Laeuft im PLOT-Thread des Spektrogramms, NICHT im GUI-Thread!
        Nur Event weiterreichen — sg.popup ist hier VERBOTEN."""
        window.write_event_value("-SPECTRO-SAVED-", (msg, ok))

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
                                            on_learn_done=_on_learn_done,
                                            initial_notches=_saved_notches)  # #11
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

    # BUG-08 fix: DB-Fehler als deutsches Popup, kein Crash
    try:
        pattern_db = PatternDB()
        n_patterns = len(pattern_db.list_patterns())
        if n_patterns:
            window["-STATUS-"].update(f"Bereit — {n_patterns} Muster in Datenbank",
                                      text_color=_DIM)
    except Exception as _db_err:
        sg.popup_error(
            f"Muster-Datenbank konnte nicht geöffnet werden:\n{_db_err}\n\n"
            "Muster-Lernen ist deaktiviert.",
            title="Datenbankfehler", background_color=_SURF, text_color=_TEXT,
        )
        pattern_db = None

    cal = load_calibration()
    if cal:
        window["-STATUS-"].update(
            f"Kalibrierung vom {cal.get('measured_at', '?')} geladen",
            text_color=_DIM)

    def _meter_tick():
        if not _meter_timer_active:
            return
        window.write_event_value("-METER-", None)
        t = threading.Timer(_METER_S, _meter_tick)
        t.daemon = True
        t.start()
    # Review 2026-07-17: auch der ERSTE Timer muss daemon sein — ein
    # non-daemon Timer haelt den Prozess nach Fensterschluss am Leben.
    _t0 = threading.Timer(_METER_S, _meter_tick)
    _t0.daemon = True
    _t0.start()

    def _log_tick():
        # BUG-05 fix: check flag so stopped chains don't restart themselves
        if not _log_timer_active:
            return
        if audio_io and audio_io.is_running():
            log_status()
        if _log_timer_active:
            t = threading.Timer(60.0, _log_tick)
            t.daemon = True
            t.start()

    # #11-Fix: mit den gespeicherten Notches initialisieren — sonst wischt ein
    # App-Schliessen OHNE Spektrogramm-Oeffnen die persistierten Notches aus
    # settings.json (Save schrieb vorher immer [] zurueck).
    _last_notch_freqs = list(_saved_notches)   # #11: Persistenz beim Schliessen
    # Erweiterung #13: separater Diff-Basis-Stand fuer NOTCH_ADD/REMOVE-Events.
    # NICHT _last_notch_freqs verwenden: das wird bereits im Plot-Thread
    # (_on_notch_change) auf den NEUEN Stand gesetzt, bevor der GUI-Thread
    # -NOTCH-CHANGED- verarbeitet — der Diff waere immer leer.
    _notch_diff_base = list(_saved_notches)

    while True:
        event, values = window.read(timeout=500)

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
            event_log.log("BAND_CHANGE", freq_hz=round(_freq_low, 1),
                          extra=f"high={_freq_high:.0f}Hz")

        if event in (sg.WIN_CLOSED, None):
            # Settings beim Schließen speichern (values enthält letzte Widget-Zustände)
            if isinstance(values, dict):
                save_settings({
                    "input_device_index":  device_index_from_selection(
                                               values.get("-INPUT-", "")),
                    "output_device_index": device_index_from_selection(
                                               values.get("-OUTPUT-", "")),
                    "mic_gain":            int(_mic_gain),
                    "mode_wide":           bool(values.get("-WIDE-", False)),
                    "freq_low":            float(_freq_low),
                    "freq_high":           float(_freq_high),
                    "adaptive_notch":      bool(values.get("-ADAPT-NOTCH-",
                                                           _adaptive_on)),
                    "predictive":          bool(values.get("-PRED-ON-", _pred_enabled)),
                    "notch_freqs":         list(_last_notch_freqs),              # #11
                    "tonal_on":            bool(values.get("-TONAL-ON-",
                                                           _tonal_synth.enabled)),
                    "tonal_freqs":         str(values.get("-TONAL-FREQS-",
                                                          _saved_tonal_freqs)),
                    "tonal_amp":           int(values.get("-TONAL-AMP-",
                                                         _saved_tonal_amp)),
                    "watchdog_on":         bool(values.get("-WATCHDOG-ON-", False)),
                })
            break

        # ── START ─────────────────────────────────────────────────────────────
        elif event == "START":
            if audio_io and audio_io.is_running():
                sg.popup_error(
                    "ANC läuft bereits.\nBitte zuerst STOP drücken.",
                    title="Fehler", background_color=_SURF, text_color=_TEXT,
                )
                continue
            try:
                in_idx  = device_index_from_selection(values["-INPUT-"])
                out_idx = device_index_from_selection(values["-OUTPUT-"])
                # Frequenz-Gate (Erweiterung #5): Band kommt aus den Slidern
                # (validierte Modul-Globals, nicht values[] — die Radios sind
                # nur noch Presets, die die Slider setzen).
                freq_low, freq_high = _freq_low, _freq_high

                cal = load_calibration()
                # Guard (#4): quality_ok=False → Kalibrierung nicht anwenden,
                # sonst vergiften unplausible Werte (z.B. Delay=1) den Filter.
                if cal and not cal.get("quality_ok", True):
                    print("WARNUNG: Gespeicherte Kalibrierung hat "
                          "quality_ok=False — verwende Config-Defaults.")
                    cal = None
                fl  = cal["filter_length"]                              if cal else config.FILTER_LENGTH
                mu  = cal["mu"]                                         if cal else config.MU
                spd = cal.get("secondary_path_delay",
                              config.SECONDARY_PATH_DELAY)              if cal else config.SECONDARY_PATH_DELAY

                # Gate adaptiv aus der Kalibrierung: GATE_CAL_OFFSET_DB (6 dB)
                # ueber gemessenem Rauschboden (geclippt auf -75..-30 dBFS).
                # Frueher +10 dB / min -70: leiser Trittschall-Bass von oben
                # (-65..-70 dBFS) kam damit nicht durchs Gate.
                _gate_dbfs = float(config.GATE_THRESHOLD_DBFS)
                if cal and cal.get("noise_floor_dbfs") is not None:
                    _gate_dbfs = float(np.clip(
                        cal["noise_floor_dbfs"] + config.GATE_CAL_OFFSET_DB,
                        -75.0, -30.0))

                anc_filter = FxLMSFilter(
                    filter_length=fl, mu=mu,
                    freq_low=freq_low, freq_high=freq_high,
                    secondary_path_delay=spd,
                    gate_threshold_dbfs=_gate_dbfs,
                )
                anc_filter.start()
                _trittschall_count = 0
                _pg_nuisance_count = 0              # Erw. #24: NUISANCE-Zähler zurücksetzen
                _last_logged_events = 0             # Erw. #13: Delta-Basis fuer log_status()
                _db_history.clear()
                _rms_history.clear()
                if spectrogram is not None:          # NEU: Anzeige leeren
                    spectrogram.reset()
                _notch_bank.reset_state()        # Einschwingzustand nullen

                audio_io = AudioIO(input_device=in_idx, output_device=out_idx,
                                   process_callback=audio_callback)
                audio_io.start()

                # Analytics: pro Session neu instanziieren (saubere Session-Stats)
                analytics = Analytics()
                analytics.start()
                analytics.on_anomaly = lambda typ, msg: window.write_event_value(
                    "-ANALYTICS-WARN-", (typ, msg))

                if visualizer is None:
                    visualizer = Visualizer()

                if pattern_db is not None:
                    pattern_learner = PatternLearner(pattern_db)

                    def _on_matched(name, score):
                        window.write_event_value("-PATTERN_MATCH-", (name, score))
                    def _on_saved(name):
                        window.write_event_value("-PATTERN_SAVED-", name)
                    def _on_protected(label, reason):
                        window.write_event_value("-PROTECTED-", (label, reason))

                    pattern_learner.on_pattern_matched  = _on_matched
                    pattern_learner.on_pattern_saved    = _on_saved
                    pattern_learner.on_signal_protected = _on_protected

                    # BUG-02 fix: initial DB-Lookup im Hintergrund-Thread statt Audio-Callback.
                    # Predictive ANC (2026-07-06): zuerst Early-Match-Polling —
                    # try_early_match() greift schon nach 4 gepufferten Bloecken
                    # (~6 ms Audio) und laedt bei Score > 0.92 die Gewichte
                    # SOFORT via preload_weights() (Warmup wird uebersprungen,
                    # _gain startet >= 0.3). Erst wenn innerhalb von 1.5 s kein
                    # Early-Match gelingt, folgt das regulaere try_match_and_load()
                    # mit vollem Puffer + Klassifikation (wie bisher nach ~2 s).
                    def _do_initial_match(pl=pattern_learner, af=anc_filter):
                        deadline = time.time() + 1.5
                        while time.time() < deadline:
                            match = pl.try_early_match()
                            if match is not None:
                                af.preload_weights(match["weights"])
                                af.open_pattern_gate()   # DB-Match → Gate sofort öffnen (Erw. #24)
                                return
                            time.sleep(0.01)
                        time.sleep(0.5)  # feed() hat jetzt sicher vollen Puffer
                        match = pl.try_match_and_load()
                        if match is not None:
                            af.set_weights(match["weights"])
                            af.open_pattern_gate()   # DB-Match → Gate sofort öffnen (Erw. #24)
                    threading.Thread(target=_do_initial_match, daemon=True).start()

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
                        event_log.log("PATTERN_MATCH", quelle="schritt",
                                      pattern_id=pid, muster_name=name,
                                      wert_ms=(round(float(mean_ms), 1)
                                               if mean_ms else None),
                                      extra=f"score={score:.2f}")
                        window.write_event_value("-FOOTSTEP-MATCH-", (name, score))

                    def _on_footstep_saved(pid, name):
                        window.write_event_value("-FOOTSTEP-SAVED-", name)

                    pattern_learner.on_footstep_matched = _on_footstep_matched
                    pattern_learner.on_footstep_saved = _on_footstep_saved
                else:
                    pattern_learner = None
                    step_predictor = None

                event_log.log("ANC_START",
                              extra=f"band={freq_low:.0f}-{freq_high:.0f}Hz;"
                                    f"gate={_gate_dbfs:.0f}dBFS")
                window["-DOT-"].update(text_color=_GRN)
                # Host-Modus anzeigen; bei WASAPI-Exclusive-Fehlschlag deutsche Warnung
                if audio_io.fallback_warning:
                    window["-STATUS-"].update(f"⚠ {audio_io.fallback_warning}",
                                              text_color="#ff9900")
                    _append_log(window, audio_io.fallback_warning)
                else:
                    window["-STATUS-"].update(
                        f"Aktiv ({audio_io.host_mode})" if audio_io.host_mode else "Aktiv",
                        text_color=_TEXT)
                window["-PATTERN-"].update("— (suche...)")
                window["-AB-TEST-"].update(disabled=False)

                # BUG-05 fix: nur eine Timer-Kette starten, auch bei mehrfachem START
                # Review 2026-07-17: daemon=True — der non-daemon 60-s-Timer
                # blockierte den Prozess-Exit bis zu 60 s nach Fensterschluss.
                if not _log_timer_active:
                    _log_timer_active = True
                    _lt = threading.Timer(60.0, _log_tick)
                    _lt.daemon = True
                    _lt.start()

                # Watchdog (Erweiterung #12): Thread starten wenn Checkbox aktiv
                if values.get("-WATCHDOG-ON-", False):
                    _watchdog_enabled = True
                    _last_callback_ts = time.time()   # Basis-Timestamp setzen
                    threading.Thread(target=_watchdog_loop, args=(window,),
                                     daemon=True).start()
                    window["-WATCHDOG-STATUS-"].update("aktiv", text_color=_GRN)

            except Exception as e:
                sg.popup_error(f"Fehler beim Starten:\n{e}", title="Fehler",
                               background_color=_SURF, text_color=_TEXT)

        # ── STOP ──────────────────────────────────────────────────────────────
        elif event == "STOP":
            _watchdog_enabled = False   # Watchdog vor manuellem STOP deaktivieren
            window["-WATCHDOG-STATUS-"].update("inaktiv", text_color=_DIM)
            event_log.log("ANC_STOP")
            # Lernmodus (Erweiterung #8): STOP bricht eine laufende
            # Lernphase ab — ohne Audio-Stream gibt es nichts zu lernen.
            # cancel_learning() -> Plot-Thread feuert -LEARN-DONE-
            # (cancelled=True) -> _reset_learn_ui hebt den Mute auf.
            if _learn_ui_active and spectrogram is not None:
                spectrogram.cancel_learning()
            # audio_io.stop() blockiert bis zum Fade-out → eigener Thread verhindert GUI-Freeze
            def _do_stop():
                global _log_timer_active
                _log_timer_active = False  # BUG-05 fix: Timer-Kette stoppen
                try:
                    if audio_io:
                        audio_io.stop()
                except Exception:
                    pass
                if anc_filter:
                    anc_filter.stop()
                if pattern_learner:
                    pattern_learner.reset()
                global step_predictor
                if step_predictor:
                    step_predictor.stop()
                    step_predictor = None
                _anti_buf.clear()
                # Analytics stoppen + Session-Report erstellen (non-blocking: eigener Thread)
                if analytics is not None:
                    try:
                        report = analytics.stop()
                        if report:
                            window.write_event_value("-ANALYTICS-REPORT-", report)
                    except Exception:
                        pass
                window.write_event_value("-STOP_DONE-", None)

            threading.Thread(target=_do_stop, daemon=True).start()
            window["-STATUS-"].update("Wird gestoppt...", text_color=_DIM)

        elif event == "-STOP_DONE-":
            _ab_running = False
            window["-AB-TEST-"].update(disabled=True)
            window["-AB-STATUS-"].update("")
            window["-DOT-"].update(text_color="#cc2222")
            window["-STATUS-"].update("Gestoppt", text_color=_DIM)
            window["-PATTERN-"].update("—")

        # ── KALIBRIERUNG ──────────────────────────────────────────────────────
        elif event == "KALIBRIERUNG":
            # Guard: Kalibrierung während laufendem ANC würde den Audio-Stream stören
            if audio_io and audio_io.is_running():
                sg.popup_error(
                    "ANC läuft noch.\nBitte zuerst STOP drücken, dann kalibrieren.",
                    title="Fehler", background_color=_SURF, text_color=_TEXT,
                )
                continue
            dev_idx = device_index_from_selection(values["-INPUT-"])
            out_idx = device_index_from_selection(values["-OUTPUT-"])
            if dev_idx is None or out_idx is None:
                sg.popup_error("Bitte zuerst Ein- und Ausgabegeraet auswaehlen.",
                               title="Fehler", background_color=_SURF, text_color=_TEXT)
                continue
            window["-STATUS-"].update("Kalibrierung laeuft...", text_color=_DIM)
            window.refresh()

            def _do_cal(idx=dev_idx, oidx=out_idx):
                try:
                    result = run_calibration(
                        idx,
                        status_callback=lambda m: window.write_event_value("-CAL_MSG-", m),
                        output_device=oidx,
                        n_sweeps=config.CALIBRATION_SWEEPS,
                    )
                    window.write_event_value("-CAL_DONE-", result)
                except Exception as ex:
                    window.write_event_value("-CAL_ERR-", str(ex))

            threading.Thread(target=_do_cal, daemon=True).start()

        elif event == "-CAL_MSG-":
            window["-STATUS-"].update(values[event], text_color=_DIM)

        elif event == "-CAL_DONE-":
            r = values[event]
            snr        = r.get("snr_db", "?")
            quality_ok = r.get("quality_ok", True)
            snr_label  = f"{snr} dB  ✓ OK" if quality_ok else f"{snr} dB  ✗ ZU SCHWACH"
            warn = "" if quality_ok else (
                "\n\nWARNUNG: Signal zu schwach fuer zuverlaessige Kalibrierung.\n"
                "→ Lautstaerke der Box erhoehen\n"
                "→ Mikrofon naeher an die Box stellen\n"
                "→ ASIO4ALL-Mixer pruefen (Ausgang aktiv?)"
            )
            sg.popup(
                f"Kalibrierung abgeschlossen!\n\n"
                f"Mikrofon-Peak:     {r.get('mic_peak_dbfs', '?')} dBFS\n"
                f"Rauschboden:       {r.get('noise_floor_dbfs', '?')} dBFS\n"
                f"SNR:               {snr_label}\n\n"
                f"Filterlaenge:      {r['filter_length']}\n"
                f"mu:                {r['mu']}\n"
                f"Raumverstaerkung:  {r['room_gain']:.3f}"
                f"{warn}",
                title="Kalibrierung",
                background_color=_SURF, text_color=_TEXT,
            )
            window["-STATUS-"].update(
                "Kalibrierung gespeichert" if quality_ok else "Kalibrierung: Signal schwach!",
                text_color=_DIM,
            )

        elif event == "-CAL_ERR-":
            sg.popup_error(f"Kalibrierung fehlgeschlagen:\n{values[event]}", title="Fehler",
                           background_color=_SURF, text_color=_TEXT)
            window["-STATUS-"].update("Bereit", text_color=_DIM)

        # ── LATENZ-MESSUNG (Erweiterung #14) ──────────────────────────────
        elif event == "-LATENZ-":
            if audio_io and audio_io.is_running():
                sg.popup_error(
                    "ANC laeuft noch.\nBitte zuerst STOP druecken.",
                    title="Fehler", background_color=_SURF, text_color=_TEXT)
                continue
            in_idx  = device_index_from_selection(values["-INPUT-"])
            out_idx = device_index_from_selection(values["-OUTPUT-"])
            if in_idx is None or out_idx is None:
                sg.popup_error("Bitte zuerst Ein- und Ausgabegeraet auswaehlen.",
                               title="Fehler", background_color=_SURF, text_color=_TEXT)
                continue
            window["-STATUS-"].update("Latenz-Messung laeuft...", text_color=_DIM)
            window.refresh()

            def _do_latenz(ii=in_idx, oi=out_idx):
                try:
                    ms = _measure_latency(ii, oi)
                    window.write_event_value("-LATENZ-DONE-", ms)
                except Exception as ex:
                    window.write_event_value("-LATENZ-ERR-", str(ex))

            threading.Thread(target=_do_latenz, daemon=True).start()

        elif event == "-LATENZ-DONE-":
            ms = float(values[event])
            try:
                cfg_path = os.path.abspath(config.__file__).replace(".pyc", ".py")
                with open(cfg_path, "r", encoding="utf-8") as _f:
                    _src = _f.read()
                _new = re.sub(
                    r"PRED_LATENCY_OFFSET_MS\s*=\s*[0-9.]+",
                    f"PRED_LATENCY_OFFSET_MS = {ms:.1f}",
                    _src,
                )
                with open(cfg_path, "w", encoding="utf-8") as _f:
                    _f.write(_new)
                config.PRED_LATENCY_OFFSET_MS = ms
            except Exception as _e:
                _append_log(window, f"Warnung: config.py nicht aktualisiert: {_e}")
            sg.popup(
                f"Latenz: {ms:.1f} ms — gespeichert",
                title="Latenz-Messung",
                background_color=_SURF, text_color=_TEXT,
            )
            window["-STATUS-"].update(f"Latenz {ms:.1f} ms gespeichert", text_color=_DIM)
            _append_log(window, f"Latenz-Messung: {ms:.1f} ms → PRED_LATENCY_OFFSET_MS")

        elif event == "-LATENZ-ERR-":
            sg.popup_error(
                f"Latenz-Messung fehlgeschlagen:\n{values[event]}",
                title="Fehler", background_color=_SURF, text_color=_TEXT)
            window["-STATUS-"].update("Bereit", text_color=_DIM)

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

        # ── MIC-GAIN ──────────────────────────────────────────────────────────
        elif event == "-MIC-GAIN-":
            _mic_gain = float(values["-MIC-GAIN-"])
            window["-GAIN-LABEL-"].update(f"{_mic_gain:.0f}x")

        # -- PIEZO-PRESET
        elif event == "-PIEZO-PRESET-":
            _mic_gain = 8.0
            window["-MIC-GAIN-"].update(value=8)
            window["-GAIN-LABEL-"].update("8x")
            sg.popup(
                "Piezo-Voreinstellung aktiv.\n\n"
                "Mic-Gain auf 8x gesetzt.\n\n"
                "Wichtig: Kalibrierung neu starten!\n"
                "Der Sekundaerpfad hat sich mit dem neuen\n"
                "Lautsprecher (Orizan AUX) geaendert.",
                title="Piezo-Preset",
                background_color=_SURF, text_color=_TEXT
            )

        # ── AUFNEHMEN ─────────────────────────────────────────────────────────
        elif event == "-REC-":
            if _rec_busy:
                continue
            in_idx = device_index_from_selection(values["-INPUT-"])
            if in_idx is None:
                sg.popup_error("Bitte zuerst Eingabegeraet auswaehlen.", title="Fehler",
                               background_color=_SURF, text_color=_TEXT)
                continue
            if audio_io and audio_io.is_running():
                sg.popup_error("ANC stoppen vor der Aufnahme.", title="Fehler",
                               background_color=_SURF, text_color=_TEXT)
                continue
            _rec_busy = True
            window["-REC-"].update(disabled=True, text="Aufnahme...")
            window["-PLAY-"].update(disabled=True)
            window["-STATUS-"].update("Nehme 10 Sekunden auf...", text_color=_DIM)

            def _do_rec(idx=in_idx):
                global _rec_buffer, _rec_busy
                try:
                    n   = int(config.SAMPLE_RATE * 10.0)
                    buf = sd.rec(n, samplerate=config.SAMPLE_RATE, channels=1,
                                 device=idx, dtype="float32")
                    sd.wait()
                    _rec_buffer = buf[:, 0]
                    window.write_event_value("-REC_DONE-", None)
                except Exception as ex:
                    _rec_busy = False
                    window.write_event_value("-REC_ERR-", str(ex))

            threading.Thread(target=_do_rec, daemon=True).start()

        elif event == "-REC_DONE-":
            _rec_busy = False
            window["-REC-"].update(disabled=False, text="Aufnehmen (10s)")
            window["-PLAY-"].update(disabled=False)
            peak_dbfs = 20.0 * np.log10(max(float(np.max(np.abs(_rec_buffer))), 1e-10))
            rms_dbfs  = 20.0 * np.log10(max(float(np.sqrt(np.mean(_rec_buffer ** 2))), 1e-10))
            window["-STATUS-"].update(f"Aufnahme fertig — Peak {peak_dbfs:.1f} dBFS",
                                      text_color=_DIM)
            _append_log(window, f"Aufnahme 10s: Peak={peak_dbfs:.1f} dBFS  RMS={rms_dbfs:.1f} dBFS")

        elif event == "-REC_ERR-":
            _rec_busy = False
            window["-REC-"].update(disabled=False, text="Aufnehmen (10s)")
            sg.popup_error(f"Aufnahme fehlgeschlagen:\n{values[event]}", title="Fehler",
                           background_color=_SURF, text_color=_TEXT)

        # ── WIEDERGEBEN ───────────────────────────────────────────────────────
        elif event == "-PLAY-":
            if _rec_buffer is None:
                continue
            out_idx = device_index_from_selection(values["-OUTPUT-"])
            if out_idx is None:
                sg.popup_error("Bitte zuerst Ausgabegeraet auswaehlen.", title="Fehler",
                               background_color=_SURF, text_color=_TEXT)
                continue

            def _do_play(buf=_rec_buffer, idx=out_idx, gain=_mic_gain):
                try:
                    amplified = np.clip(buf * gain, -1.0, 1.0)
                    sd.play(amplified, samplerate=config.SAMPLE_RATE, device=idx)
                    sd.wait()
                    window.write_event_value("-PLAY_DONE-", None)
                except Exception as ex:
                    window.write_event_value("-PLAY_ERR-", str(ex))

            threading.Thread(target=_do_play, daemon=True).start()
            window["-STATUS-"].update("Wiedergabe laeuft...", text_color=_DIM)

        elif event == "-PLAY_DONE-":
            window["-STATUS-"].update("Wiedergabe beendet", text_color=_DIM)

        elif event == "-PLAY_ERR-":
            sg.popup_error(f"Wiedergabe fehlgeschlagen:\n{values[event]}", title="Fehler",
                           background_color=_SURF, text_color=_TEXT)

        # ── TEST-OUT ─────────────────────────────────────────────────────────────
        elif event == "-TEST-OUT-":
            out_idx = device_index_from_selection(values["-OUTPUT-"])
            if out_idx is None:
                sg.popup_error("Bitte zuerst Ausgabegeraet auswaehlen.", title="Fehler",
                               background_color=_SURF, text_color=_TEXT)
                continue
            def _do_tone(idx=out_idx):
                try:
                    sr = config.SAMPLE_RATE
                    t  = np.linspace(0, 1.0, sr, endpoint=False)
                    sine = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
                    sd.play(sine, samplerate=sr, device=idx)
                    sd.wait()
                    window.write_event_value("-TONE-DONE-", None)
                except Exception as ex:
                    window.write_event_value("-TEST-ERR-", str(ex))
            threading.Thread(target=_do_tone, daemon=True).start()
            window["-STATUS-"].update("Testton 440 Hz...", text_color=_DIM)

        elif event == "-TONE-DONE-":
            window["-STATUS-"].update("Testton abgespielt", text_color=_DIM)

        elif event == "-TEST-ERR-":
            sg.popup_error(f"Test fehlgeschlagen:\n{values[event]}", title="Fehler",
                           background_color=_SURF, text_color=_TEXT)

        # ── TEST-IN ──────────────────────────────────────────────────────────────
        elif event == "-TEST-IN-":
            if _mic_check_active:
                continue
            in_idx = device_index_from_selection(values["-INPUT-"])
            if in_idx is None:
                sg.popup_error("Bitte zuerst Eingabegeraet auswaehlen.", title="Fehler",
                               background_color=_SURF, text_color=_TEXT)
                continue
            if audio_io and audio_io.is_running():
                sg.popup_error("ANC stoppen vor Mic-Test.", title="Fehler",
                               background_color=_SURF, text_color=_TEXT)
                continue
            _mic_check_active = True
            window["-MIC-LEVEL-"].update(visible=True, current_count=0)
            window["-MIC-DB-"].update(visible=True, value="---")
            window["-TEST-IN-"].update(disabled=True)
            window["-STATUS-"].update("Mic-Pegel 5s...", text_color=_DIM)

            def _mic_monitor(idx=in_idx):
                global _mic_check_active
                try:
                    chunk = int(config.SAMPLE_RATE * 0.1)
                    end_t = time.time() + 5.0
                    with sd.InputStream(device=idx, channels=1,
                                        samplerate=config.SAMPLE_RATE,
                                        dtype="float32", blocksize=chunk) as stream:
                        while time.time() < end_t and _mic_check_active:
                            data, _ = stream.read(chunk)
                            rms  = float(np.sqrt(np.mean(data ** 2)))
                            dbfs = 20.0 * np.log10(max(rms, 1e-10))
                            pct  = max(0, min(100, int((dbfs + 60) * 100 / 60)))
                            window.write_event_value("-MIC-TICK-", (pct, dbfs))
                except Exception as ex:
                    window.write_event_value("-TEST-ERR-", str(ex))
                finally:
                    _mic_check_active = False
                    window.write_event_value("-MIC-DONE-", None)

            threading.Thread(target=_mic_monitor, daemon=True).start()

        elif event == "-MIC-TICK-":
            pct, dbfs = values[event]
            window["-MIC-LEVEL-"].update(current_count=pct)
            window["-MIC-DB-"].update(value=f"{dbfs:.1f} dB")

        elif event == "-MIC-DONE-":
            _mic_check_active = False
            window["-MIC-LEVEL-"].update(visible=False, current_count=0)
            window["-MIC-DB-"].update(visible=False, value="---")
            window["-TEST-IN-"].update(disabled=False)
            window["-STATUS-"].update("Mic-Test beendet", text_color=_DIM)

        # ── SPEKTRUM ──────────────────────────────────────────────────────────
        elif event == "Spektrum-Fenster oeffnen":
            if visualizer is None:
                visualizer = Visualizer()
            visualizer.start()

        # ── SPEKTROGRAMM ──────────────────────────────────────────────────────
        elif event == "Spektrogramm oeffnen":
            if nacht_mode:
                _append_log(window, "Spektrogramm im Nachtbetrieb deaktiviert")
                continue
            _ensure_spectrogram()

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

        # ── MUSTER VERWALTEN ──────────────────────────────────────────────────
        elif event == "Muster verwalten":
            if pattern_db is None:
                sg.popup_error(
                    "Muster-Datenbank ist nicht verfügbar.\n"
                    "Die DB konnte beim Start nicht geöffnet werden.",
                    title="Fehler", background_color=_SURF, text_color=_TEXT,
                )
                continue
            show_pattern_manager(pattern_db, window)

        # ── LAERMPROTOKOLL EXPORT (Erweiterung #13) ───────────────────────────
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

        # ── DASHBOARD (Feature #19) ───────────────────────────────────────────
        elif event == "-DASHBOARD-":
            # Startet dashboard.py als eigenständigen Subprozess (eigenes Fenster).
            # Daemon-Thread verhindert, dass der Subprozess main.py blockiert.
            def _open_dashboard():
                import subprocess
                subprocess.run(
                    [sys.executable,
                     os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "dashboard.py")]
                )
            threading.Thread(target=_open_dashboard, daemon=True).start()
            _append_log(window, "Langzeit-Dashboard geöffnet")

        # ── PATTERN CALLBACKS ─────────────────────────────────────────────────
        elif event == "-PATTERN_MATCH-":
            name, score = values[event]
            event_log.log("PATTERN_MATCH", quelle="bass", muster_name=name,
                          extra=f"score={score:.2f}")
            window["-PATTERN-"].update(f"{name}  ({score:.0%})")
            window["-STATUS-"].update(f"Muster geladen: {name}", text_color=_TEXT)
            _append_log(window, f"Muster erkannt: {name} ({score:.0%})")

        elif event == "-PATTERN_SAVED-":
            name = values[event]
            window["-PATTERN-"].update(f"{name}  (neu)")
            window["-STATUS-"].update(f"Neues Muster gespeichert: {name}", text_color=_TEXT)
            _append_log(window, f"Neues Muster gespeichert: {name}")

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

        elif event == "-PROTECTED-":
            label, reason = values[event]
            color = "#ff9900" if label == nc.SPEECH else "#aa44ff"
            window["-CLASSIFIER-"].update(
                f"{nc.label_de(label)} — nicht gespeichert", text_color=color)
            _append_log(window, f"Geschuetzt: {nc.label_de(label)} — {reason}")

        # ── NOTCH-FILTER (Erweiterung #2) ─────────────────────────────────────
        elif event == "-NOTCH-CHANGED-":
            freqs, notch_src = values[event]
            label = ",  ".join(f"{f:.0f} Hz" for f in freqs) if freqs else "—"
            window["-NOTCH-"].update(label)
            _append_log(window, f"Notch-Filter: {label}")
            # Erweiterung #13: Diff alt/neu -> ADD/REMOVE-Ereignisse.
            # Beim Lernmodus (Satz-Ersetzung) entstehen so korrekt
            # n REMOVEs + m ADDs in einem Rutsch.
            # #11/#13-Fix: gegen _notch_diff_base diffen — _last_notch_freqs
            # traegt hier bereits den NEUEN Stand (Plot-Thread schreibt es in
            # _on_notch_change), der Diff dagegen war immer leer.
            for f in freqs:
                if f not in _notch_diff_base:
                    event_log.log("NOTCH_ADD", freq_hz=round(f, 1),
                                  quelle=notch_src)
            for f in _notch_diff_base:
                if f not in freqs:
                    event_log.log("NOTCH_REMOVE", freq_hz=round(f, 1),
                                  quelle=notch_src)
            _notch_diff_base = list(freqs)

        # ── AUTO-NOTCH-VORSCHLAG (Erweiterung #4) ─────────────────────────────
        elif event == "-AUTO-NOTCH-":
            freq, seconds = values[event]
            if spectrogram is None:
                continue            # Fenster weg, Vorschlag verwerfen
            if _adaptive_on:
                # Erweiterung #7: Adaptiv wurde eingeschaltet, waehrend der
                # Vorschlag schon unterwegs war -> Popup unterdruecken.
                # NICHT suggestion_result(freq, False): das wuerde die
                # Frequenz 5 min muten und den adaptiven Notch blockieren.
                spectrogram.dismiss_suggestion()
                continue
            ans = sg.popup_yes_no(
                f"{freq:.0f} Hz ist seit {seconds} Sekunden dominant.\n\n"
                f"Notch-Filter bei {freq:.1f} Hz setzen?",
                title="Stoerfrequenz erkannt",
                background_color=_SURF, text_color=_TEXT)
            accepted = (ans == "Yes")
            # Antwort zurueck an den Plot-Thread: bei Ja wird der Notch dort
            # gezeichnet + NotchBank via _on_notch_change/-NOTCH-CHANGED-
            # aktualisiert; bei Nein/X wird die Frequenz 5 min stummgeschaltet.
            spectrogram.suggestion_result(freq, accepted)
            if accepted:
                _append_log(window, f"Auto-Notch angenommen: {freq:.1f} Hz")
            else:
                _append_log(window, f"Auto-Notch abgelehnt: {freq:.1f} Hz "
                                    f"(5 min kein erneuter Vorschlag)")

        # ── ADAPTIVE NOTCH (Erweiterung #7) ───────────────────────────────────
        elif event == "-ADAPT-NOTCH-":
            _adaptive_on = bool(values["-ADAPT-NOTCH-"])
            if spectrogram is not None:
                spectrogram.set_adaptive(_adaptive_on)
            if _adaptive_on:
                _append_log(window, "Adaptive Notch AN — persistente "
                                    "Stoerlinien werden automatisch genotcht")
                if spectrogram is None or not spectrogram.is_open():
                    _append_log(window, "Hinweis: wirkt erst bei geoeffnetem "
                                        "Spektrogramm-Fenster")
            else:
                _append_log(window, "Adaptive Notch AUS — gesetzte Notches "
                                    "bleiben, Vorschlags-Popup wieder aktiv")

        # ── TONALE ANC (Erweiterung #9) ──────────────────────────────────────
        elif event == "-TONAL-ON-":
            _tonal_synth.set_enabled(bool(values["-TONAL-ON-"]))
            state = "AN" if _tonal_synth.enabled else "AUS"
            _append_log(window, f"Tonale ANC {state}")

        elif event == "-TONAL-SET-":
            raw = values.get("-TONAL-FREQS-", "")
            try:
                parsed = [float(x.strip()) for x in raw.split(",") if x.strip()]
                if not parsed:
                    raise ValueError("Keine Frequenzen eingegeben")
                _tonal_synth.set_freqs(parsed)
                liste = ", ".join(f"{f:.0f} Hz" for f in _tonal_synth.active_freqs)
                _append_log(window, f"Tonale ANC Frequenzen gesetzt: {liste}")
            except Exception as _te:
                sg.popup_error(
                    f"Ungueltige Frequenzeingabe:\n{_te}\n\n"
                    "Bitte kommagetrennte Zahlen eingeben, z.B. '50, 100, 150'.",
                    title="Fehler", background_color=_SURF, text_color=_TEXT)

        elif event == "-TONAL-AUTO-":
            window["-TONAL-AUTO-"].update("⏳")

            def _auto_worker():
                if audio_io and audio_io.is_running():
                    window.write_event_value(
                        "-TONAL-AUTO-DONE-",
                        "FEHLER: ANC muss gestoppt sein für Auto-Detect "
                        "(gleichzeitige Streams nicht möglich)")
                    return
                peaks, err = _detect_tonal_freqs(duration_s=2.0, top_n=3)
                if err and not peaks:
                    window.write_event_value("-TONAL-AUTO-DONE-", f"FEHLER: {err}")
                else:
                    freq_str = ", ".join(f"{f:.0f}" for f in peaks)
                    window.write_event_value("-TONAL-AUTO-DONE-", freq_str)

            threading.Thread(target=_auto_worker, daemon=True).start()

        elif event == "-TONAL-AUTO-DONE-":
            result = values["-TONAL-AUTO-DONE-"]
            window["-TONAL-AUTO-"].update("🔍 Auto")
            if result.startswith("FEHLER"):
                sg.popup_error(result, title="Auto-Detect Fehler",
                               background_color=_SURF, text_color=_TEXT)
            else:
                window["-TONAL-FREQS-"].update(result)
                _append_log(window,
                            f"Auto-Detect: {result} Hz erkannt — bitte 'Setzen' klicken")

        elif event == "-TONAL-AMP-":
            amp = float(values["-TONAL-AMP-"]) / 10.0
            _tonal_synth.set_amplitude(amp)
            window["-TONAL-AMP-LBL-"].update(f"{amp:.1f}")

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
            # Review 2026-07-17: Gegenrichtung zum A/B-Guard — Lernmodus
            # wuerde auch die AN-Phase der laufenden Messung muten und das
            # Ergebnis (~0 dB) entwerten.
            if _ab_running:
                sg.popup_error(
                    "A/B-Wirksamkeitsmessung laeuft noch (max. 12 s).\n"
                    "Bitte kurz warten, dann Lernmodus starten.",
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
            if not cancelled:
                event_log.log("LEARN_DONE",
                              extra=(";".join(f"{f:.1f}Hz" for f in freqs)
                                     if freqs else "keine"))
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

        # ── A/B-WIRKSAMKEITSMESSUNG (Erweiterung #10) ─────────────────────────
        elif event == "-AB-TEST-":
            if not (audio_io and audio_io.is_running()) or _ab_running:
                continue
            if _learn_ui_active or _learn_muted:
                # Lernmodus muted den Gegenschall — AN- und AUS-Phase waeren
                # identisch, das Ergebnis (~0 dB) waere bedeutungslos.
                window["-AB-STATUS-"].update("Nicht im Lernmodus möglich",
                                             text_color="#ff9900")
                continue
            _ab_phase   = 0
            _ab_cycle   = 0
            _ab_blocks  = _AB_PHASE_BLOCKS
            _ab_sum_on  = 0.0
            _ab_sum_off = 0.0
            _ab_n_on    = 0
            _ab_n_off   = 0
            _ab_running = True
            window["-AB-TEST-"].update(disabled=True)
            window["-AB-STATUS-"].update("A/B-Test läuft (12s)...")
            window["-STATUS-"].update("A/B-Wirksamkeitstest läuft...", text_color=_DIM)
            _append_log(window, "A/B-Wirksamkeitstest gestartet (3 × 2s AN / 3 × 2s AUS)")

        elif event == "-AB-RESULT-":
            db_val = float(values[event])
            window["-AB-TEST-"].update(disabled=False)
            if db_val >= 0:
                msg = f"Dämpfung: {db_val:.1f} dB"
                col = _GRN
            else:
                msg = f"Dämpfung: {db_val:.1f} dB  (ANC verschlechtert)"
                col = "#ff9900"
            window["-AB-STATUS-"].update(msg, text_color=col)
            window["-STATUS-"].update(msg, text_color=col)
            _append_log(window, f"A/B-Wirksamkeitstest: {msg}")
            sg.popup(
                f"A/B-Wirksamkeitsmessung\n\n{msg}\n\n"
                "Mikrofon-Eingang mit/ohne ANC verglichen.",
                title="Wirksamkeitsmessung",
                background_color=_SURF, text_color=_TEXT,
            )

        # ── WATCHDOG (Erweiterung #12) ────────────────────────────────────────
        elif event == "-WATCHDOG-ON-":
            want_on = bool(values["-WATCHDOG-ON-"])
            if want_on and audio_io and audio_io.is_running():
                _watchdog_enabled = True
                _last_callback_ts = time.time()
                threading.Thread(target=_watchdog_loop, args=(window,),
                                 daemon=True).start()
                window["-WATCHDOG-STATUS-"].update("aktiv", text_color=_GRN)
                _append_log(window, "Watchdog aktiviert — Stream-Überwachung AN")
            elif not want_on:
                _watchdog_enabled = False
                window["-WATCHDOG-STATUS-"].update("inaktiv", text_color=_DIM)
                _append_log(window, "Watchdog deaktiviert")
            else:
                # Checkbox aktiviert, aber ANC läuft noch nicht — startet beim START
                window["-WATCHDOG-STATUS-"].update("wartet...", text_color=_DIM)

        elif event == "-WATCHDOG-RESTART-":
            # Doppel-Feuern verhindern: erster Handler setzt _watchdog_enabled=False,
            # ein zweites -WATCHDOG-RESTART- (paralleler Thread) landet danach hier
            # und wird ignoriert — verhindert doppelten Stop+Start-Zyklus.
            if not _watchdog_enabled:
                continue
            # Watchdog hat Stall erkannt → Stream stoppen und neu starten
            _watchdog_restarts += 1
            window["-WATCHDOG-COUNT-"].update(f"Neustarts: {_watchdog_restarts}")
            window["-WATCHDOG-STATUS-"].update("Neustart...", text_color="#ff9900")
            window["-STATUS-"].update(f"Watchdog: Neustart #{_watchdog_restarts}",
                                      text_color="#ff9900")
            _append_log(window, f"Watchdog: Stream-Neustart #{_watchdog_restarts}")
            event_log.log("WATCHDOG_RESTART", extra=f"restart={_watchdog_restarts}")
            _watchdog_enabled = False   # kein zweiter Restart während laufendem Neustart
            _ab_running = False
            window["-AB-STATUS-"].update("")   # veralteten A/B-Status löschen
            if _learn_ui_active and spectrogram is not None:
                spectrogram.cancel_learning()

            def _do_watchdog_stop():
                global _log_timer_active, step_predictor
                _log_timer_active = False
                try:
                    if audio_io:
                        audio_io.stop()
                except Exception:
                    pass
                if anc_filter:
                    anc_filter.stop()
                if pattern_learner:
                    pattern_learner.reset()
                if step_predictor:
                    step_predictor.stop()
                    step_predictor = None
                _anti_buf.clear()
                if analytics is not None:
                    try:
                        analytics.stop()
                    except Exception:
                        pass
                window.write_event_value("-WATCHDOG-STOPPED-", None)

            threading.Thread(target=_do_watchdog_stop, daemon=True).start()

        elif event == "-WATCHDOG-STOPPED-":
            # Stream erfolgreich gestoppt — automatischer Neustart via START-Handler
            window.write_event_value("START", None)

        # ── ANALYTICS ─────────────────────────────────────────────────────────
        elif event == "-ANALYTICS-WARN-":
            typ, msg = values[event]
            _append_log(window, f"⚠ Analytics [{typ}]: {msg[:120]}")

        elif event == "-ANALYTICS-REPORT-":
            report = values[event]
            recs = report.get("recommendations", [])
            if recs and recs[0] != "Keine Auffaelligkeiten. System lief stabil.":
                # Nur wenn Handlungsempfehlungen vorhanden — kein Popup bei OK
                summary = "\n• ".join(recs[:3])
                _append_log(window, f"Session-Report: {summary[:200]}")

        # ── METER TICK ────────────────────────────────────────────────────────
        elif event == "-METER-":
            event_log.flush()      # Erweiterung #13: Event-Queue -> CSV (nur hier + Cleanup!)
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
            # Divergenz-Check: Engine hat Rueckkopplung erkannt und sich selbst
            # zurueckgesetzt (inkl. ~200 ms Output-Mute). Hier nur Anzeige —
            # non-blocking, kein Popup.
            if anc_filter is not None and anc_filter.divergence_detected:
                anc_filter.divergence_detected = False
                window["-STATUS-"].update(
                    "⚠ Rückkopplung erkannt — Filter zurückgesetzt",
                    text_color="#ff9900")
                _append_log(window,
                            "Rueckkopplung (Divergenz) erkannt — "
                            "Filter automatisch zurueckgesetzt")
            if anc_filter and audio_io and audio_io.is_running():
                s   = anc_filter.get_status()
                att = s["attenuation_db"]
                window["-ATT-"].update(f"{att / 30 * 100:.0f} %")
                window["-ATT-BAR-"].update(current_count=int(min(att, 30)))
                window["-ATT-PHASE-"].update(
                    "(Lernphase...)" if anc_filter.is_learning() else "")
                window["-LATENCY-"].update(f"{audio_io.latency_ms:.1f} ms")
                window["-TRITT-"].update(f"{_trittschall_count} Ereignisse")
                _db_history.append(att)
                _redraw_graph(window)
                dbfs = 20.0 * np.log10(max(_current_input_rms, 1e-10))
                _rms_history.append(dbfs)
                window["-VOL-"].update(f"{dbfs:.1f} dBFS")
                _redraw_vol_graph(window)
                if pattern_learner:
                    pname, pscore = pattern_learner.get_current_pattern()
                    if pname:
                        window["-PATTERN-"].update(f"{pname}  ({pscore:.0%})")
                    lbl, conf, _ = pattern_learner.get_last_classification()
                    if lbl == nc.NUISANCE:
                        window["-CLASSIFIER-"].update("Stoergeraeusch erkannt",
                                                       text_color=_GRN)
                        # Pattern-Gate (Erw. #24): Gate öffnen sobald MIN_DETECTIONS NUISANCE-Events
                        if anc_filter is not None:
                            _pg_nuisance_count += 1
                            if _pg_nuisance_count >= config.PATTERN_GATE_MIN_DETECTIONS:
                                anc_filter.open_pattern_gate()   # refresht auch den Timeout-Timer
                    elif lbl not in (nc.SPEECH, nc.MUSIC, nc.UNKNOWN):
                        window["-CLASSIFIER-"].update(nc.label_de(lbl),
                                                       text_color=_DIM)
                # Gate-Timeout pruefen (Erw. #24): schließt Gate wenn NUISANCE > TIMEOUT_S weg
                if anc_filter is not None:
                    anc_filter.check_gate_timeout()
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
                # ── LMS-Amplituden-Anzeige + Drift-Info (#18 + #20) ──────────
                if _tonal_synth is not None and _tonal_synth.enabled:
                    amps   = _tonal_synth.get_amplitudes()
                    drifts = _tonal_synth.get_drift_status()
                    if amps:
                        parts = []
                        for f, a in sorted(amps.items()):
                            actual = drifts.get(f, f)
                            drift_txt = (f"→{actual:.1f}Hz"
                                         if abs(actual - f) >= 0.1 else "")
                            parts.append(f"{f:.0f}Hz:{a:.2f}{drift_txt}")
                        lms_text = "  ".join(parts)
                    else:
                        lms_text = "—"
                else:
                    lms_text = "—"
                window["-TONAL-LMS-STATUS-"].update(lms_text)

    # ── Cleanup ───────────────────────────────────────────────────────────────
    _meter_timer_active = False
    _log_timer_active = False
    event_log.flush()          # Erweiterung #13: Rest-Events sichern
    try:
        if audio_io and audio_io.is_running():
            audio_io.stop()
        if anc_filter:
            anc_filter.stop()
        if visualizer:
            visualizer.stop()
        if spectrogram:
            spectrogram.stop()
        if pattern_db:
            pattern_db.close()
    except Exception:
        pass
    window.close()


if __name__ == "__main__":
    main()
