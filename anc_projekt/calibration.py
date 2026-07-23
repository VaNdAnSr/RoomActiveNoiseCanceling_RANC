import json
import os
import threading
import time
from datetime import datetime

import numpy as np
import sounddevice as sd
from scipy import signal

import config


# ── Sweep-Wiedergabe + Aufnahme ──────────────────────────────────────────────

def _duplex_sweep(device_index, output_device, sweep, sr):
    """
    Sweep ueber EINEN Duplex-Stream abspielen und synchron aufnehmen.
    Liefert die Aufnahme (gleiche Laenge wie der Sweep).
    Wirft RuntimeError wenn der Stream nicht startet oder die Aufnahme
    unvollstaendig bleibt (vorher wurde bei Timeout stillschweigend mit
    einer Teil-Aufnahme weitergerechnet).
    """
    n_samples = len(sweep)
    recorded = np.zeros(n_samples, dtype=np.float32)
    play_idx = [0]
    rec_idx = [0]
    done_event = threading.Event()

    def callback(indata, outdata, frames, time_info, status):
        pi, ri = play_idx[0], rec_idx[0]
        chunk = min(frames, n_samples - pi)
        outdata[:chunk, 0] = sweep[pi:pi + chunk]
        if chunk < frames:
            outdata[chunk:, 0] = 0.0
        play_idx[0] += chunk
        rchunk = min(frames, n_samples - ri)
        recorded[ri:ri + rchunk] = indata[:rchunk, 0]
        rec_idx[0] += rchunk
        if play_idx[0] >= n_samples and rec_idx[0] >= n_samples:
            done_event.set()

    duration = n_samples / float(sr)
    with sd.Stream(
        device=(device_index, output_device),
        samplerate=sr,
        blocksize=config.BLOCK_SIZE,
        dtype="float32",
        channels=(1, 1),
        latency=config.STREAM_LATENCY,   # Bug-fix: ohne latency öffnet MME mit Mini-Puffer → Xruns
        callback=callback,
    ):
        completed = done_event.wait(timeout=duration + 3.0)

    if not completed or rec_idx[0] < n_samples:
        raise RuntimeError(
            f"Duplex-Aufnahme unvollstaendig ({rec_idx[0]}/{n_samples} Samples)"
        )
    return recorded


def _split_sweep(device_index, output_device, sweep, sr):
    """
    Fallback fuer Treiber ohne Duplex-Faehigkeit (haeufig bei MME/WDM-KS):
    getrennter Eingangs-Stream (derselbe Stream-Typ wie beim Mic-Pegel-Test)
    plus Ausgabe via sd.play (derselbe Weg wie beim Ton-Test). Wenn Ton-Test
    und Mic-Pegel funktionieren, funktioniert auch dieser Modus.

    Der Start-Versatz zwischen beiden Streams ist unbestimmt — es wird
    laenger aufgenommen und spaeter per Kreuzkorrelation ausgerichtet.
    Die absolute Sekundaerpfad-Delay-Messung ist in diesem Modus NICHT
    verlaesslich (Versatz enthaelt Treiber-Latenz, nicht nur Akustik).
    """
    n_samples = len(sweep)
    rec_n = n_samples + int(sr * 1.5)
    recorded = np.zeros(rec_n, dtype=np.float32)
    rec_pos = [0]
    rec_done = threading.Event()

    def _in_cb(indata, frames, time_info, status):
        p = rec_pos[0]
        c = min(frames, rec_n - p)
        if c > 0:
            recorded[p:p + c] = indata[:c, 0]
            rec_pos[0] += c
        if rec_pos[0] >= rec_n:
            rec_done.set()

    stream = sd.InputStream(device=device_index, channels=1, samplerate=sr,
                            dtype="float32", blocksize=config.BLOCK_SIZE,  # Bug-fix: konsistente Blockgröße
                            latency=config.STREAM_LATENCY, callback=_in_cb)
    stream.start()
    try:
        time.sleep(0.3)  # Aufnahme sicher angelaufen, bevor der Sweep startet
        sd.play(sweep, samplerate=sr, device=output_device)
        sd.wait()
        rec_done.wait(timeout=rec_n / float(sr) + 3.0)
    finally:
        stream.stop()
        stream.close()

    if rec_pos[0] < n_samples:
        raise RuntimeError(
            f"Aufnahme unvollstaendig ({rec_pos[0]}/{rec_n} Samples)"
        )
    return recorded


# ── Kalibrierung ─────────────────────────────────────────────────────────────

def run_calibration(device_index, status_callback=None, output_device=None,
                    n_sweeps: int = 1):
    def _log(msg):
        if status_callback:
            status_callback(msg)

    sr = config.SAMPLE_RATE
    out_dev = output_device if output_device is not None else device_index

    # ── Phase 1: Rauschboden messen (0.5 s Stille) ──────────────────────────
    _log("Messe Rauschboden (0.5 s Stille)...")
    noise_n = int(sr * 0.5)
    try:
        noise_raw = sd.rec(noise_n, samplerate=sr, channels=1,
                           device=device_index, dtype="float32")
        sd.wait()
        noise_rms = float(np.sqrt(np.mean(
            np.nan_to_num(noise_raw[:, 0], nan=0.0) ** 2)))
    except Exception as e:
        raise RuntimeError(f"Rauschboden-Messung fehlgeschlagen: {e}")
    noise_dbfs = 20.0 * np.log10(max(noise_rms, 1e-10))
    _log(f"Rauschboden: {noise_dbfs:.1f} dBFS")

    # ── Phase 2: Sweep erzeugen ──────────────────────────────────────────────
    duration = 5.0
    n_samples = int(sr * duration)
    _log("Erzeuge Sweep-Signal (20-200 Hz, 5 Sekunden)...")
    t = np.linspace(0, duration, n_samples, endpoint=False)
    sweep = signal.chirp(t, f0=20, f1=200, t1=duration, method="logarithmic").astype(np.float32)
    sweep *= 0.75
    fade_n = int(sr * 0.05)  # 50 ms Fade-in/out — kein Knacken
    sweep[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    sweep[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    # ── Phase 3: Sweep(s) abspielen + aufnehmen (kohärente Mittelung) ───────
    # Erst Duplex-Stream versuchen (praezises Timing); wenn der Treiber das
    # nicht kann (MME/WDM-KS scheitern hier oft, obwohl Ton-Test und
    # Mic-Pegel einzeln laufen) → Fallback auf getrennte Streams.
    # n_sweeps > 1: kohärente Mittelung → SNR steigt um √n_sweeps.
    # Stiller Vorlauf muss nur EINMAL gemessen werden (Phase 1).
    _log(f"Starte Kalibrierungsmessung"
         f"{' (1/' + str(n_sweeps) + ')' if n_sweeps > 1 else ''}"
         " — Lautstaerke auf mittleren Pegel stellen...")
    duplex_ok = True
    try:
        rec_first = _duplex_sweep(device_index, out_dev, sweep, sr)
    except Exception as e_duplex:
        duplex_ok = False
        _log(f"Duplex-Stream nicht moeglich — nutze getrennte Streams... ({e_duplex})")
        try:
            rec_first = _split_sweep(device_index, out_dev, sweep, sr)
        except Exception as e_split:
            raise RuntimeError(
                "Kalibrierung fehlgeschlagen — weder Duplex- noch getrennte "
                "Streams moeglich.\n"
                f"Duplex-Fehler: {e_duplex}\n"
                f"Fallback-Fehler: {e_split}\n"
                "Ein- und Ausgabegeraet pruefen (gleiche Samplerate 44100 Hz?)."
            )

    # Akkumulator fuer kohärente Mittelung (float64 verhindert Rundungsfehler)
    recorded_accum = rec_first.astype(np.float64)
    for sweep_i in range(1, n_sweeps):
        _log(f"Sweep {sweep_i + 1}/{n_sweeps}...")
        try:
            rec_i = (_duplex_sweep(device_index, out_dev, sweep, sr)
                     if duplex_ok
                     else _split_sweep(device_index, out_dev, sweep, sr))
            # Laengenunterschiede (Split-Modus kann variieren) sicher handhaben
            L = min(len(recorded_accum), len(rec_i))
            recorded_accum[:L] += rec_i[:L].astype(np.float64)
        except Exception as e_sw:
            _log(f"Sweep {sweep_i + 1}/{n_sweeps} fehlgeschlagen: {e_sw} — uebersprungen")

    recorded = (recorded_accum / n_sweeps).astype(np.float32)

    # NaN/Inf entfernen — manche Treiber liefern Muell-Samples, die die
    # Kreuzkorrelation komplett zu NaN machen wuerden.
    recorded = np.nan_to_num(recorded, nan=0.0, posinf=0.0, neginf=0.0)

    # ── Kreuzkorrelation: Laufzeit + Ausrichtung ────────────────────────────
    _log("Berechne Raumimpulsantwort (FFT-Korrelation)...")

    # Referenz: Fade-in (50 ms = 2205 Samples) ueberspringen — Near-Zero-Samples
    # am Anfang des Sweeps verwirren die Korrelation (falsches delay_idx).
    # Bug-fix: vorher sweep[:4096] → 2205 Samples Fade-In im Referenzsignal
    #          → Cross-Korrelation findet Peak an falscher Position.
    # Jetzt:  sweep[fade_n : fade_n+8192] = erster echter Signalbereich.
    fade_n  = int(sr * 0.05)          # 50 ms Fade-In = 2205 Samples
    ref_end = min(len(sweep) - fade_n, fade_n + 8192)
    ref     = sweep[fade_n:ref_end]   # 8192 Samples echtes Sweep-Signal

    # Bug-fix: np.correlate ist O(N*M) brute-force → ~900M Ops fuer 5-s-Signal
    # → haengt mehrere Sekunden. signal.correlate(method='fft') = O(N log N) → <1 ms.
    corr = signal.correlate(recorded, ref, mode="valid", method="fft")
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

    # Suchfenster:
    # Duplex-Modus:  akustische Laufzeit + MME-Treiber-Latenz → bis 1.0 s
    #               (vorher 0.5 s, zu eng fuer hohe STREAM_LATENCY)
    # Fallback-Modus: zusaetzlich Stream-Start-Versatz → bis 1.5 s
    # +fade_n weil corr[i] auf sweep[fade_n] zeigt, nicht sweep[0]
    search_s   = 1.0 if duplex_ok else 1.5
    search_max = min(int(sr * search_s) + fade_n, len(corr))
    if search_max > 1:
        delay_idx_corr = int(np.argmax(np.abs(corr[:search_max])))
    else:
        delay_idx_corr = fade_n

    # corr[i] = Match wo recorded[i] ≈ sweep[fade_n].
    # Tatsaechlicher Sweep-Start (sample 0) in recorded: delay_idx_corr - fade_n.
    delay_idx = max(0, delay_idx_corr - fade_n)
    _log(f"Korrelations-Peak bei Sample {delay_idx_corr} → Sweep-Start bei {delay_idx} "
         f"({delay_idx / sr * 1000:.1f} ms)")

    # Aufnahme auf den Sweep-Anfang ausrichten — Pegel/SNR nur ueber dem
    # tatsaechlichen Sweep-Abschnitt berechnen (im Fallback-Modus enthaelt
    # der Buffer sonst >1 s Stille → SNR faelschlich zu niedrig).
    start = min(delay_idx, max(0, len(recorded) - n_samples))
    aligned = recorded[start:start + n_samples]

    peak_rec = float(np.max(np.abs(aligned)))
    rms_rec = float(np.sqrt(np.mean(aligned ** 2)))
    peak_dbfs = 20.0 * np.log10(max(peak_rec, 1e-10))
    _log(f"Mikrofon-Pegel: Peak={peak_dbfs:.1f} dBFS")

    if peak_rec < 0.001:
        raise RuntimeError(
            f"Mikrofon nimmt nichts auf (Peak={peak_dbfs:.1f} dBFS).\n"
            "Eingabegeraet pruefen, ASIO4ALL-Mixer oeffnen und Mikro-Kanal aktivieren."
        )

    # ── SNR pruefen: Aufnahme vs Rauschboden ────────────────────────────────
    rms_rec_dbfs = round(20.0 * np.log10(max(rms_rec, 1e-10)), 1)
    snr_db = round(float(20.0 * np.log10(max(rms_rec / (noise_rms + 1e-10), 1e-10))), 1)
    _log(f"SNR: {snr_db:.1f} dB  "
         f"(Sweep-RMS={rms_rec_dbfs:.1f} dBFS, Rauschboden={noise_dbfs:.1f} dBFS)")
    quality_ok = bool(snr_db >= 6.0)   # mindestens 6 dB Nutzpegel ueber Rauschen
    if not quality_ok:
        _log(
            f"WARNUNG: Schwaches Signal (SNR={snr_db:.1f} dB, Schwelle 6 dB). "
            "Lautstaerke der Box erhoehen oder Mikro naeher heranstellen. "
            "Empfehlungen sind bei diesem Pegel nicht zuverlaessig."
        )

    # ── Impulsantwort → Filterlaenge ────────────────────────────────────────
    # Energie erst AB dem Delay-Peak aufsummieren — der stille Vorlauf
    # verfaelschte idx_90 sonst nach oben.
    h = corr / (np.max(np.abs(corr)) + 1e-9)
    # Bug-fix: h muss ab dem Korrelations-Peak (delay_idx_corr) segmentiert
    # werden, nicht ab delay_idx — delay_idx ist der Sweep-Start in `recorded`,
    # delay_idx_corr ist der Peak-Index in `corr`.
    h_seg = h[delay_idx_corr: delay_idx_corr + int(sr * 0.25)]
    energy = np.cumsum(h_seg ** 2)
    if len(energy) > 0 and energy[-1] > 0:
        idx_90 = int(np.searchsorted(energy, 0.9 * energy[-1]))
    else:
        idx_90 = 64
    suggested_length = int(max(32, min(512, 2 ** int(np.ceil(np.log2(idx_90 + 2))))))

    # ── Sekundaerpfad-Delay (Lautsprecher → Mikrofon) ───────────────────────
    if duplex_ok:
        # Bug-fix: vorher max 8820 Samples = 200 ms — gemessene MME-Latenz
        # (228.8 ms) wurde geclippt. Neues Maximum: 500 ms.
        secondary_path_delay = max(1, min(delay_idx, int(sr * 0.5)))
        _log(f"Sekundaerpfad-Delay: {secondary_path_delay} Samples "
             f"({secondary_path_delay / sr * 1000:.1f} ms)")
        # Plausibilitaet: < 5 ms ist auf MME (~100 ms Stream-Latenz) physikalisch
        # unmoeglich — deutet auf elektrisches Uebersprechen (Monitor-Loopback).
        if secondary_path_delay < int(sr * 0.005):
            _log("WARNUNG: Sekundaerpfad-Delay < 5 ms — vermutlich elektrisches "
                 "Uebersprechen. Windows-Soundeinstellungen: 'Mithoeren' / "
                 "Monitor-Loopback auf dem Mic-Kanal deaktivieren.")
            quality_ok = False
            # Unplausiblen Wert nicht uebernehmen — bisherige Kalibrierung
            # (oder config-Default) behalten.
            prev = load_calibration()
            secondary_path_delay = int(
                (prev or {}).get("secondary_path_delay",
                                 config.SECONDARY_PATH_DELAY))
    else:
        # Im Fallback-Modus enthaelt delay_idx den unbestimmten Versatz
        # zwischen den beiden Streams → als Sekundaerpfad-Delay unbrauchbar.
        # Bisherigen kalibrierten Wert behalten (oder config-Default).
        prev = load_calibration()
        secondary_path_delay = int(
            (prev or {}).get("secondary_path_delay", config.SECONDARY_PATH_DELAY))
        _log(f"Hinweis: Delay nur im Duplex-Modus messbar — behalte "
             f"{secondary_path_delay} Samples.")

    rms_sw = float(np.sqrt(np.mean(sweep ** 2)))
    room_gain = round(max(0.1, min(10.0, rms_rec / (rms_sw + 1e-9))), 3)
    suggested_mu = round(float(np.clip(0.01 / (room_gain + 0.1), 0.001, 0.05)), 5)

    result = {
        "filter_length": suggested_length,
        "mu": suggested_mu,
        "room_gain": room_gain,
        "mic_peak_dbfs": round(peak_dbfs, 1),
        "noise_floor_dbfs": round(noise_dbfs, 1),
        "snr_db": snr_db,
        "quality_ok": quality_ok,
        "secondary_path_delay": secondary_path_delay,
        "duplex_mode": duplex_ok,
        "measured_at": datetime.now().isoformat(timespec="seconds"),
    }

    # Atomarer Schreibvorgang: erst in Temp-Datei, dann umbenennen.
    # Verhindert korrupte calibration.json bei Prozessabbruch mitten im json.dump().
    _cal_tmp = config.CALIBRATION_FILE + ".tmp"
    with open(_cal_tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    os.replace(_cal_tmp, config.CALIBRATION_FILE)

    _log(
        f"Fertig: Filterlaenge={suggested_length}, mu={suggested_mu}, "
        f"Raumverstaerkung={room_gain:.3f}, SNR={snr_db:.1f} dB "
        f"({'OK' if quality_ok else 'zu schwach — Mikro naeher an Box!'})"
    )
    return result


def load_calibration():
    try:
        with open(config.CALIBRATION_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
