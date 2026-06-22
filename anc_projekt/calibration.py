import json
import threading
from datetime import datetime

import numpy as np
import sounddevice as sd
from scipy import signal

import config


def run_calibration(device_index, status_callback=None, output_device=None):
    def _log(msg):
        if status_callback:
            status_callback(msg)

    sr = config.SAMPLE_RATE

    # ── Phase 1: Rauschboden messen (0.5 s Stille) ──────────────────────────
    _log("Messe Rauschboden (0.5 s Stille)...")
    noise_n = int(sr * 0.5)
    try:
        noise_raw = sd.rec(noise_n, samplerate=sr, channels=1,
                           device=device_index, dtype="float32")
        sd.wait()
        noise_rms = float(np.sqrt(np.mean(noise_raw[:, 0] ** 2)))
    except Exception as e:
        raise RuntimeError(f"Rauschboden-Messung fehlgeschlagen: {e}")
    noise_dbfs = 20.0 * np.log10(max(noise_rms, 1e-10))
    _log(f"Rauschboden: {noise_dbfs:.1f} dBFS")

    # ── Phase 2: Sweep aufzeichnen ───────────────────────────────────────────
    duration = 5.0
    n_samples = int(sr * duration)
    _log("Erzeuge Sweep-Signal (20-200 Hz, 5 Sekunden)...")
    t = np.linspace(0, duration, n_samples, endpoint=False)
    sweep = signal.chirp(t, f0=20, f1=200, t1=duration, method="logarithmic").astype(np.float32)
    sweep *= 0.75
    fade_n = int(sr * 0.05)  # 50 ms Fade-in/out — kein Knacken
    sweep[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    sweep[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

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

    _log("Starte Kalibrierungsmessung — Lautstaerke auf mittleren Pegel stellen...")
    try:
        with sd.Stream(
            device=(device_index, output_device if output_device is not None else device_index),
            samplerate=sr,
            blocksize=config.BLOCK_SIZE,
            dtype="float32",
            channels=(1, 1),
            callback=callback,
        ):
            done_event.wait(timeout=duration + 3.0)
    except Exception as e:
        raise RuntimeError(f"Kalibrierung fehlgeschlagen: {e}")

    peak_rec = float(np.max(np.abs(recorded)))
    rms_rec = float(np.sqrt(np.mean(recorded ** 2)))
    peak_dbfs = 20.0 * np.log10(max(peak_rec, 1e-10))
    _log(f"Mikrofon-Pegel: Peak={peak_dbfs:.1f} dBFS")

    if peak_rec < 0.001:
        raise RuntimeError(
            f"Mikrofon nimmt nichts auf (Peak={peak_dbfs:.1f} dBFS).\n"
            "Eingabegeraet pruefen, ASIO4ALL-Mixer oeffnen und Mikro-Kanal aktivieren."
        )

    # ── SNR prüfen: Aufnahme vs Rauschboden ─────────────────────────────────
    # Wenn der Sweep nicht ankommt, ist rms_rec ≈ noise_rms → SNR ≈ 0 dB.
    snr_db = round(float(20.0 * np.log10(max(rms_rec / (noise_rms + 1e-10), 1e-10))), 1)
    quality_ok = bool(snr_db >= 6.0)   # mindestens 6 dB Nutzpegel über Rauschen
    if not quality_ok:
        _log(
            f"WARNUNG: Schwaches Signal (SNR={snr_db:.1f} dB, Schwelle 6 dB). "
            "Lautstaerke der Box erhoehen oder Mikro naeher heranstellen. "
            "Empfehlungen sind bei diesem Pegel nicht zuverlaessig."
        )

    # ── Raumimpulsantwort ────────────────────────────────────────────────────
    _log("Berechne Raumimpulsantwort...")
    ref_len = min(len(sweep), 4096)
    corr = np.correlate(recorded, sweep[:ref_len], mode="valid")
    h = corr / (np.max(np.abs(corr)) + 1e-9)
    energy = np.cumsum(h ** 2)
    idx_90 = int(np.searchsorted(energy, 0.9 * energy[-1]))
    suggested_length = int(max(32, min(512, 2 ** int(np.ceil(np.log2(idx_90 + 2))))))

    # ── Sekundärpfad-Delay (Lautsprecher → Mikrofon) ────────────────────────
    # Kreuzkorrelation-Peak in den ersten 500 ms = akustische Laufzeit
    search_max = min(int(sr * 0.5), len(corr))
    if search_max > 1:
        delay_idx = int(np.argmax(np.abs(corr[:search_max])))
        secondary_path_delay = max(1, min(delay_idx, 2000))
    else:
        secondary_path_delay = config.SECONDARY_PATH_DELAY
    _log(f"Sekundaerpfad-Delay: {secondary_path_delay} Samples "
         f"({secondary_path_delay / sr * 1000:.1f} ms)")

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
        "measured_at": datetime.now().isoformat(timespec="seconds"),
    }

    with open(config.CALIBRATION_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    _log(
        f"Fertig: Filterlaenge={suggested_length}, mu={suggested_mu}, "
        f"Raumverstaerkung={room_gain:.3f}, SNR={snr_db:.1f} dB"
    )
    return result


def load_calibration():
    try:
        with open(config.CALIBRATION_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
