"""
RANC Diagnostic Logger v3
Zeichnet Mikrofon-Daten auf und speichert vollstaendige Konfiguration + Audio:

  CSV  — pro Sekunde: RMS, Peak, BP-RMS, Gate, Klassifikator
  TXT  — Zusammenfassung mit Konfiguration (Geraet, Gain, SNR, ...)
  JSON — Metadaten fuer spaetere Auswertung / Vergleich
  WAV  — Rohaufnahme + Bandpass-Version zum Anhoeren/Analysieren

Starte mit: python diagnostic_log.py [DAUER_SEK]
Oder:        python diagnostic_log.py 60   (1-Minute-Test)

Klopfe, tippe, erzeuge Trittschall — alles wird aufgezeichnet.
"""

import sys
import os
import time
import datetime
import csv
import wave
import json
import subprocess
import collections
import argparse
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

try:
    import sounddevice as sd
except ImportError:
    print("sounddevice nicht installiert!")
    sys.exit(1)

try:
    from noise_classifier import classify
    HAS_CLASSIFIER = True
except Exception as e:
    print(f"Klassifikator nicht geladen: {e}")
    HAS_CLASSIFIER = False


# ── Hilfsfunktionen ──────────────────────────────────────────────────────────

def make_bandpass(low, high, rate, order=4):
    sos = butter(order, [low / (rate / 2), high / (rate / 2)], btype='band', output='sos')
    return sos, sosfilt_zi(sos) * 0.0


def write_wav(path, audio_float32, rate):
    audio_int16 = np.clip(audio_float32 * 32767, -32768, 32767).astype(np.int16)
    with wave.open(path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(audio_int16.tobytes())


def get_device_info(device_index):
    """Gibt Name und Host-API des Geraets zurueck."""
    try:
        d = sd.query_devices(device_index)
        apis = sd.query_hostapis()
        api_name = apis[d['hostapi']]['name']
        return {
            "index":    device_index,
            "name":     d['name'],
            "hostapi":  api_name,
            "channels": d['max_input_channels'],
            "rate":     int(d['default_samplerate']),
        }
    except Exception as e:
        return {"index": device_index, "error": str(e)}


def get_windows_mic_volume(device_index):
    """Versucht Windows-Mic-Lautstaerke und Boost via PowerShell zu lesen."""
    try:
        ps = (
            "Add-Type -AssemblyName System.Runtime.InteropServices; "
            "$vol = (Get-AudioDevice -List | Where-Object Type -eq 'Recording' | "
            "Select-Object -First 1).Volume; "
            "if($vol){[Math]::Round($vol*100)}else{'?'}"
        )
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True, text=True, timeout=3
        )
        vol = result.stdout.strip()
        return vol if vol else "?"
    except Exception:
        return "?"


def load_cal():
    """Laedt calibration.json oder gibt leeres Dict zurueck."""
    try:
        with open(config.CALIBRATION_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


# ── Hauptprogramm ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RANC Diagnostic Logger v3")
    parser.add_argument("duration", nargs="?", type=int, default=300,
                        help="Aufnahmedauer in Sekunden (Standard: 300 = 5 Minuten)")
    parser.add_argument("--device", type=int, default=None,
                        help="Input-Device-Index (Standard: config.MME_INPUT_DEVICE)")
    parser.add_argument("--gain", type=float, default=1.0,
                        help="Software-Verstaerkung fuer Aufnahme (Standard: 1.0)")
    args = parser.parse_args()

    DURATION_SEC = args.duration
    device       = args.device if args.device is not None else config.MME_INPUT_DEVICE
    sw_gain      = args.gain
    rate         = config.SAMPLE_RATE
    LOG_INTERVAL = 1.0

    # ── Zeitstempel + Dateipfade ─────────────────────────────────────────────
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(os.path.dirname(__file__), f"diagnostic_{ts}")

    # ── Konfiguration sammeln ────────────────────────────────────────────────
    dev_info = get_device_info(device)
    cal      = load_cal()

    gate_thr = config.GATE_THRESHOLD_DBFS
    nf = cal.get("noise_floor_dbfs")
    if nf is not None:
        gate_thr = nf + config.GATE_CAL_OFFSET_DB

    cal_snr       = cal.get("snr_db", "—")
    cal_quality   = cal.get("quality_ok", "—")
    cal_delay     = cal.get("secondary_path_delay", "—")
    cal_mu        = cal.get("mu", "—")
    cal_ts        = cal.get("measured_at", "—")

    win_vol = get_windows_mic_volume(device)

    metadata = {
        "session_ts":      ts,
        "duration_sec":    DURATION_SEC,
        "sw_gain":         sw_gain,
        "windows_mic_vol": win_vol,
        "device":          dev_info,
        "gate_threshold":  round(gate_thr, 1),
        "config": {
            "SAMPLE_RATE":          config.SAMPLE_RATE,
            "BLOCK_SIZE":           config.BLOCK_SIZE,
            "FREQ_LOW":             config.FREQ_LOW,
            "FREQ_HIGH":            config.FREQ_HIGH,
            "GATE_THRESHOLD_DBFS":  config.GATE_THRESHOLD_DBFS,
            "GATE_CAL_OFFSET_DB":   config.GATE_CAL_OFFSET_DB,
            "MME_INPUT_DEVICE":     config.MME_INPUT_DEVICE,
            "MME_OUTPUT_DEVICE":    config.MME_OUTPUT_DEVICE,
        },
        "calibration": {
            "snr_db":              cal_snr,
            "quality_ok":          cal_quality,
            "secondary_path_delay": cal_delay,
            "noise_floor_dbfs":    nf,
            "mu":                  cal_mu,
            "measured_at":         cal_ts,
        },
    }

    # ── Ausgabe ──────────────────────────────────────────────────────────────
    print("=" * 70)
    print(f"RANC Diagnostic Logger v3 — {ts}")
    print(f"  Geraet  : [{dev_info['index']}] {dev_info.get('name','?')} ({dev_info.get('hostapi','?')})")
    print(f"  Rate    : {rate} Hz | Block: {config.BLOCK_SIZE} Samples")
    print(f"  SW-Gain : {sw_gain}x | Win-Mic: {win_vol}")
    print(f"  Gate    : {gate_thr:.1f} dBFS")
    print(f"  Kalibrierung: SNR={cal_snr} dB | quality={cal_quality} | delay={cal_delay} | ts={cal_ts}")
    print(f"  Dauer   : {DURATION_SEC}s")
    print("=" * 70)
    print("Klopfe, stampfe, erzeuge Geraeusche — alles wird aufgezeichnet!")
    print("Strg+C zum fruehzeitigen Stoppen.\n")

    # ── Filter + Puffer ──────────────────────────────────────────────────────
    sos_bp, zi_bp = make_bandpass(config.FREQ_LOW, config.FREQ_HIGH, rate)
    ring     = collections.deque(maxlen=int(rate * LOG_INTERVAL))
    clf_ring = collections.deque(maxlen=int(rate * 1.5))
    all_raw  = []
    aq       = collections.deque()

    def callback(indata, frames, t, status):
        chunk = indata[:, 0] * sw_gain
        aq.append(chunk.copy())

    rows   = []
    header = ["t_s", "rms_dbfs", "peak_dbfs", "bp_rms_dbfs",
              "gate", "clf_label", "clf_conf", "gate_thr_dbfs",
              "dom_freq_hz", "dom_freq_dbfs"]  # Echtzeit-Spektrum (20-500 Hz)

    start_time = time.time()
    last_log   = start_time

    # ── Aufnahme ─────────────────────────────────────────────────────────────
    try:
        with sd.InputStream(device=device, channels=1, samplerate=rate,
                            blocksize=config.BLOCK_SIZE, callback=callback):

            print(f"{'Zeit':>6} | {'dBFS':>7} | {'Peak':>7} | {'BP':>7} | Gate    | Klassifikator       | Dom.Freq")
            print("-" * 84)

            while True:
                now     = time.time()
                elapsed = now - start_time
                if elapsed >= DURATION_SEC:
                    break

                while aq:
                    chunk = aq.popleft()
                    ring.extend(chunk)
                    clf_ring.extend(chunk)
                    all_raw.append(chunk)
                    _, zi_bp = sosfilt(sos_bp, chunk, zi=zi_bp)

                if now - last_log >= LOG_INTERVAL and len(ring) >= 512:
                    win       = np.array(ring)
                    rms       = np.sqrt(np.mean(win ** 2))
                    peak      = np.max(np.abs(win))
                    dbfs      = 20 * np.log10(rms  + 1e-10)
                    peak_dbfs = 20 * np.log10(peak + 1e-10)

                    win_bp  = sosfilt(sos_bp, win)
                    bp_rms  = np.sqrt(np.mean(win_bp ** 2))
                    bp_dbfs = 20 * np.log10(bp_rms + 1e-10)

                    gate_open = dbfs > gate_thr

                    clf_label, clf_conf = "—", 0.0
                    if HAS_CLASSIFIER and len(clf_ring) >= int(rate * 1.5):
                        try:
                            arr    = np.array(clf_ring, dtype=np.float32)
                            bs     = config.BLOCK_SIZE
                            blocks = [arr[i:i+bs] for i in range(0, len(arr)-bs, bs)]
                            if blocks:
                                lbl, conf, _ = classify(blocks)
                                clf_label, clf_conf = lbl, conf
                        except Exception:
                            clf_label = "ERR"

                    # ── Echtzeit-Spektrum: dominante Frequenz 20-500 Hz ──────────
                    # Hilft Buzzing/Brumm zu identifizieren (50/60 Hz Erdschleife,
                    # Nachbarsbass, Trittschall-Grundfrequenz).
                    # rfft auf dem 1-s-Fenster → Frequenzaufloesung 1 Hz.
                    dom_freq_hz   = 0.0
                    dom_freq_dbfs = -999.0
                    if len(win) >= rate:
                        fft_win  = win[:rate]  # genau 1 Sekunde fuer 1-Hz-Aufloesung
                        mag      = np.abs(np.fft.rfft(fft_win))
                        freqs    = np.fft.rfftfreq(len(fft_win), d=1.0 / rate)
                        mask     = (freqs >= 20) & (freqs <= 500)
                        if mask.any():
                            mag_m        = mag[mask]
                            dom_idx      = int(np.argmax(mag_m))
                            dom_freq_hz  = float(freqs[mask][dom_idx])
                            dom_amp      = mag_m[dom_idx] / len(fft_win) * 2  # einseitiges Spektrum
                            dom_freq_dbfs = float(20.0 * np.log10(max(dom_amp, 1e-10)))

                    row = [f"{elapsed:.1f}", f"{dbfs:.1f}", f"{peak_dbfs:.1f}",
                           f"{bp_dbfs:.1f}", "AUF" if gate_open else "ZU",
                           clf_label, f"{clf_conf:.2f}", f"{gate_thr:.1f}",
                           f"{dom_freq_hz:.1f}", f"{dom_freq_dbfs:.1f}"]
                    rows.append(row)

                    gs = "✓ AUF" if gate_open else "· ZU"
                    freq_str = f"{dom_freq_hz:.0f}Hz" if dom_freq_hz > 0 else "---"
                    print(f"{elapsed:5.1f}s | {dbfs:7.1f} | {peak_dbfs:7.1f} | {bp_dbfs:7.1f} | {gs} | {clf_label} ({clf_conf:.0%}) | {freq_str}")
                    last_log = now

                time.sleep(0.02)

    except KeyboardInterrupt:
        print("\n[Strg+C]")

    # ── Dateien speichern ────────────────────────────────────────────────────
    print(f"\nSpeichere Dateien in: {os.path.dirname(base)}")

    # WAV
    if all_raw:
        full = np.concatenate(all_raw)
        write_wav(base + "_raw.wav", full, rate)
        print(f"  WAV roh:      {os.path.basename(base)}_raw.wav  ({len(full)/rate:.0f}s)")

        bp_full = sosfilt(make_bandpass(config.FREQ_LOW, config.FREQ_HIGH, rate)[0], full)
        bp_peak = np.max(np.abs(bp_full))
        if bp_peak > 1e-6:
            bp_full = (bp_full / bp_peak * 0.9).astype(np.float32)
        write_wav(base + "_bp.wav", bp_full, rate)
        print(f"  WAV Bandpass: {os.path.basename(base)}_bp.wav  (normalisiert)")

    # CSV
    with open(base + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  CSV:          {os.path.basename(base)}.csv")

    # JSON Metadaten
    if rows:
        dbfs_v  = [float(r[1]) for r in rows]
        bp_v    = [float(r[3]) for r in rows]
        gate_n  = sum(1 for r in rows if r[4] == "AUF")
        from collections import Counter
        lcounts = Counter(r[5] for r in rows)

        metadata["results"] = {
            "samples":        len(rows),
            "duration_actual": float(rows[-1][0]),
            "rms_min_dbfs":   round(min(dbfs_v), 1),
            "rms_max_dbfs":   round(max(dbfs_v), 1),
            "rms_median_dbfs": round(float(np.median(dbfs_v)), 1),
            "bp_min_dbfs":    round(min(bp_v), 1),
            "bp_max_dbfs":    round(max(bp_v), 1),
            "bp_median_dbfs": round(float(np.median(bp_v)), 1),
            "gate_open_sec":  gate_n,
            "gate_open_pct":  round(100 * gate_n / len(rows)),
            "classifier":     dict(lcounts),
        }
        # Dominante Frequenzen aggregieren: welche Frequenz tritt am häufigsten auf?
        freq_v = [float(r[8]) for r in rows if float(r[8]) > 0]
        if freq_v:
            # Top-5 häufigste Frequenzen (auf 5 Hz gerundet, Buzzing-Diagnose)
            from collections import Counter
            freq_rounded = [round(f / 5) * 5 for f in freq_v]
            top_freqs = Counter(freq_rounded).most_common(5)
            metadata["results"]["dom_freq_top5_hz"] = [
                {"freq_hz": f, "count": c, "pct": round(100 * c / len(freq_v))}
                for f, c in top_freqs
            ]
            metadata["results"]["dom_freq_median_hz"] = round(float(np.median(freq_v)), 1)

    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"  JSON:         {os.path.basename(base)}.json")

    # TXT Zusammenfassung
    if rows:
        r = metadata.get("results", {})
        lines = [
            f"RANC Diagnostic v3 — {ts}",
            "",
            "=== Konfiguration ===",
            f"  Geraet     : [{dev_info['index']}] {dev_info.get('name','?')} ({dev_info.get('hostapi','?')})",
            f"  Sample-Rate: {rate} Hz | Block: {config.BLOCK_SIZE} Samples",
            f"  SW-Gain    : {sw_gain}x",
            f"  Win-Mic-Vol: {win_vol}",
            f"  Gate-Schw. : {gate_thr:.1f} dBFS",
            "",
            "=== Kalibrierung ===",
            f"  SNR        : {cal_snr} dB",
            f"  quality_ok : {cal_quality}",
            f"  noise_floor: {nf} dBFS",
            f"  delay      : {cal_delay} Samples",
            f"  mu         : {cal_mu}",
            f"  gemessen   : {cal_ts}",
            "",
            f"=== Ergebnis ({r.get('duration_actual',0):.0f}s / {r.get('samples',0)} Samples) ===",
            f"  RMS  : min={r.get('rms_min_dbfs','?')} / max={r.get('rms_max_dbfs','?')} / median={r.get('rms_median_dbfs','?')} dBFS",
            f"  BP   : min={r.get('bp_min_dbfs','?')} / max={r.get('bp_max_dbfs','?')} / median={r.get('bp_median_dbfs','?')} dBFS",
            f"  Gate : {r.get('gate_open_sec',0)}/{r.get('samples',0)} Sek. offen ({r.get('gate_open_pct',0)}%)",
            "",
            "=== Dominante Frequenz 20-500 Hz (Buzzing-Diagnose) ===",
        ]
        top_freqs_txt = r.get("dom_freq_top5_hz", [])
        if top_freqs_txt:
            lines.append(f"  Median: {r.get('dom_freq_median_hz','?')} Hz")
            for entry in top_freqs_txt:
                hz  = entry['freq_hz']
                pct = entry['pct']
                hint = ""
                if abs(hz - 50) <= 5:
                    hint = " <- 50 Hz Netzbrumm (Erdschleife?)"
                elif abs(hz - 60) <= 5:
                    hint = " <- 60 Hz Netzbrumm (Erdschleife?)"
                elif 20 <= hz <= 80:
                    hint = " <- Tiefbass / Trittschall"
                elif 80 <= hz <= 200:
                    hint = " <- Nachbarsbass / Maschinenlaerm"
                lines.append(f"  {hz:>5.0f} Hz: {pct}% der Sekunden{hint}")
        else:
            lines.append("  Keine Frequenzdaten (Signal zu schwach oder Stille)")
        lines += [
            "",
            "=== Klassifikator ===",
        ]
        for lbl, cnt in sorted(r.get("classifier", {}).items(), key=lambda x: -x[1]):
            lines.append(f"  {lbl}: {cnt}x ({100*cnt//r.get('samples',1)}%)")

        summary = "\n".join(lines)
        print("\n" + summary)
        with open(base + ".txt", "w", encoding="utf-8") as f:
            f.write(summary + "\n")
        print(f"\n  TXT:          {os.path.basename(base)}.txt")

    print(f"\nAlle Dateien: {os.path.dirname(base)}")
    print(f"Vergleich mehrerer Runs: JSON-Dateien parallel oeffnen/vergleichen.")


if __name__ == "__main__":
    main()
