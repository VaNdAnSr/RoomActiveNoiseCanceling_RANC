"""
ANC Systemcheck — Latenz, Durchsatz, Geraete.
Ausfuehren: python syscheck.py
"""
import sys
import time
import numpy as np

SEP = "-" * 60

def section(t): print(f"\n{SEP}\n  {t}\n{SEP}")
def ok(m):   print(f"  [OK]   {m}")
def warn(m): print(f"  [WARN] {m}")
def fail(m): print(f"  [FAIL] {m}")
def info(m): print(f"         {m}")


# ── 1. Pakete ────────────────────────────────────────────────────────
section("1. Abhaengigkeiten")
missing = []
for pkg in ["numpy", "scipy", "sounddevice", "matplotlib"]:
    try:
        __import__(pkg); ok(pkg)
    except ImportError:
        fail(pkg); missing.append(pkg)

gui_ok = False
for pkg in ["FreeSimpleGUI", "PySimpleGUI"]:
    try:
        __import__(pkg); ok(pkg); gui_ok = True; break
    except ImportError:
        pass
if not gui_ok:
    fail("FreeSimpleGUI / PySimpleGUI"); missing.append("FreeSimpleGUI")

import sqlite3; ok(f"sqlite3 builtin v{sqlite3.sqlite_version}")

if missing:
    fail(f"Fehlend: {', '.join(missing)}  →  pip install -r requirements.txt")
    sys.exit(1)


# ── 2. Geraete ───────────────────────────────────────────────────────
section("2. Audio-Geraete")
import sounddevice as sd

try:
    devs     = sd.query_devices()
    hostapis = sd.query_hostapis()
    duplex   = []
    for i, d in enumerate(devs):
        api = hostapis[d["hostapi"]]["name"]
        if d["max_input_channels"] > 0 and d["max_output_channels"] > 0:
            duplex.append((i, d["name"], api, int(d["default_samplerate"])))

    if not duplex:
        warn("Kein Duplex-Geraet (braucht Ein- UND Ausgang)")
    else:
        ok(f"{len(duplex)} Duplex-Geraet(e):")
        for idx, name, api, sr in duplex:
            asio = " <-- ASIO" if "asio" in api.lower() else ""
            info(f"  [{idx:2d}] {name[:42]:<42} {api:<14} {sr} Hz{asio}")

    di, do = sd.default.device
    info(f"Standard-In : [{di}] {sd.query_devices(di)['name'] if di is not None else 'keins'}")
    info(f"Standard-Out: [{do}] {sd.query_devices(do)['name'] if do is not None else 'keins'}")
except Exception as e:
    fail(f"Geraeteabfrage: {e}")


# ── 3. Stream-Latenz (Treiber) ───────────────────────────────────────
section("3. Stream-Latenz (Treiber-Messung)")
import config

block_ms = config.BLOCK_SIZE / config.SAMPLE_RATE * 1000
try:
    s = sd.Stream(samplerate=config.SAMPLE_RATE, blocksize=config.BLOCK_SIZE,
                  dtype="float32", channels=(1, 1), latency="low")
    s.start()
    lat_in, lat_out = s.latency[0] * 1000, s.latency[1] * 1000
    total = lat_in + lat_out
    s.stop(); s.close()

    ok(f"Eingang : {lat_in:.2f} ms")
    ok(f"Ausgang : {lat_out:.2f} ms")
    ok(f"Gesamt  : {total:.2f} ms   (Block-Dauer: {block_ms:.2f} ms)")
    if   total < 15: info(">> Ausgezeichnet — ANC sehr effektiv moeglich")
    elif total < 30: info(">> Gut — Bass-ANC wirksam")
    elif total < 50: info(">> Mittel — nur tiefe Frequenzen kompensierbar")
    else:            warn(f">> Hoch ({total:.0f} ms) — Ergebnis begrenzt, ASIO4ALL pruefen")
except Exception as e:
    warn(f"Stream-Test uebersprungen: {e}")
    info("(ASIO4ALL nicht installiert oder kein Geraet?)")


# ── 4. Loopback-Rundlaufzeit ─────────────────────────────────────────
section("4. Loopback-Rundlaufzeit (Messung mit Testsignal)")
try:
    sr, bs = config.SAMPLE_RATE, config.BLOCK_SIZE
    t_arr  = np.linspace(0, bs * 2 / sr, bs * 2, endpoint=False)
    ping   = (np.sin(2 * np.pi * 1000 * t_arr) * 0.25).astype(np.float32)
    sent_at = [None]; recv_at = [None]; played = [False]

    def _cb(indata, outdata, frames, tc, status):
        if not played[0]:
            n = min(frames, len(ping))
            outdata[:n, 0] = ping[:n]; outdata[n:, 0] = 0.0
            sent_at[0] = time.perf_counter(); played[0] = True
        else:
            outdata[:] = 0.0
        if played[0] and recv_at[0] is None:
            if float(np.sqrt(np.mean(indata[:, 0] ** 2))) > 0.004:
                recv_at[0] = time.perf_counter()

    s2 = sd.Stream(samplerate=sr, blocksize=bs, dtype="float32",
                   channels=(1, 1), callback=_cb, latency="low")
    s2.start()
    deadline = time.perf_counter() + 3.0
    while time.perf_counter() < deadline and recv_at[0] is None:
        time.sleep(0.005)
    s2.stop(); s2.close()

    if sent_at[0] and recv_at[0]:
        rtt = (recv_at[0] - sent_at[0]) * 1000
        ok(f"Rundlauf: {rtt:.1f} ms")
        if   rtt < 20: info(">> Ausgezeichnet")
        elif rtt < 40: info(">> Gut fuer Bass-ANC")
        else:          warn(f">> {rtt:.0f} ms — Mikrofon-Abstand oder Treiber pruefen")
    else:
        warn("Loopback-Signal nicht empfangen — Mikrofon/Lautsprecher angeschlossen?")
except Exception as e:
    warn(f"Loopback-Test uebersprungen: {e}")


# ── 5. DSP-Durchsatz ─────────────────────────────────────────────────
section("5. DSP-Durchsatz (FxLMS Filter)")
from anc_engine import FxLMSFilter

filt = FxLMSFilter(); filt.start()
blk  = (np.random.randn(config.BLOCK_SIZE) * 0.05).astype(np.float32)

for _ in range(100): filt.run(blk)   # Warmup

N = 2000
t0 = time.perf_counter()
for _ in range(N): filt.run(blk)
elapsed = time.perf_counter() - t0

proc_us    = elapsed / N * 1e6
budget_us  = block_ms * 1000
rt_factor  = budget_us / proc_us

ok(f"{N} Bloecke in {elapsed*1000:.1f} ms")
info(f"Zeit pro Block : {proc_us:.1f} µs   Budget: {budget_us:.0f} µs")
info(f"Echtzeit-Faktor: {rt_factor:.0f}x")
if   rt_factor > 20: ok("CPU-Last unkritisch")
elif rt_factor > 5:  warn(f"CPU moderat ({rt_factor:.0f}x) — bei Aussetzern BLOCK_SIZE erhoehen")
else:                warn(f"CPU hoch ({rt_factor:.0f}x) — BLOCK_SIZE auf 512+ setzen")


# ── 6. Pattern-DB ────────────────────────────────────────────────────
section("6. Pattern-Datenbank")
from pattern_db import PatternDB, extract_fingerprint

db = PatternDB()
n  = len(db.list_patterns())
ok(f"DB geoeffnet — {n} Muster")

blocks = [np.random.randn(config.BLOCK_SIZE).astype(np.float32) for _ in range(16)]
N_FP   = 500
t0     = time.perf_counter()
for _  in range(N_FP): extract_fingerprint(blocks)
fp_ms  = (time.perf_counter() - t0) / N_FP * 1000
ok(f"Fingerabdruck: {fp_ms:.2f} ms  (wird alle {config.BLOCK_SIZE*16/config.SAMPLE_RATE*1000:.0f} ms berechnet)")

if n:
    fp = extract_fingerprint(blocks)
    t0 = time.perf_counter()
    for _ in range(200): db.find_best_match(fp)
    match_ms = (time.perf_counter() - t0) / 200 * 1000
    ok(f"Matching ({n} Eintraege): {match_ms:.2f} ms")
else:
    info("Matching-Test: noch keine Muster (nach erstem Betrieb verfuegbar)")

db.close()


# ── 7. Zusammenfassung ───────────────────────────────────────────────
section("7. Zusammenfassung")
info(f"Sample-Rate   : {config.SAMPLE_RATE} Hz")
info(f"Block-Groesse : {config.BLOCK_SIZE} Samples ({block_ms:.1f} ms)")
info(f"ANC-Band      : {config.FREQ_LOW}–{config.FREQ_HIGH} Hz")
info(f"Filter-Laenge : {config.FILTER_LENGTH}")
info(f"DSP µs/Block  : {proc_us:.1f} µs  (Budget {budget_us:.0f} µs, {rt_factor:.0f}x Spielraum)")
print(f"\n  Systemcheck abgeschlossen.\n")
