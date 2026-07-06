import os

SAMPLE_RATE = 44100
# BLOCK_SIZE 256 → 64 (2026-07-05): Latenz-Reduktion. 256 Samples = 5.8 ms
# pro Block; mit Treiber-Puffern lag die hoerbare Latenz bei ~100 ms — bei
# 100 Hz sind das 10 Perioden Phasenfehler → Anti-Signal VERSTAERKT statt
# loescht. 64 Samples = 1.45 ms/Block, theoretisches Minimum Round-Trip
# 2× 1.45 ms ≈ 2.9 ms. Bei Audio-Glitches (Knacken/Aussetzer): 128 als
# Kompromiss waehlen.
BLOCK_SIZE = 256   # 64 erzeugt Knistern/Xruns bei MME — 256 ist stabiler
FILTER_LENGTH = 128
MU = 0.01

# Gewuenschte Stream-Latenz fuer sounddevice (Sekunden pro Richtung).
# PortAudio behandelt das als Vorschlag und clippt auf das Geraete-Minimum.
# MME (aktuell einziger funktionierender Host-API laut Tests) kann real
# nicht unter ~20-40 ms pro Richtung — fuer <10 ms ist ASIO/WASAPI noetig.
STREAM_LATENCY = 0.005
FREQ_LOW = 20
FREQ_HIGH = 200
DEVICE_NAME = "ASIO4ALL"

# ── Audio-Geraete ─────────────────────────────────────────────────────
# WASAPI Device 15 (SB1570 Eingang) unterstuetzt NUR 88200 Hz — nicht 44100 Hz.
# Da SAMPLE_RATE = 44100 Hz, faellt audio_io.py automatisch auf MME (Device 1)
# zurueck. Device 15 wird gesetzt damit der WASAPI-Versuch auf der richtigen
# Nummer landet (nicht auf dem alten, falschen Device 12).
# Fuer echten WASAPI-Betrieb muesste Downsampling 88200→44100 implementiert
# werden (aufwaendiger Umbau, spaeteres TODO).
INPUT_DEVICE  = 15   # [Windows WASAPI] Eingang (High Definition Audio Device) @ 88200 Hz
OUTPUT_DEVICE = 10   # [Windows WASAPI] Lautsprecher (High Definition Audio Device)
USE_WASAPI_EXCLUSIVE = True

# MME-Fallback-Geraete, falls WASAPI Exclusive nicht verfuegbar ist
# (Geraet belegt, Treiber verweigert Exclusive-Mode, Samplerate nicht
# unterstuetzt). audio_io.py setzt USE_WASAPI_EXCLUSIVE dann temporaer
# auf False und faellt auf diese Geraete zurueck.
MME_INPUT_DEVICE  = 1
MME_OUTPUT_DEVICE = 3
INPUT_CHANNEL = 0
OUTPUT_CHANNEL = 0

# Gate-Schwelle auf dem ROHEN Eingangssignal. -40 dBFS war fuer typische
# Raummikrofone zu hoch (Stoerschall liegt oft bei -45..-60 dBFS) → Gate
# dauerhaft zu → Konvergenz blieb 0 %.
# -55 → -65 (2026-07-05): leiser Trittschall von oben liegt bei -65..-70 dBFS
# und wurde vom Gate blockiert. Wird beim START adaptiv ueberschrieben, wenn
# calibration.json einen Rauschboden enthaelt (Rauschboden + GATE_CAL_OFFSET_DB).
GATE_THRESHOLD_DBFS = -65

# Adaptiver Gate-Offset ueber dem kalibrierten Rauschboden (dB).
# 10 → 6 dB (2026-07-05): leiser Trittschall-Bass kam sonst nicht durchs Gate.
GATE_CAL_OFFSET_DB = 6.0
FADE_MS = 50
SECONDARY_PATH_DELAY = 8

# Divergenz-Erkennung (Larsen-/Rueckkopplungsschutz):
# Wenn der gleitende RMS des Anti-Signals (EMA ~0.5 s) diesen Faktor mal
# dem gleitenden RMS des Eingangssignals ueberschreitet, gilt der Filter
# als divergiert → Gewichte werden automatisch zurueckgesetzt.
DIVERGENCE_RATIO = 2.0

# Pfade relativ zur Quelldatei – funktioniert unabhängig vom Arbeitsverzeichnis
_DIR             = os.path.dirname(os.path.abspath(__file__))
LOG_FILE         = os.path.join(_DIR, "anc_log.csv")
CALIBRATION_FILE = os.path.join(_DIR, "calibration.json")
SETTINGS_FILE    = os.path.join(_DIR, "settings.json")

# ── Noise-Klassifikator Schwellwerte ──────────────────────────────────
# Nur Geraeusche die ALLE Bedingungen erfuellen werden in die DB aufgenommen.
# Im Zweifel wird NICHT unterdrueckt.

# Mindest-Bass-Anteil (20-200 Hz / Gesamt) um als Stoergeraeusch zu gelten
CLASSIFIER_MIN_BASS_RATIO = 0.60

# Maximal erlaubter Sprach-Energie-Anteil (300-3000 Hz / Gesamt)
# Ueberschreitung → Stimme erkannt → kein DB-Eintrag
CLASSIFIER_MAX_SPEECH_RATIO = 0.20

# Maximal erlaubte zeitliche RMS-Varianz (Variationskoeffizient)
# Sprache hat CV ~0.6-1.0, Maschinenbass ~0.05-0.2
CLASSIFIER_MAX_RMS_VARIANCE = 0.40

# Maximal erlaubte Energie-Modulations-Rate in Hz
# Sprach-Silben: 2-8 Hz; Maschinenbass: <1 Hz
CLASSIFIER_MAX_MOD_RATE = 3.0

# ── Leiser Trittschall-Bass (2026-07-05) ──────────────────────────────
# Sehr leise Signale (< CLASSIFIER_QUIET_DBFS RMS) werden vom breitbandigen
# Mikrofonrauschen verduennt → bass_ratio faellt unter die normale 0.60-
# Schwelle, obwohl die NUTZ-Energie klar bei 20-80 Hz liegt. Fuer solche
# Signale gilt eine gelockerte Bass-Schwelle, sofern die Bass-Energie
# selbst tieffrequent dominiert ist (20-80 Hz Anteil am Bass-Band).
CLASSIFIER_QUIET_DBFS          = -55.0  # ab hier gilt "leises Signal"
CLASSIFIER_QUIET_MIN_BASS_RATIO = 0.40  # gelockerte Bass-Schwelle
CLASSIFIER_QUIET_LOW_BASS_FRAC  = 0.60  # 20-80 Hz Anteil innerhalb 20-200 Hz
