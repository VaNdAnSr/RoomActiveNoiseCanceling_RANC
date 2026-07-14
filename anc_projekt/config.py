import os

SAMPLE_RATE = 44100
# BLOCK_SIZE 256 → 64 (2026-07-05): Latenz-Reduktion. 256 Samples = 5.8 ms
# pro Block; mit Treiber-Puffern lag die hoerbare Latenz bei ~100 ms — bei
# 100 Hz sind das 10 Perioden Phasenfehler → Anti-Signal VERSTAERKT statt
# loescht. 64 Samples = 1.45 ms/Block, theoretisches Minimum Round-Trip
# 2× 1.45 ms ≈ 2.9 ms. Bei Audio-Glitches (Knacken/Aussetzer): 128 als
# Kompromiss waehlen.
BLOCK_SIZE = 512   # 256 noch zu klein fuer MME — 512 = 11.6 ms, robuster gegen Callback-Timing
FILTER_LENGTH = 128
MU = 0.01

# Gewuenschte Stream-Latenz fuer sounddevice (Sekunden pro Richtung).
# PortAudio behandelt das als Vorschlag und clippt auf das Geraete-Minimum.
# MME (aktuell einziger funktionierender Host-API laut Tests) kann real
# nicht unter ~20-40 ms pro Richtung — fuer <10 ms ist ASIO/WASAPI noetig.
STREAM_LATENCY = 0.1   # MME braucht ~50-100 ms; 5 ms war unrealistisch und erzwang Mini-Puffer → Xruns
FREQ_LOW = 20
FREQ_HIGH = 200
DEVICE_NAME = "ASIO4ALL"

# ── Audio-Geraete ─────────────────────────────────────────────────────
# SB1570 MME direkt (nicht Soundmapper 0/2 — die addieren Windows-Mixer-Latenz).
# Geraete via "python -c 'import sounddevice as sd; print(sd.query_devices())'"
# pruefen. WASAPI (Device 15) braucht 88200 Hz — nicht kompatibel mit 44100 Hz.
INPUT_DEVICE  = 1    # [MME] Eingang (High Definition Audio) = SB1570 Mic-In
OUTPUT_DEVICE = 3    # [MME] Lautsprecher (High Definition Audio) = SB1570 Line-Out (Ortizan-Box)
USE_WASAPI_EXCLUSIVE = False

# MME-Fallback (gleiche Geraete — Fallback-Logik in audio_io.py)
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

# ── Session-Recording (Erweiterung #6) ────────────────────────────────
# PNG-Export des Spektrogramms. RECORDINGS_DIR liegt NEBEN anc_projekt
# (C:\Users\mathi\Projekte\RANC\recordings) — wird beim Speichern
# automatisch angelegt.
RECORDINGS_DIR       = os.path.join(os.path.dirname(_DIR), "recordings")
SPECTRO_SAVE_DPI     = 150     # 12.5 x 4.6 Zoll Figure -> 1875 x 690 px
AUTO_SAVE_INTERVAL_S = 300.0   # Daueraufnahme: alle 5 Minuten

# ── Lernmodus (Erweiterung #8) ────────────────────────────────────────
# ANC-Ausgabe wird stummgeschaltet (nur Aufnahme), persistente Frequenzen
# werden ueber die gesamte Dauer akkumuliert und am Ende als Notches gesetzt.
LEARN_DEFAULT_MIN  = 5      # Standard-Dauer (Minuten)
LEARN_MIN_MIN      = 1      # Slider-Untergrenze
LEARN_MAX_MIN      = 10     # Slider-Obergrenze
# Ein Frequenz-Cluster muss in mind. diesem Anteil der ~1-s-Checks
# aufgetaucht sein, um als Stoerfrequenz zu gelten (gegen Eintagsfliegen).
LEARN_MIN_HIT_FRAC = 0.25
LEARN_PROGRESS_S   = 0.5    # Progress-Event-Intervall an die GUI
