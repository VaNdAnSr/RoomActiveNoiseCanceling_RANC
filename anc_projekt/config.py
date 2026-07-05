import os

SAMPLE_RATE = 44100
BLOCK_SIZE = 256
FILTER_LENGTH = 128
MU = 0.01
FREQ_LOW = 20
FREQ_HIGH = 200
DEVICE_NAME = "ASIO4ALL"
INPUT_CHANNEL = 0
OUTPUT_CHANNEL = 0

# Gate-Schwelle auf dem ROHEN Eingangssignal. -40 dBFS war fuer typische
# Raummikrofone zu hoch (Stoerschall liegt oft bei -45..-60 dBFS) → Gate
# dauerhaft zu → Konvergenz blieb 0 %. Wird beim START adaptiv ueberschrieben,
# wenn calibration.json einen Rauschboden enthaelt (Rauschboden + 10 dB).
GATE_THRESHOLD_DBFS = -55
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
