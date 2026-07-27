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
GATE_THRESHOLD_DBFS = -40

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
EVENTS_FILE      = os.path.join(_DIR, "ranc_events.csv")   # Erweiterung #13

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

# ── Prädiktiver Schritt-ANC (Erweiterung #16) ─────────────────────────
# Timing-Vorhersage
PRED_MIN_INTERVAL_S    = 0.25   # Refraktärzeit: schnellster plausibler Schritt (~240 BPM);
                                # darunter = Prellen/Nachhall desselben Aufpralls
PRED_MAX_INTERVAL_S    = 3.0    # Pause > 3 s -> Predictor-Reset (Konzept-Vorgabe)
PRED_HISTORY           = 5      # gleitender Mittelwert ueber die letzten 5 Intervalle
PRED_MIN_INTERVALS     = 2      # Intervalle (= 3 Impacts) bis zur ersten Prognose
PRED_MAX_CV            = 0.25   # Variationskoeffizient-Schwelle fuer Template-Wiedergabe
PRED_SAFETY_MS         = 20.0   # Timer feuert so viel FRUEHER (Windows-Tick ~15.6 ms)
PRED_MISS_LIMIT        = 2      # Fehlprognosen in Folge -> Reset + Wiedergabe-Stopp
PRED_HIT_TOL_FRAC      = 0.25   # |Ist - Soll| < 25 % des Strides = Treffer
PRED_LATENCY_OFFSET_MS = 229.7    # gemessen via Erweiterung #14 (Chirp-Korrelation)
                                # wird per "Latenz messen"-Button automatisch aktualisiert
PRED_PERSIST_EVERY     = 10     # alle N Intervalle Timing-Statistik in die DB schreiben

# Waveform-Template
TPL_LEN_MS             = 200.0  # Aufnahmelaenge ab Onset
TPL_PREROLL_BLOCKS     = 2      # Bloecke VOR dem Onset mitschneiden (Attack)
TPL_GAIN               = 0.5    # Wiedergabe-Amplitude (Sicherheitsfaktor, s. Plan E3)
TPL_MAX_STRIDE_FRAC    = 0.6    # Wiedergabe-Laenge <= 60 % des Schrittabstands
TPL_FADE_IN_MS         = 5.0
TPL_FADE_OUT_MS        = 10.0
TPL_EMA_ALPHA          = 0.3    # Template-Drift (Konzept: EMA alle 10 Schritte)
TPL_EMA_EVERY          = 10
TPL_MATCH_THRESHOLD    = 0.80   # Fingerprint-Score fuer Schrittmuster (Impulse
                                # streuen staerker als stationaerer Bass -> < 0.85)
TPL_NEW_MIN_IMPACTS    = 3      # so viele konsistente Impulse bis NEUES Muster angelegt wird
TPL_NEW_SELF_SIM       = 0.80   # Mindest-Selbstaehnlichkeit der Kandidaten untereinander
FOOTSTEP_NOISE_TYPE    = "footstep_waveform"   # noise_type in patterns-Tabelle

# ── Sweep-Kalibrierung (Erweiterung #23) ──────────────────────────────
# Anzahl der Sweep-Durchläufe bei der Kalibrierung. Mehrere Durchläufe
# werden kohärent gemittelt → SNR steigt um √N.
# 1 = kein Mehraufwand, 3 = +4.8 dB SNR-Gewinn (~9 s extra).
CALIBRATION_SWEEPS = 3

# ── Pattern-Gate (Erweiterung #24) ────────────────────────────────────
# Wenn True: FxLMSFilter gibt erst dann Anti-Signal aus, sobald der
# PatternLearner PATTERN_GATE_MIN_DETECTIONS NUISANCE-Ereignisse gezaehlt
# hat (Impact-Klassifikation ODER 5-s-Fenster mit NUISANCE-Label).
# False = bisheriges Verhalten (sofortiger Output nach Warmup).
# Bekannte Muster aus der Datenbank oeffnen das Gate sofort (kein Warten).
PATTERN_GATE_ENABLED        = True
PATTERN_GATE_MIN_DETECTIONS = 3   # N NUISANCE-Erkennungen bis ANC aktiv
PATTERN_GATE_TIMEOUT_S      = 10.0  # Gate schließt sich automatisch N Sekunden nach letztem NUISANCE-Event
