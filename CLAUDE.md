# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

RANC — Active Noise Cancellation System für Windows 11.  
Hardware: HP Z4 G4, Creative SB1570 (PCIe), Kondensatormikrofon an Mic-In, Ortizan-Box an Line-Out, ASIO4ALL-Treiber.  
Ziel: Tieffrequenzgeräusche 20–200 Hz unterdrücken (Trittschall, Nachbarsbass).

## Commands

```bash
cd anc_projekt
pip install -r requirements.txt   # Einmalig
python main.py                     # Starten
```

## Architecture

Alle Quelldateien liegen in `anc_projekt/`:

- **config.py** — Konstanten (SAMPLE_RATE, BLOCK_SIZE, MU, FREQ_LOW/HIGH, SECONDARY_PATH_DELAY usw.). Pfade sind absolut via `_BASE = os.path.dirname(__file__)` gesetzt → `LOG_FILE` und `CALIBRATION_FILE` immer relativ zur Quelldatei, nicht zum CWD.
- **anc_engine.py** — `FxLMSFilter`: vollständig vektorisierter Block-NLMS (kein Python-Sample-Loop), Butterworth-Bandpass 20–200 Hz, adaptive Lernrate, Threshold-Gate. Anti-Signal läuft durch einen `collections.deque`-Delay-Buffer (`_delay_buf`, maxlen=`SECONDARY_PATH_DELAY`) für korrekte Phasenausrichtung. Konvergenz-Proxy: `weight_energy = gain²; suppression = weight_energy / rms²; konvergenz_pct = (20*log10(1 + suppression*99) / 30) * 100` — kein echter dB-Wert, sondern Filterkonvergenz 0–100 %. Ohne Fehler-Mikrofon ist echte Dämpfungsmessung nicht möglich.
- **audio_io.py** — `AudioIO`: sounddevice-Duplex-Stream, Fade-in/out (50 ms), Geräte-Listing.
- **calibration.py** — Zweiphasige Kalibrierung: 1) 0.5 s Rauschboden-Messung, 2) Sweep 20–200 Hz (0.75 Amplitude), Kreuzkorrelation. SNR-Check: wenn Aufnahme-RMS / Rauschboden-RMS < 6 dB → Warnung. Speichert `calibration.json` mit `filter_length`, `mu`, `room_gain`, `mic_peak_dbfs`, `noise_floor_dbfs`, `snr_db`, `quality_ok`.
- **visualizer.py** — `Visualizer`: matplotlib FuncAnimation in eigenem Thread, rot = Eingang, grün = Ausgang.
- **noise_classifier.py** — `classify(audio_blocks)` → `(label, confidence, reason)`. Labels: `NUISANCE / SPEECH / MUSIC / TRANSIENT / UNKNOWN`. Konservativ: nur eindeutiger Maschinenbass wird als NUISANCE eingestuft.
- **pattern_db.py** — SQLite (`noise_patterns.db`) + `.npy`-Gewichtsdateien in `noise_db/weights/`. WAL-Modus aktiv (`PRAGMA journal_mode=WAL`) — verhindert Write-Locks bei gleichzeitigem Read aus GUI-Thread. `extract_fingerprint()` erzeugt 15-dim Kosinusvektor.
- **pattern_learner.py** — `PatternLearner`: klassifiziert Audio vor DB-Eintrag (nur NUISANCE wird gespeichert). FFT-Fingerprint-Berechnung ist in einen eigenen Daemon-Thread (`_fp_worker`) ausgelagert via `queue.Queue` (`_fp_queue`, maxsize=4) — entkoppelt den Audio-Callback vom CPU-intensiven FFT. Callbacks: `on_pattern_matched`, `on_pattern_saved`, `on_signal_protected`.
- **main.py** — FreeSimpleGUI-GUI, verbindet alle Module, schreibt `anc_log.csv` minütlich. Kalibrierung nur möglich wenn Audio-IO **nicht** läuft (Guard-Check). STOP-Sequenz: `audio_io.stop()` in separatem Thread, GUI wartet auf `-STOP_DONE-`-Event bevor Reset. Zwei eingebettete 30-Sekunden-Verlaufsgraphen (`sg.Graph`).

**Datenfluss:** Mikrofon → `audio_callback()` in `main.py` → `FxLMSFilter.run()` → Delay-Buffer → Gegenschall → Lautsprecher  
**Threading:** Audio-Callback läuft im sounddevice-Thread. GUI im Hauptthread. Visualizer in eigenem Daemon-Thread. FFT-Worker in eigenem Daemon-Thread.

## Verlaufsgraphen

Beide Graphen: `sg.Graph`, **420 × 90 px**, 60 Punkte × 500 ms = 30 Sekunden, dunkler Hintergrund `#0d0d0d`, grüne Linie.

| Key | Inhalt | Y-Achse | Schwelle |
|---|---|---|---|
| `-GRAPH-VOL-` | Lautstärke (dBFS) | −60 … 0 | −40 dBFS (Gate) |
| `-GRAPH-` | Dämpfung (dB) | 0 … 30 | 8 dB (Konvergenz) |

Y-Achse: vertikale Linie bei x=0, Tick-Marks bei jeweils markanten Werten, rechtsbündige Labels. Zeitachse: `0s` links, `30s` rechts. Linie wird hell-grün (`#44ff88`) über Schwelle, dunkel-grün darunter. Graphen-Koordinaten starten bei x=−8 für den Label-Bereich; Datenpunkte bei x=0…59.

## Key Constraints

- Kein Feedback-Loop: Ausgabe nie auf Eingangs-Channel routen
- Fade-in/out (50 ms) bei Start/Stop — kein Knacken
- Audio-Loop nie blockieren (keine GUI-Calls im Callback, kein FFT im Audio-Thread)
- Alle Fehlermeldungen auf Deutsch als Popup
- Kalibrierung nur im gestoppten Zustand starten

## Wichtige Konfigurationswerte (config.py)

- `SECONDARY_PATH_DELAY` — Samples Verzögerung zwischen Anti-Signal und Mikrofon-Aufnahme (physikalische Laufzeit). Muss bei Hardware-Änderungen neu kalibriert werden. Aktuell auf Default-Wert — Kreuzkorrelation aus Kalibrierung liefert besseren Wert.
- `MU` — Lernrate NLMS-Filter (0.001–0.1 typisch)
- `FREQ_LOW / FREQ_HIGH` — Bandpass-Grenzen (Standard: 20–200 Hz)
- `BLOCK_SIZE` — Audio-Block-Größe in Samples

## Bekannte Einschränkungen / Nächste Schritte

- **FxLMS ist tatsächlich ein Phasen-Inverter**, kein echter adaptiver Filter mit Sekundärpfad-Modell. Echter FxLMS würde den Lautsprecher→Mikrofon-Pfad identifizieren und als Filter in die Vorwärtskette einbauen.
- `SECONDARY_PATH_DELAY` korrekt per Kreuzkorrelation messen und in `calibration.json` speichern statt als Konstante.
- Pattern-Learner `try_match_and_load()` beim GUI-Start testen — lädt bisher nur wenn DB nicht leer.
