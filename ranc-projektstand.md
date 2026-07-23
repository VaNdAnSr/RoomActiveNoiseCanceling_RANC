# RANC — Projektstand & Roadmap
*Active Noise Cancellation für Windows 11 — Mathias Bitschnau*
*Letzte Aktualisierung: 2026-07-23*

---

## System-Grundlage

**Hardware:** HP Z4 G4, Creative SB1570 (PCIe), Kondensatormikrofon an Mic-In, Ortizan-Box an Line-Out, ASIO4ALL / MME-Treiber.  
**Ziel:** Tieffrequenzgeräusche 20–200 Hz unterdrücken — Trittschall und Nachbarsbass vom gleichen Nachbarn oben.  
**Kern-Architektur:** FxLMS-Bandpass-Phaseninverter + Delay-Buffer, SAMPLE_RATE=44100, BLOCK_SIZE=512 (11,6 ms), MME Round-Trip ~100 ms.

**Physikalische Realität:**
- Reaktives ANC (auf Schall antworten) scheitert bei Trittschall-Impulsen: der Schlag ist vorbei bevor das Anti-Signal ankommt
- Für stationäres Brummen (50/100 Hz Netzbrumm) kann es funktionieren: Phase modulo Periode muss stimmen, nicht absolute Latenz
- **Kernvision:** Prädiktives ANC — Latenz als Vorhersage-Puffer nutzen statt dagegen ankämpfen

---

## ✅ Umgesetzt (committed)

| # | Feature | Beschreibung | Commit |
|---|---------|-------------|--------|
| 1 | **Vor/Nach-Vergleich** | Zwei-Panel Spektrogramm (Eingang + Ausgang nebeneinander) | 8189d1d |
| 2 | **Klick + Notch-Filter** | Klick ins Spektrogramm → Notch-Filter setzen/entfernen | e0602a9 |
| 3 | **Peak-Marker** | Automatische Markierung der 3 lautesten Frequenzen | b9d2baf |
| 4 | **Auto-Notch-Vorschlag** | Persistente Linien erkennen → Popup-Vorschlag | ebb9dd0 |
| 5 | **Frequenz-Gate Slider** | FREQ_LOW/FREQ_HIGH per Slider live einstellen, Gate-Zone im Spektrogramm | fd6104f |
| 6 | **Session-Recording PNG** | Spektrogramm als PNG speichern, Auto-Save alle 5 Min | 59a47e1 |
| 7 | **Adaptive Notch** | Notch-Filter rasten automatisch auf persistente Linien ein + Drift-Tracking | 69cac87 |
| 8 | **Lernmodus** | 5 Min stumm aufnehmen → Störprofil → Top-3 Notches automatisch setzen | d4cc178 |
| 9  | **Tonale Synthese-ANC** | Synthetischer Gegenphasen-Sinus für stationäre Töne (Netzbrumm) | 623ab34 |
| 10 | **A/B-Wirksamkeitsmessung** | ANC an/aus Vergleich → echter dBFS-Wert am Mikrofon | 9e5ccc4 |
| 11 | **Notch-Persistenz** | Notch-Konfiguration in settings.json, überlebt Neustart | 996d8a3 |
| 12 | **Stream-Watchdog** | Auto-Restart bei MME-Stream-Ausfall (Nachtbetrieb) | f6fc5bb |
| 13 | **Lärmprotokoll-Export** | ranc_events.csv: Zeitstempel, Pegel, Frequenz, Dauer | e40e342 |
| 14 | **Latenz-Messung** | Chirp-Kreuzkorrelation → Round-Trip ms anzeigen | 84db7b5 |
| 16 | **Prädiktiver Schritt-ANC** | Schrittmuster erkennen, Timing vorhersagen, Anti-Signal PRE-triggern | a7cfdd9 |
| –  | **Adaptiver TonalSynthesizer** | Quadratur-Oszillator + LMS-Amplitudenadaption pro Frequenz | 39e5a97 |
| 20 | **Frequenz-Drift-Tracking** | TonalSynthesizer erkennt frequenzdriftende Töne (Netzbrumm kalt→warm) und verschiebt die Synthese-Hz in ±0,5 Hz-Schritten automatisch nach | 745ea57 |
| 21 | **Nachtbetrieb-Modus** | `python main.py --nacht`: Auto-START nach 2s, kein Spektrogramm, Watchdog automatisch an, Popups in Log-Widget umgeleitet | 5fe322d |
| 22 | **Pattern-DB Cleanup** | `gain`-Spalte direkt in der DB statt single-float `.npy`-Datei; `get_gain()` / `update_gain()`; Footstep-Muster schreiben keine `.npy` mehr | fd2a5e0 |
| 23 | **Sweep-Kalibrierung mitteln** | `run_calibration(n_sweeps=3)` — kohärente Mittelung mehrerer Sweep-Durchläufe, SNR-Gewinn ~+4,8 dB; `CALIBRATION_SWEEPS = 3` in config.py | ef134b4 |

### Details #16 — Prädiktiver Schritt-ANC
- `step_predictor.py` (neu): `StepPredictor` Daemon + `AntiSignalBuffer` (lock-freier Slot nach NotchBank-Muster)
- Pattern-DB speichert Timing-Mittelwert + Waveform-Template pro Schrittmuster (.npy)
- Nach Pattern-Fingerprint-Match: Timing-Predictor sofort mit gespeichertem Mittelwert seeded → Prediction nach 1 realem Intervall
- Audio-Callback mischt phasenumgekehrtes Template in Ausgabe-Buffer **bevor** Impuls ankommt
- Waveform dynamisch auf 60% des Schrittabstands gekürzt (verhindert Überlappung bei schnellem Gang)
- GUI: "Schritt-Muster"-Anzeige + "Prädiktiv"-Checkbox + Hit/Miss-Zählung

---

## 📋 Geplant / dokumentiert (noch nicht umgesetzt)

*(kein offener Punkt hier — #22 hat den Gain-Overhead bereinigt)*

---

## 🧠 Kern-Vision: Prädiktiver Multi-Muster-ANC

**Konzept:** Immer gleicher Nachbar → unterschiedliche Schrittmuster (normaler Gang, schnell, schwere Schuhe, barfuß). Jedes Muster hat eigene Timing-Charakteristik und eigene Waveform.

```
Mic → audio_callback → Transient-Detektor (NUISANCE-Impact)
                                    ↓
                           Fingerprint-Extraktion
                                    ↓
                         Pattern-Matching (pattern_db)
                                    ↓
                    Muster A erkannt: "normaler Gang, 580ms"
                                    ↓
                    StepPredictor: nächster Schritt in ~380ms
                    (580ms - 100ms Systemlatenz = 480ms → Timer)
                                    ↓
                    Template A (phasenumgekehrt) → Lautsprecher
                    → Impuls kommt → Auslöschung
```

**Modus A — Timing-Vorhersage** (bereits implementiert in #16):
- Schrittabstände messen, gleitender Mittelwert, Timer vorab
- Funktioniert für beliebigen Trittschall wenn Timing stabil

**Modus B — Waveform-Template** (bereits implementiert in #16):
- Ersten Aufprall als Rohsignal aufzeichnen, phasenumkehren, speichern
- Gleicher Nachbar + gleiche Schuhe + gleiche Route → Waveform überraschend konsistent
- Template alle N Schritte aktualisieren (EMA-Drift)

**Warum das funktioniert:** Statt reaktiv auf Schall zu antworten (zu spät), sagt das System "der nächste Schritt kommt in 380ms" und startet das Anti-Signal jetzt. Die ~100ms MME-Latenz wird zum Vorhersage-Puffer.

**Voraussetzung für Präzision:** #14 (Latenz-Messung) liefert den exakten Timer-Offset. Bis dahin: `PRED_LATENCY_OFFSET_MS` manuell trimmen.

---

## Empfohlene Reihenfolge nächste Schritte

1. **Live-Test** mit echtem Nachbar → was erkennt der Transient-Detektor? Sind Schrittabstände stabil?
2. **#11** Notch-Persistenz (Quick Win, ~30 Zeilen)
3. **#10** A/B-Wirksamkeitsmessung (klärt ob das System überhaupt wirkt)
4. **#14** Latenz-Messung (kalibriert Timer-Offset für #16)
5. **#9** Tonale Synthese-ANC (für stationäres Brummen parallel zu #16)
6. **#12** Stream-Watchdog (für Nachtbetrieb)
7. **#13** Lärmprotokoll

---

## Was Fable explizit abrät

- **NLMS ohne Fehlermikro:** mathematisch undefiniert bei dieser Architektur
- **ML-Klassifikator:** regelbasierter `noise_classifier.py` ist ausreichend, YAGNI
- **Web-Dashboard:** Single-User-Desktop-Tool
- **Mehr Trittschall-DSP ohne Prediction:** bei 100ms Latenz ist der Schlag vorbei

---

## Technische Grenzen (dokumentiert)

- ±5.8 ms Block-Quantisierung = ~208° Phase bei 100 Hz → verlässliche Auslöschung nur 20–80 Hz
- Bei 50 Hz: 87ms Latenz = 4,35 Perioden → nur 0,35 Perioden Phasenfehler (korrigierbar)
- Fehlermikrofon (zweiter Eingangskanal) würde echtes FxLMS ermöglichen → erst wenn #10 zeigt dass tonaler Ansatz nicht reicht
