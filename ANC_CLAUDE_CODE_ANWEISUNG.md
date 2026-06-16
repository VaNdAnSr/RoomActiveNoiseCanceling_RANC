# 🎛️ ANC Prototyp — Claude Code Anweisung
## Raum-Aktive-Geräuschunterdrückung auf Windows 11 / HP Z4 G4 / Creative SB1570

---

## DEIN SETUP
- **PC:** HP Z4 G4, Windows 11, 64GB RAM
- **Soundkarte:** Creative Sound Blaster Audigy Fx (SB1570), PCIe
- **Lautsprecher:** Ortizan B08QF9F8BC per 3,5mm AUX-Kabel an Line-Out
- **Mikrofon:** Kondensatormikrofon 3,5mm an Mic-In der SB1570
- **Audio-Treiber:** ASIO4ALL (muss vorher installiert sein)

---

## VOR DEM START — einmalig manuell erledigen

1. **ASIO4ALL installieren:** https://www.asio4all.org → kostenlos, einfach installieren
2. **Python 3.11+ installieren:** https://python.org → bei Installation "Add to PATH" anhaken
3. **Mikrofon anschließen:** 3,5mm Klinke in den rosa/roten Mic-In der SB1570
4. **Lautsprecher anschließen:** 3,5mm Klinke vom Line-Out (grün) der SB1570 in AUX-In der Ortizan-Box

---

## CLAUDE CODE ANWEISUNG
### (Diese Anweisung komplett in Claude Code Terminal einfügen)

```
Du bist ein erfahrener Audio-DSP-Entwickler. Baue mir ein vollständiges 
Active Noise Cancellation (ANC) System für Windows 11 in Python.

## HARDWARE
- Soundkarte: Creative Sound Blaster Audigy Fx (SB1570) via ASIO4ALL
- Mikrofon: am Mic-In der Soundkarte (Referenzmikrofon, nah an Schallquelle)
- Lautsprecher: am Line-Out der Soundkarte (gibt Gegenschall aus)
- Ziel: Tieffrequenzgeräusche 20–200 Hz unterdrücken (Trittschall, Nachbarsbass)

## WAS DU BAUEN SOLLST

### 1. Projektstruktur anlegen
Erstelle folgende Ordnerstruktur:
anc_projekt/
├── main.py              # Hauptprogramm + GUI
├── anc_engine.py        # FxLMS Algorithmus
├── audio_io.py          # ASIO Audio Ein/Ausgabe
├── calibration.py       # Raumkalibrierung
├── visualizer.py        # Echtzeit-Spektrum Anzeige
├── config.py            # Einstellungen
├── requirements.txt     # Dependencies
└── README.md            # Anleitung auf Deutsch

### 2. requirements.txt
Folgende Libraries verwenden:
- sounddevice          # Audio I/O mit ASIO-Support
- numpy                # DSP Berechnungen
- scipy                # Signalfilter
- matplotlib           # Echtzeit-Visualisierung
- PySimpleGUI          # Einfache GUI
- padasip              # Adaptive Filter (FxLMS fertig implementiert)

### 3. config.py
Erstelle eine Konfigurationsdatei mit diesen Einstellungen:
SAMPLE_RATE = 44100
BLOCK_SIZE = 256        # ~5.8ms Latenz bei 44100Hz
FILTER_LENGTH = 128     # FxLMS Filterlänge
MU = 0.01               # Lernrate (anpassbar)
FREQ_LOW = 20           # Untere Grenzfrequenz Hz
FREQ_HIGH = 200         # Obere Grenzfrequenz Hz
DEVICE_NAME = "ASIO4ALL"
INPUT_CHANNEL = 0       # Mikrofon-Kanal
OUTPUT_CHANNEL = 0      # Lautsprecher-Kanal

### 4. audio_io.py
Baue eine AudioIO-Klasse mit:
- Automatische Erkennung aller ASIO/WDM Audiogeräte beim Start
- Liste verfügbarer Geräte ausgeben mit Index
- Auswahl des richtigen Geräts (ASIO4ALL bevorzugen)
- Vollständige Duplex-Schleife: Mikro rein → verarbeiten → Lautsprecher raus
- Latenz messen und ausgeben beim Start
- Sanftes Ein-/Ausblenden beim Start/Stop (Fade-in/out 50ms) um Knackgeräusche zu vermeiden
- Exception-Handling mit verständlichen Fehlermeldungen auf Deutsch

### 5. anc_engine.py
Baue den FxLMS ANC-Algorithmus:

WICHTIG - FxLMS funktioniert so:
1. Referenzmikrofon misst Störgeräusch x(n)
2. Adaptiver Filter W erzeugt Gegenschall y(n) = W * x(n)  
3. Lautsprecher gibt y(n) aus (phasenumgekehrt: -y(n))
4. Fehlermikrofon misst Restsignal e(n) = d(n) + y(n)
5. Algorithmus minimiert e(n) durch Anpassung von W

Da wir nur EIN Mikrofon haben (vereinfachter Modus):
- x(n) = Mikrofonsignal (Referenz)
- e(n) = geschätztes Fehlersignal (x(n) gefiltert)
- Sekundärpfad S(z) = vereinfacht als Verzögerung modellieren

Implementiere:
- Klasse FxLMSFilter mit run(x, e) Methode
- Bandpassfilter 20-200 Hz vor dem Algorithmus (Butterworth, Ordnung 4)
- Adaptive Lernrate: mu automatisch anpassen wenn Signal zu schwach/stark
- Schwellwert-Gate: ANC nur aktiv wenn Signal > -40 dBFS (verhindert Rauschen verstärken)
- Clipping-Schutz: Ausgabe auf ±0.9 begrenzen
- Methoden: start(), stop(), reset(), get_status()

### 6. calibration.py
Baue eine Kalibrierungsroutine:
- Sweep-Ton ausgeben (20 Hz → 200 Hz, 5 Sekunden)
- Dabei Mikrofon aufnehmen
- Raumimpulsantwort berechnen
- Optimale Filterlänge und Lernrate vorschlagen
- Ergebnis als calibration.json speichern
- Beim nächsten Start automatisch laden

### 7. visualizer.py
Baue eine Echtzeit-Visualisierung mit matplotlib:
- Zwei Kurven übereinander:
  * ROT: Originalsignal Frequenzspektrum (Mikro rein)
  * GRÜN: Restsignal nach ANC (was übrig bleibt)
- X-Achse: 0–500 Hz
- Y-Achse: dBFS -80 bis 0
- Update alle 100ms (flüssig aber nicht CPU-fressend)
- Oben anzeigen: aktuelle Dämpfung in dB (z.B. "-18 dB @ 80 Hz")
- Unten anzeigen: Latenz in ms

### 8. main.py  
Baue eine simple GUI mit PySimpleGUI:

Layout:
┌─────────────────────────────────────┐
│  🎛️  ANC Prototyp - Raumgeräusch    │
├─────────────────────────────────────┤
│  Gerät:  [ASIO4ALL           ▼]     │
│  Modus:  ○ Bass-ANC  ○ Breitband   │
│                                     │
│  [▶ START]    [⏹ STOP]             │
│  [🎵 KALIBRIERUNG]                  │
│                                     │
│  Status: ● Bereit                   │
│  Latenz: -- ms                      │
│  Dämpfung: -- dB                    │
│                                     │
│  [Spektrum-Fenster öffnen]          │
└─────────────────────────────────────┘

Funktionen:
- Geräteliste beim Start automatisch befüllen
- START: AudioIO starten + FxLMS aktivieren + Visualizer öffnen
- STOP: sanft ausblenden + alles stoppen
- KALIBRIERUNG: calibration.py ausführen
- Status-Anzeige: grüner Punkt = aktiv, roter Punkt = gestoppt
- Alle Fehler auf Deutsch als Popup anzeigen
- Beim Schließen sauber alles herunterfahren (kein Knacksen)

### 9. README.md auf Deutsch
Schreibe eine klare Anleitung:
1. Installation (pip install -r requirements.txt)
2. ASIO4ALL konfigurieren (Screenshot-Beschreibung)
3. Mikrofon positionieren (Tipps für bestes Ergebnis)
4. Erster Start
5. Was bedeuten die Anzeigen
6. Troubleshooting: häufige Fehler und Lösungen
7. Tipps zum Tunen (mu, BLOCK_SIZE anpassen)

## WICHTIGE CONSTRAINTS

1. **Kein Feedback-Loop:** Ausgabe NIEMALS auf Eingabe-Channel routen
2. **Kein Knacken beim Start/Stop:** Immer Fade-in/out verwenden  
3. **Kein Absturz bei falschem Gerät:** Immer try/except mit deutscher Fehlermeldung
4. **Keine Latenz durch GUI:** Audio-Loop läuft in eigenem Thread, GUI nie blockieren
5. **Windows-kompatibel:** Keine Linux-spezifischen Libraries

## NACH DEM ERSTELLEN

Führe aus:
1. pip install -r requirements.txt
2. python main.py

Wenn Fehler auftreten, analysiere sie und fixe sie sofort.
Teste dann ob Audio-Devices erkannt werden.

Gib mir am Ende eine kurze Zusammenfassung was gebaut wurde und 
wie ich den ersten Test mache.
```

---

## NACH DEM ERSTEN TEST — Optimierungen

Wenn das Grundprogramm läuft, sage Claude Code folgendes:

```
Das ANC läuft. Jetzt optimiere folgendes:

1. MU-AUTOTUNING: Analysiere das Eingangssignal der letzten 2 Sekunden 
   und passe mu automatisch an (zu viel Rauschen = mu runter, 
   Signal stabil = mu rauf). Ziel: immer optimale Konvergenz.

2. TRITTSCHALL-ERKENNUNG: Baue einen einfachen Energie-Detektor der 
   erkennt wenn ein impulsiver Tiefton-Burst kommt (Trittschall-Signatur: 
   schneller Anstieg >20dB in <50ms bei 40-80Hz). Zeige in der GUI an 
   wenn Trittschall erkannt wurde.

3. LOGGING: Speichere jede Minute eine Zeile in anc_log.csv:
   Zeitstempel, durchschnittliche Dämpfung dB, erkannte Ereignisse, 
   aktuelle mu-Wert. So kann ich über Zeit sehen ob es besser wird.
```

---

## HARDWARE-TIPP FÜR BESTEN EFFEKT

**Mikrofon-Position:**
- Für Trittschall von oben: Mikrofon so nah wie möglich an die Decke 
  (Klebeband, langer USB-Verlängerung oder Klinken-Verlängerungskabel)
- Für Nachbarsbass durch Wand: Mikrofon direkt an die betroffene Wand

**Lautsprecher-Position:**
- Ortizan-Box in die Ecke des Raumes stellen (Bassfrequenzen 
  werden in Ecken verstärkt — Schalldruckverstärkung bis +6dB)
- Nicht direkt neben dem Mikrofon (Feedback-Risiko)

---

## WAS DU REALISTISCH ERWARTEN KANNST

| Geräusch | Erwartete Dämpfung |
|---|---|
| Sinuston 50-150 Hz (Test) | 15–25 dB |
| Regelmäßiger Maschinenbass | 10–18 dB |
| Trittschall (periodisch) | 8–15 dB |
| Nachbars-TV-Bass | 6–12 dB |
| Kinderschreien (>500 Hz) | 0 dB (funktioniert nicht) |

---

*Erstellt für: HP Z4 G4 + Creative SB1570 + Ortizan B08QF9F8BC*
*Stack: Python 3.11 + sounddevice + padasip + ASIO4ALL + Windows 11*
