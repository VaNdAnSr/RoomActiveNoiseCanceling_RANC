# ANC Prototyp — Aktive Geraeuschdaempfung

Raumgeraeusche (Trittschall, Nachbarsbass) aktiv daempfen auf Windows 11  
mit Creative SB1570, ASIO4ALL und Python.

---

## 1. Installation

```bash
pip install -r requirements.txt
```

> Hinweis: `FreeSimpleGUI` ist ein kostenloser Fork von PySimpleGUI.  
> Falls nicht verfuegbar: `pip install PySimpleGUI==4.60.5`

---

## 2. ASIO4ALL konfigurieren

1. ASIO4ALL herunterladen und installieren: https://www.asio4all.org
2. Nach der Installation im System-Tray das ASIO4ALL-Symbol oeffnen
3. Creative SB1570 in der Liste aktivieren (Haekchen setzen)
4. Buffer-Groesse auf 256 Samples stellen (= ca. 5.8 ms Latenz)
5. Mikrofon-Eingang (rosa Buchse) und Lautsprecher-Ausgang (gruene Buchse) aktivieren

---

## 3. Hardware anschliessen

| Anschluss | Buchse SB1570 | Geraet |
|---|---|---|
| Mikrofon | Rosa (Mic-In) | Kondensatormikrofon 3,5mm |
| Lautsprecher | Gruen (Line-Out) | Ortizan Box (AUX-In) |

**Mikrofon-Position:**
- Trittschall von oben → moeglichst nah an der Decke befestigen
- Nachbarsbass durch Wand → direkt an der betroffenen Wand

**Lautsprecher-Position:**
- Ortizan-Box in die Raumecke stellen (bis +6 dB Bassverstaerkung durch Eckeneffekt)
- Mindestens 1 Meter Abstand vom Mikrofon (Feedback-Risiko)

---

## 4. Erster Start

```bash
python main.py
```

1. Im Dropdown **ASIO4ALL** auswaehlen
2. Modus **Bass-ANC (20-200 Hz)** fuer Trittschall/Nachbarsbass waehlen
3. **KALIBRIERUNG** starten — dauert 5 Sekunden (Sweep-Ton wird ausgegeben)
4. **START** druecken
5. Optional: **Spektrum-Fenster oeffnen** fuer Echtzeit-Anzeige

---

## 5. Anzeigen verstehen

| Anzeige | Bedeutung |
|---|---|
| **● Aktiv** (gruen) | ANC laeuft, Audio wird verarbeitet |
| **● Gestoppt** (rot) | ANC inaktiv |
| **Latenz** | Gesamtverzoegerung Ein- + Ausgang in ms |
| **Daempfung** | Aktuell erzielte Daempfung in dB |
| **Trittschall** | Erkannte impulsive Tieftonereignisse seit Start |

**Spektrum-Fenster:**
- Rote Linie = Originalsignal (Mikrofon)
- Gruene Linie = Restsignal nach ANC
- Oben: Daempfung in dB bei Spitzenfrequenz
- Unten: Latenz in ms

---

## 6. Troubleshooting

**"Kein Audiogeraet gefunden"**
→ ASIO4ALL installieren, SB1570 in ASIO4ALL-Panel aktivieren

**Kein Signal im Spektrum**
→ Mikrofon-Kabel pruefen, Eingangs-Kanal in ASIO4ALL aktivieren

**Knackgeraeusche beim Start**
→ Buffer-Groesse in ASIO4ALL auf 512 Samples erhoehen

**Daempfung unter 5 dB**
→ Kalibrierung erneut durchfuehren, Mikrofon naeher an Geraeuschquelle

**GUI reagiert langsam**
→ Spektrum-Fenster schliessen, BLOCK_SIZE in config.py auf 512 erhoehen

**Feedback-Pfeifton**
→ Sofort STOP, Lautsprecher weiter vom Mikrofon entfernen

---

## 7. Parameter tunen

`config.py` anpassen:

| Parameter | Standard | Effekt |
|---|---|---|
| `MU` | 0.01 | Lernrate — hoeher = schneller aber instabiler |
| `FILTER_LENGTH` | 128 | Laenger = bessere Daempfung, mehr CPU |
| `BLOCK_SIZE` | 64 | Kleiner = weniger Latenz, mehr CPU-Last (bei Glitches: 128) |
| `FREQ_HIGH` | 200 | Obere Grenzfrequenz in Hz |

Nach Kalibrierung werden `FILTER_LENGTH` und `MU` automatisch optimiert.  
`anc_log.csv` protokolliert den Verlauf minuetlich.

---

## Erwartete Daempfung

| Geraeusch | Daempfung |
|---|---|
| Sinuston 50-150 Hz (Test) | 15-25 dB |
| Regelmaessiger Maschinenbass | 10-18 dB |
| Trittschall (periodisch) | 8-15 dB |
| Nachbars-TV-Bass | 6-12 dB |

---

*Hardware: HP Z4 G4 · Creative SB1570 · Ortizan B08QF9F8BC*  
*Stack: Python 3.11 · sounddevice · FreeSimpleGUI · ASIO4ALL · Windows 11*
