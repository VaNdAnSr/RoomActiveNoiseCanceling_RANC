# Erweiterung #16 — Prädiktiver Schritt-ANC (Kern-Vision des Projekts)

Stand: 2026-07-14  
Autor: Mathias Bitschnau  
Status: Konzept / Planung — noch nicht implementiert

---

## Warum das der ursprüngliche Kern ist

Das Latenz-Problem macht reaktives ANC für Trittschall-Impulse physikalisch unmöglich.

Die aktuelle Hardware-Konfiguration (`config.py`):

```
BLOCK_SIZE      = 512 Samples   → 11,6 ms pro Callback-Aufruf
SAMPLE_RATE     = 44100 Hz
STREAM_LATENCY  = 0,1 s         → PortAudio-Wunsch, MME gibt real 50–100 ms
```

Ein Trittschall-Impuls dauert 80–250 ms. Der MME-Round-Trip (Mic → Software →
Lautsprecher) beträgt nach vorliegenden Tests ~100 ms. Das Gegensignal käme also
entweder zu spät oder würde mitten in den Nachhall fallen und den Schall verstärken
statt auslöschen.

**Prädiktives ANC dreht das um: die Latenz wird zum Vorhersage-Puffer.**

Wenn das System weiß, *wann* der nächste Schritt kommt, kann es das Anti-Signal
genau `system_latency` Millisekunden früher starten — und trifft dann zeitgleich
mit dem Bodenschall ein:

```
Anti-Signal-Start = T_predicted_impact − T_system_latency
```

Derselbe Grundgedanke funktioniert in industrieller Gebäude-ANC seit Jahrzehnten
(Lüftungskanäle, Schlagwerke). Beim Trittschall von oben ersetzt die rhythmische
Vorhersage aus dem Schritt-Timing den physischen Upstream-Referenzsensor.

---

## Ist-Zustand des Systems (relevante Infrastruktur)

### Vorhandene Transient-Erkennung in `main.py` (`audio_callback`)

Zeilen 193–197 — läuft bereits im Audio-Callback, kein FFT, O(1):

```python
if _prev_rms > 1e-6:
    rise_db = 20.0 * np.log10(max(rms / _prev_rms, 1e-10))
    if rise_db > 20.0:
        _trittschall_count += 1
_prev_rms = rms
```

Diese Logik ist die direkte Basis für Modus A: ein `_impact_times.append(time.monotonic())`
an gleicher Stelle reicht als Timestamp-Log.

### Transient-Klassifikation in `noise_classifier.py`

Zeilen 111–116:

```python
if crest > 3.0 and speech_ratio < 0.15:
    if bass_ratio >= 0.5:
        return NUISANCE, ...   # Bass-Impuls = Trittschall → ANC-würdig
    return TRANSIENT, ...      # Breitband-Impuls → ignorieren
```

Bass-dominante Impulse (NUISANCE mit Crest > 3) sind die Zielklasse für #16.
Der Classifier läuft im Hintergrund-Thread von `pattern_learner.py` (via `_fp_queue`),
nie im Audio-Callback — dieses Muster soll für den neuen `TimingPredictor` übernommen werden.

### Template-Speicherung in `pattern_db.py`

`save_pattern()` schreibt beliebige numpy-Arrays als `.npy` in `noise_db/weights/`.
`find_best_match()` lädt sie zurück. Der 15-dim-Fingerprint aus `extract_fingerprint()`
identifiziert das Muster. Beides kann unverändert für Waveform-Templates genutzt werden —
das `weights`-Argument nimmt statt Filtergewichten das Roh-Impuls-Array auf.

Schema-Erweiterung nötig (rückwärtskompatibel, per `ALTER TABLE`):

```sql
ALTER TABLE patterns ADD COLUMN template_type TEXT;       -- NULL | 'footstep_waveform'
ALTER TABLE patterns ADD COLUMN template_samples INTEGER; -- Länge in Samples
```

### Early-Match in `pattern_learner.py`

`try_early_match()` (Zeile 125–171) matcht bereits nach nur 4 Blöcken (~23 ms)
gegen die DB — das ist konzeptuell der Vorläufer von Modus B. Hier müsste
statt Filtergewichten ein Waveform-Template geladen und in den Ausgabe-Buffer
geschrieben werden.

---

## Zwei Modi

### Modus A: Timing-Vorhersage (für beliebigen Trittschall)

Keine Template-Aufnahme nötig. Gibt dem FxLMS-Filter einen Vorsprung, damit er
mit konvergierten Gewichten in den Impuls startet.

**Ablauf:**

1. Transient erkannt (`rise_db > 20 dB` im `audio_callback`):  
   `_impact_times.append(time.monotonic())` — GIL-atomare deque-Operation, blockiert nicht.

2. `TimingPredictor`-Hintergrundthread empfängt das Signal via `threading.Event.set()`.

3. Nach ≥ 3 Aufprallen: gleitender Mittelwert der letzten 5 Abstände:
   ```python
   stride_ms = mean(diff(impact_timestamps[-5:])) * 1000
   ```

4. Timer setzen:
   ```python
   fire_in_ms = stride_ms − system_latency_ms − safety_margin_ms  # safety ≈ 15 ms
   ```

5. Beim Timer-Ablauf:
   - FxLMS-Filter in "primed"-Zustand setzen: Gate-Threshold vorübergehend absenken,
     Warmup-Reset verhindern, konvergierte Gewichte halten.
   - Kein synthetisches Anti-Signal — der FxLMS reagiert auf den tatsächlichen Impuls,
     hat aber jetzt `system_latency_ms` mehr Zeit.

**Grenzen:**  
Keine Waveform-Kompensation. Nur Zeitpunkt-Optimierung. Unregelmäßiger Gang →
Predictor resetzt automatisch bei Pause > `MAX_INTERVAL_S` (Vorschlag: 3 s).

---

### Modus B: Waveform-Template (für konsistente Schrittmuster)

**Warum Waveform-Templates für Trittschall funktionieren:**  
Gleicher Nachbar + gleiche Schuhe + gleiche Route → gleiche Bodenkonstruktion →
die Eigenfrequenz der Decke (meist 30–120 Hz bei Holzbalken, 60–180 Hz bei Beton)
bestimmt das Impuls-Profil. Industrielle Messungen zeigen Korrelationskoeffizienten
> 0,8 zwischen aufeinanderfolgenden Schritten desselben Menschen auf demselben Boden.
Der Impuls entsteht primär durch die Stoß-Eigenfrequenz der Konstruktion, weniger
durch die genaue Auftritt-Stärke — daher ist die Waveform überraschend reproduzierbar.

**Ablauf:**

1. **Template-Aufnahme** (einmalig nach erstem Schritt-Burst):  
   - ~300 ms Rohsignal ab Transient-Onset aus `pattern_learner._audio_buf` (deque) entnehmen.
   - Phasenumkehr: `template = −raw_impulse`
   - Normierung auf Peak-Amplitude 0,5 (Sicherheitspuffer gegen Clipping)
   - In DB speichern via `pattern_db.save_pattern(noise_type='footstep_waveform')`

2. **Wiedergabe** (bei jedem vorhergesagten Schritt via Modus A-Timer):  
   - Template in `AntiSignalBuffer` laden (lock-freier Slot-Swap, kein Audio-Callback-Lock)
   - `audio_callback` mischt Template-Buffer additiv in den FxLMS-Ausgang:
     ```python
     y_combined = np.clip(y_fxlms + template_buffer.read(len(y)), -1.0, 1.0)
     ```
   - 5-ms-Fade-in, 10-ms-Fade-out gegen Klick-Artefakte

3. **Adaptive Aktualisierung** (alle 10 Schritte, EMA α = 0,3):
   ```python
   template = (1 − alpha) * template_old + alpha * new_recording
   ```
   Driftet langsam mit, ohne einzelne Ausreißer zu übernehmen.

**Einfachere Startvariante:** Flüchtiges Template (Session-Only), ohne DB-Persistenz.
Template wird beim Systemstart neu aufgezeichnet. DB-Persistenz als Stufe 2.

---

## Architektur-Datenfluss

```
Mikrofon
  │
  ▼
audio_callback()  [sounddevice-Thread, alle 11,6 ms bei BLOCK_SIZE=512]
  │
  ├─► rise_db > 20 dB?
  │     └─► _impact_times.append(now)          [deque, GIL-atomar]
  │         TimingPredictor._impact_event.set() [threading.Event, non-blocking]
  │
  ├─► PatternLearner.feed()                     [snapshot → _fp_queue, non-blocking]
  │
  ├─► FxLMSFilter.run()
  │
  ├─► AntiSignalBuffer.read()                   [Modus B: Template additiv einmischen]
  │
  └─► return y  → Lautsprecher

         │ _impact_event
         ▼
TimingPredictor-Thread (Daemon)
  ├─► stride_ms berechnen (letzten 5 Abstände mitteln)
  ├─► N < 3 Schritte? → warten
  └─► threading.Timer(fire_in_ms / 1000, _on_trigger)

         │ Timer-Ablauf
         ▼
_on_trigger() [Timer-Thread]
  ├─► Modus A: anc_filter.prime() + Gate-Threshold absenken
  └─► Modus B: AntiSignalBuffer.preload(template)

         │ _fp_queue
         ▼
_fp_worker-Thread (bereits in PatternLearner vorhanden)
  ├─► extract_fingerprint() → find_best_match()
  └─► Bei Match mit noise_type='footstep_waveform': TimingPredictor.set_template()
```

**Thread-Safety:**  
- `_impact_times.append()` → deque-append ist GIL-atomar, kein Lock nötig  
- `AntiSignalBuffer` → atomic Slot-Swap (analoges Muster zu `NotchBank` in Erweiterung #2)  
- Timer-Thread berührt den Audio-Callback nur via `AntiSignalBuffer` (Slot-Swap)

---

## Bestehende Infrastruktur die genutzt wird

| Modul / Element | Was genutzt wird | Wie |
|-----------------|-----------------|-----|
| `pattern_db.py` | `.npy`-Dateien in `noise_db/weights/` | Template-Array statt Filtergewichte speichern |
| `pattern_db.py` | `save_pattern()`, `find_best_match()` | `noise_type='footstep_waveform'` als neuer Typ |
| `pattern_learner.py` | `_audio_buf` deque | Rohsignal-Snapshot für Template-Aufnahme |
| `pattern_learner.py` | `on_pattern_matched` Callback | Basis für neuen `on_footstep_predicted` Callback |
| `pattern_learner.py` | `try_early_match()` (4 Blöcke) | Frühes Template-Laden, bevor Hauptschall vollständig |
| `pattern_learner.py` | `_fp_worker` Hintergrund-Thread | Pattern-Typ des Matches prüfen → Template setzen |
| `noise_classifier.py` | NUISANCE bei Crest > 3,0 + Bass ≥ 50 % | Trittschall-Bestätigung im Hintergrundpfad |
| `main.py audio_callback` | `rise_db`-Block (Zeilen 193–197) | `_impact_times.append()` hier einhängen |
| `main.py audio_callback` | Ausgabe-Return `y` | Template additiv einmischen |
| `config.py` | `STREAM_LATENCY`, `BLOCK_SIZE`, `SAMPLE_RATE` | Timer-Offset-Kalkulation |

---

## Abgrenzung zu Erweiterung #9 (Tonale Synthese)

| Aspekt | #9 Tonale Synthese | #16 Prädiktiver Schritt-ANC |
|--------|-------------------|------------------------------|
| Ziel-Geräusch | Stationäres Brummen (50 Hz Netzbrumm, Lüfter) | Trittschall-Impulse (Schritte, Stöße) |
| Zeitcharakter | Dauerton, kontinuierlich, periodisch | Kurze Impulse, 80–250 ms, mit Pausen |
| Anti-Signal | Sinus-Synthese (Frequenz + Phase bekannt) | Waveform-Template (aufgezeichnet + phasenverkehrt) |
| Latenz-Problem | Gering (Sinus-Phase jederzeit berechenbar) | Kritisch — Impuls ist vor Reaktion vorbei |
| Vorhersage nötig? | Nein — kontinuierlich synchronisiert | Ja — Timer aus Schritt-Rhythmus |
| DB-Nutzung | Keine | Ja — `.npy`-Template in `noise_db/weights/` |
| Sekundärpfad | Weniger kritisch | Kritisch für präzises Timing |

**Kombinierter Betrieb ist sinnvoll und konfliktfrei:** #9 unterdrückt stationäres
Brummen (z. B. Waschmaschine in der Decke), #16 behandelt Transient-Impulse (Schritte).
Beide bearbeiten nicht-überlappende Signalklassen und können parallel aktiv sein.
Der FxLMS-Filter bleibt in beiden Fällen das Rückgrat.

---

## Offene Fragen vor Umsetzung

### 1. Sekundärpfad-Messung

Das Anti-Signal durchläuft: Software → DAC → Verstärker → Lautsprecher → Boden → Decke.
Ohne Sekundärpfad-Modell ist `-raw_signal` nur eine grobe Approximation. Ein Fehler
von 1 ms (= 44 Samples bei 44,1 kHz) kann das Anti-Signal in die konstruktive statt
destruktive Überlagerung kippen.

`SECONDARY_PATH_DELAY = 8 Samples` in `config.py` ist ein unkalibrierter Defaultwert.
`calibration.py` macht bereits eine Kreuzkorrelations-Messung (Sweep 20–200 Hz),
liefert aber keinen `secondary_path_delay`-Messwert zurück (steht als "Nächster Schritt"
in `CLAUDE.md`). Das muss vor Modus B erledigt sein.

### 2. Template-Länge

200–300 ms ist eine Erstschätzung. Reale Bodenresonanz kann kürzer oder länger sein.  
Empfehlung: Onset-to-noise-floor-Messung (Aufnahme endet wenn RMS unter Rauschboden + 3 dB
für 50 ms). Aus dieser Messung die Template-Länge dynamisch bestimmen.

### 3. Timing-Genauigkeit bei unregelmäßigem Gang

Schätzungen aus der Biomechanik: Varianz der Schrittdauer bei konstantem Gehen ca. 5–10 %,
bei Richtungswechsel/Beschleunigen bis zu 50 % Ausreißer.  
Absicherung: Gleitender Mittelwert der letzten 5 Intervalle + automatischer `reset()`
wenn ein Schritt > 2× der erwarteten Dauer ausbleibt.

### 4. Buffer-Zuverlässigkeit des MME-Streams

`threading.Timer` unter Windows MME hat keinen Echtzeit-Guarantee — Jitter von ±10–20 ms
ist realistisch (entspricht ±1–2 Blöcken bei BLOCK_SIZE=512). Gegenmaßnahme: Timer
um einen Sicherheitsoffset (15–20 ms) früher feuern lassen und Template im Pre-Buffer
halten bis zum korrekten Ausgabe-Block.

### 5. Hardware — Zweiter Eingangskanal für Fehlermikrofon

Echter adaptiver FxLMS mit Fehlermikrofon (Mic 2 misst das residuale Geräusch nach
der Lautsprecher-Kompensation) würde Template-Update ohne manuelle Rekalibrierung
ermöglichen. Die SB1570 hat mehrere Kanäle — ob ein zweiter MME-Eingang gleichzeitig
geöffnet werden kann, ist ungetestet. Klärung vor Modus-B-Implementierung.

### 6. Konflikt zwischen Template-Overlay und FxLMS

Wenn beide gleichzeitig aktiv sind, können ihre Ausgaben sich addieren und clipping
verursachen. Kontrolle via `template_gain`-Parameter (experimentell bestimmen) und
`np.clip()` am Ende der Ausgabe.

---

## Nächste Schritte (empfohlene Reihenfolge)

1. **Zuerst Erweiterung #10** — A/B-Wirksamkeitsmessung  
   Klärt ob das System überhaupt messbar wirkt. Ohne diese Antwort ist #16 blinder Aufwand.

2. **Dann Erweiterung #14** — Latenz-Messung  
   Liefert den exakten `fire_in_ms`-Offset für den `TimingPredictor`.  
   Aktuell ist `STREAM_LATENCY = 0,1 s` nur ein PortAudio-Wunsch, kein Messwert.  
   Messmethode: Klick abspielen → Mic-Aufnahme → Kreuzkorrelation → `total_roundtrip_ms`
   in `calibration.json` speichern.

3. **Modus A implementieren** — Timing-only, kein Template  
   Minimaler Eingriff: `_impact_times`-deque + `TimingPredictor`-Daemon-Thread + 
   `anc_filter.prime()` in `anc_engine.py`. Kein DB-Schema-Change nötig.  
   Protokollierung: `impact_timestamp, predicted_next, actual_next, delta_ms` in `anc_log.csv`.

4. **Wenn Modus A nachweislich funktioniert: Modus B ergänzen**  
   DB-Schema-Erweiterung (`ALTER TABLE`), `AntiSignalBuffer`, Template-Aufnahme-Logik,
   Overlay im `audio_callback`, EMA-Aktualisierung.

5. **GUI-Integration:** Status-Zeile ("Schrittrhythmus: 520 ms, Template aktiv"),
   Checkbox "Prädiktiver Modus" für opt-in, Timing-Qualitätsanzeige (Variationskoeffizient).

---

## Risiken und Fallbacks

| Risiko | Fallback |
|--------|----------|
| Timer-Jitter macht Vorhersage zu ungenau | Modus A deaktivieren, normaler reaktiver FxLMS-Betrieb |
| Template verstärkt statt dämpft (falsche Phase) | Notaus: `template_active = False`, Spektrogramm-Check |
| MME-Puffer-Underrun durch Template-Mischung | Template-Buffer auf MME-Puffer-Größe begrenzen |
| Nachbar geht unregelmäßig | `TimingPredictor.reset()` bei Ausbleiben > `MAX_INTERVAL_S` |
| Sekundärpfad-Verzerrung zu groß | #14 messen, Sekundärpfad-Korrekturfilterer hinzufügen |
| Template-Clipping bei Addition mit FxLMS | `template_gain` < 1,0, `np.clip()` am Ausgang |

---

*Ende des Konzept-Dokuments.*
