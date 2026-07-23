# Erweiterung #4 — Automatische Störfrequenz-Erkennung (Auto-Notch-Vorschlag)

**Ziel:** RANC erkennt persistente Frequenzlinien im Eingangs-Spektrogramm und schlägt
im Haupt-GUI-Thread per Popup vor, einen Notch-Filter zu setzen:
*„50 Hz ist seit 28 Sekunden dominant. Notch-Filter bei 50.0 Hz setzen?"*

Betroffene Dateien: `anc_projekt/spectrogram.py`, `anc_projekt/main.py`.
`anc_engine.py` und `config.py` bleiben **unverändert** — die bestehende
NotchBank-Kette (`_on_notch_change` → `set_freqs` → `-NOTCH-CHANGED-`) wird
vollständig wiederverwendet.

---

## 1. Architektur-Entscheidungen (begründet)

### 1.1 Persistenz-Check: Z-Matrix-Historie (KEIN separater Frequency-Tracker)

**Entscheidung: direkt auf `self._Z_in` rechnen.**

Begründung:
- `_Z_in` enthält bereits exakt die geforderte Historie: ~258 Spalten × ~89
  Frequenz-Bins (20–500 Hz bei FFT_N=8192, df ≈ 5.38 Hz) = **~23.000 floats**.
  Median + `np.partition` (Top-5 je Spalte) über diese Matrix kosten
  **deutlich unter 1 ms** — vollständig vektorisiert, kein Python-Loop über Spalten.
- Ein separater inkrementeller Tracker (Zähler je Bin, pro neuer Spalte
  aktualisiert) wäre nur bei großen Matrizen sinnvoll. Hier bringt er nichts
  außer **zusätzlichem Zustand**, der bei `reset()`, Fenster-Reopen (`_run()`
  alloziert Z neu!) und STOP/START synchron gehalten werden müsste — drei
  zusätzliche Fehlerquellen für null messbaren Gewinn (YAGNI).
- Die Z-Matrix ist die **Single Source of Truth**: Was der Nutzer im
  Spektrogramm sieht, ist exakt das, worauf der Vorschlag basiert.
  `reset()` leert Z → Persistenz-Historie ist automatisch mit weg.

Einzige nötige Zusatz-Variable: `_data_cols` (Anzahl echter Daten-Spalten seit
Reset). Ohne sie würde die mit `DB_MIN` vorbefüllte Matrix beim Start falsche
Statistik liefern — Vorschläge sind erst erlaubt, wenn **volle 30 s** echte
Daten da sind (`_data_cols >= N_COLS`).

### 1.2 Prüf-Intervall: ~1 s, huckepack auf dem Peak-Tick

**Entscheidung: `_check_persistent()` läuft im selben Raster wie
`_update_peaks()` — jeden `PEAK_UPDATE_TICKS`-ten Daten-Tick (~1 s).**

Begründung:
- Der Check kostet < 1 ms → selbst sekündlich irrelevant für den Plot-Thread
  (der alle 100 ms läuft und pro Tick 2 FFTs à 8192 rechnet — der Check ist
  Rauschen dagegen).
- Reaktionszeit: Das Persistenz-Kriterium braucht ohnehin 30 s Historie und
  der Cooldown ist 30 s — eine feinere Prüfung als 1 s bringt nichts.
  Gröber (z. B. alle 5 s) würde den Vorschlag im Schnitt 2,5 s verzögern,
  spart aber nichts Messbares. 1 s ist der Sweet Spot, und die Wieder-
  verwendung des vorhandenen `_peak_tick`-Zählers vermeidet einen zweiten
  Zähler/Timer.

### 1.3 Frequenz-Verfeinerung: Parabel-Interpolation (WICHTIG, sonst wirkungsloser Notch)

Die FFT-Bins sind **5.38 Hz** breit (Bin 9 = 48.45 Hz, Bin 10 = 53.83 Hz) —
der Notch hat bei Q=30 aber nur **~1.7 Hz Bandbreite** bei 50 Hz. Ein Notch
auf der Bin-Mittenfrequenz 48.45 Hz würde echtes 50-Hz-Netzbrummen **komplett
verfehlen**. Deshalb wird die Kandidaten-Frequenz per quadratischer
Interpolation über die drei dB-Werte um den Peak-Bin verfeinert
(Standard-Verfahren, mit Hann-Fenster auf ~0.1–0.5 Hz genau).

### 1.4 Thread-Modell / Popup-Weg

```
Plot-Thread (Spektrogramm)                GUI-Main-Thread (main.py)
──────────────────────────                ─────────────────────────
_check_persistent()
  └─ on_auto_suggest(freq, sek)
       └─ window.write_event_value("-AUTO-NOTCH-", (freq, sek))  ──►  Event-Loop
                                                                       └─ sg.popup_yes_no(...)   ← NUR hier erlaubt
                                                                       └─ spectrogram.suggestion_result(freq, ja/nein)
Plot-Thread._tick()
  └─ drainiert _notch_add_q  ◄──────────────  (bei "Ja": Queue-Put)
       └─ _apply_notch_add(f)
            ├─ rote Linie zeichnen
            └─ _notify_notch_change()
                 ├─ NotchBank.set_freqs()        (lock-frei, Slot-Swap)
                 └─ write_event_value("-NOTCH-CHANGED-")  → Label im Haupt-GUI
```

Kernregeln (konsistent mit dem bestehenden Code):
- **`_notch_freqs` wird weiterhin ausschließlich im Plot-Thread beschrieben.**
  Der GUI-Thread übergibt bestätigte Frequenzen über eine `queue.Queue`
  (`_notch_add_q`), die `_tick()` drainiert — gleiche Disziplin wie beim
  Klick-Handler. Einzige Ausnahme: Ist das Spektrogramm-Fenster beim „Ja"
  bereits geschlossen (`_running == False`), existiert kein Plot-Thread mehr
  → direkte Listen-Mutation ist dann racefrei erlaubt (Fallback
  `_add_notch_direct`).
- **Kein `sg.*` und kein `write_event_value`-Ersatz im Plot-Thread außer dem
  Callback**, das seinerseits nur `write_event_value` aufruft (das ist die
  einzige threadsichere FreeSimpleGUI-API — identisch zu `_on_notch_change`).

### 1.5 Anti-Spam: Cooldown + Pending-Flag + Ablehnungs-Gedächtnis

Drei Mechanismen (alle nötig, jeweils gegen einen anderen Spam-Pfad):
1. **`SUGGEST_COOLDOWN_S = 30 s`** — max. 1 Vorschlag pro 30 s (Anforderung).
2. **`_suggest_pending`-Flag** — solange das Popup unbeantwortet ist, kommt
   kein zweiter Vorschlag, auch wenn der Nutzer das Popup > 30 s offen lässt
   (sonst stapeln sich modale Popups). Failsafe: nach 120 s ohne Antwort
   wird das Flag automatisch gelöst (falls das Event je verloren ginge).
3. **`_declined`-Dict (freq → Zeitstempel)** — eine abgelehnte Frequenz wird
   **5 Minuten** (`SUGGEST_DECLINE_MUTE_S`) nicht erneut vorgeschlagen.
   Ohne das würde dieselbe 50-Hz-Linie alle 30 s erneut nerven — das wäre
   faktisch Spam trotz Cooldown. Überlebt bewusst STOP/START (Session-weit).

Alle Zeitstempel via `time.monotonic()` — immun gegen Systemuhr-Änderungen.

---

## 2. Vollständiger Code

### 2.1 `spectrogram.py`

#### Änderung A — Import (Zeile 39, nach `import threading`)

```python
import queue
import threading
import time
import tkinter as tk
```

*(nur die Zeile `import time` ist neu)*

#### Änderung B — Parameterblock (nach Zeile 80, `_PEAK_COLOR = "#ffe08a"`, vor dem Kommentar „Farben passend zum bestehenden Visualizer")

```python
# ── Auto-Notch-Vorschlag (Erweiterung #4) ─────────────────────────────
PERSIST_TOP_N          = 5       # Frequenz muss unter den Top-5 Peaks der Spalte sein
PERSIST_FRAC           = 0.80    # ... in mind. 80 % der letzten 30 s (aller N_COLS Spalten)
PERSIST_MIN_DB_ABOVE   = 6.0     # ... und mind. 6 dB ueber dem Spalten-Median (Rauschboden)
SUGGEST_COOLDOWN_S     = 30.0    # max. 1 Vorschlag alle 30 s (kein Spam)
SUGGEST_DECLINE_MUTE_S = 300.0   # abgelehnte Frequenz 5 min nicht erneut vorschlagen
SUGGEST_PENDING_MAX_S  = 120.0   # Failsafe: haengendes Pending-Flag nach 2 min loesen
SUGGEST_TOL_HZ         = NOTCH_TOL_HZ   # Mindestabstand zu Notches / abgelehnten Freqs
```

#### Änderung C — `__init__` (Signatur Zeile 95 + neuer Zustand nach Zeile 117, `self._peak_texts = []`)

Signatur ändern:

```python
    def __init__(self, on_notch_change=None, on_auto_suggest=None):
```

Nach dem Peak-Marker-Block (`self._peak_texts = []`) einfügen:

```python
        # Auto-Notch-Vorschlag (Erweiterung #4).
        # on_auto_suggest(freq_hz, seconds) laeuft im PLOT-Thread — der
        # Callback darf NUR window.write_event_value() aufrufen, nie sg.popup!
        self.on_auto_suggest = on_auto_suggest
        self._notch_add_q = queue.Queue()   # GUI-Thread -> Plot-Thread: "Ja"-Notches
        self._data_cols = 0                 # echte Daten-Spalten seit Reset (Guard)
        self._last_suggest_t = -1e9         # monotonic des letzten Vorschlags
        self._suggest_pending = False       # Popup offen -> keine neue Meldung
        self._suggest_pending_t = 0.0
        self._declined = {}                 # freq -> monotonic der Ablehnung
```

#### Änderung D — Thread-sichere GUI-Thread-API (nach `reset()`, Zeile 185, vor dem Kommentar „Consumer-Seite")

```python
    def suggestion_result(self, freq, accepted):
        """Antwort des Nutzers auf einen Auto-Notch-Vorschlag (Erweiterung #4).
        Laeuft im GUI-MAIN-Thread. Threadsicher:
          - accepted: Frequenz via Queue an den Plot-Thread (der als einziger
            _notch_freqs/Artists anfassen darf). Ist das Fenster geschlossen
            (kein Plot-Thread), wird die Liste direkt mutiert — racefrei,
            weil dann niemand sonst schreibt; _run() zeichnet beim Reopen neu.
          - declined: nur Dict-Write (GIL-atomar), Plot-Thread liest.
        """
        self._suggest_pending = False
        f = round(float(freq), 1)
        if accepted:
            if self._running:
                self._notch_add_q.put(f)
            else:
                self._add_notch_direct(f)
        else:
            self._declined[f] = time.monotonic()

    def _add_notch_direct(self, f):
        """NUR aufrufen, wenn der Plot-Thread NICHT laeuft (Fenster zu).
        Keine Artists anfassen — die existieren ohne Fenster nicht."""
        if any(abs(nf - f) <= NOTCH_TOL_HZ for nf in self._notch_freqs):
            return
        if len(self._notch_freqs) >= NOTCH_MAX:
            self._notch_freqs.pop(0)
        self._notch_freqs.append(f)
        self._notify_notch_change()
```

#### Änderung E — `_run()`: Zähler bei Fenster-(Re-)Open nullen (nach Zeile 288, `self._peak_tick = 0`)

`_run()` alloziert `_Z_in` bei jedem Fenster-Open neu (voll `DB_MIN`) — der
Spalten-Zähler MUSS mitgenullt werden:

```python
        self._peak_tick = 0
        self._data_cols = 0     # Z frisch alloziert -> Persistenz-Historie leer
```

#### Änderung F — Plot-Thread: Notch aus Queue anwenden (neue Methode, direkt nach `_on_click`, d. h. nach Zeile 366)

```python
    def _apply_notch_add(self, f):
        """Bestaetigten Auto-Notch-Vorschlag anwenden (Plot-Thread).
        Gleiche Regeln wie der Add-Zweig von _on_click."""
        f = round(float(np.clip(f, FREQ_MIN + 2.0, FREQ_MAX - 2.0)), 1)
        if any(abs(nf - f) <= NOTCH_TOL_HZ for nf in self._notch_freqs):
            return                          # existiert inzwischen schon
        if len(self._notch_freqs) >= NOTCH_MAX:
            oldest = self._notch_freqs.pop(0)
            self._erase_notch(oldest)
        self._notch_freqs.append(f)
        self._draw_notch(f)
        self._update_peaks()
        self._canvas.draw_idle()
        self._notify_notch_change()
```

#### Änderung G — Detektion (zwei neue Methoden, direkt nach `_update_peaks`, d. h. nach Zeile 414, vor `_column`)

```python
    # ── Auto-Notch-Vorschlag (Erweiterung #4) — alles im Plot-Thread ─────
    def _refine_freq(self, idx, avg_db):
        """Parabel-Interpolation um den Peak-Bin. FFT-Bins sind ~5.4 Hz
        breit, der Notch (Q=30) bei 50 Hz aber nur ~1.7 Hz — ohne
        Interpolation kann der Notch die echte Linie (z.B. 50.0 Hz zwischen
        Bin 48.4 und 53.8) komplett verfehlen."""
        if idx <= 0 or idx >= len(self._f_bins) - 1:
            return float(self._f_bins[idx])
        l, c, r = float(avg_db[idx - 1]), float(avg_db[idx]), float(avg_db[idx + 1])
        denom = l - 2.0 * c + r
        if abs(denom) < 1e-9:
            return float(self._f_bins[idx])
        delta = float(np.clip(0.5 * (l - r) / denom, -0.5, 0.5))
        df = self._f_bins[1] - self._f_bins[0]
        return float(self._f_bins[idx] + delta * df)

    def _check_persistent(self):
        """Persistente Stoerlinien im EINGANG finden und (max. alle 30 s)
        einen Vorschlag an den GUI-Thread melden. Kosten: Median + Partition
        ueber ~89x258 floats — deutlich unter 1 ms, laeuft ~1x pro Sekunde."""
        if self.on_auto_suggest is None:
            return
        now = time.monotonic()
        if self._suggest_pending:
            # Failsafe: verlorenes Event darf Vorschlaege nicht ewig blocken
            if now - self._suggest_pending_t > SUGGEST_PENDING_MAX_S:
                self._suggest_pending = False
            return
        if self._data_cols < N_COLS:            # noch keine vollen 30 s Daten
            return
        if now - self._last_suggest_t < SUGGEST_COOLDOWN_S:
            return

        Z = self._Z_in                           # (n_freq, N_COLS)
        # Kriterium 1: mind. 6 dB ueber dem Median-Rauschboden der Spalte
        med = np.median(Z, axis=0)
        loud = Z >= (med[None, :] + PERSIST_MIN_DB_ABOVE)
        # Kriterium 2: unter den Top-5 Peaks der Spalte
        kth = np.partition(Z, -PERSIST_TOP_N, axis=0)[-PERSIST_TOP_N, :]
        hit = loud & (Z >= kth[None, :])
        # +-1-Bin-Dilatation entlang der Frequenzachse: eine stabile Linie
        # darf zwischen zwei Nachbar-Bins (Bin-Breite ~5.4 Hz) wackeln,
        # ohne die 80%-Persistenz zu reissen.
        hit_d = hit.copy()
        hit_d[1:, :] |= hit[:-1, :]
        hit_d[:-1, :] |= hit[1:, :]
        frac = hit_d.mean(axis=1)                # Persistenz-Anteil je Bin

        cand = np.where(frac >= PERSIST_FRAC)[0]
        if cand.size == 0:
            return

        avg_db = Z.mean(axis=1)
        cand = cand[np.argsort(avg_db[cand])[::-1]]   # lauteste zuerst
        declined = [f for f, t in self._declined.items()
                    if now - t < SUGGEST_DECLINE_MUTE_S]
        for idx in cand:
            f0 = float(self._f_bins[idx])
            if not (FREQ_MIN + 2.0 <= f0 <= FREQ_MAX - 2.0):
                continue
            # nur Frequenzen OHNE bestehenden Notch vorschlagen
            if any(abs(nf - f0) <= SUGGEST_TOL_HZ for nf in self._notch_freqs):
                continue
            if any(abs(d - f0) <= SUGGEST_TOL_HZ for d in declined):
                continue
            f_ref = round(self._refine_freq(idx, avg_db), 1)
            seconds = int(round(frac[idx] * TIME_SPAN_S))
            self._suggest_pending = True
            self._suggest_pending_t = now
            self._last_suggest_t = now
            try:
                self.on_auto_suggest(f_ref, seconds)
            except Exception:
                self._suggest_pending = False    # Callback-Fehler nie fatal
            return                               # max. 1 Vorschlag pro Check
```

#### Änderung H — `_tick()`: drei kleine Einfügungen

**H1** — Reset-Zweig: nach Zeile 439 (`self._peak_tick = 0`):

```python
            self._peak_tick = 0
            self._data_cols = 0     # Persistenz-Historie ist mit Z geleert
```

**H2** — Queue-Drain für bestätigte Vorschläge: direkt **vor** `updated = False`
(Zeile 452), also nach dem Reset-Block:

```python
        # Auto-Notch (Erweiterung #4): vom GUI-Thread bestaetigte Vorschlaege
        while True:
            try:
                fnew = self._notch_add_q.get_nowait()
            except queue.Empty:
                break
            self._apply_notch_add(fnew)

        updated = False
```

**H3** — Daten-Drain-Schleife: nach Zeile 468 (`updated = True`) den
Spalten-Zähler pflegen, und im `if updated:`-Block (Zeilen 470–474) den
Check anhängen:

```python
            self._Z_out[:, :-1] = self._Z_out[:, 1:]
            self._Z_out[:, -1] = self._column(self._ring_out)
            updated = True
            self._data_cols = min(N_COLS, self._data_cols + 1)

        if updated:
            self._peak_tick += 1
            if self._peak_tick >= PEAK_UPDATE_TICKS:
                self._peak_tick = 0
                self._update_peaks()
                self._check_persistent()    # Auto-Notch (Erweiterung #4)
            self._quad_in.set_array(self._Z_in.ravel())
            self._quad_out.set_array(self._Z_out.ravel())
            self._canvas.draw_idle()
```

---

### 2.2 `main.py`

#### Änderung I — Callback definieren (direkt nach `_on_notch_change`, d. h. nach Zeile 514)

```python
    def _on_auto_suggest(freq, seconds):
        """Laeuft im PLOT-Thread des Spektrogramms, NICHT im GUI-Thread!
        sg.popup_yes_no() ist hier VERBOTEN (falscher Thread / kein Tk-Kontext
        des Hauptfensters) — nur Event an den Haupt-GUI-Thread weiterreichen."""
        window.write_event_value("-AUTO-NOTCH-", (freq, seconds))
```

#### Änderung J — Konstruktor-Aufruf erweitern (Zeilen 959–962, Handler „Spektrogramm oeffnen")

```python
        # ── SPEKTROGRAMM ──────────────────────────────────────────────────────
        elif event == "Spektrogramm oeffnen":
            if spectrogram is None:
                spectrogram = SpectrogramWindow(on_notch_change=_on_notch_change,
                                                on_auto_suggest=_on_auto_suggest)
            spectrogram.start()     # idempotent — laeuft es, passiert nichts
```

#### Änderung K — Event-Handler (direkt nach dem `-NOTCH-CHANGED-`-Block, d. h. nach Zeile 1000, vor `elif event == "-METER-":`)

```python
        # ── AUTO-NOTCH-VORSCHLAG (Erweiterung #4) ─────────────────────────────
        elif event == "-AUTO-NOTCH-":
            freq, seconds = values[event]
            if spectrogram is None:
                continue            # Fenster weg, Vorschlag verwerfen
            ans = sg.popup_yes_no(
                f"{freq:.0f} Hz ist seit {seconds} Sekunden dominant.\n\n"
                f"Notch-Filter bei {freq:.1f} Hz setzen?",
                title="Stoerfrequenz erkannt",
                background_color=_SURF, text_color=_TEXT)
            accepted = (ans == "Yes")
            # Antwort zurueck an den Plot-Thread: bei Ja wird der Notch dort
            # gezeichnet + NotchBank via _on_notch_change/-NOTCH-CHANGED-
            # aktualisiert; bei Nein/X wird die Frequenz 5 min stummgeschaltet.
            spectrogram.suggestion_result(freq, accepted)
            if accepted:
                _append_log(window, f"Auto-Notch angenommen: {freq:.1f} Hz")
            else:
                _append_log(window, f"Auto-Notch abgelehnt: {freq:.1f} Hz "
                                    f"(5 min kein erneuter Vorschlag)")
```

**Das war alles.** Die NotchBank wird NICHT direkt aus dem Handler gesetzt —
die Kette `_apply_notch_add → _notify_notch_change → _on_notch_change →
NotchBank.set_freqs + "-NOTCH-CHANGED-"-Event → Label-Update` existiert bereits
und bleibt der einzige Schreibpfad (kein doppelter Zustand, keine Divergenz
zwischen Anzeige und Filter).

---

## 3. Einfügepunkte — Übersicht

| # | Datei | Anker (Stand heute) | Aktion |
|---|-------|---------------------|--------|
| A | spectrogram.py | Zeile 39 (`import threading`) | `import time` danach |
| B | spectrogram.py | nach Zeile 80 (`_PEAK_COLOR = "#ffe08a"`) | Parameterblock |
| C | spectrogram.py | Zeile 95 (`def __init__`) + nach Zeile 117 (`self._peak_texts = []`) | Signatur + Zustand |
| D | spectrogram.py | nach Zeile 185 (`reset()`-Ende), vor „Consumer-Seite" | `suggestion_result` + `_add_notch_direct` |
| E | spectrogram.py | nach Zeile 288 (`self._peak_tick = 0` in `_run`) | `self._data_cols = 0` |
| F | spectrogram.py | nach Zeile 366 (`_on_click`-Ende) | `_apply_notch_add` |
| G | spectrogram.py | nach Zeile 414 (`_update_peaks`-Ende), vor `_column` | `_refine_freq` + `_check_persistent` |
| H1 | spectrogram.py | Zeile 439 (`self._peak_tick = 0` im Reset-Zweig von `_tick`) | `self._data_cols = 0` danach |
| H2 | spectrogram.py | vor Zeile 452 (`updated = False`) | Queue-Drain-Block |
| H3 | spectrogram.py | Zeile 468 (`updated = True`) + Zeile 474 (`self._update_peaks()`) | Zähler + `_check_persistent()` |
| I | main.py | nach Zeile 514 (`_on_notch_change`-Ende) | `_on_auto_suggest` |
| J | main.py | Zeilen 960–961 (SpectrogramWindow-Konstruktor) | Parameter ergänzen |
| K | main.py | nach Zeile 1000 (`-NOTCH-CHANGED-`-Block), vor `-METER-` | `-AUTO-NOTCH-`-Handler |

---

## 4. Pitfalls

1. **Thread-Safety beim Popup.** `sg.popup_yes_no()` aus dem Plot-Thread wäre
   ein Zugriff auf Tk-Objekte des Hauptfensters aus einem fremden Thread —
   Crash oder stiller Deadlock. Einziger erlaubter Weg:
   `window.write_event_value()` (Änderung I). Umgekehrt gilt: Der
   GUI-Thread darf `_notch_freqs`/Artists nie direkt anfassen — deshalb die
   `_notch_add_q` (Änderung D/F/H2).

2. **Modales Popup blockiert den Event-Loop.** Während `popup_yes_no` offen
   ist, verarbeitet der GUI-Thread keine Events — u. a. bleiben `-METER-`-Ticks
   liegen (Graphen frieren kurz ein; harmlos, holt danach auf). Kritischer:
   Ohne `_suggest_pending` würden bei > 30 s offenem Popup weitere
   `-AUTO-NOTCH-`-Events auflaufen und sich nach dem Schließen Popups stapeln.
   Das Pending-Flag verhindert das; der 120-s-Failsafe verhindert, dass ein
   verlorenes Event (z. B. Fenster wird genau dann geschlossen) Vorschläge
   dauerhaft blockiert.

3. **False Positives bei Musik/Sprache.** Sprache hat keine 30 s stabile
   Einzellinie; Musik nur bei Drones/Orgelpunkten. Die Kombination
   *80 % von 30 s* + *Top-5* + *+6 dB über Median* filtert fast alles außer
   echtem Maschinenbass/Netzbrumm. Restrisiko fängt das Ablehnungs-Gedächtnis
   ab (5 min Ruhe nach „Nein"). Falls es in der Praxis doch triggert:
   `PERSIST_FRAC` auf 0.9 oder `PERSIST_MIN_DB_ABOVE` auf 10 erhöhen —
   deshalb sind beide als Konstanten oben in der Datei definiert.
   Bewusst NICHT eingebaut: den `noise_classifier` hier mitlaufen zu lassen —
   der arbeitet auf Zeitsignal-Blöcken im Pattern-Learner-Kontext; ihn in den
   Plot-Thread zu ziehen wäre neue Kopplung für minimalen Gewinn (YAGNI).

4. **30-s-Reset bei STOP/START.** `START` ruft `spectrogram.reset()` → der
   Reset-Zweig in `_tick()` leert Z **und** nullt `_data_cols` (H1). Dadurch
   ist nach jedem START erst wieder nach vollen 30 s frischer Daten ein
   Vorschlag möglich — keine Geister-Vorschläge aus alter Historie.
   `_last_suggest_t` und `_declined` basieren auf `time.monotonic()` und
   überleben STOP/START absichtlich (Cooldown/Ablehnung sind Nutzer-,
   nicht Session-Zustand). Fenster-Reopen: `_run()` alloziert Z neu, deshalb
   nullt auch `_run()` den Zähler (E).

5. **Startbefüllung der Z-Matrix.** Z ist mit `DB_MIN` vorbefüllt; ohne den
   `_data_cols >= N_COLS`-Guard wären Median und Top-5 der Füllspalten
   entartet (alles gleich `DB_MIN`) und `frac` könnte kurz nach Start
   fälschlich hoch sein.

6. **Bin-Auflösung vs. Notch-Bandbreite.** df ≈ 5.38 Hz, Notch-BW bei 50 Hz
   ≈ 1.7 Hz → ohne Parabel-Interpolation (`_refine_freq`) kann der gesetzte
   Notch die Störlinie verfehlen (Abschnitt 1.3). Nicht weglassen!

7. **„Ja" bei geschlossenem Spektrogramm-Fenster.** Popup offen, Nutzer
   schließt währenddessen das Spektrogramm, klickt dann „Ja": Der Plot-Thread
   ist tot, die Queue würde nie drainiert. `suggestion_result` erkennt das
   (`_running == False`) und mutiert die Liste direkt (racefrei, da kein
   Plot-Thread) — NotchBank wird trotzdem gesetzt, die rote Linie erscheint
   beim nächsten Fenster-Open (Redraw aus `_notch_freqs` in `_run()`).

8. **Popup mit „X" geschlossen.** `popup_yes_no` liefert dann `None` —
   wird wie „Nein" behandelt (inkl. 5-min-Mute). Bewusste Entscheidung:
   Wegklicken heißt „nicht jetzt".

9. **Voller Notch-Satz (3/3).** Ein angenommener Vorschlag verdrängt wie beim
   Klick den ältesten Notch (`_apply_notch_add` nutzt dieselbe Regel).
   Konsistent mit dem bestehenden Verhalten — kein Sonderfall nötig.

---

## 5. Testanweisung

**Vorbereitung:** 50-Hz-Testton auf einem ZWEITEN Gerät (Handy-Tongenerator
oder zweiter Rechner) abspielen — NICHT über die Ortizan-Box, die gibt das
Anti-Signal aus. Alternativ Python auf einem anderen Ausgabegerät:

```python
import numpy as np, sounddevice as sd
t = np.arange(44100 * 90) / 44100.0
sd.play(0.3 * np.sin(2 * np.pi * 50.0 * t), 44100)   # 90 s 50-Hz-Ton
sd.wait()
```

**Test 1 — Happy Path (Vorschlag + Ja):**
1. RANC starten (`python main.py`), START, „Spektrogramm" öffnen.
2. 50-Hz-Ton starten, so laut, dass im linken Panel eine klare helle Linie
   bei 50 Hz steht (Peak-Marker sollte „50 Hz / …dB" zeigen).
3. **~35–65 s warten** (30 s Historie müssen erst voll sein; je nachdem, wann
   der Ton relativ zum Fenster-Open startete). Erwartung: Popup
   „50 Hz ist seit ~24–30 Sekunden dominant. Notch-Filter bei 50.0 Hz setzen?"
   erscheint **im Hauptfenster-Kontext**, Spektrogramm scrollt währenddessen weiter.
4. „Yes" klicken. Erwartung: rote Notch-Linie bei 50 Hz in beiden Panels,
   GUI-Label „Notch-Filter: 50 Hz", Event-Log-Einträge
   „Auto-Notch angenommen: 50.0 Hz" und „Notch-Filter: 50 Hz".
5. Prüfen: vorgeschlagene Frequenz muss 49–51 Hz sein (Parabel-Interpolation),
   NICHT 48 oder 54 (Bin-Mitte).

**Test 2 — Kein Doppel-Vorschlag für genotchte Frequenz:**
Ton weiterlaufen lassen. Erwartung: KEIN weiteres Popup für 50 Hz (Frequenz
hat jetzt einen Notch). Ein zweiter, andersfrequenter Dauerton (z. B. 80 Hz)
darf frühestens 30 s nach dem ersten Popup vorgeschlagen werden.

**Test 3 — Ablehnung + 5-min-Mute:**
Neustart des Tons auf z. B. 120 Hz, beim Popup „No" klicken. Erwartung:
Log „Auto-Notch abgelehnt: 120.0 Hz", danach ≥ 5 Minuten kein erneutes
Popup für 120 Hz, obwohl die Linie weiter dominant ist.

**Test 4 — STOP/START-Reset:**
Bei laufendem Ton STOP, dann sofort wieder START. Erwartung: Spektrogramm
leert sich; ein neues Popup kommt frühestens ~30 s nach START (Historie muss
neu vollaufen) — nie sofort.

**Test 5 — Fenster-zu-Randfall:**
Popup provozieren, Spektrogramm-Fenster schließen SOLANGE das Popup offen ist,
dann „Yes". Erwartung: kein Crash, Label „Notch-Filter: … Hz" aktualisiert
sich trotzdem; beim erneuten Öffnen des Spektrogramms ist die rote Linie da.

**Test 6 — Ruhe-Betrieb (keine False Positives):**
5 Minuten normale Raumstille bzw. Sprache/Radio laufen lassen. Erwartung:
kein Popup. Falls doch: `PERSIST_FRAC`/`PERSIST_MIN_DB_ABOVE` anheben
(Abschnitt 4.3).

**Performance-Sichtprüfung:** Während der Tests darf das Spektrogramm nicht
ruckeln; Latenz-Anzeige im Hauptfenster unverändert (~wie vor der Änderung).
Der Check läuft ausschließlich im Plot-Thread — der Audio-Callback ist von
Erweiterung #4 komplett unberührt (kein neuer Code in `audio_callback`).
