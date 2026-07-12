# RANC Erweiterung #2 — Klickbares Spektrogramm mit Notch-Filter

**Implementierungsplan** · Stand 2026-07-12 · Basis: `spectrogram.py` (Vor/Nach-Panels), `anc_engine.py` (Phaseninverter), `main.py` (GUI + Callback)

Feature: Klick auf eine Frequenz im linken Spektrogramm-Panel („Eingang") → schmaler Notch-Filter auf dieser Frequenz. Rote Linie als Marker, max. 3 Notches (ältester fliegt raus), zweiter Klick auf dieselbe Linie entfernt den Notch, GUI-Label zeigt aktive Frequenzen.

---

## 1. Architektur-Entscheidungen

### 1.1 Was ein Notch hier physikalisch tut (wichtig für die Erwartungshaltung)

Ein Notch kann die Raumfrequenz **nicht stärker dämpfen** — die Kette ist Mikrofon → Inverter → Lautsprecher, und ein Notch *entfernt* Energie. Er nimmt die angeklickte Frequenz also **aus der ANC-Verarbeitung heraus**. Das ist bei genau diesem System trotzdem sehr nützlich, aus zwei Gründen:

1. **Phasenfalsche Frequenzen ausblenden.** Laut `config.py`-Kommentar liegt die reale Latenz (MME) bei ~50–100 ms — bei 100 Hz sind das mehrere Perioden Phasenfehler → das Anti-Signal **verstärkt** dort statt zu löschen. Klick auf die Frequenz, die durch RANC lauter wird → Problem weg.
2. **Elektrisches Netzbrummen.** 50-Hz-Brummen, das elektrisch in die Mic-Leitung einstreut (nicht akustisch existiert), würde der Phaseninverter als Anti-Signal in den Raum *spielen* — er erzeugt damit Lärm. Zusätzlich hält das Brummen das Gate dauerhaft offen und verschmutzt die Pattern-Fingerprints.

### 1.2 Vor oder nach FxLMS? → **VOR** (Vorfilterung des Eingangssignals im Audio-Callback)

Für den reinen Signalpfad wäre es egal (die Kette Notch → Bandpass → Inverter ist LTI, Reihenfolge kommutiert). Die Entscheidung fällt an den **Nebenwirkungen**:

| Kriterium | Notch VOR FxLMS (Eingang) | Notch NACH FxLMS (Anti-Signal) |
|---|---|---|
| Anti-Signal enthält Notch-Frequenz | nein ✓ | nein ✓ |
| Gate (`_gate_env` auf rms_in) | sieht genotchtes Signal → Brummen hält Gate **nicht** offen ✓ | Gate sieht Brummen weiter → Gate klemmt offen ✗ |
| Transient-/Divergenz-Detektor | konsistent auf genotchtem Signal ✓ | Eingangs-EMA vs. Anti-EMA sehen unterschiedliche Signale → Ratio-Kriterium verzerrt ✗ |
| Pattern-Learner-Fingerprint | ohne Brumm-Peak (sauberere Muster) ✓ | mit Brumm-Peak ✗ |
| Zukunft: echtes FxLMS mit Fehlermikrofon | Referenz-Shaping = Standardansatz; adaptiver Filter sieht die Frequenz nie und lässt sie in Ruhe ✓ | Notch läge **im Sekundärpfad** — der adaptive Filter würde ihn als Teil des Pfads identifizieren müssen bzw. dagegen anarbeiten ✗ |
| Visuelle Erfolgskontrolle im Spektrogramm | linkes Panel bekommt weiter das **rohe** Signal (man sieht, was man notcht) + rechtes Panel wird auf der Notch-Frequenz dunkel ✓ | gleich ✓ |

→ **Entscheidung: Notch als Vorfilter, angewendet in `audio_callback()` auf `x_block`, bevor `anc_filter.run()` es sieht.** `spectrogram.feed()` und `visualizer` bekommen weiter das **rohe** `x_block` (linkes Panel = ungefiltertes Original mit roter Markierungslinie; rechtes Panel zeigt das Anti-Signal, in dem die Frequenz fehlt → direkte Vorher/Nachher-Kontrolle). `pattern_learner.feed()` bekommt das **genotchte** Signal.

**Ownership:** Die `NotchBank` lebt als Modul-Global in `main.py`, NICHT im `FxLMSFilter` — der wird bei jedem START neu erzeugt (main.py Z. 585), die Notches sollen START/STOP aber überleben.

### 1.3 Filtertyp → **`scipy.signal.iirnotch` (Biquad, als SOS-Stack)**

| Typ | Bewertung |
|---|---|
| **IIR-Notch (`iirnotch`, Q=30)** ✓ | 2. Ordnung, eine Biquad-Section pro Notch. **Keine Bulk-Latenz** (IIR = kausal ohne Gruppenverzögerungs-Sockel). Phasendrehung konzentriert sich auf ±BW um f0 — genau dort, wo das Signal ohnehin entfernt wird; abseits davon Phase ≈ 0 → die Phasenlage des restlichen Anti-Signals (kritisch für ANC!) bleibt intakt. BW = f0/Q: bei 50 Hz nur ~1,7 Hz → 45/55 Hz unberührt. Rechenlast: `sosfilt` mit ≤3 Sections auf 512 Samples = Mikrosekunden. |
| Butterworth-Bandstop (4. Ordnung) ✗ | Für dieselbe Schmalheit bei 50 Hz numerisch heikler, breitere Übergangsbänder, mehr Phasendrehung an den Flanken, 4 Sections statt 1 pro Notch — kein Vorteil. |
| FIR-Notch ✗ | Linearphasig klingt attraktiv, aber: Übergangsband ~1,7 Hz bei fs=44100 → N ≈ 3,3/(1,7/44100) ≈ **85 000 Taps** → Latenz N/2 ≈ **~1 Sekunde**. Für ANC mit einem Latenzbudget von Millisekunden absolut unbrauchbar. |

Alle aktiven Notches werden zu **einem** SOS-Array gestapelt (`np.vstack` der `[b0,b1,b2,1,a1,a2]`-Zeilen) und mit einem einzigen `sosfilt(sos, x, zi=zi)`-Aufruf angewendet. (`iirnotch(f, Q, fs=...)` braucht scipy ≥ 1.2 — ist in `requirements.txt` längst erfüllt.)

### 1.4 Thread-Safety → **lock-freier Slot-Swap (GIL-atomares Referenz-Assignment)**

Drei Threads sind beteiligt:

- **Plot-Thread** (Tk-mainloop des Spektrogramms): Klick-Handler → ruft `NotchBank.set_freqs()` + `window.write_event_value()`
- **sounddevice-Thread**: `NotchBank.process()` pro Block
- **GUI-Main-Thread** (FreeSimpleGUI): Label-Update via Event `-NOTCH-CHANGED-`

Muster (kein Lock, keine Queue nötig):

```
set_freqs() (Plot-Thread):  baut [sos, zi] KOMPLETT neu → self._slot = new_slot   (EIN Assignment, GIL-atomar)
process()  (Audio-Thread):  slot = self._slot  (Referenz EINMAL greifen)
                            → sosfilt → slot[1] = zi_new  (zi in DENSELBEN Slot zurück)
```

Ersetzt der Plot-Thread den Slot zwischen Lesen und zi-Rückschreiben, landet das zi-Write im verwaisten alten Slot — harmlos, der neue Slot startet definiert. **Nie** das zi-Array in-place zwischen altem und neuem sos-Stack teilen (Shape-Mismatch → Exception im Audio-Callback → Stream tot).

GUI-Label: aus dem Plot-Thread **ausschließlich** `window.write_event_value()` (dafür threadsicher), niemals `window[...].update()` direkt.

### 1.5 Klick → Frequenz

**Keine manuelle Pixel-Umrechnung.** matplotlib liefert im `button_press_event` bereits `event.ydata` in Datenkoordinaten — bei dieser Achse also direkt **Hz**. Pflicht-Guards: `event.inaxes is ax_in` (nur linkes Panel; Klicks auf Colorbar/rechtes Panel/Rand haben anderes `inaxes` oder `None`), `event.ydata is not None`, `event.button == 1`.

Toggle-Logik: Klick innerhalb ±8 Hz einer bestehenden Notch-Linie → entfernen; sonst neu setzen (bei 3 aktiven: ältesten ersetzen, Liste ist insertion-ordered).

---

## 2. Vollständiger Code

### 2.1 `anc_engine.py` — neue Klasse `NotchBank`

**Einfügepunkt:** nach Zeile 6 (`import config`), vor Zeile 9 (`class FxLMSFilter:`).

```python
class NotchBank:
    """
    Bis zu MAX_NOTCHES schmale IIR-Notch-Filter (scipy.signal.iirnotch, Q=30),
    als EIN sosfilt-Stack angewendet. Erweiterung #2: klickbares Spektrogramm.

    Einsatzort: VOR dem FxLMSFilter (Vorfilterung in audio_callback).
    Ein Notch daempft die Frequenz nicht staerker — er nimmt sie aus der
    ANC-Verarbeitung HERAUS: fuer elektrisch eingestreutes Netzbrummen und
    fuer Frequenzen, bei denen die Systemlatenz das Anti-Signal phasenfalsch
    macht (Verstaerkung statt Loeschung).

    Thread-Modell (lock-frei):
      - set_freqs()/reset_state(): GUI-/Plot-Thread. Baut [sos, zi] komplett
        NEU und tauscht mit EINEM Referenz-Assignment (GIL-atomar).
      - process(): Audio-Thread. Greift die Slot-Referenz einmal pro Block,
        schreibt zi in DENSELBEN Slot zurueck. Wird der Slot zwischenzeitlich
        ersetzt, landet das zi-Write im verwaisten alten Slot — harmlos.
    """

    MAX_NOTCHES = 3
    Q = 30.0   # BW = f0/Q -> bei 50 Hz ~1.7 Hz; 45/55 Hz bleiben unberuehrt

    def __init__(self, sample_rate=None):
        self.sample_rate = (sample_rate if sample_rate is not None
                            else config.SAMPLE_RATE)
        self._freqs = []    # nur GUI-/Plot-Thread schreibt
        self._slot = None   # [sos (n,6), zi (n,2)] oder None

    @property
    def freqs(self):
        return list(self._freqs)

    def set_freqs(self, freqs):
        """Kompletten Notch-Satz ersetzen (aus Plot-/GUI-Thread aufrufbar).
        zi-Zeilen von Frequenzen, die bleiben, werden uebernommen (kein
        erneutes Einschwingen); neue Frequenzen starten mit zi=0."""
        freqs = [float(f) for f in freqs][: self.MAX_NOTCHES]

        # zi bestehender Notches per Frequenz retten
        old_slot, old_freqs = self._slot, self._freqs
        old_zi = {}
        if old_slot is not None:
            for i, f in enumerate(old_freqs[: len(old_slot[1])]):
                old_zi[f] = old_slot[1][i].copy()

        if not freqs:
            self._freqs = []
            self._slot = None            # atomar: Notches aus
            return

        rows, zi_rows = [], []
        for f in freqs:
            f = float(np.clip(f, 1.0, self.sample_rate / 2.0 - 1.0))
            b, a = signal.iirnotch(f, self.Q, fs=self.sample_rate)
            rows.append(np.hstack([b, a]))       # a[0] == 1 (normalisiert)
            zi_rows.append(old_zi.get(f, np.zeros(2)))

        new_slot = [np.vstack(rows).astype(np.float64),
                    np.vstack(zi_rows).astype(np.float64)]
        self._freqs = freqs
        self._slot = new_slot            # EIN Assignment — GIL-atomar

    def reset_state(self):
        """Filterzustand nullen (z.B. bei START nach laengerer Pause)."""
        slot = self._slot
        if slot is not None:
            slot[1] = np.zeros_like(slot[1])     # Item-Assignment: GIL-atomar

    def process(self, x):
        """Audio-Thread. Gibt x UNVERAENDERT zurueck, wenn keine Notches
        aktiv sind (keine Kopie); sonst float64-Array gleicher Laenge."""
        slot = self._slot                # Referenz EINMAL greifen
        if slot is None:
            return x
        sos, zi = slot
        y, zi_new = signal.sosfilt(sos, np.asarray(x, dtype=np.float64), zi=zi)
        slot[1] = zi_new                 # zurueck in DENSELBEN Slot
        return y
```

Sonst **keine** Änderung an `FxLMSFilter` — der Notch bleibt bewusst außerhalb (überlebt so die Neu-Erzeugung des Filters bei jedem START).

---

### 2.2 `spectrogram.py` — Klick-Handler + rote Linien

**Edit A — Parameter.** Nach Zeile 64 (`QUEUE_MAX = 32 ...`) einfügen:

```python
# ── Notch-Filter (Erweiterung #2) ─────────────────────────────────────
NOTCH_MAX    = 3       # max. gleichzeitige Notches (aeltester fliegt raus)
NOTCH_TOL_HZ = 8.0     # Klick-Toleranz: Klick nahe einer Linie = Entfernen
_NOTCH_COLOR = "#ff3050"
```

**Edit B — `__init__`.** Zeile 79 Signatur ändern und am Ende von `__init__` (nach Zeile 90, `self._reset_evt = threading.Event()`) ergänzen:

```python
    def __init__(self, on_notch_change=None):
        self._q = queue.Queue(maxsize=QUEUE_MAX)
        # ... (bestehender Code unveraendert) ...
        self._reset_evt = threading.Event()
        # Notch-Filter (Erweiterung #2): Frequenzliste lebt in der Instanz —
        # ueberlebt Fenster-Schliessen/Neuoeffnen und STOP/START.
        # Geschrieben wird sie NUR im Plot-Thread (Klick-Handler).
        self.on_notch_change = on_notch_change  # callback(list[float]) — laeuft im Plot-Thread!
        self._notch_freqs = []                  # Insertion-Reihenfolge = Alter
        self._notch_artists = {}                # freq -> [line_in, line_out, text]
```

**Edit C — Achsen merken.** In `_run()`, nach Zeile 192 (`ax_out = fig.add_subplot(1, 2, 2, sharey=ax_in)`):

```python
        self._ax_in, self._ax_out = ax_in, ax_out
```

**Edit D — Linien wiederherstellen + Klick verbinden.** In `_run()`, zwischen Zeile 240 (`...pack(fill=tk.BOTH, expand=True)`) und Zeile 241 (`self._canvas.draw()`):

```python
        # Notch-Linien aus frueherer Session neu zeichnen (Fenster-Reopen —
        # _run() erzeugt Figure/Achsen jedes Mal neu, die Freq-Liste bleibt).
        self._notch_artists = {}
        for f in list(self._notch_freqs):
            self._draw_notch(f)

        # Klick-Handler: Frequenz im linken Panel anklicken -> Notch togglen.
        # Der mpl-Event feuert im Tk-mainloop DIESES Threads (Plot-Thread).
        self._canvas.mpl_connect("button_press_event", self._on_click)
```

**Edit E — neue Methoden.** Nach `_on_close()` (Zeile 260, `pass`) und vor `_column()` (Zeile 262) einfügen:

```python
    # ── Notch-Filter: Klick-Interaktion (alles im Plot-Thread) ────────
    def _draw_notch(self, f):
        line_in = self._ax_in.axhline(f, color=_NOTCH_COLOR, lw=1.4, alpha=0.9)
        line_out = self._ax_out.axhline(f, color=_NOTCH_COLOR, lw=1.4,
                                        alpha=0.9, ls="--")
        txt = self._ax_in.text(-TIME_SPAN_S + 0.3, min(f + 6.0, FREQ_MAX - 14.0),
                               "Notch %.0f Hz" % f,
                               color=_NOTCH_COLOR, fontsize=7, alpha=0.9)
        self._notch_artists[f] = [line_in, line_out, txt]

    def _erase_notch(self, f):
        for art in self._notch_artists.pop(f, []):
            try:
                art.remove()
            except (ValueError, NotImplementedError):
                pass

    def _notify_notch_change(self):
        if self.on_notch_change is None:
            return
        try:
            self.on_notch_change(list(self._notch_freqs))
        except Exception:
            pass   # Callback-Fehler duerfen den Plot-Thread nie killen

    def _on_click(self, ev):
        """matplotlib button_press_event. NUR linkes Panel ("Eingang"),
        nur Linksklick. ev.ydata ist bereits die Frequenz in Hz
        (Daten-Koordinaten) — KEINE Pixel-Umrechnung noetig."""
        if ev.inaxes is not getattr(self, "_ax_in", None):
            return                       # rechtes Panel, Colorbar oder Rand
        if ev.ydata is None or ev.button != 1:
            return
        f = float(np.clip(ev.ydata, FREQ_MIN + 2.0, FREQ_MAX - 2.0))

        # Toggle: Klick nahe einer bestehenden Linie -> Notch entfernen
        hit = next((nf for nf in self._notch_freqs
                    if abs(nf - f) <= NOTCH_TOL_HZ), None)
        if hit is not None:
            self._notch_freqs.remove(hit)
            self._erase_notch(hit)
        else:
            f = round(f, 1)
            if len(self._notch_freqs) >= NOTCH_MAX:
                oldest = self._notch_freqs.pop(0)    # aeltesten ersetzen
                self._erase_notch(oldest)
            self._notch_freqs.append(f)
            self._draw_notch(f)

        self._canvas.draw_idle()
        self._notify_notch_change()
```

Hinweis: `reset()` (Anzeige leeren bei START) lässt die Notch-Linien bewusst stehen — sie sind Einstellung, keine Daten.

---

### 2.3 `main.py` — NotchBank verdrahten + GUI-Label

**Edit 1 — Import.** Zeile 24 ändern:

```python
from anc_engine import FxLMSFilter, NotchBank
```

**Edit 2 — Modul-Global.** Nach Zeile 55 (`_gate_dbfs: float = ...`):

```python
# Notch-Bank (Erweiterung #2): Modulebene — ueberlebt START/STOP, denn
# anc_filter wird bei jedem START neu erzeugt, die Notches sollen bleiben.
_notch_bank = NotchBank()
```

(Kein `global`-Statement nötig — es wird nie neu gebunden, nur Methoden aufgerufen.)

**Edit 3 — Audio-Callback.** Zeile 160 (`y = anc_filter.run(x_block)`) ersetzen durch:

```python
    # Notch-Vorfilterung (Erweiterung #2): angeklickte Frequenzen werden aus
    # der ANC-Verarbeitung entfernt BEVOR Gate/Inverter sie sehen. Lock-frei;
    # ohne aktive Notches wird x_block ohne Kopie durchgereicht.
    x_nf = _notch_bank.process(x_block)
    y = anc_filter.run(x_nf)
```

und Zeile 172 (`pattern_learner.feed(x_block, ...)`) ändern in:

```python
        pattern_learner.feed(x_nf, anc_filter.get_weights(), status["attenuation_db"])
```

**Unverändert lassen:** `rms`/`_trittschall`-Berechnung auf `x_block` (Z. 162–168), `visualizer.update_data(x_block, y, ...)` (Z. 177) und `spectrogram.feed(x_block)` (Z. 183) — Anzeige und Pegel zeigen bewusst das **rohe** Eingangssignal.

**Edit 4 — Layout: Notch-Zeile.** In `make_layout()` nach der Klassifikator-Zeile (Zeilen 321–322) einfügen:

```python
        [sg.Text("Notch-Filter", size=(12, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Text("—", key="-NOTCH-", font=F, text_color=_TEXT, background_color=_BG)],
```

**Edit 5 — Callback-Funktion.** In `main()`, direkt nach der Window-Erzeugung (nach Zeile 497, `)` des `sg.Window(...)`-Aufrufs):

```python
    def _on_notch_change(freqs):
        """Laeuft im PLOT-Thread des Spektrogramms, NICHT im GUI-Thread!
        NotchBank.set_freqs ist lock-frei (Slot-Swap); das GUI-Label darf
        aus fremden Threads NUR via write_event_value aktualisiert werden."""
        _notch_bank.set_freqs(freqs)
        window.write_event_value("-NOTCH-CHANGED-", list(freqs))
```

**Edit 6 — START: Zustand nullen.** Nach Zeilen 595–596 (`if spectrogram is not None: spectrogram.reset()`):

```python
                _notch_bank.reset_state()        # Einschwingzustand nullen
```

**Edit 7 — Spektrogramm-Erzeugung.** Zeilen 941–944 ändern in:

```python
        elif event == "Spektrogramm oeffnen":
            if spectrogram is None:
                spectrogram = SpectrogramWindow(on_notch_change=_on_notch_change)
            spectrogram.start()     # idempotent — laeuft es, passiert nichts
```

**Edit 8 — Event-Handler.** Nach dem `-PROTECTED-`-Block (nach Zeile 975, `_append_log(...)`) und vor `# ── METER TICK ──`:

```python
        # ── NOTCH-FILTER (Erweiterung #2) ─────────────────────────────────────
        elif event == "-NOTCH-CHANGED-":
            freqs = values[event]
            label = ",  ".join(f"{f:.0f} Hz" for f in freqs) if freqs else "—"
            window["-NOTCH-"].update(label)
            _append_log(window, f"Notch-Filter: {label}")
```

---

## 3. Einfügepunkte — Übersicht

| Datei | Anker (Zeile im aktuellen Stand) | Änderung |
|---|---|---|
| `anc_engine.py` | nach Z. 6 `import config`, vor Z. 9 `class FxLMSFilter:` | Klasse `NotchBank` neu |
| `spectrogram.py` | nach Z. 64 `QUEUE_MAX = 32` | Konstanten `NOTCH_MAX`, `NOTCH_TOL_HZ`, `_NOTCH_COLOR` |
| `spectrogram.py` | Z. 79 `def __init__(self):` + nach Z. 90 | Signatur `on_notch_change=None`, Instanz-Attribute |
| `spectrogram.py` | nach Z. 192 `ax_out = fig.add_subplot(...)` | `self._ax_in, self._ax_out = ax_in, ax_out` |
| `spectrogram.py` | zwischen Z. 240 `.pack(...)` und Z. 241 `self._canvas.draw()` | Linien wiederherstellen + `mpl_connect` |
| `spectrogram.py` | nach Z. 260 (Ende `_on_close`), vor Z. 262 `def _column` | Methoden `_draw_notch`, `_erase_notch`, `_notify_notch_change`, `_on_click` |
| `main.py` | Z. 24 | `NotchBank` importieren |
| `main.py` | nach Z. 55 `_gate_dbfs = ...` | `_notch_bank = NotchBank()` |
| `main.py` | Z. 160 `y = anc_filter.run(x_block)` | `x_nf = _notch_bank.process(x_block)` davor; `run(x_nf)` |
| `main.py` | Z. 172 `pattern_learner.feed(x_block, ...)` | `feed(x_nf, ...)` |
| `main.py` | nach Z. 322 (Klassifikator-Zeile im Layout) | Notch-Label-Zeile `-NOTCH-` |
| `main.py` | nach Z. 497 (Window-Erzeugung) | `def _on_notch_change(freqs)` |
| `main.py` | nach Z. 596 `spectrogram.reset()` | `_notch_bank.reset_state()` |
| `main.py` | Z. 941–944 | `SpectrogramWindow(on_notch_change=_on_notch_change)` |
| `main.py` | nach Z. 975 (`-PROTECTED-`-Block) | Handler `-NOTCH-CHANGED-` |

---

## 4. Pitfalls

1. **Phasengang.** Der IIR-Notch dreht die Phase nur in einem schmalen Band um f0 (±BW/2 ≈ ±0,8 Hz bei 50 Hz, Q=30) — dort wird das Signal ohnehin entfernt, die Phase ist also irrelevant. Abseits von f0 ist die Phase ≈ 0 → die Phasenlage des restlichen Anti-Signals (für ANC kritisch!) bleibt unangetastet. FIR wäre linearphasig, bräuchte für 1,7 Hz Übergangsband aber ~85 000 Taps ≈ 1 s Latenz → tot für ANC.

2. **zi-State bei Koeffizientenwechsel.** Der SOS-Stack wird bei jeder Änderung **komplett neu** gebaut; alte zi-Arrays passen dimensional nicht mehr (Shape (n_alt, 2) vs. (n_neu, 2)) — ein versehentlich weiterverwendetes altes zi wirft in `sosfilt` eine Exception **im Audio-Thread** und killt den Stream. Deshalb: zi-Zeilen *verbleibender* Frequenzen per Frequenz-Mapping in den neuen Stack kopieren, neue Notches starten mit zi=0. Der Einschwing-Transient eines frischen Notches klingt mit τ ≈ 2Q/(2π·f0) ≈ 190 ms @ 50 Hz ab — hörbar allenfalls als kurzes, leises „Atmen" im Anti-Signal, kein Knacken (das Signal selbst bleibt stetig, nur der Filterzustand schwingt ein).

3. **Klick-Koordinaten.** Nicht selbst Pixel→Hz rechnen — `event.ydata` ist bereits in Datenkoordinaten (Hz), matplotlib erledigt die Transformation inkl. DPI/Resize. Aber: ohne die drei Guards (`inaxes is ax_in`, `ydata is not None`, `button == 1`) liefern Klicks auf Colorbar, rechtes Panel oder den Figure-Rand Müllwerte bzw. `None`. `ax_out` teilt sich die Y-Achse (`sharey`) — ein Klick dort hätte auch gültige ydata, soll aber laut Spezifikation **nicht** togglen.

4. **Thread-Safety.**
   - `set_freqs()` darf den Slot **nie in-place mutieren**, immer komplett neu bauen + einmalig zuweisen (GIL-atomar). `process()` greift die Referenz genau **einmal** pro Block (`slot = self._slot`) — zweimaliges Lesen könnte alten sos mit neuem zi mischen.
   - Das GUI-Label nur über `window.write_event_value()` aus dem Plot-Thread — direktes `window["-NOTCH-"].update()` aus einem fremden Thread korruptiert Tk.
   - Keine Popups/blockierende Aufrufe im Klick-Handler (er läuft im Tk-mainloop des Plot-Threads; alles > ein paar ms lässt das Spektrogramm ruckeln).
   - `on_notch_change` in try/except wrappen — eine Exception im Callback würde sonst den Plot-Thread beenden.

5. **dtype.** `sosfilt` liefert float64; `x_nf` geht in `anc_filter.run()` (castet intern nach float64, ok) und `pattern_learner.feed()`. Der Callback castet den Rückgabewert ohnehin auf float32 (Z. 186) — nichts weiter zu tun. `process()` ohne aktive Notches reicht das Original-float32-Array ohne Kopie durch (Null-Overhead im Normalbetrieb).

6. **Fenster-Reopen.** `_run()` baut Figure/Achsen bei jedem `start()` neu — die Artist-Handles in `_notch_artists` sind danach tot. Deshalb: `_notch_artists = {}` und Neuzeichnen aus `_notch_freqs` in `_run()` (Edit D). Die Frequenzliste selbst lebt in der Instanz und überlebt.

7. **Toleranz vs. Bin-Breite.** FFT-Bins liegen df = 44100/8192 ≈ 5,4 Hz auseinander; die Achse ist ~480 px für 480 Hz ≈ 1 px/Hz. ±8 Hz Toggle-Toleranz ≈ ±8 px — treffbar, aber eng genug, um zwei Notches im Abstand ≥ 17 Hz getrennt setzen zu können. Wer 50 **und** 55 Hz notchen will, kommt wegen der Toleranz nicht hin — bewusster Trade-off, im Plan-Scope ok.

8. **Gate-Interaktion (gewollt, aber wissen).** Notch auf ein dominantes Dauersignal (z.B. Brummen) kann `rms_in` unter die Gate-Schwelle drücken → Gate schließt, ANC pausiert. Das ist korrekt (das Brummen sollte ja nicht mehr bekämpft werden), sieht im Konvergenz-Graph aber wie ein Ausfall aus.

---

## 5. Testanweisung

### 5.1 Offline-Verifikation der NotchBank (ohne Audio-Hardware)

```powershell
cd C:\Users\mathi\Projekte\RANC\anc_projekt
python -c "
import numpy as np
from anc_engine import NotchBank
nb = NotchBank()
nb.set_freqs([50.0])
sr = 44100
t = np.arange(sr * 2) / sr
x = (np.sin(2*np.pi*50*t) + np.sin(2*np.pi*55*t)).astype(np.float32)
out = np.concatenate([np.asarray(nb.process(x[i:i+512])) for i in range(0, len(x), 512)])
X = np.fft.rfft(out[-sr:] * np.hanning(sr)); f = np.fft.rfftfreq(sr, 1/sr)
amp = lambda q: 20*np.log10(abs(X[np.argmin(abs(f-q))]) + 1e-12)
print('50 Hz: %.1f dB   55 Hz: %.1f dB' % (amp(50), amp(55)))
assert amp(55) - amp(50) > 30, 'Notch zu schwach oder zu breit!'
print('OK — 50 Hz >30 dB unterdrueckt, 55 Hz unberuehrt (Q=30 bestaetigt)')
"
```

Erwartung: 50 Hz mindestens 30–40 dB unter 55 Hz. Zusätzlich `nb.set_freqs([])` → `process(x) is x` (Durchreichung), und `set_freqs([50,100,150,200])` → `nb.freqs` hat nur 3 Einträge.

### 5.2 Live-Test (App)

1. `python main.py` → **Spektrogramm** öffnen → **START**. Auf dem Handy/zweiter Box einen 80-Hz-Sinus in Mikrofonnähe abspielen (z.B. Online-Tongenerator) → helle Linie bei 80 Hz in **beiden** Panels.
2. **Setzen:** Im **linken** Panel auf die 80-Hz-Linie klicken → rote durchgezogene Linie links + rote gestrichelte rechts + Text „Notch 80 Hz"; GUI-Label „Notch-Filter: 80 Hz"; EVLOG-Eintrag. Innerhalb ~1 s wird die 80-Hz-Spur im **rechten** Panel dunkel, links bleibt sie hell (rohes Signal).
3. **Toggle:** Nochmal auf die rote Linie klicken (±8 Hz) → Linie weg, Label „—", rechtes Panel bei 80 Hz wieder hell.
4. **Q-Schärfe:** Notch auf 50 Hz setzen, Sinus auf 60 Hz stellen → 60-Hz-Spur rechts bleibt hell (Nachbarfrequenzen überleben).
5. **Max 3 / Ältester fliegt:** Nacheinander 60, 120, 180, 240 Hz klicken → nach dem 4. Klick zeigt das Label „120 Hz, 180 Hz, 240 Hz" (60 wurde ersetzt), nur noch 3 rote Linien.
6. **Guards:** Klicks ins rechte Panel, auf die Colorbar und neben die Achsen → nichts passiert, kein Fehler in der Konsole.
7. **Persistenz:** Spektrogramm-Fenster schließen und neu öffnen → rote Linien wieder da. STOP → START → Label unverändert, Notches wirken sofort weiter (`reset_state()` nullt nur den Einschwingzustand).
8. **Ohne Spektrogramm gestartet:** App starten, sofort START ohne Spektrogramm-Fenster → läuft unverändert (NotchBank leer → Null-Overhead-Durchreichung).
