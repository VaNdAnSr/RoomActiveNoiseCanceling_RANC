# RANC — Erweiterung #7: Adaptive Notch-Filter — Implementierungsplan

Stand der Analyse: 2026-07-14, basierend auf `spectrogram.py` (777 Zeilen), `main.py` (1207 Zeilen),
`anc_engine.py` (NotchBank), `config.py`.

**Ziel:** Checkbox „Adaptiv" im Hauptfenster. Wenn an: persistente Störlinien (Erkennung aus
Erweiterung #4) werden **ohne Popup** automatisch genotcht, driftende Linien nachgeführt,
verschwundene Linien nach 15 s Hysterese wieder freigegeben. Wenn aus: Popup-Verhalten
von #4 exakt wie bisher.

---

## 1. Architektur-Entscheidungen

### 1.1 Wo lebt der Adaptive-Notch-Zustand? → In `SpectrogramWindow` (spectrogram.py)

**Keine eigene Klasse.** Begründung:

- Alle benötigten Daten (`_Z_in`, `_f_bins`, `_data_cols`, `_notch_freqs`, Artists) sind
  Plot-Thread-Eigentum der `SpectrogramWindow`-Instanz. Eine eigene Klasse müsste sich
  all das injizieren lassen — mehr Kopplung, null Nutzen (YAGNI).
- Die Invariante des bestehenden Codes lautet: **`_notch_freqs` und Artists fasst NUR der
  Plot-Thread an.** Der adaptive Mechanismus setzt/entfernt Notches — er MUSS also im
  Plot-Thread laufen. Dort läuft bereits `_check_persistent()` (~1×/s via `PEAK_UPDATE_TICKS`).
- Die Instanz überlebt Fenster-Schließen/STOP/START (wie `_notch_freqs`, `_autosave_enabled`)
  — der Track-Zustand bekommt diese Persistenz gratis.

Neuer Zustand in `__init__`:
- `self._adaptive` — bool, Toggle-Flag
- `self._adaptive_was_on` — bool, Flanken-Erkennung AUS→AN (nur Plot-Thread)
- `self._adaptive_tracks` — dict `freq -> {"last_seen": monotonic, "drift_n": int}`,
  **ausschließlich vom Plot-Thread beschrieben**. Nur Notches, die der adaptive Modus
  selbst gesetzt hat, stehen hier drin — manuelle Klick-Notches werden NIE automatisch
  entfernt oder nachgeführt.

### 1.2 Toggle-Übertragung GUI-Thread → Plot-Thread → Atomares bool-Flag, kein threading.Event

`set_adaptive(enabled)` macht ein einzelnes bool-Assignment — **GIL-atomar**, exakt das
Idiom, das die Datei schon dreimal nutzt (`_band`-Tuple-Assignment in `set_band()`,
`_declined`-Dict-Write in `suggestion_result()`, `_suggest_pending`). Ein `threading.Event`
brächte nichts: das Flag wird nicht „gewartet", sondern 1×/s gepollt. Kein `_dirty`-Event
nötig (anders als beim Band), weil keine Artists sofort nachgezogen werden müssen.

### 1.3 Drift-Tracking: Prüftakt, „verschwunden" vs. „gedriftet"

- **Prüftakt:** im bestehenden `PEAK_UPDATE_TICKS`-Raster (~1×/s), gleiche Stelle in
  `_tick()` wie `_check_persistent()`. Kein eigener Timer.
- **Gemeinsamer Erkennungskern:** die Persistenz-Analyse (Median/Partition/Dilatation/frac)
  wird aus `_check_persistent()` in einen Helper `_persistent_candidates()` extrahiert,
  den #4 und #7 teilen. Rückgabe: `[(bin_idx, f_verfeinert, frac)]`, lauteste zuerst.
- **Zuordnung Kandidat ↔ bestehender adaptiver Notch:** Kandidat innerhalb
  `ADAPT_ASSOC_HZ = NOTCH_TOL_HZ` (8 Hz) um die Notch-Frequenz = „dieselbe Linie" →
  `last_seen` refreshen. Zuordnung immer per **minimalem |Δf|** (nicht „erster Treffer"),
  weil die ±1-Bin-Dilatation Nachbar-Bins derselben Linie als eigene Kandidaten liefern kann.
- **„Gedriftet":** zugeordneter Kandidat existiert, aber |Δf| > `ADAPT_RETUNE_HZ = 1.0 Hz`,
  und zwar **3 Checks in Folge** (`ADAPT_RETUNE_TICKS = 3`, ~3 s) → alten Notch entfernen,
  neuen setzen (Reihenfolge in `_notch_freqs` bleibt erhalten).
  **Bewusste Abweichung von der Aufgabenstellung** („driftet um mehr als NOTCH_TOL_HZ"):
  NOTCH_TOL_HZ = 8 Hz ist die *Klick-Toleranz*. Der iirnotch hat bei Q=30 und 50 Hz nur
  ~1.7 Hz Bandbreite — eine Linie, die 3 Hz gedriftet ist, liegt längst außerhalb des
  Notches. Retune-Schwelle muss daher ≈ halbe Notch-Bandbreite sein (1.0 Hz), sonst ist
  das Nachführen wirkungslos. Die 8 Hz bleiben als *Zuordnungsfenster* („noch dieselbe Linie").
  Die 3-Ticks-Bestätigung verhindert Nachjittern auf dem Rauschen der Parabel-Interpolation
  (±0.3 Hz typisch).
- **„Verschwunden":** kein Kandidat im Zuordnungsfenster. Achtung, das ist träge: die
  80 %-Persistenz über 30 s fällt erst ~6 s nach dem realen Ende der Linie unter die
  Schwelle. Effektive Entfernzeit ≈ 6 s (Persistenz reißt) + 15 s Hold ≈ 21 s. Gewollt —
  Flatterschutz.

### 1.4 Hysterese: Sekunden per `time.monotonic()`, nicht Ticks

`last_seen`-Timestamp pro Track; Entfernen wenn `now - last_seen >= ADAPT_HOLD_S (15.0)`.
Ticks wären falsch: der Check läuft nur, wenn Audio fließt (`updated`-Flag in `_tick`) —
Tick-Zählung würde bei Queue-Stau/Audio-Pausen beliebig gedehnt. `monotonic()` ist das
Idiom der Datei (`_last_suggest_t`, `_declined`, `_last_autosave`).
Der STOP/START-Sonderfall wird über das `_data_cols`-Gate gelöst (siehe Pitfall 4.2).

### 1.5 Koexistenz mit #4 und max-3-Grenze

- **Adaptiv AN ⇒ #4 komplett stumm** (`_check_persistent` returnt sofort). Nicht nur „für
  dieselbe Frequenz": jede persistente Linie, die #4 vorschlagen würde, wird von #7 ohnehin
  behandelt — bis der Satz voll ist. Ein Popup für eine 4. Linie wäre kontraproduktiv, weil
  ein „Ja" den ältesten (evtl. adaptiven) Notch evicten und Churn erzeugen würde.
- **Adaptiv verdrängt NIE:** `_apply_notch_add(f, adaptive=True)` returnt bei vollem Satz,
  statt den ältesten (womöglich manuell gesetzten!) Notch zu evicten. Manuelle Klicks und
  #4-Bestätigungen evicten weiter wie bisher — dabei wird ein evtl. Track des Evicteten
  mit aufgeräumt.
- **Manuelles Entfernen eines adaptiven Notches per Klick** trägt die Frequenz in
  `_declined` ein (5 min Mute via `SUGGEST_DECLINE_MUTE_S`) — sonst setzt die Automatik
  den Notch beim nächsten Check sofort wieder.
- **Toggle AUS:** gesetzte adaptive Notches **bleiben** (Least Surprise; Entfernen wie immer
  per Klick). Tracks bleiben liegen; bei erneutem AN wird die Hysterese-Uhr per
  Flanken-Erkennung neu aufgezogen.
- Neue adaptive Notches werden **orange** gezeichnet (Label „Auto-Notch") — unterscheidbar
  von manuellen (rot).

Toggle-Zustand wird in `settings.json` persistiert (Key `adaptive_notch`), Spiegel-Variable
`_adaptive_on` im GUI-Thread (nötig, weil `spectrogram` beim Toggle noch `None` sein kann).

---

## 2. Vollständiger Code

### 2.1 `spectrogram.py`

#### A) Konstanten — einfügen nach Zeile 92 (`SUGGEST_TOL_HZ = NOTCH_TOL_HZ ...`), vor dem Kommentar „Farben passend zum bestehenden Visualizer"

```python
# ── Adaptive Notch (Erweiterung #7) ───────────────────────────────────
# Checkbox im Hauptfenster: persistente Linien (Erkennung aus Erw. #4)
# werden OHNE Popup automatisch genotcht, driftende Linien nachgefuehrt,
# verschwundene nach Hysterese freigegeben. Aller Zustand + Logik lebt
# im Plot-Thread; der Toggle ist ein GIL-atomares bool.
ADAPT_ASSOC_HZ     = NOTCH_TOL_HZ  # Kandidat<->Notch: "noch dieselbe Linie"
ADAPT_RETUNE_HZ    = 1.0    # Drift-Schwelle fuers Nachfuehren. BEWUSST NICHT
                            # NOTCH_TOL_HZ (8 Hz): der iirnotch (Q=30) hat bei
                            # 50 Hz nur ~1.7 Hz Bandbreite — 8 Hz Drift laege
                            # laengst ausserhalb des Notches.
ADAPT_RETUNE_TICKS = 3      # Drift muss ~3 Checks (~3 s) stabil sein — kein
                            # Nachjittern auf Parabel-Interpolations-Rauschen
ADAPT_HOLD_S       = 15.0   # Hysterese: Linie muss >= 15 s nicht mehr
                            # persistent sein, bevor der Notch faellt
_ADAPT_COLOR       = "#ff9030"   # orange — adaptive Notches vs. manuelle (rot)
```

#### B) `__init__` — einfügen nach Zeile 139 (`self._declined = {}  # freq -> monotonic der Ablehnung`)

```python
        # Adaptive Notch (Erweiterung #7). _adaptive schreibt NUR der
        # GUI-MAIN-Thread (set_adaptive: bool-Assignment, GIL-atomar),
        # der Plot-Thread liest es 1x pro Persistenz-Check.
        # _adaptive_tracks schreibt AUSSCHLIESSLICH der Plot-Thread —
        # nur adaptiv gesetzte Notches stehen drin, manuelle NIE.
        self._adaptive = False
        self._adaptive_was_on = False    # AUS->AN-Flanke (nur Plot-Thread)
        self._adaptive_tracks = {}       # freq -> {"last_seen": float, "drift_n": int}
```

#### C) Steuer-Methoden — einfügen nach `suggestion_result()` (nach Zeile 244, vor `def set_band`)

```python
    def set_adaptive(self, enabled):
        """Erweiterung #7: Adaptive-Notch-Modus an/aus (GUI-MAIN-Thread).
        Threadsicher ohne Lock: bool-Assignment ist GIL-atomar; der
        Plot-Thread pollt das Flag ~1x/s. AUS stoppt nur die Automatik —
        bereits gesetzte adaptive Notches BLEIBEN (Entfernen per Klick)."""
        self._adaptive = bool(enabled)

    def is_open(self):
        """True solange der Plot-Thread laeuft (Fenster offen)."""
        return self._running

    def dismiss_suggestion(self):
        """Erweiterung #7: pending #4-Vorschlag verwerfen OHNE den
        5-min-Decline-Mute (GUI-MAIN-Thread; bool-Write GIL-atomar).
        Noetig fuer die Race: Vorschlag-Event unterwegs, waehrend der
        Nutzer den Adaptiv-Modus einschaltet."""
        self._suggest_pending = False
```

#### D) `_draw_notch` — **ersetzt** die bestehende Methode (Zeilen 489–496)

```python
    def _draw_notch(self, f, adaptive=False):
        color = _ADAPT_COLOR if adaptive else _NOTCH_COLOR
        label = ("Auto-Notch %.0f Hz" if adaptive else "Notch %.0f Hz") % f
        line_in = self._ax_in.axhline(f, color=color, lw=1.4, alpha=0.9)
        line_out = self._ax_out.axhline(f, color=color, lw=1.4,
                                        alpha=0.9, ls="--")
        txt = self._ax_in.text(-TIME_SPAN_S + 0.3, min(f + 6.0, FREQ_MAX - 14.0),
                               label, color=color, fontsize=7, alpha=0.9)
        self._notch_artists[f] = [line_in, line_out, txt]
```

#### E) `_run()` — Notch-Redraw beim Fenster-Reopen: **ersetzt** Zeilen 400–402

Alt:
```python
        self._notch_artists = {}
        for f in list(self._notch_freqs):
            self._draw_notch(f)
```
Neu:
```python
        self._notch_artists = {}
        for f in list(self._notch_freqs):
            self._draw_notch(f, adaptive=(f in self._adaptive_tracks))
```

#### F) `_on_click` — Entfernen-Zweig: **ersetzt** Zeilen 526–528 (`if hit is not None:` Block-Anfang)

Alt:
```python
        if hit is not None:
            self._notch_freqs.remove(hit)
            self._erase_notch(hit)
```
Neu:
```python
        if hit is not None:
            self._notch_freqs.remove(hit)
            self._erase_notch(hit)
            # Erweiterung #7: adaptiven Notch manuell entfernt -> Track weg
            # + 5-min-Sperre (_declined), sonst setzt die Automatik ihn
            # beim naechsten Check (~1 s) sofort wieder.
            if self._adaptive_tracks.pop(hit, None) is not None:
                self._declined[hit] = time.monotonic()
```

#### G) `_apply_notch_add` — **ersetzt** die bestehende Methode (Zeilen 541–554)

```python
    def _apply_notch_add(self, f, adaptive=False):
        """Notch setzen — Erw. #4 (bestaetigter Vorschlag, adaptive=False)
        und Erw. #7 (adaptive=True). NUR im Plot-Thread.
        adaptive=True: verdraengt NIE einen bestehenden (evtl. manuellen)
        Notch — bei vollem Satz passiert nichts; zusaetzlich wird der
        Notch als adaptiver Track registriert (Drift + Hysterese)."""
        f = round(float(np.clip(f, FREQ_MIN + 2.0, FREQ_MAX - 2.0)), 1)
        if any(abs(nf - f) <= NOTCH_TOL_HZ for nf in self._notch_freqs):
            return                          # existiert inzwischen schon
        if len(self._notch_freqs) >= NOTCH_MAX:
            if adaptive:
                return                      # max-3: adaptiv verdraengt NIE
            oldest = self._notch_freqs.pop(0)
            self._erase_notch(oldest)
            self._adaptive_tracks.pop(oldest, None)   # Track ggf. mit raus
        self._notch_freqs.append(f)
        if adaptive:
            self._adaptive_tracks[f] = {"last_seen": time.monotonic(),
                                        "drift_n": 0}
        self._draw_notch(f, adaptive=adaptive)
        self._update_peaks()
        self._canvas.draw_idle()
        self._notify_notch_change()
```

#### H) Persistenz-Kern + `_check_persistent` + `_check_adaptive` — **ersetzt** die bestehende `_check_persistent`-Methode komplett (Zeilen 620–678)

```python
    def _persistent_candidates(self):
        """Gemeinsamer Erkennungskern fuer Erw. #4 (Popup) und #7 (adaptiv).
        NUR im Plot-Thread. -> Liste [(bin_idx, f_verfeinert, frac)],
        lauteste zuerst; [] solange keine vollen 30 s Historie da sind.
        Kosten: Median + Partition ueber ~89x258 floats — << 1 ms, ~1x/s."""
        if self._data_cols < N_COLS:            # noch keine vollen 30 s Daten
            return []
        Z = self._Z_in                           # (n_freq, N_COLS)
        # Kriterium 1: mind. 6 dB ueber dem Median-Rauschboden der Spalte
        med = np.median(Z, axis=0)
        loud = Z >= (med[None, :] + PERSIST_MIN_DB_ABOVE)
        # Kriterium 2: unter den Top-5 Peaks der Spalte
        kth = np.partition(Z, -PERSIST_TOP_N, axis=0)[-PERSIST_TOP_N, :]
        hit = loud & (Z >= kth[None, :])
        # +-1-Bin-Dilatation: stabile Linie darf zwischen Nachbar-Bins
        # (~5.4 Hz) wackeln, ohne die 80%-Persistenz zu reissen.
        hit_d = hit.copy()
        hit_d[1:, :] |= hit[:-1, :]
        hit_d[:-1, :] |= hit[1:, :]
        frac = hit_d.mean(axis=1)                # Persistenz-Anteil je Bin
        cand = np.where(frac >= PERSIST_FRAC)[0]
        if cand.size == 0:
            return []
        avg_db = Z.mean(axis=1)
        cand = cand[np.argsort(avg_db[cand])[::-1]]   # lauteste zuerst
        out = []
        for idx in cand:
            f0 = float(self._f_bins[idx])
            if not (FREQ_MIN + 2.0 <= f0 <= FREQ_MAX - 2.0):
                continue
            out.append((int(idx),
                        round(self._refine_freq(idx, avg_db), 1),
                        float(frac[idx])))
        return out

    def _check_persistent(self, cands):
        """Erweiterung #4: persistente Linie -> Vorschlag an den GUI-Thread
        (max. 1 alle 30 s). Erweiterung #7: laeuft der Adaptiv-Modus, ist
        das Popup KOMPLETT stumm — der adaptive Pfad uebernimmt."""
        if self.on_auto_suggest is None or self._adaptive:
            return
        now = time.monotonic()
        if self._suggest_pending:
            # Failsafe: verlorenes Event darf Vorschlaege nicht ewig blocken
            if now - self._suggest_pending_t > SUGGEST_PENDING_MAX_S:
                self._suggest_pending = False
            return
        if now - self._last_suggest_t < SUGGEST_COOLDOWN_S:
            return
        declined = [f for f, t in self._declined.items()
                    if now - t < SUGGEST_DECLINE_MUTE_S]
        for _idx, f_ref, frac in cands:
            # nur Frequenzen OHNE bestehenden Notch vorschlagen
            if any(abs(nf - f_ref) <= SUGGEST_TOL_HZ for nf in self._notch_freqs):
                continue
            if any(abs(d - f_ref) <= SUGGEST_TOL_HZ for d in declined):
                continue
            seconds = int(round(frac * TIME_SPAN_S))
            self._suggest_pending = True
            self._suggest_pending_t = now
            self._last_suggest_t = now
            try:
                self.on_auto_suggest(f_ref, seconds)
            except Exception:
                self._suggest_pending = False    # Callback-Fehler nie fatal
            return                               # max. 1 Vorschlag pro Check

    # ── Adaptive Notch (Erweiterung #7) — alles im Plot-Thread ───────────
    def _check_adaptive(self, cands):
        """Adaptiver Modus: Tracks refreshen, Drift nachfuehren, Hysterese
        auswerten, neue Linien notchen. cands aus _persistent_candidates()."""
        now = time.monotonic()
        if not self._adaptive:
            self._adaptive_was_on = False
            return
        if not self._adaptive_was_on:
            # AUS->AN-Flanke: Hysterese-Uhr neu aufziehen, sonst fliegen
            # Notches aus einer aelteren Session beim ersten Check sofort.
            self._adaptive_was_on = True
            for tr in self._adaptive_tracks.values():
                tr["last_seen"] = now
                tr["drift_n"] = 0
        if self._data_cols < N_COLS:
            # Historie unvollstaendig (nach START/Reset): cands ist leer,
            # ohne dieses Gate wuerde die Hysterese ALLE adaptiven Notches
            # in der 30-s-Auffuellphase faelschlich entfernen.
            return

        # 0) Verwaiste Tracks (Notch extern entfernt/evicted) entsorgen
        for nf in list(self._adaptive_tracks):
            if nf not in self._notch_freqs:
                del self._adaptive_tracks[nf]

        # 1) Bestehende adaptive Notches: naechstliegenden Kandidaten im
        #    Zuordnungsfenster suchen. IMMER min |df| — die Dilatation kann
        #    Nachbar-Bins derselben Linie als eigene Kandidaten liefern;
        #    "erster Treffer" wuerde daraus Phantom-Drift von ~5 Hz machen.
        claimed = set()
        for nf in list(self._adaptive_tracks):
            tr = self._adaptive_tracks[nf]
            best, best_d = None, ADAPT_ASSOC_HZ + 1.0
            for ci, (_idx, f_ref, _frac) in enumerate(cands):
                d = abs(f_ref - nf)
                if ci not in claimed and d <= ADAPT_ASSOC_HZ and d < best_d:
                    best, best_d = ci, d
            if best is None:
                # Linie aktuell nicht persistent -> Hysterese laeuft
                tr["drift_n"] = 0
                if now - tr["last_seen"] >= ADAPT_HOLD_S:
                    self._adaptive_remove(nf)
                continue
            claimed.add(best)
            tr["last_seen"] = now
            f_ref = cands[best][1]
            if abs(f_ref - nf) > ADAPT_RETUNE_HZ:
                tr["drift_n"] += 1
                if tr["drift_n"] >= ADAPT_RETUNE_TICKS:
                    self._adaptive_retune(nf, f_ref)
            else:
                tr["drift_n"] = 0

        # 2) Neue persistente Linien -> Notch OHNE Popup setzen
        declined = [f for f, t in self._declined.items()
                    if now - t < SUGGEST_DECLINE_MUTE_S]
        for ci, (_idx, f_ref, _frac) in enumerate(cands):
            if ci in claimed:
                continue                     # gehoert zu einem Track
            if len(self._notch_freqs) >= NOTCH_MAX:
                break                        # Satz voll — NIE verdraengen
            if any(abs(nf - f_ref) <= NOTCH_TOL_HZ for nf in self._notch_freqs):
                continue                     # von (manuellem) Notch abgedeckt
            if any(abs(d - f_ref) <= SUGGEST_TOL_HZ for d in declined):
                continue                     # kuerzlich manuell entfernt
            self._apply_notch_add(f_ref, adaptive=True)

    def _adaptive_remove(self, nf):
        """Adaptiven Notch nach abgelaufener Hysterese entfernen."""
        self._adaptive_tracks.pop(nf, None)
        if nf not in self._notch_freqs:
            return
        self._notch_freqs.remove(nf)
        self._erase_notch(nf)
        self._update_peaks()
        self._canvas.draw_idle()
        self._notify_notch_change()

    def _adaptive_retune(self, old, new):
        """Adaptiven Notch nachfuehren: Frequenz in-place ersetzen —
        Position in _notch_freqs (= Alter fuer Eviction) bleibt erhalten."""
        new = round(float(np.clip(new, FREQ_MIN + 2.0, FREQ_MAX - 2.0)), 1)
        tr = self._adaptive_tracks.pop(old, None)
        if tr is None or old not in self._notch_freqs:
            return
        if any(abs(nf - new) <= NOTCH_TOL_HZ
               for nf in self._notch_freqs if nf != old):
            # Ziel-Frequenz laege in der Toleranz eines ANDEREN Notches:
            # alten schlicht entfernen — der andere deckt die Linie ab.
            self._notch_freqs.remove(old)
            self._erase_notch(old)
        else:
            self._notch_freqs[self._notch_freqs.index(old)] = new
            self._erase_notch(old)
            self._draw_notch(new, adaptive=True)
            tr["last_seen"] = time.monotonic()
            tr["drift_n"] = 0
            self._adaptive_tracks[new] = tr
        self._update_peaks()
        self._canvas.draw_idle()
        self._notify_notch_change()
```

#### I) `_tick()` — Aufrufstelle: **ersetzt** Zeilen 766–771

Alt:
```python
        if updated:
            self._peak_tick += 1
            if self._peak_tick >= PEAK_UPDATE_TICKS:
                self._peak_tick = 0
                self._update_peaks()
                self._check_persistent()    # Auto-Notch (Erweiterung #4)
```
Neu:
```python
        if updated:
            self._peak_tick += 1
            if self._peak_tick >= PEAK_UPDATE_TICKS:
                self._peak_tick = 0
                self._update_peaks()
                cands = self._persistent_candidates()
                self._check_adaptive(cands)      # Erw. #7 (no-op wenn aus)
                self._check_persistent(cands)    # Erw. #4 (stumm wenn #7 an)
```

### 2.2 `main.py`

#### A) `make_layout`-Signatur — **ersetzt** Zeilen 229–232

```python
def make_layout(input_list, output_list,
                default_input=None, default_output=None,
                default_gain=1, default_wide=False,
                default_flow=None, default_fhigh=None,
                default_adaptive=False):
```

#### B) Notch-Filter-Zeile im Layout — **ersetzt** Zeilen 355–356

Alt:
```python
        [sg.Text("Notch-Filter", size=(12, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Text("—", key="-NOTCH-", font=F, text_color=_TEXT, background_color=_BG)],
```
Neu:
```python
        [sg.Text("Notch-Filter", size=(12, 1), font=F, text_color=_DIM, background_color=_BG),
         sg.Text("—", key="-NOTCH-", font=F, text_color=_TEXT, background_color=_BG),
         sg.Checkbox("Adaptiv", key="-ADAPT-NOTCH-", default=default_adaptive,
                     enable_events=True, font=FH, background_color=_BG,
                     text_color=_DIM, pad=((14, 0), (0, 0)))],
```

#### C) Settings laden — einfügen nach Zeile 538 (`_saved_wide = bool(_settings.get("mode_wide", False))`)

```python
    _saved_adaptive = bool(_settings.get("adaptive_notch", False))
```

#### D) Window-Erzeugung — **ersetzt** Zeilen 548–551 (`make_layout(...)`-Aufruf)

```python
        make_layout(input_list, output_list,
                    default_input=_def_in, default_output=_def_out,
                    default_gain=_saved_gain, default_wide=_saved_wide,
                    default_flow=_freq_low, default_fhigh=_freq_high,
                    default_adaptive=_saved_adaptive),
```

#### E) Spiegel-Variable — einfügen direkt nach dem `sg.Window(...)`-Block (nach Zeile 553, vor `def _on_notch_change`)

```python
    # Adaptive Notch (Erweiterung #7): Toggle-Zustand im GUI-Thread spiegeln.
    # spectrogram kann beim Toggle noch None sein (Fenster nie geoeffnet) —
    # der Wunsch-Zustand muss das spaetere Oeffnen ueberleben.
    _adaptive_on = _saved_adaptive
```

#### F) Settings speichern — im `WIN_CLOSED`-Zweig, einfügen in das `save_settings({...})`-Dict (nach Zeile 644, `"freq_high": ...`)

```python
                    "adaptive_notch":      bool(values.get("-ADAPT-NOTCH-",
                                                           _adaptive_on)),
```

#### G) „Spektrogramm oeffnen"-Handler — einfügen nach Zeile 1064 (`spectrogram.set_band(...)`), vor `spectrogram.start()`

```python
            spectrogram.set_adaptive(_adaptive_on)   # Erw. #7: Zustand VOR start()
```

#### H) `-AUTO-NOTCH-`-Handler — Guard einfügen nach Zeile 1129 (`continue  # Fenster weg, ...`), vor `ans = sg.popup_yes_no(`

```python
            if _adaptive_on:
                # Erweiterung #7: Adaptiv wurde eingeschaltet, waehrend der
                # Vorschlag schon unterwegs war -> Popup unterdruecken.
                # NICHT suggestion_result(freq, False): das wuerde die
                # Frequenz 5 min muten und den adaptiven Notch blockieren.
                spectrogram.dismiss_suggestion()
                continue
```

#### I) Neuer Event-Handler — einfügen nach dem `-AUTO-NOTCH-`-Block (nach Zeile 1144), vor `# ── METER TICK ──`

```python
        # ── ADAPTIVE NOTCH (Erweiterung #7) ───────────────────────────────────
        elif event == "-ADAPT-NOTCH-":
            _adaptive_on = bool(values["-ADAPT-NOTCH-"])
            if spectrogram is not None:
                spectrogram.set_adaptive(_adaptive_on)
            if _adaptive_on:
                _append_log(window, "Adaptive Notch AN — persistente "
                                    "Stoerlinien werden automatisch genotcht")
                if spectrogram is None or not spectrogram.is_open():
                    _append_log(window, "Hinweis: wirkt erst bei geoeffnetem "
                                        "Spektrogramm-Fenster")
            else:
                _append_log(window, "Adaptive Notch AUS — gesetzte Notches "
                                    "bleiben, Vorschlags-Popup wieder aktiv")
```

`anc_engine.py` und `config.py` bleiben **unverändert** — die NotchBank wird über die
bestehende `_notify_notch_change` → `_on_notch_change` → `set_freqs()`-Kette bedient,
die Konstanten leben (wie bei Erw. #2–#4) in `spectrogram.py`.

---

## 3. Einfügepunkte — Übersicht

| Datei | Stelle (Zeile im Ist-Stand) | Aktion |
|---|---|---|
| spectrogram.py | nach 92 (`SUGGEST_TOL_HZ`) | Konstanten-Block #7 einfügen (2.1 A) |
| spectrogram.py | nach 139 (`self._declined = {}`) | `__init__`-Zustand einfügen (2.1 B) |
| spectrogram.py | nach 244 (Ende `suggestion_result`) | `set_adaptive`/`is_open`/`dismiss_suggestion` (2.1 C) |
| spectrogram.py | 400–402 (Notch-Redraw in `_run`) | ersetzen (2.1 E) |
| spectrogram.py | 489–496 (`_draw_notch`) | ersetzen (2.1 D) |
| spectrogram.py | 526–528 (`_on_click`, hit-Zweig) | ersetzen (2.1 F) |
| spectrogram.py | 541–554 (`_apply_notch_add`) | ersetzen (2.1 G) |
| spectrogram.py | 620–678 (`_check_persistent`) | komplett ersetzen durch 4 Methoden (2.1 H) |
| spectrogram.py | 766–771 (`_tick`, Peak-Block) | ersetzen (2.1 I) |
| main.py | 229–232 (`make_layout`-Signatur) | ersetzen (2.2 A) |
| main.py | 355–356 (Notch-Filter-Zeile) | ersetzen (2.2 B) |
| main.py | nach 538 (`_saved_wide`) | `_saved_adaptive` einfügen (2.2 C) |
| main.py | 548–551 (`make_layout(...)`-Aufruf) | ersetzen (2.2 D) |
| main.py | nach 553 (nach `sg.Window(...)`) | `_adaptive_on` einfügen (2.2 E) |
| main.py | nach 644 (`save_settings`-Dict) | `"adaptive_notch"` einfügen (2.2 F) |
| main.py | nach 1064 (`set_band` im Öffnen-Handler) | `set_adaptive` einfügen (2.2 G) |
| main.py | nach 1129 (`-AUTO-NOTCH-`, `continue`) | Adaptiv-Guard einfügen (2.2 H) |
| main.py | nach 1144 (Ende `-AUTO-NOTCH-`-Block) | `-ADAPT-NOTCH-`-Handler einfügen (2.2 I) |

Zeilennummern verschieben sich beim Einfügen — **von unten nach oben arbeiten** oder per
Anker-Text matchen.

---

## 4. Pitfalls

1. **Koexistenz mit #4-Popup (Race):** `_check_persistent` feuert `write_event_value`
   Bruchteile einer Sekunde bevor der Nutzer „Adaptiv" anhakt → Popup-Event liegt schon in
   der GUI-Queue. Ohne Guard (2.2 H) erschiene das Popup trotz aktivem Adaptiv-Modus.
   Wichtig: der Guard darf **nicht** `suggestion_result(freq, False)` rufen — das würde die
   Frequenz 5 min in `_declined` muten und damit genau den adaptiven Notch blockieren, den
   der Nutzer gerade haben will. Deshalb die neue Methode `dismiss_suggestion()` (löst nur
   das Pending-Flag). Umgekehrte Race (Popup offen, dann Adaptiv an, Nutzer klickt „Ja"):
   harmlos — der Notch kommt als *manueller* Notch rein (kein Track), der Duplikat-Guard in
   `_apply_notch_add` fängt den Fall ab, dass #7 schneller war.

2. **Hysterese bei STOP/START:** START ruft `spectrogram.reset()` → `_data_cols = 0`,
   Z-Historie leer → `_persistent_candidates()` liefert `[]`. **Ohne das
   `_data_cols < N_COLS`-Gate in `_check_adaptive` würde die Hysterese während der
   30-s-Auffüllphase alle adaptiven Notches fälschlich entfernen** (leere cands = „Linie
   weg"). Mit Gate: Hysterese pausiert, Notches überleben START. Beim ersten Check (~30 s
   nach START) gilt dann: Linie wieder persistent → `last_seen` refresht, Notch bleibt;
   Linie wirklich weg → Notch fällt beim ersten Check (konservativ korrekt). Während STOP
   selbst läuft gar kein Check (`updated`-Flag in `_tick` bleibt False, Queue ist leer).
   Der AUS→AN-Flanken-Bump deckt zusätzlich den Fall „Toggle war lange aus" ab.

3. **Max-3-Grenze / Eviction:** `_apply_notch_add(adaptive=True)` returnt bei vollem Satz —
   die Automatik verdrängt **nie** einen manuell gesetzten Notch. Umgekehrt dürfen manuelle
   Klicks und #4-Bestätigungen weiterhin den ältesten evicten — dabei muss der evtl.
   zugehörige `_adaptive_tracks`-Eintrag mit raus (in 2.1 G enthalten), sonst könnte der
   Redraw in `_run()` (Fenster-Reopen) einen fremden Notch fälschlich orange zeichnen.

4. **Klick-Entfernen eines adaptiven Notches:** Ohne `_declined`-Eintrag (2.1 F) setzt die
   Automatik den Notch beim nächsten Check (~1 s) sofort wieder — der Nutzer könnte
   adaptive Notches faktisch nicht entfernen. Der 5-min-Mute (`SUGGEST_DECLINE_MUTE_S`)
   ist hier bewusst wiederverwendet.

5. **`feed()` bekommt das ROHE `x_block` — nicht „optimieren"!** `main.py:200` füttert das
   Spektrogramm mit dem Signal **vor** der NotchBank (`x_nf = _notch_bank.process(x_block)`
   in Zeile 176 geht nur an den FxLMS). Nur deshalb bleibt eine genotchte Linie in `_Z_in`
   sichtbar und das Tracking (Drift + Hysterese) funktioniert. Würde man auf `x_nf`
   umstellen, verschwände jede genotchte Linie aus der Anzeige → Hysterese entfernt den
   Notch nach 15 s → Linie taucht wieder auf → Notch kommt wieder →
   **Dauerschwingen Add/Remove**.

6. **Drift-Schwelle ≠ NOTCH_TOL_HZ:** 8 Hz ist Klick-/Zuordnungstoleranz. Die
   Retune-Schwelle muss an der Notch-Bandbreite hängen (Q=30 → ~1.7 Hz bei 50 Hz), sonst
   führt der „adaptive" Notch nie nach. Daher `ADAPT_RETUNE_HZ = 1.0` + 3-Ticks-Bestätigung
   gegen Interpolations-Jitter.

7. **Nachbar-Bin-Kandidaten:** Die ±1-Bin-Dilatation in der Persistenz-Erkennung kann für
   EINE physikalische Linie zwei Kandidaten (~5.4 Hz auseinander) liefern. Zuordnung strikt
   per min |Δf| + `claimed`-Set, sonst misst das Drift-Tracking Phantom-Drift und retunet
   auf den Nachbar-Bin.

8. **Threading-Invarianten (unverändert halten):** `_adaptive_tracks`, `_notch_freqs`,
   Artists → nur Plot-Thread. `set_adaptive`/`dismiss_suggestion` → nur GUI-MAIN-Thread,
   nur GIL-atomare bool-Writes. Kein `sg.*` und kein `window.*` in spectrogram.py; die
   GUI erfährt von adaptiven Änderungen über die bestehende
   `_notify_notch_change` → `-NOTCH-CHANGED-`-Kette (Label + Ereignis-Log).

9. **Retune setzt zi neu:** `NotchBank.set_freqs` rettet zi nur bei identischer Frequenz —
   die nachgeführte Frequenz startet mit zi=0 und schwingt neu ein (~0.2 s bei Q=30/50 Hz).
   Harmlos, aber ein Grund für die 3-Ticks-Bestätigung: nicht öfter retunen als nötig.

10. **Adaptive wirkt nur bei geöffnetem Spektrogramm-Fenster** — wie #4: die gesamte
    Analyse lebt im Plot-Thread. Der Hinweis im Ereignis-Log (2.2 I) macht das für den
    Nutzer sichtbar; bereits gesetzte Notches wirken über die NotchBank natürlich weiter,
    auch wenn das Fenster zu ist.

---

## 5. Testanweisung

Vorbereitung: Sinus-Generator (Handy-App oder zweiter PC an Box), RANC starten,
Spektrogramm-Fenster öffnen, ANC mit START laufen lassen.

1. **Grundfunktion (kein Popup):** Checkbox „Adaptiv" anhaken. 50-Hz-Sinus abspielen,
   ≥ 35 s warten (30 s Historie + 1 Check). Erwartet: orange Linie „Auto-Notch 50 Hz"
   erscheint **ohne Popup**; Hauptfenster-Label „Notch-Filter: 50 Hz"; Ereignis-Log-Eintrag.
2. **#4-Koexistenz:** Checkbox abhaken, Notch per Klick entfernen, 5 min warten
   (Decline-Mute!) oder App neu starten, Ton wieder ≥ 35 s → Popup „Störfrequenz erkannt"
   erscheint wie bisher (Erw. #4 unverändert).
3. **Drift/Nachführen:** Adaptiv an, Notch bei 50 Hz aktiv. Sinus auf 52–53 Hz stellen
   (innerhalb 8-Hz-Fenster). Erwartet: nach ~6 s Persistenz-Nachlauf + 3 Bestätigungs-Checks
   springt die orange Linie mit, Label aktualisiert, NotchBank folgt (-NOTCH-CHANGED- im
   Log). Kein Flattern bei konstantem Ton (Interpolations-Jitter < 1 Hz).
4. **Hysterese:** Sinus stoppen. Erwartet: Notch bleibt ~20 s (6 s Persistenz-Abfall +
   15 s Hold) und verschwindet dann von selbst; Label geht auf „—".
5. **Max-3-Grenze:** 3 Notches manuell klicken (rot), Adaptiv an, neuen Dauerton ≥ 35 s.
   Erwartet: KEIN 4. Notch, kein manueller Notch verschwindet.
6. **Klick-Entfernen:** adaptiven Notch bei laufendem Ton per Klick entfernen. Erwartet:
   bleibt mindestens 5 min weg (Decline-Mute), obwohl die Linie weiter persistent ist.
7. **STOP/START:** Bei aktivem adaptivem Notch STOP, 5 s warten, START (Ton läuft weiter).
   Erwartet: Notch überlebt; kein Entfernen in den ersten 30 s (Gate); danach normales
   Tracking. Gegenprobe: gleicher Ablauf mit gestopptem Ton → Notch fällt beim ersten
   Check nach der 30-s-Auffüllphase.
8. **Fenster-Reopen:** Spektrogramm-Fenster schließen und wieder öffnen. Erwartet:
   adaptiver Notch wird wieder **orange** gezeichnet (manuelle rot), Tracking läuft nach
   der 30-s-Auffüllphase weiter.
9. **Settings-Persistenz:** Checkbox an, App schließen, `settings.json` prüfen
   (`"adaptive_notch": true`), App neu starten → Checkbox ist an; Spektrogramm öffnen →
   Automatik aktiv ohne weiteren Klick.
10. **Regression #4-Failsafe:** Adaptiv aus, Popup provozieren, 130 s offen stehen lassen,
    mit „Nein" beantworten → keine Exception, Vorschläge kommen wieder
    (Pending-Failsafe unverändert).
