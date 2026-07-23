import threading
import collections
import queue
from datetime import datetime

import numpy as np

from pattern_db import PatternDB, extract_fingerprint
import noise_classifier as nc
import config

CONVERGENCE_ATT_DB = 8.0
CONVERGENCE_SECS = 8.0       # Trittschall ist kurz (5-10 Schritte ≈ 5-10 s)
MATCH_THRESHOLD = 0.85
# ── Predictive ANC (2026-07-06) ──────────────────────────────────────────
# Early-Match: schon nach EARLY_MATCH_BLOCKS gepufferten Bloecken gegen die
# DB matchen — bevor der Hauptschall vollstaendig angekommen ist. Wegen der
# sehr kurzen Analyse (4 x 64 Samples ≈ 5.8 ms → grobe FFT-Aufloesung) gilt
# eine deutlich strengere Schwelle als beim regulaeren Matching (0.85).
EARLY_MATCH_BLOCKS = 4
EARLY_MATCH_THRESHOLD = 0.92
# Zeitbasiert statt fixer Block-Anzahl (2026-07-05): 16 Bloecke waren bei
# BLOCK_SIZE=256 ≈ 93 ms Audio — bei BLOCK_SIZE=64 nur noch 23 ms, zu wenig
# fuer Fingerprint/Klassifikation (eine 20-Hz-Periode dauert 50 ms).
AUDIO_HISTORY_BLOCKS = max(16, int(round(0.1 * config.SAMPLE_RATE / config.BLOCK_SIZE)))

# ── Erweiterung #16: Schrittmuster (Waveform-Templates) ──────────────────
FOOTSTEP_TYPE = config.FOOTSTEP_NOISE_TYPE


class PatternLearner:
    def __init__(self, db: PatternDB):
        self._db = db
        self._lock = threading.Lock()
        self._audio_buf = collections.deque(maxlen=AUDIO_HISTORY_BLOCKS)
        self._stable_since = None
        self._current_id = None
        self._current_name = None
        self._current_score = 0.0
        self._early_match_done = False   # Predictive ANC: nur einmal pro Session
        self._last_label = nc.UNKNOWN
        self._last_confidence = 0.0
        self._last_reason = ""

        self.on_pattern_matched = None    # fn(name, score)
        self.on_pattern_saved = None      # fn(name)
        self.on_signal_protected = None   # fn(label, reason) — Stimme/Musik erkannt

        # Queue für FFT-Aufgaben: Audio-Thread steckt nur Snapshots rein,
        # Background-Thread übernimmt die rechenintensive Fingerprint-Berechnung.
        self._fp_queue = queue.Queue(maxsize=4)
        _t = threading.Thread(target=self._fp_worker, daemon=True)
        _t.start()

        # Erweiterung #16: Queue fuer Impact-Rohsignale (Template-Kandidaten).
        # Audio-Thread steckt fertige Block-Listen rein (put_nowait),
        # _tpl_worker uebernimmt Klassifikation, Fingerprint, DB — analog
        # zum _fp_worker-Muster.
        self.on_footstep_matched = None   # fn(pattern_id, name, score, timing_mean_ms, waveform)
        self.on_footstep_saved = None     # fn(pattern_id, name)
        self._tpl_queue = queue.Queue(maxsize=4)
        self._tpl_seen = {}               # pattern_id -> Impacts seit letztem EMA-Update
        self._tpl_pending = collections.deque(maxlen=6)  # (fp, raw) unzugeordnete Kandidaten
        _t2 = threading.Thread(target=self._tpl_worker, daemon=True)
        _t2.start()

    def feed(self, audio_block, weights, attenuation_db):
        """Aus Audio-Thread aufrufen. Nur Block puffern – kein FFT hier."""
        with self._lock:
            self._audio_buf.append(audio_block.copy())
            if len(self._audio_buf) < AUDIO_HISTORY_BLOCKS:
                return
            # Snapshot für den Background-Thread – Lock wird danach sofort freigegeben
            snapshot = list(self._audio_buf)
        try:
            self._fp_queue.put_nowait((snapshot, weights, attenuation_db))
        except queue.Full:
            pass  # Ältere Frames verwerfen wenn Background-Thread nicht mitkommt

    def feed_impact(self, blocks):
        """
        Aus dem Audio-Thread: fertig gesammelte Impact-Aufnahme
        (Pre-Roll + TPL_LEN_MS ab Onset) einreihen. Non-blocking.
        """
        try:
            self._tpl_queue.put_nowait(blocks)
        except queue.Full:
            pass  # Kandidat verwerfen wenn der Worker nicht mitkommt

    def _tpl_worker(self):
        """Background-Thread: Impact klassifizieren, matchen, Template pflegen."""
        while True:
            blocks = self._tpl_queue.get()
            try:
                self._handle_impact(blocks)
            except Exception:
                pass  # Fehler im Hintergrund-Thread nie propagieren

    def _handle_impact(self, blocks):
        # 1) Nur bass-dominante Impulse (Trittschall) werden Templates.
        #    classify() liefert fuer genau diese Klasse NUISANCE mit
        #    Crest > 3 + Bass >= 50 % (noise_classifier.py Regel 2).
        label, conf, reason = nc.classify(blocks)
        if label != nc.NUISANCE:
            return
        fp = extract_fingerprint(blocks)
        raw = np.concatenate([np.asarray(b, dtype=np.float64) for b in blocks])

        match = self._db.find_best_match(fp, config.TPL_MATCH_THRESHOLD,
                                         only_type=FOOTSTEP_TYPE)
        if match is not None:
            pid = match["id"]
            self._db.update_usage(pid, 0.0)
            tw = self._db.load_timing_waveform(pid)
            # 2a) EMA-Drift: alle TPL_EMA_EVERY Impacts Template nachziehen
            cnt = self._tpl_seen.get(pid, 0) + 1
            self._tpl_seen[pid] = cnt
            if tw is not None and cnt % config.TPL_EMA_EVERY == 0:
                a = config.TPL_EMA_ALPHA
                old = tw["waveform"]
                new = -raw                          # Phasenumkehr wie beim Anlegen
                L = min(len(old), len(new))
                blended = (1.0 - a) * old[:L] + a * new[:L]
                self._db.save_timing_waveform(
                    pid, tw["timing_mean_ms"] or 0.0,
                    tw["timing_std_ms"] or 0.0, blended)
                tw = {"timing_mean_ms": tw["timing_mean_ms"],
                      "timing_std_ms": tw["timing_std_ms"],
                      "waveform": blended}
            # 2b) Predictor informieren (main.py verbindet den Callback)
            if tw is not None and self.on_footstep_matched:
                self.on_footstep_matched(pid, match["name"], match["score"],
                                         tw["timing_mean_ms"], tw["waveform"])
            return

        # 3) Kein Match: Kandidaten sammeln, erst nach TPL_NEW_MIN_IMPACTS
        #    UNTEREINANDER konsistenten Impulsen ein neues Muster anlegen —
        #    verhindert Einweg-Muster durch Tuerknall/Einzelstoss.
        self._tpl_pending.append((fp, raw))
        if len(self._tpl_pending) < config.TPL_NEW_MIN_IMPACTS:
            return
        recent = list(self._tpl_pending)[-config.TPL_NEW_MIN_IMPACTS:]
        fps = [r[0] for r in recent]
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                num = float(np.dot(fps[i], fps[j]))
                den = float(np.linalg.norm(fps[i]) * np.linalg.norm(fps[j])) + 1e-12
                if num / den < config.TPL_NEW_SELF_SIM:
                    return  # noch nicht konsistent genug
        # Template = phasenumgekehrter Mittelwert der Kandidaten (gleiche Laenge)
        L = min(len(r[1]) for r in recent)
        template = -np.mean(np.stack([r[1][:L] for r in recent]), axis=0)
        mean_fp = np.mean(np.stack(fps), axis=0)
        n = np.linalg.norm(mean_fp)
        if n > 1e-9:
            mean_fp = mean_fp / n
        name = f"Gang {datetime.now().strftime('%d.%m %H:%M')}"
        # Erweiterung #22: gain=1.0 direkt in DB-Spalte statt als .npy (None → gain-only)
        pid = self._db.save_pattern(name, mean_fp, None, 0.0,
                                    noise_type=FOOTSTEP_TYPE,
                                    confidence=round(conf, 3))
        self._db.save_timing_waveform(pid, 0.0, 0.0, template)
        self._tpl_pending.clear()
        if self.on_footstep_saved:
            self.on_footstep_saved(pid, name)

    def _fp_worker(self):
        """Background-Thread: berechnet Fingerprint und prüft Konvergenz."""
        while True:
            snapshot, weights, attenuation_db = self._fp_queue.get()
            try:
                fp = extract_fingerprint(snapshot)
                # BUG-10 fix: classify() AUSSERHALB des Locks, damit feed() im
                # Audio-Callback nicht auf den Lock warten muss (FFT-Latenz).
                label, conf, reason = nc.classify(snapshot)
                # BUG-09 fix: _check_convergence gibt Callback-Info zurück;
                # Callbacks werden NACH Lock-Freigabe ausgelöst.
                # Review 2026-07-17: _check_convergence lockt selbst
                # feingranular — DB-I/O laeuft NICHT mehr unter self._lock
                # (feed() im Audio-Callback wartete sonst auf SQLite/np.save).
                cb = self._check_convergence(fp, weights, attenuation_db,
                                             label, conf, reason)
                if cb:
                    cb_type, cb_args = cb
                    if cb_type == "protected" and self.on_signal_protected:
                        self.on_signal_protected(*cb_args)
                    elif cb_type == "matched" and self.on_pattern_matched:
                        self.on_pattern_matched(*cb_args)
                    elif cb_type == "saved" and self.on_pattern_saved:
                        self.on_pattern_saved(*cb_args)
            except Exception:
                pass  # Fehler im Hintergrund-Thread nie propagieren

    def try_match_and_load(self):
        """
        Einmalig nach Start — laedt passende Filtergewichte aus DB.
        Muss aus einem Hintergrund-Thread (NICHT Audio-Callback) aufgerufen werden.
        Setzt voraus, dass feed() bereits AUDIO_HISTORY_BLOCKS Bloecke gepuffert hat.
        BUG-02 fix: kein audio_block-Argument mehr; BUG-03 fix: Lock um _audio_buf-Zugriff.
        """
        # BUG-03 fix: _audio_buf unter Lock lesen
        with self._lock:
            if len(self._audio_buf) < AUDIO_HISTORY_BLOCKS:
                return None
            snapshot = list(self._audio_buf)

        label, conf, reason = nc.classify(snapshot)
        with self._lock:
            self._last_label, self._last_confidence, self._last_reason = label, conf, reason

        if label != nc.NUISANCE:
            if label in (nc.SPEECH, nc.MUSIC) and self.on_signal_protected:
                self.on_signal_protected(label, reason)
            return None

        fp = extract_fingerprint(snapshot)
        match = self._db.find_best_match(fp, MATCH_THRESHOLD, exclude_type=FOOTSTEP_TYPE)
        if match:
            with self._lock:
                self._current_id = match["id"]
                self._current_name = match["name"]
                self._current_score = match["score"]
            self._db.update_usage(match["id"], 0.0)
            if self.on_pattern_matched:
                self.on_pattern_matched(match["name"], match["score"])
            return match
        return None

    def try_early_match(self, audio_block=None):
        """
        Predictive ANC (2026-07-06): fruehes Matching nach nur
        EARLY_MATCH_BLOCKS (4) gepufferten Bloecken — statt der vollen
        AUDIO_HISTORY_BLOCKS wie bei try_match_and_load(). Ziel: bekannte
        Muster erkennen, waehrend der Hauptschall noch ankommt, damit
        anc_engine.preload_weights() die Gewichte SOFORT setzen kann.

        Muss aus einem Hintergrund-Thread aufgerufen werden — NIE aus dem
        Audio-Callback (FFT + SQLite-Zugriff). feed() befuellt den Puffer
        bereits aus dem Audio-Thread; audio_block ist optional und wird,
        falls uebergeben, nur dem Snapshot angehaengt (Puffer bleibt
        unveraendert).

        Rueckgabe: match-dict (id, name, score, weights) oder None.
        Feuert on_pattern_matched nur bei Score > EARLY_MATCH_THRESHOLD
        (0.92) — strenger als regulaer, weil die Datenbasis winzig ist.
        Keine Klassifikation hier (zu wenig Audio fuer classify()); der
        strenge Score ersetzt den Schutz, und try_match_and_load() prueft
        spaeter regulaer nach.
        """
        with self._lock:
            if self._early_match_done or self._current_id is not None:
                return None
            if len(self._audio_buf) < EARLY_MATCH_BLOCKS:
                return None
            snapshot = list(self._audio_buf)
        if audio_block is not None:
            snapshot.append(np.asarray(audio_block))

        try:
            fp = extract_fingerprint(snapshot)
            match = self._db.find_best_match(fp, EARLY_MATCH_THRESHOLD,
                                             exclude_type=FOOTSTEP_TYPE)
        except Exception:
            return None  # Fehler im Hintergrund-Thread nie propagieren
        if match is None:
            return None

        with self._lock:
            self._early_match_done = True
            self._current_id = match["id"]
            self._current_name = match["name"]
            self._current_score = match["score"]
        self._db.update_usage(match["id"], 0.0)
        if self.on_pattern_matched:
            self.on_pattern_matched(match["name"], match["score"])
        return match

    def reset(self):
        with self._lock:
            self._audio_buf.clear()
            self._stable_since = None
            self._current_id = None
            self._current_name = None
            self._current_score = 0.0
            self._early_match_done = False

    def get_current_pattern(self):
        with self._lock:
            return self._current_name, self._current_score

    def get_last_classification(self):
        with self._lock:
            return self._last_label, self._last_confidence, self._last_reason

    def _check_convergence(self, fingerprint, weights, attenuation_db,
                           label, conf, reason):
        """
        Wird NUR vom _fp_worker-Thread aufgerufen (einzelner Consumer —
        keine nebenlaeufigen Aufrufe dieser Methode).
        Lock-Disziplin (Review 2026-07-17): self._lock wird nur fuer die
        kurzen Zustands-Updates gehalten. Die DB-Zugriffe (SQLite-Commit +
        np.save, zusammen zig Millisekunden) laufen AUSSERHALB des Locks —
        vorher wartete feed() im Audio-Callback auf genau diesen Lock und
        der Audio-Thread blockierte auf Disk-I/O (hoerbarer Glitch bei
        jedem Pattern-Save).
        BUG-09 fix: feuert KEINE Callbacks direkt — gibt stattdessen
        (typ, args) zurück; Aufrufer feuert den Callback NACH Lock-Freigabe.
        BUG-10 fix: label/conf/reason werden vom Aufrufer (_fp_worker) AUSSERHALB
        des Locks vorberechnet — classify() läuft nicht mehr unter Lock.
        """
        with self._lock:
            if attenuation_db < CONVERGENCE_ATT_DB:
                self._stable_since = None
                return None
            now = datetime.now().timestamp()
            if self._stable_since is None:
                self._stable_since = now
                return None
            if now - self._stable_since < CONVERGENCE_SECS:
                return None
            self._stable_since = now
            self._last_label, self._last_confidence, self._last_reason = \
                label, conf, reason

        if label != nc.NUISANCE:
            if label in (nc.SPEECH, nc.MUSIC):
                return ("protected", (label, reason))
            return None

        # DB-Zugriffe OHNE self._lock (s. Docstring)
        match = self._db.find_best_match(fingerprint, MATCH_THRESHOLD,
                                         exclude_type=FOOTSTEP_TYPE)
        if match:
            self._db.update_usage(match["id"], attenuation_db)
            self._db.update_weights(match["id"], weights)
            with self._lock:
                if self._current_id != match["id"]:
                    self._current_id = match["id"]
                    self._current_name = match["name"]
                    self._current_score = match["score"]
                    return ("matched", (match["name"], match["score"]))
        else:
            name = f"Muster {datetime.now().strftime('%d.%m %H:%M')}"
            self._db.save_pattern(name, fingerprint, weights, attenuation_db,
                                  noise_type=nc.NUISANCE, confidence=round(conf, 3))
            with self._lock:
                self._current_name = name
                self._current_score = 1.0
            return ("saved", (name,))
        return None
