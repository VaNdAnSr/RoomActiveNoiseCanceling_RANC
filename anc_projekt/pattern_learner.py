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
                with self._lock:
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
        match = self._db.find_best_match(fp, MATCH_THRESHOLD)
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
            match = self._db.find_best_match(fp, EARLY_MATCH_THRESHOLD)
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
        Muss unter self._lock aufgerufen werden.
        BUG-09 fix: feuert KEINE Callbacks direkt — gibt stattdessen
        (typ, args) zurück; Aufrufer feuert den Callback NACH Lock-Freigabe.
        BUG-10 fix: label/conf/reason werden vom Aufrufer (_fp_worker) AUSSERHALB
        des Locks vorberechnet — classify() läuft nicht mehr unter Lock.
        """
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

        self._last_label, self._last_confidence, self._last_reason = label, conf, reason

        if label != nc.NUISANCE:
            if label in (nc.SPEECH, nc.MUSIC):
                return ("protected", (label, reason))
            return None

        match = self._db.find_best_match(fingerprint, MATCH_THRESHOLD)
        if match:
            self._db.update_usage(match["id"], attenuation_db)
            self._db.update_weights(match["id"], weights)
            if self._current_id != match["id"]:
                self._current_id = match["id"]
                self._current_name = match["name"]
                self._current_score = match["score"]
                return ("matched", (match["name"], match["score"]))
        else:
            name = f"Muster {datetime.now().strftime('%d.%m %H:%M')}"
            self._db.save_pattern(name, fingerprint, weights, attenuation_db,
                                  noise_type=nc.NUISANCE, confidence=round(conf, 3))
            self._current_name = name
            self._current_score = 1.0
            return ("saved", (name,))
        return None
