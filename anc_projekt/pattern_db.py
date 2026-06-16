import sqlite3
import json
import os
import threading
from datetime import datetime

import numpy as np

import config

# BUG-01 fix: absolute paths relative to this source file (not CWD)
_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(_DIR, "noise_patterns.db")
WEIGHTS_DIR = os.path.join(_DIR, "noise_db", "weights")


def extract_fingerprint(audio_blocks, sample_rate=None):
    """
    Normierter 15-dim Fingerabdruck: 5 Bandenergien + 5 Top-Freq-Positionen + 5 Top-Amplituden.
    audio_blocks: Liste von numpy-Arrays (letzte N Bloecke).
    """
    sr = sample_rate or config.SAMPLE_RATE
    combined = np.concatenate(audio_blocks) if len(audio_blocks) > 1 else audio_blocks[0]
    n = len(combined)
    if n < 64:
        return np.zeros(15)

    win = np.hanning(n)
    spectrum = np.abs(np.fft.rfft(combined * win))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)

    edges = np.linspace(config.FREQ_LOW, config.FREQ_HIGH, 6)
    band_energies = []
    for i in range(5):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        band_energies.append(float(np.sum(spectrum[mask] ** 2)))

    band_mask = (freqs >= config.FREQ_LOW) & (freqs <= config.FREQ_HIGH)
    band_spec = spectrum.copy()
    band_spec[~band_mask] = 0.0
    top_idx = np.argsort(band_spec)[-5:][::-1]
    top_freqs = (freqs[top_idx] / max(config.FREQ_HIGH, 1.0)).tolist()
    top_amps = band_spec[top_idx].tolist()

    fp = np.array(band_energies + top_freqs + top_amps, dtype=np.float64)
    norm = np.linalg.norm(fp)
    return fp / norm if norm > 1e-9 else fp


def _cosine_sim(a, b):
    if len(a) != len(b):
        return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class PatternDB:
    def __init__(self):
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(DB_FILE, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        # WAL-Modus: erlaubt gleichzeitige Lese- und Schreibzugriffe ohne Blockierung
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS patterns (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                name            TEXT    NOT NULL,
                fingerprint     TEXT    NOT NULL,
                weight_file     TEXT    NOT NULL,
                created_at      TEXT    NOT NULL,
                last_used       TEXT,
                match_count     INTEGER NOT NULL DEFAULT 0,
                avg_attenuation REAL    NOT NULL DEFAULT 0.0,
                noise_type      TEXT,
                confidence      REAL    NOT NULL DEFAULT 0.0
            )
        """)
        # Migration: add columns to existing DBs that lack them
        for col, defn in [("noise_type", "TEXT"), ("confidence", "REAL NOT NULL DEFAULT 0.0")]:
            try:
                self._conn.execute(f"ALTER TABLE patterns ADD COLUMN {col} {defn}")
            except sqlite3.OperationalError:
                pass  # column already exists
        self._conn.commit()

    def save_pattern(self, name, fingerprint, weights, attenuation_db,
                     noise_type=None, confidence=0.0):
        ts = int(datetime.now().timestamp() * 1000)
        weight_file = os.path.join(WEIGHTS_DIR, f"pattern_{ts}.npy")
        np.save(weight_file, weights.astype(np.float64))
        with self._lock:
            self._conn.execute(
                """INSERT INTO patterns
                   (name, fingerprint, weight_file, created_at, avg_attenuation,
                    noise_type, confidence)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (name, json.dumps(fingerprint.tolist()), weight_file,
                 datetime.now().isoformat(timespec="seconds"), round(attenuation_db, 2),
                 noise_type, round(confidence, 3))
            )
            self._conn.commit()

    def find_best_match(self, fingerprint, threshold=0.85):
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, fingerprint, weight_file FROM patterns"
            ).fetchall()

        best_score, best_row = 0.0, None
        for row in rows:
            score = _cosine_sim(fingerprint, np.array(json.loads(row["fingerprint"])))
            if score > best_score:
                best_score, best_row = score, row

        if best_row is None or best_score < threshold:
            return None
        try:
            weights = np.load(best_row["weight_file"])
        except (FileNotFoundError, ValueError):
            return None
        return {"id": best_row["id"], "name": best_row["name"],
                "score": round(best_score, 3), "weights": weights}

    def update_usage(self, pattern_id, attenuation_db):
        with self._lock:
            row = self._conn.execute(
                "SELECT match_count, avg_attenuation FROM patterns WHERE id = ?",
                (pattern_id,)
            ).fetchone()
            if row is None:
                return
            n = row["match_count"]
            new_avg = (row["avg_attenuation"] * n + attenuation_db) / (n + 1)
            self._conn.execute(
                """UPDATE patterns SET last_used = ?, match_count = match_count + 1,
                   avg_attenuation = ? WHERE id = ?""",
                (datetime.now().isoformat(timespec="seconds"), round(new_avg, 2), pattern_id)
            )
            self._conn.commit()

    def update_weights(self, pattern_id, weights):
        with self._lock:
            row = self._conn.execute(
                "SELECT weight_file FROM patterns WHERE id = ?", (pattern_id,)
            ).fetchone()
            if row:
                np.save(row["weight_file"], weights.astype(np.float64))

    def list_patterns(self):
        with self._lock:
            return [dict(r) for r in self._conn.execute(
                """SELECT id, name, created_at, last_used, match_count, avg_attenuation,
                          noise_type, confidence
                   FROM patterns ORDER BY match_count DESC"""
            ).fetchall()]

    def rename_pattern(self, pattern_id, new_name):
        with self._lock:
            self._conn.execute(
                "UPDATE patterns SET name = ? WHERE id = ?", (new_name, pattern_id)
            )
            self._conn.commit()

    def delete_pattern(self, pattern_id):
        with self._lock:
            row = self._conn.execute(
                "SELECT weight_file FROM patterns WHERE id = ?", (pattern_id,)
            ).fetchone()
            if row:
                try:
                    os.remove(row["weight_file"])
                except FileNotFoundError:
                    pass
            self._conn.execute("DELETE FROM patterns WHERE id = ?", (pattern_id,))
            self._conn.commit()

    def close(self):
        self._conn.close()
