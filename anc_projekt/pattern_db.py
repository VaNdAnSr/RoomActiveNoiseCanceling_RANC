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
        for col, defn in [
            ("noise_type", "TEXT"),
            ("confidence", "REAL NOT NULL DEFAULT 0.0"),
            # Erweiterung #16 — Praediktiver Schritt-ANC:
            ("timing_mean_ms", "REAL"),      # mittlerer Schrittabstand
            ("timing_std_ms",  "REAL"),      # Streuung des Schrittabstands
            ("waveform_len",   "INTEGER"),   # Template-Laenge in Samples
            ("waveform_file",  "TEXT"),      # .npy-Pfad des Waveform-Templates
            # Erweiterung #22 — Pattern-DB Cleanup:
            # gain direkt in der DB statt als single-float .npy-Datei.
            # Alte weight_file-Eintraege (Footstep-Muster mit np.array([1.0]))
            # werden nicht migriert, aber auch nicht mehr neu geschrieben.
            ("gain",           "REAL DEFAULT 1.0"),
        ]:
            try:
                self._conn.execute(f"ALTER TABLE patterns ADD COLUMN {col} {defn}")
            except sqlite3.OperationalError:
                pass  # column already exists
        self._conn.commit()

    def save_pattern(self, name, fingerprint, weights, attenuation_db,
                     noise_type=None, confidence=0.0):
        """
        weights=None oder ein 1-Element-Array -> kein .npy-File, gain in DB-Spalte.
        Vollstaendige Filter-Gewicht-Arrays werden weiterhin als .npy gespeichert.
        (Erweiterung #22: beseitigt .npy-Overhead fuer reine Gain-Skalare.)
        """
        ts = int(datetime.now().timestamp() * 1000)
        gain_only = (weights is None or
                     (hasattr(weights, "__len__") and len(weights) <= 1))
        if gain_only:
            # Gain-only: Skalar in DB, kein .npy schreiben
            gain_val = float(weights[0]) if (weights is not None and len(weights)) else 1.0
            weight_file = ""
        else:
            gain_val = 1.0
            weight_file = os.path.join(WEIGHTS_DIR, f"pattern_{ts}.npy")
            np.save(weight_file, weights.astype(np.float64))
        with self._lock:
            cur = self._conn.execute(
                """INSERT INTO patterns
                   (name, fingerprint, weight_file, created_at, avg_attenuation,
                    noise_type, confidence, gain)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (name, json.dumps(fingerprint.tolist()), weight_file,
                 datetime.now().isoformat(timespec="seconds"), round(attenuation_db, 2),
                 noise_type, round(confidence, 3), round(gain_val, 6))
            )
            self._conn.commit()
            return cur.lastrowid

    def find_best_match(self, fingerprint, threshold=0.85,
                        only_type=None, exclude_type=None):
        """
        only_type:    nur Muster dieses noise_type vergleichen (z.B. Footsteps).
        exclude_type: Muster dieses noise_type ueberspringen (z.B. Footsteps
                      aus dem regulaeren Stationaer-Matching heraushalten —
                      deren weight_file enthaelt nur einen Platzhalter-Gain).
        Beide None -> bisheriges Verhalten (alle Muster).
        """
        query = "SELECT id, name, fingerprint, weight_file, noise_type, gain FROM patterns"
        params = ()
        if only_type is not None:
            query += " WHERE noise_type = ?"
            params = (only_type,)
        elif exclude_type is not None:
            query += " WHERE noise_type IS NULL OR noise_type != ?"
            params = (exclude_type,)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()

        best_score, best_row = 0.0, None
        for row in rows:
            score = _cosine_sim(fingerprint, np.array(json.loads(row["fingerprint"])))
            if score > best_score:
                best_score, best_row = score, row

        if best_row is None or best_score < threshold:
            return None
        # Weights laden: volles .npy-Array (NUISANCE-Filter) oder gain-Fallback
        wf = best_row["weight_file"] or ""
        if wf:
            try:
                weights = np.load(wf)
            except (FileNotFoundError, ValueError):
                # Datei fehlt → gain aus DB-Spalte verwenden (rueckwaertskompatibel)
                weights = np.array([float(best_row["gain"] or 1.0)])
        else:
            # Gain-only Muster (Erweiterung #22): kein .npy vorhanden
            weights = np.array([float(best_row["gain"] or 1.0)])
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
            if row and row["weight_file"]:
                np.save(row["weight_file"], weights.astype(np.float64))

    # ── Erweiterung #22: Gain-Spalte (ersetzt single-float .npy) ────────────

    def get_gain(self, pattern_id) -> float:
        """Gain-Skalar direkt aus der DB-Spalte (default 1.0)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT gain FROM patterns WHERE id = ?", (pattern_id,)
            ).fetchone()
        return float(row["gain"] or 1.0) if row else 1.0

    def update_gain(self, pattern_id, gain: float):
        """Gain-Skalar direkt in der DB-Spalte aktualisieren (kein .npy)."""
        with self._lock:
            self._conn.execute(
                "UPDATE patterns SET gain = ? WHERE id = ?",
                (round(float(gain), 6), pattern_id)
            )
            self._conn.commit()

    # ── Erweiterung #16: Timing-Statistik + Waveform-Template ──────────────

    def save_timing_waveform(self, pattern_id, mean_ms, std_ms, waveform_array):
        """
        Waveform-Template als separates .npy speichern (NICHT im weight_file —
        update_weights() wuerde es sonst mit dem Gain-Array ueberschreiben)
        und Timing-Spalten setzen. Idempotent: ueberschreibt Bestehendes.
        Rueckgabe: True bei Erfolg.
        """
        wf = np.asarray(waveform_array, dtype=np.float64).ravel()
        with self._lock:
            row = self._conn.execute(
                "SELECT waveform_file FROM patterns WHERE id = ?", (pattern_id,)
            ).fetchone()
            if row is None:
                return False
            wf_file = row["waveform_file"] or os.path.join(
                WEIGHTS_DIR, f"waveform_{pattern_id}.npy")
            np.save(wf_file, wf)
            self._conn.execute(
                """UPDATE patterns SET timing_mean_ms = ?, timing_std_ms = ?,
                   waveform_len = ?, waveform_file = ? WHERE id = ?""",
                (round(float(mean_ms), 1), round(float(std_ms), 1),
                 int(len(wf)), wf_file, pattern_id)
            )
            self._conn.commit()
        return True

    def update_timing(self, pattern_id, mean_ms, std_ms):
        """Nur die Timing-Statistik aktualisieren (Waveform unangetastet)."""
        with self._lock:
            self._conn.execute(
                "UPDATE patterns SET timing_mean_ms = ?, timing_std_ms = ? WHERE id = ?",
                (round(float(mean_ms), 1), round(float(std_ms), 1), pattern_id)
            )
            self._conn.commit()

    def load_timing_waveform(self, pattern_id):
        """
        Rueckgabe: {"timing_mean_ms", "timing_std_ms", "waveform"} oder None
        (kein Eintrag / keine Waveform / Datei fehlt).
        """
        with self._lock:
            row = self._conn.execute(
                """SELECT timing_mean_ms, timing_std_ms, waveform_file
                   FROM patterns WHERE id = ?""", (pattern_id,)
            ).fetchone()
        if row is None or not row["waveform_file"]:
            return None
        try:
            wf = np.load(row["waveform_file"])
        except (FileNotFoundError, ValueError):
            return None
        return {"timing_mean_ms": row["timing_mean_ms"],
                "timing_std_ms":  row["timing_std_ms"],
                "waveform":       wf}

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
                "SELECT weight_file, waveform_file FROM patterns WHERE id = ?",
                (pattern_id,)
            ).fetchone()
            if row:
                for f in (row["weight_file"], row["waveform_file"]):
                    if f:
                        try:
                            os.remove(f)
                        except FileNotFoundError:
                            pass
            self._conn.execute("DELETE FROM patterns WHERE id = ?", (pattern_id,))
            self._conn.commit()

    def close(self):
        self._conn.close()
