"""
Klassifiziert Audio-Segmente bevor sie in die Stoergeraeusch-Datenbank aufgenommen werden.
Konservativ: Im Zweifel wird NICHT unterdrueckt.
"""
import numpy as np
import config

NUISANCE  = "nuisance"   # Stoergeraeusch — sicher zum Unterdruecken
SPEECH    = "speech"     # Stimme erkannt — NICHT unterdruecken
MUSIC     = "music"      # Musik erkannt — NICHT unterdruecken
TRANSIENT = "transient"  # Kurzer Impuls — ignorieren
UNKNOWN   = "unknown"    # Unklar — NICHT unterdruecken


def classify(audio_blocks, sample_rate=None):
    """
    Analysiert eine Liste von Audio-Bloecken.
    Gibt (label, confidence, reason) zurueck.

    NUISANCE nur wenn ALLE Bedingungen erfuellt:
      - Bass-Energie dominiert (>60 % in 20-200 Hz)
      - Zeitlich stationaer (kein Sprach-Rhythmus, CV < 0.4)
      - Keine Sprach-Formanten-Variabilitaet (300-3000 Hz gleichmaessig)
      - Kein Breitband-Transienten
    """
    sr = sample_rate or config.SAMPLE_RATE

    if len(audio_blocks) < 4:
        return UNKNOWN, 0.0, "Zu wenig Bloecke"

    combined = np.concatenate(audio_blocks)
    n = len(combined)
    if n < 512:
        return UNKNOWN, 0.0, "Zu wenig Samples"

    # ── Spektrum ────────────────────────────────────────────────────
    win  = np.hanning(n)
    spec = np.abs(np.fft.rfft(combined * win)) ** 2
    freq = np.fft.rfftfreq(n, d=1.0 / sr)

    def band_power(lo, hi):
        return float(np.sum(spec[(freq >= lo) & (freq <= hi)])) + 1e-12

    total_p  = band_power(20, min(sr / 2, 8000))
    bass_p   = band_power(20, 200)
    low_bass_p = band_power(20, 80)   # Trittschall-Kernbereich
    speech_p = band_power(300, 3000)

    rms_dbfs = 20.0 * np.log10(max(float(np.sqrt(np.mean(combined ** 2))), 1e-10))

    bass_ratio   = bass_p   / total_p
    speech_ratio = speech_p / total_p

    # ── Spektrale Flachheit (Wiener Entropy) ────────────────────────
    # 0 = tonal/Sinus, 1 = weisses Rauschen
    s = spec[(freq >= 20) & (freq <= 3000)] + 1e-12
    flatness = float(np.exp(np.mean(np.log(s))) / np.mean(s))

    # ── Zeitliche RMS-Varianz (Sprach-Rhythmus ~2-8 Hz) ─────────────
    block_rms = np.array([float(np.sqrt(np.mean(b ** 2))) + 1e-10 for b in audio_blocks])

    # Crest-Faktor auf UNGEGLAETTETEM Block-RMS (Impuls-Schaerfe):
    # perkussive Impulse (Klopfen, Trittschall) erkennen
    peak  = float(np.max(block_rms))
    mean  = float(np.mean(block_rms))
    crest = peak / mean

    # Huellkurve ueber ~50 ms glaetten: ein 256-Sample-Block (5.8 ms) ist
    # KUERZER als eine Bass-Periode (60 Hz = 16.7 ms) — das Block-RMS
    # oszilliert deshalb innerhalb jeder Schwingung. Ungeglaettet zaehlte
    # das als riesige Modulations-Rate → stationaerer Maschinenbass
    # landete faelschlich bei MUSIC statt NUISANCE.
    smooth_n = max(1, int(round(0.05 * sr / config.BLOCK_SIZE)))
    if smooth_n > 1 and len(block_rms) >= smooth_n:
        env = np.convolve(block_rms, np.ones(smooth_n) / smooth_n, mode="valid")
    else:
        env = block_rms
    rms_cv = float(np.std(env) / np.mean(env))

    # Modulations-Rate: nur SIGNIFIKANTE Energie-Richtungswechsel
    # (>10 % des Mittels) pro Sekunde — numerisches Zittern zaehlt nicht.
    d   = np.diff(env)
    sig = np.abs(d) > 0.1 * float(np.mean(env))
    dirs = np.sign(d[sig])
    sign_changes = int(np.sum(np.diff(dirs) != 0)) if len(dirs) > 1 else 0
    blocks_per_sec = sr / config.BLOCK_SIZE
    mod_rate = sign_changes / max(len(audio_blocks) / blocks_per_sec, 0.1)

    # ── Sprach-Band-Variabilitaet ────────────────────────────────────
    seg_energies = []
    for blk in audio_blocks[-min(len(audio_blocks), 8):]:
        w2  = np.hanning(len(blk))
        s2  = np.abs(np.fft.rfft(blk * w2)) ** 2
        f2  = np.fft.rfftfreq(len(blk), d=1.0 / sr)
        seg_energies.append(float(np.sum(s2[(f2 >= 300) & (f2 <= 3000)])))
    speech_var = float(np.std(seg_energies) / (np.mean(seg_energies) + 1e-10))

    # ── Entscheidungslogik (konservativ: Ausschluss vor Einschluss) ──

    # 1. Stimme — sofortiger Ausschluss
    if speech_ratio > config.CLASSIFIER_MAX_SPEECH_RATIO:
        return SPEECH, float(speech_ratio), \
            f"Sprach-Energie {speech_ratio:.0%} > Schwelle {config.CLASSIFIER_MAX_SPEECH_RATIO:.0%}"

    # 2. Perkussiver Impuls (Tischklopfen, Trittschall) — MUSS vor den
    #    Rhythmus-/Modulations-Regeln stehen: Klopfen erzeugt hohe
    #    RMS-Varianz und Modulations-Rate und landete sonst faelschlich
    #    bei SPEECH (Regel 3) oder MUSIC (Regel 5). Sprach-Guard via
    #    speech_ratio; bass-dominante Impulse sind genau das Zielsignal
    #    des ANC (Trittschall) → NUISANCE, sonst TRANSIENT.
    if crest > 3.0 and speech_ratio < 0.15:
        if bass_ratio >= 0.5:
            return NUISANCE, round(min(crest / 6.0, 1.0), 3), \
                f"Bass-Impuls (Peak {crest:.1f}x Mittel, Bass {bass_ratio:.0%}) — Klopfen/Trittschall"
        return TRANSIENT, 0.6, \
            f"Impuls: Peak {crest:.1f}x Mittel, Bass nur {bass_ratio:.0%}"

    # 3. Rhythmische Energieschwankung = Sprach-Rhythmus
    if rms_cv > config.CLASSIFIER_MAX_RMS_VARIANCE:
        return SPEECH, float(rms_cv), \
            f"RMS-Varianz {rms_cv:.2f} > {config.CLASSIFIER_MAX_RMS_VARIANCE:.2f} (Sprache?)"

    # 4. Variables Sprach-Band mit nennenswerter Energie
    if speech_var > 0.8 and speech_ratio > 0.15:
        return SPEECH, float(speech_var), \
            f"Sprach-Band variabel ({speech_var:.2f}) bei {speech_ratio:.0%} Energie"

    # 5. Hohe Modulations-Rate = Musik oder Sprache
    if mod_rate > config.CLASSIFIER_MAX_MOD_RATE:
        return MUSIC, min(float(mod_rate / 10), 1.0), \
            f"Modulations-Rate {mod_rate:.1f} Hz > {config.CLASSIFIER_MAX_MOD_RATE} Hz"

    # 5b. Leiser Trittschall-Bass (2026-07-05): sehr leise Signale
    #     (< CLASSIFIER_QUIET_DBFS) werden vom breitbandigen Mikrofon-
    #     rauschen verduennt → bass_ratio faellt unter 0.60 und das Signal
    #     landete via Regel 6/7 bei MUSIC/UNKNOWN, obwohl die Nutz-Energie
    #     klar bei 20-80 Hz liegt. Gelockerte SNR-/Bass-Anforderung:
    #     bass_ratio >= 0.40 reicht, WENN der Bass selbst tieffrequent
    #     dominiert ist (20-80 Hz Anteil) und kein Sprach-Verdacht besteht.
    #     Muss VOR Regel 6 stehen (Flatness-Regel wuerde sonst greifen).
    if (rms_dbfs < config.CLASSIFIER_QUIET_DBFS
            and bass_ratio >= config.CLASSIFIER_QUIET_MIN_BASS_RATIO
            and low_bass_p / bass_p >= config.CLASSIFIER_QUIET_LOW_BASS_FRAC
            and speech_ratio < 0.10):
        confidence = round(min(bass_ratio / 0.6, 1.0) * 0.8, 3)
        return NUISANCE, confidence, \
            f"Leiser Tiefbass ({rms_dbfs:.0f} dBFS, Bass {bass_ratio:.0%}, " \
            f"20-80Hz {low_bass_p / bass_p:.0%}) — Trittschall"

    # 6. Breitband ohne Bass = Musik/Umgebung
    if flatness > 0.5 and bass_ratio < 0.5:
        return MUSIC, float(flatness), \
            f"Breitband (Flachheit {flatness:.2f}) ohne Bass-Dominanz"

    # 7. Bass zu schwach = nicht klar genug fuer ANC
    if bass_ratio < config.CLASSIFIER_MIN_BASS_RATIO:
        return UNKNOWN, float(bass_ratio), \
            f"Bass-Anteil {bass_ratio:.0%} < Mindest {config.CLASSIFIER_MIN_BASS_RATIO:.0%}"

    # 8. Immer noch zu variabel
    if rms_cv > 0.5:
        return UNKNOWN, float(1 - rms_cv), f"Signal instabil (CV {rms_cv:.2f})"

    # ── NUISANCE bestätigt ──────────────────────────────────────────
    confidence = float(
        0.4 * min(bass_ratio / config.CLASSIFIER_MIN_BASS_RATIO, 1.0) +
        0.3 * max(0.0, 1.0 - rms_cv / 0.5) +
        0.3 * max(0.0, 1.0 - speech_ratio / config.CLASSIFIER_MAX_SPEECH_RATIO)
    )
    return NUISANCE, round(confidence, 3), \
        f"Bass {bass_ratio:.0%}, Sprach-E {speech_ratio:.0%}, CV={rms_cv:.2f}, Flat={flatness:.2f}"


def label_de(label):
    return {
        NUISANCE:  "Stoergeraeusch",
        SPEECH:    "Stimme (geschuetzt)",
        MUSIC:     "Musik (geschuetzt)",
        TRANSIENT: "Impuls (ignoriert)",
        UNKNOWN:   "Unbekannt (vorsichtig)",
    }.get(label, label)
