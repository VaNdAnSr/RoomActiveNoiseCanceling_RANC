"""
dashboard.py — Langzeit-Wirksamkeits-Dashboard für RANC (Feature #19)

Liest anc_log.csv und ranc_events.csv und zeigt drei Zeitreihen-Panels:
  Panel 1: Trittschall-Ereignisse pro Minute (IMPACT-Häufigkeit + Pegel-Farbe)
  Panel 2: Filter-Konvergenz (attenuation_db-Proxy aus anc_log.csv)
  Panel 3: System-Ereignisse (PATTERN_MATCH, NOTCH_*, ANC_START/STOP)

Wird als eigenständiger Prozess aus main.py gestartet (subprocess).
Keine Abhängigkeiten außer matplotlib + csv + datetime (Standard-Bibliothek).
"""

import csv
import os
import sys
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches
import numpy as np

# ── Pfad-Auflösung: dashboard.py liegt neben config.py ───────────────────────
_DIR = os.path.dirname(os.path.abspath(__file__))

# Versuche config.py zu importieren; Fallback auf hartcodierte Pfade
try:
    sys.path.insert(0, _DIR)
    import config as _cfg
    LOG_FILE    = _cfg.LOG_FILE
    EVENTS_FILE = _cfg.EVENTS_FILE
except Exception:
    LOG_FILE    = os.path.join(_DIR, "anc_log.csv")
    EVENTS_FILE = os.path.join(_DIR, "ranc_events.csv")

# ── Konvergenz-Schwelle (identisch mit main.py) ───────────────────────────────
CONVERGENCE_THRESH = 8.0   # attenuation_db ab hier gilt als "konvergiert"


# ── CSV-Lader ──────────────────────────────────────────────────────────────────

def _parse_ts(s):
    """ISO-Timestamp parsen; gibt None zurück wenn das Format nicht passt."""
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f",
                "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except ValueError:
            continue
    return None


def load_log(path):
    """
    Liest anc_log.csv.
    Gibt (timestamps, attenuation_values, events_delta_values) als Listen zurück.
    Bei fehlendem/leerem File: leere Listen + Warnmeldung.
    """
    timestamps, attenuation, events_delta = [], [], []
    if not os.path.isfile(path):
        print(f"[Dashboard] Warnung: Protokolldatei nicht gefunden: {path}")
        return timestamps, attenuation, events_delta

    try:
        with open(path, newline="", encoding="utf-8") as f:
            # Kommentarzeilen überspringen (beginnen mit #)
            lines = [l for l in f if not l.startswith("#")]
        reader = csv.DictReader(lines)
        for row in reader:
            ts = _parse_ts(row.get("timestamp", ""))
            if ts is None:
                continue
            try:
                att = float(row.get("attenuation_db", 0))
            except (ValueError, TypeError):
                att = 0.0
            try:
                evd = int(row.get("events_delta", 0))
            except (ValueError, TypeError):
                evd = 0
            timestamps.append(ts)
            attenuation.append(att)
            events_delta.append(evd)
    except Exception as e:
        print(f"[Dashboard] Fehler beim Lesen von {path}: {e}")

    return timestamps, attenuation, events_delta


def load_events(path):
    """
    Liest ranc_events.csv.
    Gibt eine Liste von Dicts zurück:
      {'ts': datetime, 'event': str, 'pegel_dbfs': float|None, ...}
    """
    rows = []
    if not os.path.isfile(path):
        print(f"[Dashboard] Warnung: Ereignisdatei nicht gefunden: {path}")
        return rows

    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts = _parse_ts(row.get("timestamp", ""))
                if ts is None:
                    continue
                try:
                    pegel = float(row["pegel_dbfs"]) if row.get("pegel_dbfs", "").strip() else None
                except (ValueError, TypeError):
                    pegel = None
                rows.append({
                    "ts":          ts,
                    "event":       row.get("event", "").strip().upper(),
                    "freq_hz":     row.get("freq_hz", "").strip(),
                    "pegel_dbfs":  pegel,
                    "quelle":      row.get("quelle", "").strip(),
                    "pattern_id":  row.get("pattern_id", "").strip(),
                    "muster_name": row.get("muster_name", "").strip(),
                    "wert_ms":     row.get("wert_ms", "").strip(),
                    "extra":       row.get("extra", "").strip(),
                })
    except Exception as e:
        print(f"[Dashboard] Fehler beim Lesen von {path}: {e}")

    return rows


# ── X-Achsen-Formatierung ─────────────────────────────────────────────────────

def _make_time_formatter(all_timestamps):
    """
    Wählt das passende Datums-Format je nach Zeitspanne:
      - Alles am gleichen Tag → HH:MM
      - Mehrere Tage          → DD.MM HH:MM
    Gibt (DateFormatter, AutoDateLocator) zurück.
    """
    if not all_timestamps:
        return mdates.DateFormatter("%H:%M"), mdates.AutoDateLocator()
    dates = sorted(all_timestamps)
    span = dates[-1] - dates[0]
    if span <= timedelta(days=1) and dates[0].date() == dates[-1].date():
        fmt = "%H:%M"
        loc = mdates.HourLocator(interval=1)
    else:
        fmt = "%d.%m %H:%M"
        loc = mdates.HourLocator(interval=3)
    return mdates.DateFormatter(fmt), loc


# ── IMPACT-Aggregation: Ereignisse pro Minute ──────────────────────────────────

def _aggregate_impacts_per_minute(event_rows):
    """
    Aggregiert IMPACT-Ereignisse auf Minuten-Bins.
    Gibt (bin_timestamps, counts, mean_pegel_per_bin) zurück.
    bin_timestamps ist die Mitte des jeweiligen 60-s-Fensters.
    mean_pegel_per_bin: mittlerer pegel_dbfs oder None wenn nicht verfügbar.
    """
    impacts = [r for r in event_rows if r["event"] == "IMPACT"]
    if not impacts:
        return [], [], []

    # Frühesten/spätesten Zeitpunkt bestimmen
    ts_list = [r["ts"] for r in impacts]
    t_min = min(ts_list)
    t_max = max(ts_list)

    # Minuten-Bins anlegen
    t_start = t_min.replace(second=0, microsecond=0)
    t_end   = t_max.replace(second=0, microsecond=0) + timedelta(minutes=1)
    bins = {}
    t = t_start
    while t <= t_end:
        bins[t] = {"count": 0, "pegels": []}
        t += timedelta(minutes=1)

    for r in impacts:
        bin_key = r["ts"].replace(second=0, microsecond=0)
        if bin_key not in bins:
            bins[bin_key] = {"count": 0, "pegels": []}
        bins[bin_key]["count"] += 1
        if r["pegel_dbfs"] is not None:
            bins[bin_key]["pegels"].append(r["pegel_dbfs"])

    sorted_bins = sorted(bins.items())
    bin_ts    = [k + timedelta(seconds=30) for k, _ in sorted_bins]   # Bin-Mitte
    counts    = [v["count"] for _, v in sorted_bins]
    mean_pegel = [
        float(np.mean(v["pegels"])) if v["pegels"] else None
        for _, v in sorted_bins
    ]
    return bin_ts, counts, mean_pegel


# ── Pegel → Farbe (hellblau = leise, dunkelrot = laut) ───────────────────────

def _pegel_to_color(pegel_dbfs, vmin=-70.0, vmax=-30.0):
    """
    Normiert pegel_dbfs auf [0, 1] und mappt auf eine Blau→Rot-Farbskala.
    Gibt einen matplotlib-Farbstring zurück.
    """
    if pegel_dbfs is None:
        return "#5599cc"   # Standard-Blau wenn kein Pegel vorhanden
    t = max(0.0, min(1.0, (pegel_dbfs - vmin) / (vmax - vmin)))
    # Hellblau (#55aaee) → Dunkelrot (#cc2222)
    r = 0.33 + t * (0.80 - 0.33)
    g = 0.67 - t * (0.67 - 0.13)
    b = 0.93 - t * (0.93 - 0.13)
    return (r, g, b)


# ── Hauptfunktion ─────────────────────────────────────────────────────────────

def build_dashboard():
    """Baut das Dashboard und zeigt es an (blockierend)."""

    # ── Daten laden ───────────────────────────────────────────────────────────
    log_ts, log_att, log_evd = load_log(LOG_FILE)
    event_rows = load_events(EVENTS_FILE)

    # Alle Zeitstempel für X-Achsen-Format
    all_ts = log_ts + [r["ts"] for r in event_rows]
    date_fmt, date_loc = _make_time_formatter(all_ts)

    # IMPACT-Aggregation
    imp_bins, imp_counts, imp_pegel = _aggregate_impacts_per_minute(event_rows)

    # Matplotlib-Datumsformat: datetime → float
    log_mpl    = [mdates.date2num(t) for t in log_ts]    if log_ts    else []
    imp_mpl    = [mdates.date2num(t) for t in imp_bins]  if imp_bins  else []

    # ── Figure-Grundlayout ────────────────────────────────────────────────────
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1,
        figsize=(14, 9),
        sharex=False,          # jeder Subplot hat eigene X-Achse (unterschiedliche Datendichte)
        facecolor="#0d0d12",
    )
    fig.suptitle("RANC — Langzeit-Wirksamkeits-Dashboard",
                 color="#c0c0d8", fontsize=13, fontweight="bold", y=0.98)

    _style_axes = {
        "facecolor":        "#0d0d18",
        "tick_color":       "#505068",
        "label_color":      "#707088",
        "grid_color":       "#1a1a2a",
        "spine_color":      "#22223a",
        "title_color":      "#9090b0",
    }

    def _style_ax(ax, title):
        ax.set_facecolor(_style_axes["facecolor"])
        ax.set_title(title, color=_style_axes["title_color"],
                     fontsize=9, loc="left", pad=4)
        ax.tick_params(colors=_style_axes["tick_color"], labelsize=7)
        ax.grid(True, color=_style_axes["grid_color"], linewidth=0.5, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color(_style_axes["spine_color"])
        ax.xaxis.set_major_formatter(date_fmt)
        ax.xaxis.set_major_locator(date_loc)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right",
                 color=_style_axes["tick_color"])

    # ── Panel 1: Trittschall-Ereignisse / Minute ──────────────────────────────
    _style_ax(ax1, "Trittschall-Ereignisse / Minute")

    if imp_bins:
        bar_colors = [_pegel_to_color(p) for p in imp_pegel]
        ax1.bar(imp_mpl, imp_counts, width=1.0 / 24 / 60 * 0.9,   # ~54 s Breite in Tages-Einheiten
                color=bar_colors, align="center")
        ax1.set_ylabel("Impacts/min", color=_style_axes["label_color"],
                       fontsize=7, labelpad=4)
        ax1.yaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=5))
        ax1.yaxis.set_tick_params(labelcolor=_style_axes["tick_color"])
        # Legende für Farbskala
        leise_patch  = mpatches.Patch(color=_pegel_to_color(-70), label="leise (–70 dBFS)")
        laut_patch   = mpatches.Patch(color=_pegel_to_color(-30), label="laut  (–30 dBFS)")
        ax1.legend(handles=[leise_patch, laut_patch], fontsize=6,
                   facecolor="#13131c", edgecolor="#22223a",
                   labelcolor="#8080a0", loc="upper right")
    else:
        ax1.text(0.5, 0.5, "Keine IMPACT-Ereignisse in ranc_events.csv",
                 transform=ax1.transAxes, ha="center", va="center",
                 color="#505070", fontsize=9)

    ax1.set_xlim(_xlim(imp_mpl or log_mpl))

    # ── Panel 2: Filter-Konvergenz ────────────────────────────────────────────
    _style_ax(ax2, "Filter-Konvergenz  (Proxy 0–30, kein kalibrierter dB-Wert)")

    if log_ts:
        att_arr = np.array(log_att, dtype=float)
        log_mpl_arr = np.array(log_mpl)

        # Grüner Hintergrundbereich ab Schwelle
        ax2.axhspan(CONVERGENCE_THRESH, 32, color="#002a10", alpha=0.4, zorder=0)
        ax2.axhline(CONVERGENCE_THRESH, color="#00553a", linewidth=0.8,
                    linestyle="--", alpha=0.8, label=f"Schwelle {CONVERGENCE_THRESH:.0f}")

        # Linie: hell-grün über Schwelle, dunkel-grün darunter
        for i in range(1, len(log_mpl_arr)):
            seg_x = [log_mpl_arr[i - 1], log_mpl_arr[i]]
            seg_y = [att_arr[i - 1], att_arr[i]]
            farbe = "#00e872" if att_arr[i] >= CONVERGENCE_THRESH else "#1a6632"
            ax2.plot(seg_x, seg_y, color=farbe, linewidth=1.2)

        ax2.set_ylabel("Konvergenz-Proxy", color=_style_axes["label_color"],
                       fontsize=7, labelpad=4)
        ax2.set_ylim(-1, 33)
        ax2.yaxis.set_tick_params(labelcolor=_style_axes["tick_color"])
        ax2.legend(fontsize=6, facecolor="#13131c", edgecolor="#22223a",
                   labelcolor="#8080a0", loc="upper right")
    else:
        ax2.text(0.5, 0.5, "Keine Daten in anc_log.csv",
                 transform=ax2.transAxes, ha="center", va="center",
                 color="#505070", fontsize=9)

    ax2.set_xlim(_xlim(log_mpl or imp_mpl))

    # ── Panel 3: System-Ereignisse ────────────────────────────────────────────
    _style_ax(ax3, "System-Ereignisse")

    # Gemeinsamer X-Bereich: alle Zeitstempel zusammenführen
    all_mpl = sorted(log_mpl + imp_mpl)
    ax3.set_xlim(_xlim(all_mpl))
    ax3.set_ylim(-0.5, 3.5)
    ax3.set_yticks([0, 1, 2, 3])
    ax3.set_yticklabels(["ANC Start/Stop", "Notch", "Pattern Match", "IMPACT"],
                         color=_style_axes["tick_color"], fontsize=6)

    legend_handles = []

    for r in event_rows:
        t_mpl = mdates.date2num(r["ts"])
        ev    = r["event"]

        if ev == "ANC_START":
            ax3.axvline(t_mpl, color="#00cc55", linewidth=1.2, alpha=0.8, zorder=3)
        elif ev == "ANC_STOP":
            ax3.axvline(t_mpl, color="#cc3333", linewidth=1.2, alpha=0.8, zorder=3)
        elif ev == "PATTERN_MATCH":
            ax3.scatter([t_mpl], [2], marker="o", color="#00e872",
                        s=30, zorder=4, alpha=0.85)
        elif ev in ("NOTCH_ADD",):
            ax3.scatter([t_mpl], [1], marker="^", color="#44aaff",
                        s=25, zorder=4, alpha=0.85)
        elif ev in ("NOTCH_REMOVE",):
            ax3.scatter([t_mpl], [1], marker="v", color="#ff8844",
                        s=25, zorder=4, alpha=0.85)
        elif ev == "IMPACT":
            # IMPACT auch in Panel 3 als kleine graue Punkte (Kontext)
            ax3.scatter([t_mpl], [3], marker="|", color="#404060",
                        s=12, zorder=2, alpha=0.5)
        elif ev == "BAND_CHANGE":
            ax3.axvline(t_mpl, color="#886600", linewidth=0.8,
                        linestyle=":", alpha=0.6, zorder=2)

    # Legende für Panel 3 manuell zusammenstellen
    legend_handles = [
        mpatches.Patch(color="#00cc55",   label="ANC Start"),
        mpatches.Patch(color="#cc3333",   label="ANC Stop"),
        plt.Line2D([0], [0], marker="o",  color="none", markerfacecolor="#00e872",
                   markersize=5,          label="Pattern Match"),
        plt.Line2D([0], [0], marker="^",  color="none", markerfacecolor="#44aaff",
                   markersize=5,          label="Notch hinzugefügt"),
        plt.Line2D([0], [0], marker="v",  color="none", markerfacecolor="#ff8844",
                   markersize=5,          label="Notch entfernt"),
    ]
    if legend_handles:
        ax3.legend(handles=legend_handles, fontsize=6, ncol=3,
                   facecolor="#13131c", edgecolor="#22223a",
                   labelcolor="#8080a0", loc="upper right")

    # ── Gemeinsame X-Achse: Hinweis nur auf unterem Panel ────────────────────
    ax3.set_xlabel("Zeit", color=_style_axes["label_color"], fontsize=7)

    # ── Layout und Anzeige ────────────────────────────────────────────────────
    fig.patch.set_facecolor("#0d0d12")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.subplots_adjust(hspace=0.45)

    # Datei-Pfad als Untertitel (hilfreich beim Debuggen)
    fig.text(0.01, 0.005,
             f"Daten: {LOG_FILE}  |  {EVENTS_FILE}",
             color="#303048", fontsize=5, va="bottom")

    plt.show()


def _xlim(mpl_times):
    """
    Gibt sinnvolle X-Grenzen für einen Achsenbereich zurück.
    Fügt je 2 Minuten Puffer links und rechts hinzu.
    """
    if not mpl_times:
        # Kein Datum → letzte 60 Minuten als Fallback
        now = mdates.date2num(datetime.now())
        return (now - 1 / 24, now + 0.01)
    lo = min(mpl_times)
    hi = max(mpl_times)
    pad = max((hi - lo) * 0.02, 1 / 24 / 60 * 2)   # mindestens 2 Minuten
    return (lo - pad, hi + pad)


# ── Einstiegspunkt ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    build_dashboard()
