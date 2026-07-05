import threading
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

import config


# FFT-Fenster fuer die Spektrum-Anzeige (2026-07-05): frueher wurde ueber
# einen einzelnen Block ge-FFT-et — bei BLOCK_SIZE=64 waere die Aufloesung
# 689 Hz/Bin und der 20-200-Hz-Bereich unsichtbar. Stattdessen sammelt der
# Visualizer die letzten _FFT_N Samples (4096 ≈ 93 ms → 10.8 Hz/Bin).
_FFT_N = 4096


class Visualizer:
    def __init__(self):
        self._lock = threading.Lock()
        self._input_block = np.zeros(_FFT_N)
        self._output_block = np.zeros(_FFT_N)
        self._latency_ms = 0.0
        self._attenuation_db = 0.0
        self._thread = None
        self._running = False

    def update_data(self, input_block, output_block, latency_ms=0.0, attenuation_db=0.0):
        ib = np.asarray(input_block, dtype=float)
        ob = np.asarray(output_block, dtype=float)
        with self._lock:
            # Ring-Buffer: letzte _FFT_N Samples behalten (billig, kein FFT hier)
            self._input_block  = np.concatenate([self._input_block,  ib])[-_FFT_N:]
            self._output_block = np.concatenate([self._output_block, ob])[-_FFT_N:]
            self._latency_ms = latency_ms
            self._attenuation_db = attenuation_db

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_plot, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _run_plot(self):
        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#16213e")
        ax.set_xlim(0, 500)
        ax.set_ylim(-80, 0)
        ax.set_xlabel("Frequenz (Hz)", color="white")
        ax.set_ylabel("Pegel (dBFS)", color="white")
        ax.set_title("ANC Echtzeit-Spektrum", color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

        # ANC-Arbeitsbereich 20-200 Hz hervorheben
        ax.axvspan(config.FREQ_LOW, config.FREQ_HIGH,
                   alpha=0.08, color="#00e872", zorder=0)
        ax.axvline(config.FREQ_LOW,  color="#00e872", lw=0.8, alpha=0.5, ls="--")
        ax.axvline(config.FREQ_HIGH, color="#00e872", lw=0.8, alpha=0.5, ls="--")
        ax.text(config.FREQ_LOW + 3, -3, f"ANC ({config.FREQ_LOW}–{config.FREQ_HIGH} Hz)",
                color="#00e872", fontsize=7, alpha=0.7, va="top")

        freqs = np.fft.rfftfreq(_FFT_N, d=1.0 / config.SAMPLE_RATE)
        mask = freqs <= 500
        f_plot = freqs[mask]

        (line_in,) = ax.plot([], [], color="red", lw=1.5, label="Original (Mikro)")
        (line_out,) = ax.plot([], [], color="lime", lw=1.5, label="Rest nach ANC")
        ax.legend(loc="upper right", facecolor="#1a1a2e", labelcolor="white", fontsize=8)

        info_text = ax.text(0.02, 0.95, "", transform=ax.transAxes,
                            color="cyan", fontsize=9, va="top")
        lat_text = ax.text(0.02, 0.05, "", transform=ax.transAxes,
                           color="yellow", fontsize=8, va="bottom")

        def _dbfs(block):
            n = len(block)
            if n == 0:
                return np.full(int(np.sum(mask)), -80.0)
            win = np.hanning(n)
            spec = np.abs(np.fft.rfft(block * win))[mask]
            with np.errstate(divide="ignore"):
                db = 20.0 * np.log10(spec / (n / 2.0) + 1e-10)
            return np.clip(db, -80.0, 0.0)

        def _animate(_):
            with self._lock:
                ib = self._input_block.copy()
                ob = self._output_block.copy()
                lat = self._latency_ms
                att = self._attenuation_db

            db_in = _dbfs(ib)
            db_out = _dbfs(ob)

            line_in.set_data(f_plot, db_in)
            line_out.set_data(f_plot, db_out)

            peak_f = float(f_plot[np.argmax(db_in)]) if len(db_in) > 0 else 0
            info_text.set_text(f"Daempfung: {att:.1f} dB @ {peak_f:.0f} Hz")
            lat_text.set_text(f"Latenz: {lat:.1f} ms")
            return line_in, line_out, info_text, lat_text

        ani = animation.FuncAnimation(
            fig, _animate, interval=100, blit=True, cache_frame_data=False
        )
        plt.tight_layout()
        plt.show()
        self._running = False
