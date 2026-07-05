import threading
import time
import numpy as np
import sounddevice as sd
import config


def list_devices():
    devices = sd.query_devices()
    result = []
    for i, d in enumerate(devices):
        result.append({
            "index": i,
            "name": d["name"],
            "inputs": d["max_input_channels"],
            "outputs": d["max_output_channels"],
            "hostapi": sd.query_hostapis(d["hostapi"])["name"],
        })
    return result


def list_input_devices():
    return [d for d in list_devices() if d["inputs"] > 0]


def list_output_devices():
    return [d for d in list_devices() if d["outputs"] > 0]


def find_device(preferred_name=None):
    name = preferred_name or config.DEVICE_NAME
    devices = list_devices()
    for d in devices:
        if name.lower() in d["name"].lower() and d["inputs"] > 0 and d["outputs"] > 0:
            return d["index"]
    for d in devices:
        if d["inputs"] > 0 and d["outputs"] > 0:
            return d["index"]
    return None


def _fade_curve(n, fade_in=True):
    t = np.linspace(0.0, 1.0, n)
    c = np.sin(t * np.pi / 2.0) ** 2
    return c if fade_in else c[::-1]


class AudioIO:
    def __init__(self, device_index=None, process_callback=None,
                 input_device=None, output_device=None):
        # input_device / output_device override device_index when provided
        self.input_device = input_device if input_device is not None else device_index
        self.output_device = output_device if output_device is not None else device_index
        self.process_callback = process_callback
        self._stream = None
        self._running = False
        self._stopping = False
        self._fade_samples = int(config.SAMPLE_RATE * config.FADE_MS / 1000.0)
        self._fade_pos = 0
        self.latency_ms = 0.0

    def start(self):
        if self._running:
            return
        in_dev = self.input_device if self.input_device is not None else find_device()
        out_dev = self.output_device if self.output_device is not None else in_dev
        if in_dev is None:
            raise RuntimeError(
                "Kein Eingabegeraet gefunden.\n"
                "Bitte Mikrofon anschliessen und Geraet auswaehlen."
            )
        if out_dev is None:
            raise RuntimeError(
                "Kein Ausgabegeraet gefunden.\n"
                "Bitte Lautsprecher anschliessen und Geraet auswaehlen."
            )
        # Explizit niedrige Latenz anfordern (config.STREAM_LATENCY, z.B. 5 ms).
        # PortAudio behandelt den Wert als Vorschlag und clippt auf das
        # Geraete-Minimum — MME kann real nicht unter ~20-40 ms pro Richtung.
        # Fallback auf 'low', falls der Treiber den expliziten Wert ablehnt.
        last_err = None
        for lat in (config.STREAM_LATENCY, "low"):
            try:
                self._stream = sd.Stream(
                    device=(in_dev, out_dev),
                    samplerate=config.SAMPLE_RATE,
                    blocksize=config.BLOCK_SIZE,
                    dtype="float32",
                    channels=(1, 1),
                    callback=self._callback,
                    latency=lat,
                )
                self._stream.start()
                last_err = None
                break
            except Exception as e:
                last_err = e
                self._stream = None
        if last_err is not None:
            raise RuntimeError(f"Audiostream konnte nicht gestartet werden: {last_err}")
        self._running = True
        self._stopping = False
        self._fade_pos = 0
        self._warmup_pos = 0
        self._warmup_samples = int(config.SAMPLE_RATE * 0.15)  # 150ms Stille vor Fade-in
        self.latency_ms = round(
            (self._stream.latency[0] + self._stream.latency[1]) * 1000.0, 1
        )

    def stop(self):
        if not self._running:
            return
        self._stopping = True
        time.sleep(config.FADE_MS / 1000.0 + 0.05)
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass
        self._running = False
        self._stream = None

    def is_running(self):
        return self._running

    def _callback(self, indata, outdata, frames, time_info, status):
        try:
            x = indata[:, 0].copy()
            if self.process_callback is not None:
                y = np.asarray(self.process_callback(x), dtype=np.float32)
            else:
                y = np.zeros(frames, dtype=np.float32)

            # 150ms Stille vor dem Fade-in (verhindert Knacken beim ASIO-Start)
            if self._warmup_pos < self._warmup_samples:
                self._warmup_pos += frames
                outdata[:] = 0
                return

            # Fade-in beim Start
            if self._fade_pos < self._fade_samples:
                chunk = min(self._fade_samples - self._fade_pos, frames)
                y[:chunk] *= _fade_curve(chunk, fade_in=True)
                self._fade_pos += chunk

            # Fade-out beim Stoppen
            if self._stopping:
                y *= _fade_curve(frames, fade_in=False)

            outdata[:, 0] = np.clip(y, -0.9, 0.9)
        except Exception:
            outdata[:] = 0
