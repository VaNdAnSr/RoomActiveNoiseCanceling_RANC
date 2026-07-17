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


def _is_wasapi(device_index):
    """True wenn das Geraet zur Windows-WASAPI-Host-API gehoert."""
    try:
        info = sd.query_devices(device_index)
        return "wasapi" in sd.query_hostapis(info["hostapi"])["name"].lower()
    except Exception:
        return False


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
        # Review 2026-07-17: Warmup-Zustand schon HIER initialisieren —
        # der Callback feuert sofort nach stream.start(); wurden die
        # Attribute erst danach in start() gesetzt, warfen die ersten
        # Callbacks AttributeError (still verschluckt -> Ausgabe 0).
        self._warmup_pos = 0
        self._warmup_samples = int(config.SAMPLE_RATE * 0.15)
        self._fade_out_done = False
        self.latency_ms = 0.0
        self.output_latency_ms = 0.0   # Erweiterung #16: nur Ausgaberichtung
        # Aktiver Host-Modus nach start(): "WASAPI Exclusive" | "MME" | "Standard"
        self.host_mode = None
        # Deutsche Warnung wenn der WASAPI-Exclusive-Versuch scheiterte
        # und auf MME zurueckgefallen wurde (main.py kann das anzeigen).
        self.fallback_warning = None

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
        # ── Stream-Konfigurationen in Prioritaets-Reihenfolge ────────────────
        # 1) WASAPI Exclusive (11-13 ms Latenz, getestet 2026-07-05):
        #    nur wenn config.USE_WASAPI_EXCLUSIVE gesetzt ist UND beide
        #    Geraete zur WASAPI-Host-API gehoeren. extra_settings braucht
        #    ein Tupel (Input-Settings, Output-Settings) fuer Duplex.
        # 2) Fallback: MME-Geraete aus config (MME_INPUT/OUTPUT_DEVICE),
        #    hoehere Latenz ~20-40 ms pro Richtung — mit deutscher Warnung.
        # Waehlt der Nutzer in der GUI ein Nicht-WASAPI-Geraet, wird es
        # unveraendert ohne Exclusive-Settings geoeffnet ("Standard").
        attempts = []
        if (getattr(config, "USE_WASAPI_EXCLUSIVE", False)
                and _is_wasapi(in_dev) and _is_wasapi(out_dev)):
            try:
                _excl = (sd.WasapiSettings(exclusive=True),
                         sd.WasapiSettings(exclusive=True))
                attempts.append(((in_dev, out_dev), _excl, "WASAPI Exclusive"))
            except Exception:
                pass  # PortAudio-Build ohne WASAPI-Support
            attempts.append(((config.MME_INPUT_DEVICE, config.MME_OUTPUT_DEVICE),
                             None, "MME"))
        else:
            attempts.append(((in_dev, out_dev), None, "Standard"))

        # Explizit niedrige Latenz anfordern (config.STREAM_LATENCY, z.B. 5 ms).
        # PortAudio behandelt den Wert als Vorschlag und clippt auf das
        # Geraete-Minimum. Fallback auf 'low', falls der Treiber den
        # expliziten Wert ablehnt.
        last_err = None
        self.host_mode = None
        self.fallback_warning = None
        # Review 2026-07-17: Fade-/Warmup-Zustand VOR stream.start() setzen —
        # der Callback laeuft sofort los; ein Reset NACH dem Start setzte
        # _fade_pos mitten im Stream zurueck (Fade begann doppelt).
        self._stopping = False
        self._fade_pos = 0
        self._fade_out_done = False
        self._warmup_pos = 0
        self._warmup_samples = int(config.SAMPLE_RATE * 0.15)  # 150ms Stille vor Fade-in
        for devs, extra, mode in attempts:
            for lat in (config.STREAM_LATENCY, "low"):
                try:
                    self._stream = sd.Stream(
                        device=devs,
                        samplerate=config.SAMPLE_RATE,
                        blocksize=config.BLOCK_SIZE,
                        dtype="float32",
                        channels=(1, 1),
                        callback=self._callback,
                        latency=lat,
                        extra_settings=extra,
                    )
                    self._stream.start()
                    last_err = None
                    self.host_mode = mode
                    break
                except Exception as e:
                    last_err = e
                    self._stream = None
            if self._stream is not None:
                break
            if mode == "WASAPI Exclusive":
                self.fallback_warning = ("WASAPI Exclusive nicht verfügbar — "
                                         "Fallback auf MME (höhere Latenz)")
                print(f"WARNUNG: {self.fallback_warning}  [{last_err}]")
        if self._stream is None:
            raise RuntimeError(f"Audiostream konnte nicht gestartet werden: {last_err}")
        self._running = True
        self.latency_ms = round(
            (self._stream.latency[0] + self._stream.latency[1]) * 1000.0, 1
        )
        # Erweiterung #16: Der StepPredictor braucht NUR die Ausgabe-Latenz —
        # der Block, den der Callback zur Zeit T uebergibt, ist erst
        # T + Output-Latenz hoerbar. PortAudio-Schaetzwert; via
        # config.PRED_LATENCY_OFFSET_MS manuell trimmbar.
        self.output_latency_ms = round(self._stream.latency[1] * 1000.0, 1)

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
                # Bug-fix: vorher _fade_curve(chunk) erzeugte pro Block eine neue
                # 0→1-Kurve statt einer kontinuierlichen Kurve über _fade_samples.
                # Ergebnis: Amplitude fiel am Block-Anfang auf 0 zurück → Knistern
                # alle 11.6 ms (= BLOCK_SIZE/SAMPLE_RATE). Jetzt: nur den Abschnitt
                # [fade_pos … fade_pos+chunk] der vollen Kurve berechnen.
                t_start = self._fade_pos / float(self._fade_samples)
                t_end   = (self._fade_pos + chunk) / float(self._fade_samples)
                t       = np.linspace(t_start, t_end, chunk, endpoint=False,
                                      dtype=np.float32)
                y[:chunk] *= (np.sin(t * (np.pi / 2.0)) ** 2)
                # y[chunk:] bleibt bei voller Amplitude (Fade abgeschlossen)
                self._fade_pos += chunk

            # Fade-out beim Stoppen (ein Block reicht: 11 ms < Ohrwahrnehmung).
            # Review 2026-07-17: nur EINMAL faden, danach Stille — vorher
            # wurde die 1->0-Kurve bei JEDEM Block waehrend der ~100 ms
            # Stop-Phase neu angewendet: Amplitude sprang nach jedem Block
            # auf voll zurueck (Saegezahn-Knattern im Blocktakt).
            if self._stopping:
                if self._fade_out_done:
                    outdata[:] = 0
                    return
                y *= _fade_curve(frames, fade_in=False)
                self._fade_out_done = True

            outdata[:, 0] = np.clip(y, -0.9, 0.9)
        except Exception:
            outdata[:] = 0
