# RoomActiveNoiseCanceling (RANC)

Aktive Geräuschdämpfung für Räume: Trittschall und Nachbarsbass werden per
Mikrofon erfasst und über einen Lautsprecher mit einem adaptiven FxLMS-Filter
gegenphasig ausgelöscht. Läuft auf Windows 11 mit Python.

## Features

- FxLMS-Filter (vektorisiert, Block-NLMS) mit Sekundärpfad-Kalibrierung
- Automatische Raumkalibrierung (Sweep, SNR-Prüfung, Plausibilitäts-Checks)
- Echtzeit-Spektrogramm (20–500 Hz) und Dämpfungs-Trend
- Tonales ANC mit Notch-Filterbank und Auto-Notch
- Geräuschklassifikation und Muster-Lernen (Pattern-Datenbank)
- Lärmprotokoll und Analytics

## Schnellstart

```bash
cd anc_projekt
pip install -r requirements.txt
python main.py
```

Hardware-Setup, ASIO4ALL-Konfiguration und Bedienung: siehe
[anc_projekt/README.md](anc_projekt/README.md).

Entwicklungsstand und Erweiterungspläne: siehe
[ranc-projektstand.md](ranc-projektstand.md) und die `ranc-erweiterung-*.md`-Dateien.
