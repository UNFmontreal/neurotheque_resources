# dsi-lsl

Real-time tools for the **Wearable Sensing DSI** EEG family on the latest LSL stack — plot, record, markers, impedance — with a one-click Windows install. Replaces the legacy [Wearable Sensing LSL examples](https://support.wearablesensing.com/examples/lsl/tools.html), which used the now-deprecated `mne_realtime` browser.

![Real-time DSI-24 EEG plot — dsi-lsl plot via mne-lsl StreamViewer](docs/streamviewer-eeg.png)

---

## TL;DR (Windows)

```cmd
git clone https://github.com/UNFmontreal/neurotheque_resources.git
cd neurotheque_resources\tools\dsi-lsl
install.bat        :: creates .venv, installs deps, sets up the bridge
doctor.bat         :: verifies everything is in order (run any time)
gui.bat            :: unified GUI — Connect / Plot / Record / Markers / Impedance
```

For a brand-new machine, follow [**INSTALL.md**](INSTALL.md) — it covers prerequisites, the `dsi2lsl` bridge download, COM-port quirks, and a troubleshooting table.

> **Close DSI Streamer before starting the bridge.** It locks the COM port exclusively. The COM port number is auto-detected — you do **not** need to edit anything when moving between PCs.

---

## What's in the box

- **`install.bat`** — one-click installer (Python venv + deps + bridge).
- **`run.bat`** — auto-detects the COM port and opens the real-time plot.
- **`gui.bat`** — unified Qt GUI with tabs for every feature.
- **`doctor.bat`** — diagnostic that pinpoints what's wrong if a step fails.
- **`dsi-lsl`** CLI — every feature is also a one-liner.

The unified GUI's six tabs mirror what you'd otherwise do in five separate terminals:

| Tab | What it does |
|---|---|
| **Connect** | Auto-detect the BT serial port, start/stop the `dsi2lsl` bridge, watch its log live |
| **Streams** | List every LSL stream visible on the network |
| **Plot** | Real-time scrolling EEG (pyqtgraph + mne-lsl) with notch + bandpass controls |
| **Record** | Write the live stream to BrainVision / EDF / CSV (with working Stop button) |
| **Markers** | Push event markers + listen to incoming ones |
| **Impedance** | Per-channel bar chart with green/amber/red thresholds |

## CLI reference

```cmd
dsi-lsl doctor                                          :: full diagnostic
dsi-lsl find-port [--all]                               :: auto-detect the DSI Bluetooth COM port
dsi-lsl gui                                             :: unified Qt control panel
dsi-lsl list                                            :: list visible LSL streams
dsi-lsl plot                                            :: real-time mne-lsl StreamViewer
dsi-lsl plot --simple --window 5                        :: lightweight pyqtgraph plot
dsi-lsl record run01 -f brainvision -d 60               :: 60s to BrainVision
dsi-lsl record run01 -f edf -d 60                       :: ...or EDF
dsi-lsl markers send trial-start stim-on trial-end      :: push markers
dsi-lsl markers listen                                  :: print incoming markers
dsi-lsl impedance --good 5 --ok 10                      :: live impedance bars
```

Activate the venv first (`.venv\Scripts\activate`) or call via `python -m dsi_lsl ...`. Programmatic equivalents: see `examples/01_list_streams.py` … `examples/05_impedance.py`.

## Project layout

```
dsi-lsl/
├── install.bat              one-click installer
├── run.bat                  one-click plot launcher
├── gui.bat                  unified GUI launcher
├── doctor.bat               diagnostic launcher
├── INSTALL.md               full new-user install + troubleshooting guide
├── src/dsi_lsl/             package
│   ├── cli.py               `dsi-lsl` Click entry point
│   ├── gui.py               unified PyQt6 control panel
│   ├── doctor.py            install diagnostic
│   ├── find_port.py         pyserial-based COM-port auto-detect
│   ├── stream.py            list / resolve LSL streams
│   ├── plot.py              real-time EEG plot (mne-lsl StreamViewer + pyqtgraph)
│   ├── record.py            BrainVision / EDF / CSV writer (thread-safe stop_event API)
│   ├── markers.py           Markers outlet + listener
│   ├── impedance.py         live impedance bar viewer
│   └── utils.py
├── examples/                minimal scripts mirroring each CLI subcommand
├── scripts/start_dsi2lsl.bat   bridge launcher (called by run.bat)
├── docs/                    README screenshots
└── tests/                   pytest unit tests
```

`vendor/dsi2lsl/` is created by `install.bat` and holds Wearable Sensing's binaries — `.gitignore`d.

## Built on

- [`pylsl`](https://github.com/labstreaminglayer/liblsl-Python) ≥ 1.16
- [`mne-lsl`](https://mne.tools/mne-lsl/) — successor to the deprecated `mne-realtime`
- [`mne-python`](https://mne.tools) for BrainVision / EDF export
- [`pyserial`](https://pyserial.readthedocs.io/) for auto port detection

## License

MIT (this repo's source). The Wearable Sensing `dsi2lsl.exe` and `libDSI.dll` you place under `vendor/dsi2lsl/` are governed by [Wearable Sensing's license](https://github.com/WearableSensing/LSL).
