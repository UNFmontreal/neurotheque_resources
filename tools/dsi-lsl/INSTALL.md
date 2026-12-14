# Installation guide (Windows)

This is the long-form install guide for setting up `dsi-lsl` on a fresh Windows PC, with a paired DSI EEG headset. If you just want the TL;DR, see the [README](README.md). If anything goes wrong, run `doctor.bat` and read what it tells you.

> **Supported OS:** Windows 10 / 11. The Wearable Sensing `dsi2lsl.exe` bridge is Windows-only, so this repo targets Windows. The Python package itself works on macOS and Linux for analysis / playback, but you can't capture from the headset there without a different bridge.

---

## What you need before you start

| Item | Notes |
|---|---|
| Windows 10 or 11 | 64-bit |
| Python 3.10 – 3.13 | install from [python.org](https://www.python.org/downloads/windows/), tick *"Add python.exe to PATH"* during setup |
| Git for Windows | optional, but easier than downloading the repo as a ZIP — [git-scm.com](https://git-scm.com/download/win) |
| The Wearable Sensing dsi2lsl release ZIP | download from [github.com/WearableSensing/LSL/releases](https://github.com/WearableSensing/LSL/releases) — contains `dsi2lsl.exe` + DLLs + `platforms/` |
| Microsoft Visual C++ Redistributable (x64) | only if `liblsl` fails to load — [download](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) |
| The DSI Bluetooth dongle | plugged in and paired with the headset (do this in Windows Bluetooth Settings if not already paired) |

You **do not** need DSI Streamer installed — but if you have it, it must be **closed** when you run `dsi-lsl`, because both apps want exclusive access to the COM port.

---

## Step 1. Get the repo onto your PC

Clone (recommended — you can `git pull` updates later):

```cmd
git clone https://github.com/UNFmontreal/neurotheque_resources.git
cd neurotheque_resources\tools\dsi-lsl
```

…or download the ZIP from GitHub (green "Code" button → Download ZIP), extract it, and `cd` into `tools\dsi-lsl` inside the resulting folder.

The path doesn't matter — `C:\Users\you\dsi-lsl`, `D:\projects\dsi-lsl`, anywhere works. Avoid OneDrive-synced folders; they sometimes lock files mid-install.

---

## Step 2. Get the dsi2lsl bridge ZIP onto your PC

1. Open [github.com/WearableSensing/LSL/releases](https://github.com/WearableSensing/LSL/releases).
2. Download the latest release ZIP for Windows.
3. Extract it. The simplest place is your `Downloads\` folder — leave it there. The installer probes:

   - `%USERPROFILE%\Downloads\Release\Release\` ← what you typically get when you double-extract a release ZIP
   - `%USERPROFILE%\Downloads\Release\`
   - `%USERPROFILE%\Downloads\dsi2lsl\…`
   - `%USERPROFILE%\Downloads\LSL\…`
   - `%USERPROFILE%\Downloads\WearableSensing\…`
   - `%ProgramFiles%\WearableSensing\LSL\`
   - …and falls back to whatever you set in the `DSI2LSL_DIR` environment variable.

If you put the bridge somewhere else, the installer will prompt you for the path interactively. No need to edit any scripts.

---

## Step 3. Run `install.bat`

Double-click `install.bat` in the repo folder. It will:

1. **Check Python.** Aborts with a download link if Python 3.10+ isn't on PATH.
2. **Create a local virtualenv** at `.\.venv\`. Reused on subsequent runs.
3. **Install the `dsi-lsl` package + every dependency** (`pylsl`, `mne-lsl`, `mne`, `numpy`, `scipy`, `pyqtgraph`, `PyQt6`, `pyedflib`, `click`, `pyserial`).
4. **Set up the bridge** at `.\vendor\dsi2lsl\`. Probes the locations in step 2; otherwise asks for a path.
5. **Verify** the package imports and `dsi2lsl.exe` responds to `--help`.

Total time: ~1–3 minutes on first run, mostly pip downloads.

---

## Step 4. Run `doctor.bat`

Double-click `doctor.bat` to verify every piece works on this PC:

```
[ OK ] python       Python 3.12.x
[ OK ] packages     pylsl=..., mne_lsl=..., ...
[ OK ] bridge       found at C:\...\vendor\dsi2lsl\dsi2lsl.exe
[ OK ] serial       likely DSI dongle on COM5 (score 14, MAC 00:07:80:...)
[ OK ] port-open    COM5 opens cleanly (headset is awake)
[ OK ] lsl          liblsl loaded; multicast resolver works
```

If any line is `[FAIL]`, the doctor prints exactly which fix to apply (usually: power on the headset, close DSI Streamer, install the VC++ redist, or download the bridge).

---

## Step 5. Use it

**Easiest — the unified GUI:**

```cmd
gui.bat
```

Tabs: Connect → Streams → Plot → Record → Markers → Impedance.

**Or the CLI quick-launcher:**

```cmd
run.bat
```

Auto-detects the COM port and opens the real-time plot. Add a `COMx` argument to override the port.

---

## What the installer does **not** do

- Does **not** install Python for you. Python 3.10+ must already be on `PATH`.
- Does **not** download the dsi2lsl bridge over the internet. You bring the ZIP; the installer copies it into the right place. (The bridge is ~20 MB of Wearable Sensing binaries we deliberately don't redistribute.)
- Does **not** modify global pip, Python, or the registry. Everything goes into the repo's `.venv\` and `vendor\`.

To uninstall: delete the `dsi-lsl\` folder. That's it.

---

## Different machines, different COM ports — no edits required

The DSI Bluetooth dongle enumerates to a different `COMx` number on every PC (typically `COM3` to `COM7`). The toolkit auto-detects it via `pyserial`:

- The dongle's hwid contains a real Bluetooth MAC + VID/PID (paired remote device).
- Empty / outgoing Bluetooth virtual ports show all-zero MAC + `LOCALMFG&0000`.
- We score every port by these signals and pick the highest.

You can verify on your machine with:

```cmd
.venv\Scripts\dsi-lsl.exe find-port           :: prints the chosen port (e.g. "COM5")
.venv\Scripts\dsi-lsl.exe find-port --all     :: shows the full ranking
```

If auto-detect picks the wrong port, override on the command line: `run.bat COM7`.

---

## Troubleshooting

Run `doctor.bat` first. The most common failures:

| Symptom | Fix |
|---|---|
| `port-open: device which does not exist` | Headset is OFF or asleep. Press the power button on the headset; wait ~10 s for the BT link to come back up. |
| `port-open: Access is denied` | DSI Streamer or another LSL app is holding the COM port. Close it. The doctor lists which suspect processes are running. |
| `lsl: liblsl init failed` | Install the [Microsoft Visual C++ Redistributable (x64)](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). |
| `bridge: dsi2lsl.exe not found` | Download the [WearableSensing/LSL release](https://github.com/WearableSensing/LSL/releases), extract to `Downloads\Release\Release\`, re-run `install.bat`. |
| `packages: missing X` | `install.bat` failed mid-pip-install. Re-run it; the venv is reused so it's fast. |
| `serial: no serial ports visible at all` | The Bluetooth dongle isn't plugged in / paired. Re-pair via Windows Bluetooth Settings. |
| Bridge starts but no LSL stream appears | Switch to the `Streams` tab in the GUI and click `Scan`. If still empty, the headset's BT link is up but it's not transmitting — push the power button briefly. |
| GUI window opens then closes immediately | Run `dsi-lsl gui` from a `cmd` window instead of `gui.bat` — you'll see the Python traceback. Most likely a missing dep; run `doctor.bat`. |

If the doctor passes but you still can't see EEG, file an issue with the doctor output and the bridge log from the GUI's Connect tab.
