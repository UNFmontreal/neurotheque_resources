"""``dsi-lsl doctor`` — one-shot diagnostic that reports the state of every
prerequisite for running this toolkit on the current machine.

Checks (in order):

1. Python interpreter version (>= 3.10).
2. Required Python packages can be imported.
3. The ``dsi2lsl.exe`` bridge binary is reachable.
4. Serial ports are enumerable and at least one BTHENUM port looks like a
   real DSI dongle.
5. The COM port the dongle is on can actually be opened (catches
   "headset is off / asleep" and "DSI Streamer is locking the port").
6. LSL networking works — there is at least one network interface that
   liblsl can bind to.

Each check returns a status (`ok` / `warn` / `fail`) and an explanation. The
command exits 0 if every check is `ok` or `warn`, 1 if any check is `fail`.
"""
from __future__ import annotations

import importlib
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


@dataclass
class CheckResult:
    name: str
    status: str   # "ok" | "warn" | "fail"
    detail: str


def _check_python() -> CheckResult:
    v = sys.version_info
    if v >= (3, 10):
        return CheckResult("python", "ok", f"Python {v.major}.{v.minor}.{v.micro}")
    return CheckResult("python", "fail",
                       f"Python {v.major}.{v.minor}.{v.micro} (need >= 3.10)")


def _check_packages() -> CheckResult:
    # Some packages (PyQt6) don't expose __version__ on the top-level module —
    # map them to the right attribute path.
    needed = [
        ("pylsl",     "pylsl"),
        ("mne_lsl",   "mne_lsl"),
        ("mne",       "mne"),
        ("numpy",     "numpy"),
        ("scipy",     "scipy"),
        ("pyqtgraph", "pyqtgraph"),
        ("PyQt6",     "PyQt6.QtCore:PYQT_VERSION_STR"),
        ("click",     "click"),
        ("serial",    "serial"),  # pyserial
    ]
    missing = []
    versions = []
    for label, spec in needed:
        try:
            if ":" in spec:
                mod_name, attr = spec.split(":", 1)
                m = importlib.import_module(mod_name)
                ver = getattr(m, attr, "?")
            else:
                m = importlib.import_module(spec)
                ver = getattr(m, "__version__", "?")
            versions.append(f"{label}={ver}")
        except ImportError as e:
            missing.append(f"{label} ({e})")
    if missing:
        return CheckResult("packages", "fail",
                           f"missing: {', '.join(missing)}\n"
                           f"  fix: run install.bat, or 'pip install -e .'")
    return CheckResult("packages", "ok", "  " + "\n  ".join(versions))


def _check_bridge() -> CheckResult:
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [repo_root / "vendor" / "dsi2lsl" / "dsi2lsl.exe",
                  Path.cwd() / "vendor" / "dsi2lsl" / "dsi2lsl.exe"]
    env_dir = os.environ.get("DSI2LSL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir) / "dsi2lsl.exe")
    for c in candidates:
        if c.is_file():
            return CheckResult("bridge", "ok", f"found at {c}")
    on_path = shutil.which("dsi2lsl")
    if on_path:
        return CheckResult("bridge", "ok", f"on PATH at {on_path}")
    return CheckResult("bridge", "fail",
                       "dsi2lsl.exe not found.\n"
                       "  fix: run install.bat (it copies the bridge into vendor/dsi2lsl/),\n"
                       "  or set the DSI2LSL_DIR env var to a folder that contains it.\n"
                       "  Download from https://github.com/WearableSensing/LSL/releases")


def _check_serial_ports() -> CheckResult:
    try:
        from .find_port import list_candidates  # noqa: WPS433 (local import)
    except ImportError as e:
        return CheckResult("serial", "fail", f"could not import find_port: {e}")
    cands = list_candidates()
    if not cands:
        return CheckResult("serial", "warn",
                           "no serial ports visible at all — plug the BT dongle in?")
    confident = [c for c in cands if c.score >= 6]
    if confident:
        c = confident[0]
        return CheckResult("serial", "ok",
                           f"likely DSI dongle on {c.device} (score {c.score}, MAC {c.bt_mac})")
    return CheckResult("serial", "warn",
                       f"{len(cands)} serial port(s) visible but none scored as a confident\n"
                       f"  DSI dongle. Highest: {cands[0].device} score {cands[0].score}.\n"
                       f"  Run 'dsi-lsl find-port --all' for the full table.")


def _processes_likely_holding_com() -> list[str]:
    """Return a list of process names that are commonly responsible for
    locking the DSI BT COM port. We can't enumerate handles without admin,
    but we can list *suspects* the user can simply close."""
    if os.name != "nt":
        return []
    suspects = ("DSI-Streamer", "DSIStreamer", "dsi2lsl", "dsi2lslGUI",
                "OpenViBE", "LabRecorder")
    try:
        import subprocess as _sp
        out = _sp.run(["tasklist"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return []
    hits = set()
    low = out.lower()
    for s in suspects:
        if s.lower() in low:
            hits.add(s)
    return sorted(hits)


def _check_open_port() -> CheckResult:
    try:
        import serial
        from .find_port import find_dsi_port
    except ImportError as e:
        return CheckResult("port-open", "fail", str(e))
    port = find_dsi_port()
    if not port:
        return CheckResult("port-open", "warn",
                           "no high-confidence port to test (skipping open-test)")
    try:
        s = serial.Serial(port, timeout=0.2)
        s.close()
        return CheckResult("port-open", "ok",
                           f"{port} opens cleanly (headset is awake)")
    except Exception as e:
        msg = str(e)
        if "Access is denied" in msg or "PermissionError" in type(e).__name__:
            hint = "another app is holding the port. Close it, then retry."
            holders = _processes_likely_holding_com()
            if holders:
                hint += f"\n         Suspects currently running: {', '.join(holders)}"
            else:
                hint += ("\n         No DSI/LSL processes obviously running — "
                         "could be a stale BT pairing.\n"
                         "         Try unplugging + replugging the BT dongle.")
        elif "device which does not exist" in msg or "OSError(22" in msg:
            hint = ("headset is OFF or asleep — press the power button on the\n"
                    "         headset, wait ~10 s for the BT link, then retry.")
        else:
            hint = "see error above."
        return CheckResult("port-open", "fail",
                           f"could not open {port}: {type(e).__name__} - {e}\n  fix: {hint}")


def _check_lsl_network() -> CheckResult:
    try:
        from mne_lsl.lsl import resolve_streams
        # 0.5 s is plenty to load liblsl and bind to a NIC; mne-lsl rejects 0.
        resolve_streams(timeout=0.5)
    except Exception as e:
        return CheckResult("lsl", "fail",
                           f"liblsl init failed: {type(e).__name__} - {e}\n"
                           f"  fix: install Microsoft Visual C++ Redistributable\n"
                           f"  https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist")
    return CheckResult("lsl", "ok", "liblsl loaded; multicast resolver works")


def run_doctor(verbose: bool = False) -> int:
    """Run every check and print a status report. Returns 0 if all OK/warn, 1 if any fail."""
    checks: list[Callable[[], CheckResult]] = [
        _check_python,
        _check_packages,
        _check_bridge,
        _check_serial_ports,
        _check_open_port,
        _check_lsl_network,
    ]
    icon = {"ok": "[ OK ]", "warn": "[WARN]", "fail": "[FAIL]"}
    any_fail = False
    print("dsi-lsl doctor - checking your install...")
    print()
    for fn in checks:
        try:
            r = fn()
        except Exception as e:  # belt & braces
            r = CheckResult(fn.__name__, "fail", f"check crashed: {e}")
        print(f"  {icon[r.status]} {r.name}")
        for line in r.detail.splitlines():
            print(f"         {line}")
        if r.status == "fail":
            any_fail = True
    print()
    if any_fail:
        print("Some checks failed. Fix the FAIL items above and re-run 'dsi-lsl doctor'.")
        return 1
    print("All required checks pass. You should be good to go - try 'gui.bat' or 'run.bat'.")
    return 0
