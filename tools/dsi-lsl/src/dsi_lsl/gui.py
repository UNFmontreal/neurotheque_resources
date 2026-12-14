"""Unified PyQt6 GUI for the DSI LSL toolkit.

A single window with tabs for every feature in this package, so colleagues
don't need to memorise CLI subcommands or run multiple terminals:

* **Connect** — auto-detect the DSI Bluetooth COM port, start/stop the
  ``dsi2lsl`` bridge in a child process, watch its log live.
* **Streams** — list every LSL stream visible on the network.
* **Plot** — real-time scrolling EEG plot (pyqtgraph, mne-lsl backend).
* **Record** — write the live stream to BrainVision / EDF / CSV.
* **Markers** — push event markers and listen to incoming ones.
* **Impedance** — live per-channel bar chart with green/amber/red thresholds.

Launched from the CLI (``dsi-lsl gui``) or via ``gui.bat``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from . import (
    DEFAULT_EEG_NAME,
    DEFAULT_IMPEDANCE_NAME,
    DEFAULT_MARKER_NAME,
    __version__,
)


# Substrings that the dsi2lsl bridge prints when COM port acquisition fails.
# We watch for them in the bridge log to give the user actionable advice.
_PORT_FAIL_HINTS = (
    "Failed to open COM port",
    "could not open port",
    "device which does not exist",
)


# ---------------------------------------------------------------------------
# Bridge process manager — wraps dsi2lsl.exe
# ---------------------------------------------------------------------------
class BridgeProcess:
    """Spawn and track a child ``dsi2lsl.exe`` process."""

    def __init__(self) -> None:
        self.proc: Optional[subprocess.Popen] = None

    def find_executable(self) -> Optional[Path]:
        # Probe order:
        # 1. <repo>/vendor/dsi2lsl/dsi2lsl.exe (editable install — usual case)
        # 2. <cwd>/vendor/dsi2lsl/dsi2lsl.exe   (launched from a clone via gui.bat)
        # 3. $DSI2LSL_DIR/dsi2lsl.exe
        # 4. anywhere on PATH
        # __file__ is .../src/dsi_lsl/gui.py — repo root is parents[2].
        repo_root = Path(__file__).resolve().parents[2]
        candidates = [
            repo_root / "vendor" / "dsi2lsl" / "dsi2lsl.exe",
            Path.cwd() / "vendor" / "dsi2lsl" / "dsi2lsl.exe",
        ]
        env_dir = os.environ.get("DSI2LSL_DIR", "").strip()
        if env_dir:
            candidates.append(Path(env_dir) / "dsi2lsl.exe")
        for cand in candidates:
            if cand.is_file():
                return cand
        path_hit = shutil.which("dsi2lsl")
        return Path(path_hit) if path_hit else None

    def start(self, port: str, stream_name: str) -> tuple[Optional[subprocess.Popen], str]:
        if self.is_running():
            return self.proc, "(already running)"
        exe = self.find_executable()
        if exe is None:
            return None, "dsi2lsl.exe not found — run install.bat or set DSI2LSL_DIR."
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            [str(exe), f"--port={port}", f"--lsl-stream-name={stream_name}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=creationflags,
        )
        return self.proc, f"started PID {self.proc.pid}: {exe.name} --port={port}"

    def stop(self) -> str:
        if not self.is_running():
            return "(not running)"
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        msg = f"stopped PID {self.proc.pid}"
        self.proc = None
        return msg

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
def _build_connect_tab(parent, bridge: BridgeProcess):
    from PyQt6 import QtCore, QtWidgets

    w = QtWidgets.QWidget()
    v = QtWidgets.QVBoxLayout(w)

    form = QtWidgets.QFormLayout()
    port_combo = QtWidgets.QComboBox()
    port_combo.setEditable(True)
    name_edit = QtWidgets.QLineEdit(DEFAULT_EEG_NAME)
    form.addRow("COM port:", port_combo)
    form.addRow("LSL stream name:", name_edit)
    v.addLayout(form)

    btn_row = QtWidgets.QHBoxLayout()
    rescan = QtWidgets.QPushButton("Auto-detect ports")
    start = QtWidgets.QPushButton("Start bridge")
    stop = QtWidgets.QPushButton("Stop bridge")
    btn_row.addWidget(rescan)
    btn_row.addWidget(start)
    btn_row.addWidget(stop)
    v.addLayout(btn_row)

    log = QtWidgets.QPlainTextEdit()
    log.setReadOnly(True)
    log.setPlaceholderText("Bridge log will appear here.")
    v.addWidget(log, stretch=1)

    def append_log(s: str) -> None:
        log.appendPlainText(s.rstrip())

    def populate_ports() -> None:
        try:
            from .find_port import list_candidates
        except ImportError as e:
            append_log(f"Could not import find_port (pyserial missing?): {e}")
            return
        port_combo.clear()
        cands = list_candidates()
        for c in cands:
            port_combo.addItem(f"{c.device}  (score {c.score})  {c.description}", c.device)
        if cands and cands[0].score >= 6:
            port_combo.setCurrentIndex(0)
            append_log(f"Detected {cands[0].device} (score {cands[0].score}).")
        elif not cands:
            append_log("No serial ports found.")
        else:
            append_log("No high-confidence DSI port; pick one manually above.")

    def selected_port() -> str:
        # If user typed a raw port, use that text; otherwise use the data role.
        idx = port_combo.currentIndex()
        if idx >= 0 and port_combo.itemData(idx):
            return port_combo.itemData(idx)
        return port_combo.currentText().split()[0] if port_combo.currentText() else ""

    def do_start():
        import queue
        port = selected_port()
        if not port:
            append_log("No port selected.")
            return
        proc, msg = bridge.start(port, name_edit.text() or DEFAULT_EEG_NAME)
        append_log(msg)
        if proc is None:
            QtWidgets.QMessageBox.warning(w, "Start bridge", msg)
            return

        # Pump stdout in a worker thread so readline() does not block the UI.
        log_queue: queue.Queue[str] = queue.Queue()
        stop_evt = threading.Event()
        port_fail_seen = {"flag": False}

        def reader():
            try:
                for line in iter(proc.stdout.readline, ""):
                    if stop_evt.is_set():
                        return
                    log_queue.put(line)
            except Exception as e:
                log_queue.put(f"(reader error: {e})")
            finally:
                log_queue.put("(bridge stdout closed)")
        threading.Thread(target=reader, daemon=True).start()

        timer = QtCore.QTimer(w)
        timer.setInterval(150)

        def drain():
            drained = 0
            while drained < 200:
                try:
                    line = log_queue.get_nowait()
                except queue.Empty:
                    break
                append_log(line)
                drained += 1
                if (not port_fail_seen["flag"]
                        and any(h in line for h in _PORT_FAIL_HINTS)):
                    port_fail_seen["flag"] = True
                    QtWidgets.QMessageBox.warning(
                        w, "Bridge could not open the COM port",
                        f"dsi2lsl reported:\n  {line.strip()}\n\n"
                        "Most likely causes:\n"
                        "  1. The DSI headset is OFF or asleep — press the\n"
                        "     power button on the headset and try again.\n"
                        "  2. DSI Streamer is still running — close it; it\n"
                        "     locks the COM port exclusively.\n"
                        "  3. The dongle was just unplugged or hasn't paired\n"
                        "     yet — re-pair via Windows Bluetooth Settings."
                    )
            if not bridge.is_running():
                append_log(f"(bridge exited, code {proc.returncode})")
                stop_evt.set()
                timer.stop()
        timer.timeout.connect(drain)
        timer.start()

    def do_stop():
        append_log(bridge.stop())

    rescan.clicked.connect(populate_ports)
    start.clicked.connect(do_start)
    stop.clicked.connect(do_stop)

    populate_ports()
    return w


def _build_streams_tab(parent):
    from PyQt6 import QtWidgets

    w = QtWidgets.QWidget()
    v = QtWidgets.QVBoxLayout(w)

    top = QtWidgets.QHBoxLayout()
    btn = QtWidgets.QPushButton("⟳ Scan LSL network")
    status = QtWidgets.QLabel("")
    status.setStyleSheet("color: #888;")
    top.addWidget(btn)
    top.addWidget(status, stretch=1)
    v.addLayout(top)

    table = QtWidgets.QTableWidget()
    table.setColumnCount(5)
    table.setHorizontalHeaderLabels(["Name", "Type", "Channels", "FS (Hz)", "Source"])
    table.horizontalHeader().setStretchLastSection(True)
    v.addWidget(table, stretch=1)

    empty_hint = QtWidgets.QLabel(
        "<b>No LSL streams found.</b><br>"
        "Open the <b>Connect</b> tab and click <i>Start bridge</i> first — the<br>"
        "dsi2lsl bridge has to be running before any DSI stream is visible<br>"
        "on the network. If DSI Streamer is open, close it (it locks the<br>"
        "COM port). Then come back and scan again."
    )
    empty_hint.setStyleSheet("color: #666; padding: 16px;")
    empty_hint.setVisible(False)
    v.addWidget(empty_hint)

    def scan():
        from .stream import list_streams
        status.setText("Scanning…")
        QtWidgets.QApplication.processEvents()
        streams = list_streams(timeout=3.0)
        table.setRowCount(len(streams))
        for r, s in enumerate(streams):
            for c, val in enumerate((s.name, s.stype, s.n_channels, f"{s.sfreq:.1f}", s.source_id)):
                table.setItem(r, c, QtWidgets.QTableWidgetItem(str(val)))
        if streams:
            status.setText(f"Found {len(streams)} stream(s).")
            empty_hint.setVisible(False)
        else:
            status.setText("No streams visible.")
            empty_hint.setVisible(True)

    btn.clicked.connect(scan)
    return w


def _build_plot_tab(parent):
    from PyQt6 import QtCore, QtWidgets
    import pyqtgraph as pg

    w = QtWidgets.QWidget()
    v = QtWidgets.QVBoxLayout(w)

    ctrls = QtWidgets.QHBoxLayout()
    name_combo = QtWidgets.QComboBox()
    name_combo.setEditable(True)
    name_combo.setMinimumWidth(200)
    name_combo.addItem(DEFAULT_EEG_NAME)
    rescan_btn = QtWidgets.QPushButton("⟳ Scan")
    win_spin = QtWidgets.QDoubleSpinBox()
    win_spin.setRange(1.0, 30.0)
    win_spin.setValue(5.0)
    win_spin.setSuffix(" s window")
    notch_spin = QtWidgets.QDoubleSpinBox()
    notch_spin.setRange(0.0, 200.0)
    notch_spin.setValue(60.0)
    notch_spin.setSuffix(" Hz notch")
    bp_lo = QtWidgets.QDoubleSpinBox(); bp_lo.setRange(0.0, 100.0); bp_lo.setValue(1.0); bp_lo.setSuffix(" Hz lo")
    bp_hi = QtWidgets.QDoubleSpinBox(); bp_hi.setRange(0.0, 200.0); bp_hi.setValue(40.0); bp_hi.setSuffix(" Hz hi")
    start_btn = QtWidgets.QPushButton("Start plot")
    stop_btn = QtWidgets.QPushButton("Stop")
    ctrls.addWidget(QtWidgets.QLabel("Stream:"))
    ctrls.addWidget(name_combo)
    ctrls.addWidget(rescan_btn)
    ctrls.addWidget(win_spin)
    ctrls.addWidget(notch_spin)
    ctrls.addWidget(bp_lo)
    ctrls.addWidget(bp_hi)
    ctrls.addWidget(start_btn)
    ctrls.addWidget(stop_btn)
    v.addLayout(ctrls)

    status = QtWidgets.QLabel("")
    status.setStyleSheet("color: #888;")
    v.addWidget(status)

    def rescan():
        from .stream import list_streams
        current = name_combo.currentText()
        name_combo.clear()
        eeg = [s for s in list_streams(timeout=1.5) if s.stype == "EEG"]
        if eeg:
            for s in eeg:
                name_combo.addItem(f"{s.name}  ({s.n_channels} ch @ {s.sfreq:.0f} Hz)", s.name)
            # restore previous selection by data role if still present
            for i in range(name_combo.count()):
                if name_combo.itemData(i) == current:
                    name_combo.setCurrentIndex(i)
                    break
            status.setText(f"Found {len(eeg)} EEG stream(s).")
        else:
            name_combo.addItem(DEFAULT_EEG_NAME)
            status.setText("No EEG streams visible. Start the bridge from the Connect tab first.")

    rescan_btn.clicked.connect(rescan)
    rescan()  # populate on first open

    glw = pg.GraphicsLayoutWidget()
    v.addWidget(glw, stretch=1)

    state: dict = {"stream": None, "timer": None, "curves": [], "plots": [], "n_samples": 0,
                   "ch_names": [], "sfreq": 0.0}

    def stop_plot():
        if state["timer"] is not None:
            state["timer"].stop()
            state["timer"] = None
        if state["stream"] is not None:
            try:
                state["stream"].disconnect()
            except Exception:
                pass
            state["stream"] = None
        glw.clear()
        state["curves"] = []
        state["plots"] = []

    def selected_stream_name() -> str:
        idx = name_combo.currentIndex()
        if idx >= 0 and name_combo.itemData(idx):
            return name_combo.itemData(idx)
        # User typed a raw name; strip any "(... ch @ ... Hz)" annotation just in case.
        text = name_combo.currentText().strip()
        return text.split()[0] if text else DEFAULT_EEG_NAME

    def start_plot():
        from mne_lsl.stream import StreamLSL
        stop_plot()
        nm = selected_stream_name()
        try:
            stream = StreamLSL(bufsize=win_spin.value(), name=nm,
                               stype="EEG").connect(acquisition_delay=0.05)
        except Exception as e:
            msg = str(e)
            if "do not uniquely identify" in msg or "0 were found" in msg:
                friendly = (
                    f"No EEG stream named {nm!r} is visible on the network.\n\n"
                    "Open the Connect tab and click 'Start bridge' first, then "
                    "come back here and hit '⟳ Scan'."
                )
            else:
                friendly = f"Could not connect:\n{e}"
            QtWidgets.QMessageBox.warning(w, "Plot", friendly)
            status.setText(friendly.split('\n')[0])
            return
        status.setText(f"Connected to {nm}.")
        if notch_spin.value() > 0:
            stream.notch_filter(notch_spin.value())
        if bp_lo.value() < bp_hi.value():
            stream.filter(l_freq=bp_lo.value(), h_freq=bp_hi.value())
        sfreq = float(stream.info["sfreq"])
        ch_names = list(stream.ch_names)
        n_samples = int(win_spin.value() * sfreq)
        plots, curves = [], []
        for i, ch in enumerate(ch_names):
            p = glw.addPlot(row=i, col=0)
            p.showAxis("left", False)
            p.setMouseEnabled(x=False, y=False)
            p.setLabel("left", ch)
            if i < len(ch_names) - 1:
                p.hideAxis("bottom")
            curves.append(p.plot(pen=pg.mkPen("#88c", width=1)))
            plots.append(p)
        state.update(stream=stream, sfreq=sfreq, ch_names=ch_names, n_samples=n_samples,
                     curves=curves, plots=plots)
        t_axis = np.arange(n_samples) / sfreq

        def tick():
            try:
                data, _ts = state["stream"].get_data(winsize=win_spin.value())
            except RuntimeError:
                return
            if data.shape[1] < 2:
                return
            n = state["n_samples"]
            for i in range(len(state["ch_names"])):
                y = data[i, -n:]
                if y.shape[0] < n:
                    pad = np.full(n - y.shape[0], y[0] if y.size else 0.0)
                    y = np.concatenate([pad, y])
                mad = np.median(np.abs(y - np.median(y))) or 1.0
                state["curves"][i].setData(t_axis, (y - np.median(y)) * (25.0 / mad))

        timer = QtCore.QTimer(w)
        timer.timeout.connect(tick)
        timer.start(33)
        state["timer"] = timer

    start_btn.clicked.connect(start_plot)
    stop_btn.clicked.connect(stop_plot)
    return w


def _build_record_tab(parent):
    from PyQt6 import QtCore, QtWidgets

    w = QtWidgets.QWidget()
    v = QtWidgets.QVBoxLayout(w)
    form = QtWidgets.QFormLayout()
    name_edit = QtWidgets.QLineEdit(DEFAULT_EEG_NAME)
    fmt_combo = QtWidgets.QComboBox()
    fmt_combo.addItems(["brainvision", "edf", "csv"])
    out_row = QtWidgets.QHBoxLayout()
    out_edit = QtWidgets.QLineEdit(str(Path("recordings") / "run01"))
    browse = QtWidgets.QPushButton("Browse…")
    out_row.addWidget(out_edit)
    out_row.addWidget(browse)
    dur_spin = QtWidgets.QDoubleSpinBox()
    dur_spin.setRange(0.0, 24 * 3600.0)
    dur_spin.setValue(60.0)
    dur_spin.setSuffix(" s (0 = manual stop)")
    form.addRow("Stream:", name_edit)
    form.addRow("Format:", fmt_combo)
    out_row_w = QtWidgets.QWidget(); out_row_w.setLayout(out_row)
    form.addRow("Output stem:", out_row_w)
    form.addRow("Duration:", dur_spin)
    v.addLayout(form)
    rec_btn = QtWidgets.QPushButton("Record")
    stop_btn = QtWidgets.QPushButton("Stop")
    row = QtWidgets.QHBoxLayout(); row.addWidget(rec_btn); row.addWidget(stop_btn)
    v.addLayout(row)
    log = QtWidgets.QPlainTextEdit()
    log.setReadOnly(True)
    v.addWidget(log, stretch=1)

    def append(msg: str) -> None:
        log.appendPlainText(msg)

    def pick():
        path, _ = QtWidgets.QFileDialog.getSaveFileName(w, "Output stem", out_edit.text())
        if path:
            out_edit.setText(path)
    browse.clicked.connect(pick)

    state: dict = {"thread": None, "stop_event": None}

    def do_record():
        if state["thread"] is not None and state["thread"].is_alive():
            append("(already recording — hit Stop first)")
            return
        from .record import record

        out = Path(out_edit.text())
        out.parent.mkdir(parents=True, exist_ok=True)
        fmt = fmt_combo.currentText()
        dur = dur_spin.value() or None
        stop_event = threading.Event()
        state["stop_event"] = stop_event
        append(f"recording {fmt} → {out}  (duration={'unbounded' if dur is None else f'{dur:g}s'})")

        def runner():
            try:
                p = record(output=out, stream_name=name_edit.text() or DEFAULT_EEG_NAME,
                           fmt=fmt, duration=dur, stop_event=stop_event,
                           handle_sigint=False)
                append(f"wrote {p}")
            except Exception as e:
                append(f"error: {e}")
            finally:
                state["thread"] = None
                state["stop_event"] = None
        t = threading.Thread(target=runner, daemon=True)
        state["thread"] = t
        t.start()

    def do_stop():
        evt = state.get("stop_event")
        if evt is None:
            append("(not recording)")
            return
        evt.set()
        append("Stop requested. The current chunk will finish writing.")

    rec_btn.clicked.connect(do_record)
    stop_btn.clicked.connect(do_stop)
    return w


def _build_markers_tab(parent):
    from PyQt6 import QtCore, QtWidgets

    w = QtWidgets.QWidget()
    v = QtWidgets.QVBoxLayout(w)

    send_box = QtWidgets.QGroupBox("Send")
    sb = QtWidgets.QHBoxLayout(send_box)
    name_send = QtWidgets.QLineEdit(DEFAULT_MARKER_NAME)
    label_edit = QtWidgets.QLineEdit("trial-start")
    push_btn = QtWidgets.QPushButton("Push marker")
    sb.addWidget(QtWidgets.QLabel("Outlet name:"))
    sb.addWidget(name_send)
    sb.addWidget(QtWidgets.QLabel("Label:"))
    sb.addWidget(label_edit)
    sb.addWidget(push_btn)
    v.addWidget(send_box)

    listen_box = QtWidgets.QGroupBox("Listen")
    lb = QtWidgets.QVBoxLayout(listen_box)
    listen_row = QtWidgets.QHBoxLayout()
    name_listen = QtWidgets.QLineEdit(DEFAULT_MARKER_NAME)
    listen_btn = QtWidgets.QPushButton("Start listening")
    listen_stop_btn = QtWidgets.QPushButton("Stop")
    listen_row.addWidget(name_listen, stretch=1)
    listen_row.addWidget(listen_btn)
    listen_row.addWidget(listen_stop_btn)
    log = QtWidgets.QPlainTextEdit(); log.setReadOnly(True)
    lb.addWidget(QtWidgets.QLabel("Stream name (blank = any Markers stream):"))
    lb.addLayout(listen_row)
    lb.addWidget(log, stretch=1)
    v.addWidget(listen_box, stretch=1)

    state: dict = {"outlet": None, "outlet_name": None, "inlet": None, "timer": None}

    def push():
        try:
            from .markers import make_outlet
            from mne_lsl.lsl import local_clock
        except ImportError as e:
            QtWidgets.QMessageBox.critical(w, "Markers", f"Import failed: {e}")
            return
        nm = name_send.text() or DEFAULT_MARKER_NAME
        if state["outlet"] is None or state["outlet_name"] != nm:
            state["outlet"] = make_outlet(name=nm)
            state["outlet_name"] = nm
        ts = local_clock()
        state["outlet"].push_sample([label_edit.text() or "marker"], timestamp=ts)
        log.appendPlainText(f"sent {label_edit.text()!r} @ {ts:.4f}")

    def start_listen():
        if state["inlet"] is not None:
            log.appendPlainText("(already listening — hit Stop first)")
            return
        try:
            from mne_lsl.lsl import resolve_streams, StreamInlet
        except ImportError as e:
            QtWidgets.QMessageBox.critical(w, "Markers", f"Import failed: {e}")
            return
        nm = name_listen.text().strip() or None
        infos = resolve_streams(timeout=3.0, name=nm) if nm else \
                resolve_streams(timeout=3.0, stype="Markers")
        if not infos:
            log.appendPlainText(f"No Markers stream found (name={nm!r}).")
            return
        inlet = StreamInlet(infos[0])
        inlet.open_stream()
        state["inlet"] = inlet

        def pump():
            sample, ts = inlet.pull_sample(timeout=0.0)
            if sample is None:
                return
            log.appendPlainText(f"{ts:.4f}\t{sample[0]}")
        timer = QtCore.QTimer(w)
        timer.timeout.connect(pump)
        timer.start(50)
        state["timer"] = timer
        log.appendPlainText(f"listening on {infos[0].name!r}…")

    def stop_listen():
        if state["timer"]:
            state["timer"].stop()
            state["timer"] = None
        if state["inlet"]:
            try: state["inlet"].close_stream()
            except Exception: pass
            state["inlet"] = None
            log.appendPlainText("(stopped)")

    push_btn.clicked.connect(push)
    listen_btn.clicked.connect(start_listen)
    listen_stop_btn.clicked.connect(stop_listen)
    return w


def _build_impedance_tab(parent):
    from PyQt6 import QtCore, QtWidgets
    import pyqtgraph as pg

    w = QtWidgets.QWidget()
    v = QtWidgets.QVBoxLayout(w)
    ctrls = QtWidgets.QHBoxLayout()
    name_edit = QtWidgets.QLineEdit(DEFAULT_IMPEDANCE_NAME)
    good_spin = QtWidgets.QDoubleSpinBox(); good_spin.setRange(0, 1000); good_spin.setValue(5.0); good_spin.setSuffix(" kΩ good")
    ok_spin = QtWidgets.QDoubleSpinBox(); ok_spin.setRange(0, 1000); ok_spin.setValue(10.0); ok_spin.setSuffix(" kΩ ok")
    start = QtWidgets.QPushButton("Start"); stop = QtWidgets.QPushButton("Stop")
    ctrls.addWidget(QtWidgets.QLabel("Stream:")); ctrls.addWidget(name_edit)
    ctrls.addWidget(good_spin); ctrls.addWidget(ok_spin)
    ctrls.addWidget(start); ctrls.addWidget(stop)
    v.addLayout(ctrls)

    plot = pg.PlotWidget()
    plot.setLabel("left", "Impedance (kΩ)")
    v.addWidget(plot, stretch=1)
    bar = None

    state: dict = {"inlet": None, "timer": None, "bar": None}

    def start_imp():
        try:
            from mne_lsl.lsl import StreamInlet, resolve_streams
        except ImportError as e:
            QtWidgets.QMessageBox.critical(w, "Impedance", f"Import failed: {e}")
            return
        nm = name_edit.text().strip() or DEFAULT_IMPEDANCE_NAME
        infos = resolve_streams(timeout=3.0, name=nm)
        if not infos:
            QtWidgets.QMessageBox.warning(w, "Impedance",
                f"No Impedance stream named {nm!r} is visible.\n\n"
                "1. Put the headset into impedance mode via DSI Streamer.\n"
                "2. Close DSI Streamer.\n"
                "3. Start the bridge from the Connect tab.\n"
                "4. Click Start here.")
            return
        info = infos[0]
        inlet = StreamInlet(info); inlet.open_stream()
        n_ch = info.n_channels
        labels = []
        try:
            ch = info.desc.child("channels").child("channel")
            while not ch.empty():
                labels.append(ch.child_value("label") or "")
                ch = ch.next_sibling()
        except Exception:
            pass
        if len(labels) != n_ch:
            labels = [f"ch{i+1}" for i in range(n_ch)]
        plot.clear()
        plot.getAxis("bottom").setTicks([list(enumerate(labels))])
        plot.addLine(y=good_spin.value(), pen=pg.mkPen("#3a3", style=QtCore.Qt.PenStyle.DashLine))
        plot.addLine(y=ok_spin.value(), pen=pg.mkPen("#c83", style=QtCore.Qt.PenStyle.DashLine))
        bar = pg.BarGraphItem(x=np.arange(n_ch), height=np.zeros(n_ch), width=0.8, brush="#888")
        plot.addItem(bar)
        state["inlet"] = inlet
        state["bar"] = bar

        def color_for(v: float) -> str:
            if not np.isfinite(v): return "#888"
            if v <= good_spin.value(): return "#3a3"
            if v <= ok_spin.value():   return "#c83"
            return "#c33"

        def pump():
            sample, _ts = inlet.pull_sample(timeout=0.0)
            if sample is None:
                return
            vals = np.asarray(sample, dtype=float)
            bar.setOpts(height=vals, brushes=[color_for(v) for v in vals])

        timer = QtCore.QTimer(w)
        timer.timeout.connect(pump)
        timer.start(200)
        state["timer"] = timer

    def stop_imp():
        if state["timer"]: state["timer"].stop(); state["timer"] = None
        if state["inlet"]:
            try: state["inlet"].close_stream()
            except Exception: pass
            state["inlet"] = None
        plot.clear()

    start.clicked.connect(start_imp)
    stop.clicked.connect(stop_imp)
    return w


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
def run() -> None:
    """Open the unified DSI-LSL GUI and block until the user closes it."""
    from PyQt6 import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    bridge = BridgeProcess()

    main = QtWidgets.QMainWindow()
    main.setWindowTitle(f"DSI-LSL  v{__version__}")
    main.resize(1200, 800)

    tabs = QtWidgets.QTabWidget()
    tabs.addTab(_build_connect_tab(main, bridge), "Connect")
    tabs.addTab(_build_streams_tab(main),         "Streams")
    tabs.addTab(_build_plot_tab(main),            "Plot")
    tabs.addTab(_build_record_tab(main),          "Record")
    tabs.addTab(_build_markers_tab(main),         "Markers")
    tabs.addTab(_build_impedance_tab(main),       "Impedance")
    main.setCentralWidget(tabs)

    def on_close(_event):
        bridge.stop()
        _event.accept()
    main.closeEvent = on_close  # type: ignore[assignment]

    main.show()
    app.exec()
