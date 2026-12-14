"""Live impedance bar viewer for the Wearable Sensing impedance LSL stream.

dsi2lsl publishes an impedance stream when the headset is in impedance check
mode. Channel labels mirror the EEG montage; sample values are kΩ. We render
them as a vertical bar chart with green/yellow/red thresholds (5, 10 kΩ
default), updated at ~5 Hz.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from . import DEFAULT_IMPEDANCE_NAME
from .stream import find_stream
from .utils import logger


def show(stream_name: str = DEFAULT_IMPEDANCE_NAME,
         good_threshold_kohm: float = 5.0,
         ok_threshold_kohm: float = 10.0,
         refresh_hz: float = 5.0) -> None:
    """Open a pyqtgraph bar chart driven by the impedance stream (blocking)."""
    import pyqtgraph as pg
    from PyQt6 import QtCore, QtWidgets
    from mne_lsl.lsl import StreamInlet

    info = find_stream(name=stream_name)
    inlet = StreamInlet(info)
    inlet.open_stream()
    n_ch = info.n_channels
    ch_names = _read_channel_labels(info, n_ch)
    logger.info("Impedance: %d channels — %s", n_ch, ", ".join(ch_names))

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = pg.PlotWidget(title=f"DSI-LSL Impedance :: {stream_name}")
    win.resize(900, 500)
    win.setLabel("left", "Impedance (kΩ)")
    win.setYRange(0, max(ok_threshold_kohm * 4.0, 40.0))
    win.getAxis("bottom").setTicks([list(enumerate(ch_names))])
    bar = pg.BarGraphItem(x=np.arange(n_ch), height=np.zeros(n_ch),
                          width=0.8, brush="#888")
    win.addItem(bar)
    # Threshold guide lines
    for y, color in ((good_threshold_kohm, "#3a3"), (ok_threshold_kohm, "#c83")):
        win.addLine(y=y, pen=pg.mkPen(color, style=QtCore.Qt.PenStyle.DashLine))
    win.show()

    def _tick():
        sample, _ts = inlet.pull_sample(timeout=0.0)
        if sample is None:
            return
        vals = np.asarray(sample, dtype=float)
        bar.setOpts(height=vals,
                    brushes=[_color_for(v, good_threshold_kohm, ok_threshold_kohm)
                             for v in vals])

    timer = QtCore.QTimer()
    timer.timeout.connect(_tick)
    timer.start(int(1000.0 / refresh_hz))

    try:
        app.exec()
    finally:
        inlet.close_stream()


def _color_for(v: float, good: float, ok: float) -> str:
    if not np.isfinite(v):
        return "#888"
    if v <= good:
        return "#3a3"
    if v <= ok:
        return "#c83"
    return "#c33"


def _read_channel_labels(info, n_ch: int) -> list[str]:
    labels: list[str] = []
    try:
        ch = info.desc.child("channels").child("channel")
        while not ch.empty():
            labels.append(ch.child_value("label") or "")
            ch = ch.next_sibling()
    except Exception:
        pass
    if len(labels) != n_ch:
        labels = [f"ch{i+1}" for i in range(n_ch)]
    return labels
