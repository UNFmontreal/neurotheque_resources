"""Real-time multi-channel plotter built on the mne-lsl :class:`StreamViewer`.

The legacy ``mne-realtime`` package is deprecated; ``mne-lsl`` is its modern
successor. ``StreamViewer`` opens a Qt-based scrolling browser fed by the LSL
inlet, and supports filtering, scaling, and channel selection from inside the
window.

If the user prefers a lighter-weight scrolling plot we also expose
:func:`pyqtgraph_plot` which uses :mod:`pyqtgraph` directly.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from . import DEFAULT_EEG_NAME
from .stream import find_stream
from .utils import logger


def mne_browser(stream_name: str = DEFAULT_EEG_NAME, bufsize: float = 0.2) -> None:
    """Open the mne-lsl ``StreamViewer`` for the named EEG stream (blocking)."""
    from mne_lsl.stream_viewer import StreamViewer

    # Make sure the stream is actually visible before we hand off to the viewer
    # so the user gets a sensible error instead of a blank window.
    find_stream(name=stream_name, stype="EEG")
    logger.info("Opening mne-lsl StreamViewer for %r (bufsize=%.2fs).", stream_name, bufsize)
    viewer = StreamViewer(stream_name=stream_name)
    viewer.start(bufsize=bufsize)


def pyqtgraph_plot(
    stream_name: str = DEFAULT_EEG_NAME,
    window_seconds: float = 5.0,
    refresh_hz: float = 30.0,
    notch: Optional[float] = 60.0,
    bandpass: Optional[tuple[float, float]] = (1.0, 40.0),
) -> None:
    """A lightweight scrolling plot built directly on pyqtgraph + mne-lsl Stream.

    Parameters
    ----------
    stream_name : str
        Name of the EEG LSL stream (default produced by ``dsi2lsl``).
    window_seconds : float
        Visible time window.
    refresh_hz : float
        Plot refresh rate; the underlying buffer fills at the device's sfreq.
    notch : float | None
        Notch filter freq (Hz). ``None`` to disable.
    bandpass : (float, float) | None
        Band-pass corner freqs (Hz). ``None`` to disable.
    """
    import pyqtgraph as pg
    from PyQt6 import QtCore, QtWidgets
    from mne_lsl.stream import StreamLSL

    stream = StreamLSL(bufsize=window_seconds, name=stream_name, stype="EEG").connect(
        acquisition_delay=0.05
    )
    if notch is not None:
        stream.notch_filter(notch)
    if bandpass is not None:
        stream.filter(l_freq=bandpass[0], h_freq=bandpass[1])

    sfreq = stream.info["sfreq"]
    ch_names = stream.ch_names
    n_ch = len(ch_names)
    n_samples = int(window_seconds * sfreq)
    logger.info("Plotting %d ch @ %.1f Hz (window=%.1fs).", n_ch, sfreq, window_seconds)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = pg.GraphicsLayoutWidget(show=True, title=f"DSI-LSL :: {stream_name}")
    win.resize(1200, 800)
    plots, curves, offsets = [], [], []
    spread = 100.0  # uV between traces, will auto-scale

    for i, ch in enumerate(ch_names):
        p = win.addPlot(row=i, col=0)
        p.showAxis("left", False)
        p.showAxis("bottom", i == n_ch - 1)
        p.setMouseEnabled(x=False, y=False)
        p.setLabel("left", ch)
        if i < n_ch - 1:
            p.hideAxis("bottom")
        curve = p.plot(pen=pg.mkPen("#88c", width=1))
        plots.append(p)
        curves.append(curve)
        offsets.append(0.0)
    t_axis = np.arange(n_samples) / sfreq

    def _tick():
        try:
            data, _ts = stream.get_data(winsize=window_seconds)  # (n_ch, n_samples)
        except RuntimeError:
            return
        if data.shape[1] < 2:
            return
        # Auto-scale per channel using a robust spread (median absolute deviation).
        for i in range(n_ch):
            y = data[i, -n_samples:]
            if y.shape[0] < n_samples:
                pad = np.full(n_samples - y.shape[0], y[0] if y.size else 0.0)
                y = np.concatenate([pad, y])
            mad = np.median(np.abs(y - np.median(y))) or 1.0
            scale = (spread / 4.0) / mad
            curves[i].setData(t_axis, (y - np.median(y)) * scale)

    timer = QtCore.QTimer()
    timer.timeout.connect(_tick)
    timer.start(int(1000.0 / refresh_hz))

    try:
        app.exec()
    finally:
        stream.disconnect()
