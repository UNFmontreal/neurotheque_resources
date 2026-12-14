"""Record an LSL stream to BrainVision / EDF / CSV.

Pulls samples in chunks from the latest mne-lsl :class:`StreamLSL`, accumulates
them in an in-memory buffer, and on stop wraps the data in
:class:`mne.io.RawArray` for the BrainVision / EDF writers (or dumps straight
to CSV for quick inspection).

The recorder is fully thread-safe — it can be driven from a worker thread (the
GUI's Record tab does this) by passing a :class:`threading.Event` as
``stop_event``. SIGINT handling is opt-in via ``handle_sigint`` so we don't try
to install a signal handler from a non-main thread, which would raise
``ValueError: signal only works in main thread``.
"""
from __future__ import annotations

import csv
import datetime as _dt
import signal
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from . import DEFAULT_EEG_NAME
from .utils import logger


_VALID_FORMATS = ("brainvision", "edf", "csv")


def record(
    output: Path | str,
    stream_name: str = DEFAULT_EEG_NAME,
    fmt: str = "brainvision",
    duration: Optional[float] = None,
    chunk_seconds: float = 1.0,
    stop_event: Optional[threading.Event] = None,
    handle_sigint: Optional[bool] = None,
) -> Path:
    """Record ``stream_name`` to ``output`` until ``duration`` elapses,
    ``stop_event`` is set, or Ctrl-C is received.

    Parameters
    ----------
    output : Path | str
        Output file path. The proper extension is appended if missing.
    stream_name : str
        LSL EEG stream name (default produced by dsi2lsl).
    fmt : {'brainvision', 'edf', 'csv'}
        Output format.
    duration : float | None
        Recording length in seconds. ``None`` means "until ``stop_event`` is set
        or Ctrl-C".
    chunk_seconds : float
        How often we pull from the stream buffer.
    stop_event : threading.Event | None
        If set, the recorder finishes the in-flight chunk and returns.
        Use this from the GUI / other threads — it works without SIGINT.
    handle_sigint : bool | None
        Install a SIGINT handler that sets ``stop_event``. Defaults to ``True``
        when called from the main thread, ``False`` otherwise (so worker
        threads don't crash with ``ValueError``).
    """
    if fmt not in _VALID_FORMATS:
        raise ValueError(f"fmt must be one of {_VALID_FORMATS}, got {fmt!r}")

    from mne_lsl.stream import StreamLSL

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if stop_event is None:
        stop_event = threading.Event()
    if handle_sigint is None:
        handle_sigint = threading.current_thread() is threading.main_thread()

    prev_handler = None
    if handle_sigint:
        try:
            prev_handler = signal.signal(signal.SIGINT, lambda *_: stop_event.set())
        except (ValueError, OSError):
            prev_handler = None  # not in main thread / not allowed

    stream = StreamLSL(bufsize=max(chunk_seconds * 2, 2.0), name=stream_name,
                       stype="EEG").connect(acquisition_delay=0.05)
    sfreq = float(stream.info["sfreq"])
    ch_names = list(stream.ch_names)
    n_ch = len(ch_names)
    logger.info("Connected: %d ch @ %.1f Hz from %r.", n_ch, sfreq, stream_name)

    buf: list[np.ndarray] = []
    n_samples_total = 0
    target_samples = int(duration * sfreq) if duration else None
    t_start = time.monotonic()
    try:
        while not stop_event.is_set():
            time.sleep(chunk_seconds)
            n_new = stream.n_new_samples
            if n_new <= 0:
                continue
            data, _ts = stream.get_data(winsize=n_new / sfreq)
            buf.append(data.astype(np.float32, copy=False))
            n_samples_total += data.shape[1]
            elapsed = time.monotonic() - t_start
            logger.info("rec %.1fs  samples=%d", elapsed, n_samples_total)
            if target_samples and n_samples_total >= target_samples:
                break
    finally:
        stream.disconnect()
        if prev_handler is not None:
            try:
                signal.signal(signal.SIGINT, prev_handler)
            except (ValueError, OSError):
                pass

    if not buf:
        raise RuntimeError("No samples were captured.")
    data = np.concatenate(buf, axis=1)  # (n_ch, n_samples)

    out_path = _write(output, fmt, data, sfreq, ch_names)
    logger.info("Wrote %s (%.2f MB, %.2f s).", out_path,
                out_path.stat().st_size / 1e6, data.shape[1] / sfreq)
    return out_path


def _write(output: Path, fmt: str, data: np.ndarray, sfreq: float,
           ch_names: list[str]) -> Path:
    if fmt == "csv":
        out = output.with_suffix(".csv")
        with out.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s"] + ch_names)
            t = np.arange(data.shape[1]) / sfreq
            for i in range(data.shape[1]):
                w.writerow([f"{t[i]:.6f}"] + [f"{v:.6f}" for v in data[:, i]])
        return out

    import mne  # imported lazily; heavy.
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_meas_date(_dt.datetime.now(tz=_dt.timezone.utc))

    if fmt == "brainvision":
        out = output.with_suffix(".vhdr")
        mne.export.export_raw(out, raw, fmt="brainvision", overwrite=True, verbose="ERROR")
        return out
    if fmt == "edf":
        out = output.with_suffix(".edf")
        mne.export.export_raw(out, raw, fmt="edf", overwrite=True, verbose="ERROR")
        return out
    raise AssertionError(f"unreachable fmt={fmt!r}")
