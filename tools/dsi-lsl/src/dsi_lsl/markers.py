"""Send and receive event-marker LSL streams.

The producer side opens a one-channel string outlet so other LSL apps (e.g.
LabRecorder, OpenViBE) can co-record markers on the same timebase as the EEG.
The receiver side resolves a markers stream and prints each event with its LSL
timestamp.

These match the marker semantics used by the original Wearable Sensing
``examples/lsl/tools.html`` scripts but use the current ``mne_lsl.lsl`` API.
"""
from __future__ import annotations

import time
from typing import Iterable, Iterator, Optional

from mne_lsl.lsl import StreamInfo, StreamInlet, StreamOutlet, resolve_streams, local_clock

from . import DEFAULT_MARKER_NAME
from .utils import logger


def make_outlet(
    name: str = DEFAULT_MARKER_NAME,
    source_id: str = "dsi-lsl-markers",
) -> StreamOutlet:
    """Create a one-channel string Markers LSL outlet."""
    info = StreamInfo(
        name=name,
        stype="Markers",
        n_channels=1,
        sfreq=0.0,  # irregular
        dtype="string",
        source_id=source_id,
    )
    out = StreamOutlet(info)
    logger.info("Markers outlet ready: name=%r source_id=%r.", name, source_id)
    return out


def push_markers(events: Iterable[str], spacing_s: float = 1.0,
                 outlet: Optional[StreamOutlet] = None,
                 name: str = DEFAULT_MARKER_NAME) -> None:
    """Push a sequence of string markers, one every `spacing_s` seconds."""
    out = outlet or make_outlet(name=name)
    for ev in events:
        ts = local_clock()
        out.push_sample([ev], timestamp=ts)
        logger.info("→ marker %r @ %.4f", ev, ts)
        time.sleep(spacing_s)


def listen(name: Optional[str] = DEFAULT_MARKER_NAME, timeout: float = 5.0
           ) -> Iterator[tuple[str, float]]:
    """Yield ``(label, timestamp)`` tuples from a markers stream forever."""
    infos = resolve_streams(timeout=timeout, name=name) if name else \
            resolve_streams(timeout=timeout, stype="Markers")
    if not infos:
        raise RuntimeError(f"No Markers stream found (name={name!r}).")
    inlet = StreamInlet(infos[0])
    inlet.open_stream()
    logger.info("Listening to markers from %r.", infos[0].name)
    try:
        while True:
            sample, ts = inlet.pull_sample(timeout=1.0)
            if sample is None:
                continue
            yield (str(sample[0]), float(ts))
    finally:
        inlet.close_stream()
