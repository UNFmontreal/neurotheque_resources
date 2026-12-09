"""Discover and describe DSI / Wearable Sensing LSL streams.

The dsi2lsl bridge typically publishes:

* an EEG stream (type ``"EEG"``, default name ``"WS-default"``),
* an optional impedance stream (type ``"Impedance"``),
* and any user-defined marker stream that you push from your experiment.

This module wraps the latest :mod:`mne_lsl.lsl` resolver and exposes a few
ergonomic helpers used by every other CLI subcommand.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

from mne_lsl.lsl import resolve_streams

from .utils import logger


@dataclass
class StreamSummary:
    """Lightweight, JSON-serialisable view of an LSL stream."""

    name: str
    stype: str
    n_channels: int
    sfreq: float
    source_id: str
    hostname: str
    channels: list[str] = field(default_factory=list)

    @classmethod
    def from_info(cls, info) -> "StreamSummary":
        # ``desc`` is an XMLElement that we walk for channel labels.
        labels: list[str] = []
        try:
            desc = info.desc
            ch = desc.child("channels").child("channel")
            while not ch.empty():
                lab = ch.child_value("label")
                labels.append(lab or "")
                ch = ch.next_sibling()
        except Exception:  # pragma: no cover - desc layout varies by producer
            pass
        return cls(
            name=info.name,
            stype=info.stype,
            n_channels=info.n_channels,
            sfreq=info.sfreq,
            source_id=info.source_id,
            hostname=getattr(info, "hostname", ""),
            channels=labels,
        )


def list_streams(timeout: float = 2.0) -> list[StreamSummary]:
    """Return a snapshot of every LSL stream currently visible on the network."""
    infos = resolve_streams(timeout=timeout)
    return [StreamSummary.from_info(i) for i in infos]


def find_stream(
    *,
    name: Optional[str] = None,
    stype: Optional[str] = None,
    source_id: Optional[str] = None,
    timeout: float = 5.0,
    retries: int = 3,
):
    """Resolve a single LSL stream by any combination of name/type/source-id.

    Parameters
    ----------
    name, stype, source_id
        Filters forwarded to :func:`mne_lsl.lsl.resolve_streams`.
    timeout
        Seconds to wait per attempt.
    retries
        How many additional attempts to make (with the same timeout) before
        giving up. dsi2lsl can be slow to advertise after starting.

    Returns
    -------
    info : ``_BaseStreamInfo``
        The LSL stream info handle.

    Raises
    ------
    RuntimeError
        If no stream matches after all retries.
    """
    last_seen: list = []
    for attempt in range(1, retries + 1):
        infos = resolve_streams(
            timeout=timeout, name=name, stype=stype, source_id=source_id, minimum=1
        )
        if infos:
            if len(infos) > 1:
                logger.warning(
                    "Multiple streams matched (n=%d) - using the first: %r",
                    len(infos), infos[0].name,
                )
            return infos[0]
        last_seen = resolve_streams(timeout=0.5)
        logger.info(
            "Attempt %d/%d: no match for name=%r stype=%r source_id=%r - visible: %s",
            attempt, retries, name, stype, source_id,
            [i.name for i in last_seen] or "<none>",
        )
        time.sleep(0.5)
    raise RuntimeError(
        f"No LSL stream found matching name={name!r} stype={stype!r} source_id={source_id!r}. "
        f"Visible streams: {[i.name for i in last_seen] or 'none'}. "
        "Is dsi2lsl running?"
    )


def pretty_print(streams: Iterable[StreamSummary]) -> str:
    rows = ["NAME                       TYPE          CH   FS(HZ)   SOURCE"]
    for s in streams:
        rows.append(
            f"{s.name:<26} {s.stype:<13} {s.n_channels:<4} {s.sfreq:<8.1f} {s.source_id}"
        )
    return "\n".join(rows)
