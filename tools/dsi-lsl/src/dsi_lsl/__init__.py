"""dsi-lsl — modern Python tools for Wearable Sensing DSI EEG over LSL.

This package replaces the older Wearable Sensing LSL examples
(https://support.wearablesensing.com/examples/lsl/tools.html) with a clean,
maintained codebase that targets the current ``pylsl`` and ``mne-lsl`` APIs.

Submodules
----------
- :mod:`dsi_lsl.stream`     — discover DSI EEG / Marker / Impedance LSL streams.
- :mod:`dsi_lsl.plot`       — real-time multi-channel browser (mne-lsl StreamViewer).
- :mod:`dsi_lsl.record`     — write live LSL stream to BrainVision / EDF / CSV.
- :mod:`dsi_lsl.markers`    — push & receive event-marker LSL streams.
- :mod:`dsi_lsl.impedance`  — live impedance bar chart.
- :mod:`dsi_lsl.cli`        — ``dsi-lsl`` command-line entry point.
"""
from __future__ import annotations

__version__ = "0.1.0"

# Default LSL stream names produced by the dsi2lsl bridge.
# Override with --name on the CLI or the DSI_LSL_NAME env var.
DEFAULT_EEG_NAME = "WS-default"
DEFAULT_MARKER_NAME = "WS-markers"
DEFAULT_IMPEDANCE_NAME = "WS-impedance"

__all__ = [
    "__version__",
    "DEFAULT_EEG_NAME",
    "DEFAULT_MARKER_NAME",
    "DEFAULT_IMPEDANCE_NAME",
]
