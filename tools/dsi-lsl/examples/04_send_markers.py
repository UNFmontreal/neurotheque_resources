"""Push a few timed string markers onto an LSL Markers stream.

Run this in one terminal, and ``python -m dsi_lsl markers listen`` in another.
"""
from dsi_lsl.markers import push_markers

if __name__ == "__main__":
    push_markers(
        events=["trial-start", "stim-on", "stim-off", "trial-end"],
        spacing_s=1.0,
    )
