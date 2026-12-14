"""Record 30s of DSI EEG to BrainVision (.vhdr/.vmrk/.eeg)."""
from pathlib import Path

from dsi_lsl.record import record

if __name__ == "__main__":
    out = record(
        output=Path("recordings") / "demo",
        stream_name="WS-default",
        fmt="brainvision",
        duration=30.0,
    )
    print("wrote", out)
