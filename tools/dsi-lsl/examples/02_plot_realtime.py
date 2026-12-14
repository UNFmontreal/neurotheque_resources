"""Open the mne-lsl real-time browser on the dsi2lsl EEG stream."""
from dsi_lsl.plot import mne_browser

if __name__ == "__main__":
    mne_browser(stream_name="WS-default", bufsize=0.2)
