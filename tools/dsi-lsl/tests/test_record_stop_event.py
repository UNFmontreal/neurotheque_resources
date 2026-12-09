"""Test that ``record()`` is thread-safe and respects the ``stop_event`` API.

Mocks ``mne_lsl.stream.StreamLSL`` so we never touch real LSL networking.
"""
from __future__ import annotations

import threading
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from dsi_lsl import record as record_mod


def _fake_stream(sfreq: float = 300.0, n_ch: int = 4):
    s = MagicMock()
    s.connect.return_value = s
    s.info = {"sfreq": sfreq}
    s.ch_names = [f"ch{i}" for i in range(n_ch)]
    s.n_new_samples = int(sfreq * 0.5)
    s.get_data.return_value = (np.zeros((n_ch, int(sfreq * 0.5)), dtype=np.float32),
                               np.zeros(int(sfreq * 0.5)))
    return s


def test_record_rejects_unknown_format(tmp_path):
    with pytest.raises(ValueError):
        record_mod.record(output=tmp_path / "x", fmt="parquet")


def test_record_can_be_stopped_from_a_worker_thread(tmp_path, monkeypatch):
    """The GUI's Record tab calls record() from a daemon thread. SIGINT
    handlers don't work there. The stop_event API must work."""
    fake = _fake_stream()
    out_csv = tmp_path / "rec.csv"
    stop_evt = threading.Event()

    with patch("mne_lsl.stream.StreamLSL", return_value=fake):
        result = {}

        def runner():
            try:
                result["path"] = record_mod.record(
                    output=out_csv, fmt="csv", duration=None,
                    chunk_seconds=0.05, stop_event=stop_evt,
                    handle_sigint=False,
                )
            except Exception as e:
                result["error"] = e
        t = threading.Thread(target=runner, daemon=True)
        t.start()

        # Let the recorder collect a chunk or two, then stop it.
        import time as _time
        _time.sleep(0.2)
        stop_evt.set()
        t.join(timeout=3.0)
        assert not t.is_alive(), "recorder thread did not stop"
        assert "error" not in result, f"recorder errored: {result.get('error')}"
        assert result["path"].exists()


def test_record_handle_sigint_false_does_not_install_handler(tmp_path):
    """Worker threads must not try to install SIGINT handlers (would crash
    with ``ValueError: signal only works in main thread``)."""
    import signal
    before = signal.getsignal(signal.SIGINT)

    fake = _fake_stream()
    stop_evt = threading.Event()
    stop_evt.set()  # stop immediately so we don't actually run

    with patch("mne_lsl.stream.StreamLSL", return_value=fake):
        # Will raise "No samples were captured" because we stopped before any
        # chunk — that's fine; we just want to confirm no signal-related crash.
        with pytest.raises(RuntimeError, match="No samples"):
            record_mod.record(output=tmp_path / "x", fmt="csv",
                              chunk_seconds=0.05, stop_event=stop_evt,
                              handle_sigint=False)

    after = signal.getsignal(signal.SIGINT)
    assert before == after, "SIGINT handler was modified despite handle_sigint=False"
