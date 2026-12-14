"""Smoke tests — exercise imports and CLI registration without touching LSL."""
from __future__ import annotations

import importlib

import pytest


def test_import_package():
    pkg = importlib.import_module("dsi_lsl")
    assert pkg.__version__
    for name in ("DEFAULT_EEG_NAME", "DEFAULT_MARKER_NAME", "DEFAULT_IMPEDANCE_NAME"):
        assert getattr(pkg, name)


def test_import_submodules():
    for sub in ("stream", "plot", "record", "markers", "impedance", "cli", "utils"):
        importlib.import_module(f"dsi_lsl.{sub}")


def test_cli_registers_subcommands():
    from click.testing import CliRunner

    from dsi_lsl.cli import main

    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0, result.output
    for sub in ("list", "plot", "record", "markers", "impedance"):
        assert sub in result.output


def test_stream_summary_shape():
    from dsi_lsl.stream import StreamSummary

    s = StreamSummary(
        name="x", stype="EEG", n_channels=2, sfreq=300.0,
        source_id="sid", hostname="h", channels=["A", "B"],
    )
    assert s.n_channels == 2 and s.channels == ["A", "B"]


def test_record_rejects_bad_format(tmp_path):
    from dsi_lsl.record import record

    with pytest.raises(ValueError):
        record(output=tmp_path / "x", fmt="parquet")
