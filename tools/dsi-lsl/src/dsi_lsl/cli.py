"""Command-line interface for ``dsi-lsl``.

Subcommands::

    dsi-lsl list                              # show all visible LSL streams
    dsi-lsl plot   [--name NAME] [--simple]   # real-time browser (mne-lsl)
    dsi-lsl record OUT [--format FMT] [-d N]  # record to BrainVision/EDF/CSV
    dsi-lsl markers send EVT [EVT...]         # push a Markers outlet
    dsi-lsl markers listen [--name NAME]      # print incoming markers
    dsi-lsl impedance [--name NAME]           # live impedance bar chart
"""
from __future__ import annotations

import sys
from pathlib import Path

import click

from . import (
    DEFAULT_EEG_NAME,
    DEFAULT_IMPEDANCE_NAME,
    DEFAULT_MARKER_NAME,
    __version__,
)
from .utils import logger, setup_logging


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging.")
@click.version_option(__version__, prog_name="dsi-lsl")
def main(verbose: bool) -> None:
    """Modern Wearable Sensing DSI tools over LSL."""
    setup_logging(verbose=verbose)


# -------------------------------------------------------------------- doctor
@main.command("doctor")
@click.option("-v", "--verbose", is_flag=True, default=False,
              help="Print package versions in full.")
def doctor_cmd(verbose: bool) -> None:
    """Diagnose the install: Python, deps, bridge, serial ports, LSL."""
    from .doctor import run_doctor

    sys.exit(run_doctor(verbose=verbose))


# ----------------------------------------------------------------- find-port
@main.command("find-port")
@click.option("--all", "show_all", is_flag=True, default=False,
              help="Print every candidate, not just the best one.")
@click.option("--min-score", type=int, default=6, show_default=True,
              help="Minimum score to consider a port a confident match.")
def find_port_cmd(show_all: bool, min_score: int) -> None:
    """Auto-detect the DSI Bluetooth COM port (Windows pyserial)."""
    from .find_port import find_dsi_port, list_candidates, pretty_print

    if show_all:
        click.echo(pretty_print(list_candidates()))
        return
    port = find_dsi_port(min_score=min_score)
    if port:
        click.echo(port)
    else:
        click.echo("(no DSI dongle confidently detected; try --all)", err=True)
        sys.exit(2)


# ---------------------------------------------------------------------- list
@main.command("list")
@click.option("--timeout", type=float, default=2.0, show_default=True,
              help="Seconds to wait for stream announcements.")
def list_cmd(timeout: float) -> None:
    """List every LSL stream currently visible on the network."""
    from .stream import list_streams, pretty_print

    streams = list_streams(timeout=timeout)
    if not streams:
        click.echo("No LSL streams visible. Is dsi2lsl running?", err=True)
        sys.exit(2)
    click.echo(pretty_print(streams))


# ---------------------------------------------------------------------- plot
@main.command("plot")
@click.option("--name", default=DEFAULT_EEG_NAME, show_default=True,
              help="EEG LSL stream name.")
@click.option("--simple", is_flag=True, default=False,
              help="Use the lightweight pyqtgraph plot instead of mne-lsl's StreamViewer.")
@click.option("--bufsize", type=float, default=0.2, show_default=True,
              help="Viewer buffer size in seconds (mne-lsl only).")
@click.option("--window", type=float, default=5.0, show_default=True,
              help="Visible window in seconds (--simple only).")
def plot_cmd(name: str, simple: bool, bufsize: float, window: float) -> None:
    """Open a real-time scrolling EEG plot."""
    from .plot import mne_browser, pyqtgraph_plot

    if simple:
        pyqtgraph_plot(stream_name=name, window_seconds=window)
    else:
        mne_browser(stream_name=name, bufsize=bufsize)


# -------------------------------------------------------------------- record
@main.command("record")
@click.argument("output", type=click.Path(dir_okay=False, path_type=Path))
@click.option("-f", "--format", "fmt",
              type=click.Choice(["brainvision", "edf", "csv"], case_sensitive=False),
              default="brainvision", show_default=True)
@click.option("--name", default=DEFAULT_EEG_NAME, show_default=True,
              help="EEG LSL stream name.")
@click.option("-d", "--duration", type=float, default=None,
              help="Recording length in seconds. Default: until Ctrl-C.")
def record_cmd(output: Path, fmt: str, name: str, duration: float | None) -> None:
    """Record an EEG LSL stream to disk."""
    from .record import record

    out = record(output=output, stream_name=name, fmt=fmt.lower(), duration=duration)
    click.echo(f"Wrote {out}")


# ------------------------------------------------------------------- markers
@main.group("markers")
def markers_cmd() -> None:
    """Push or listen to LSL marker streams."""


@markers_cmd.command("send")
@click.argument("events", nargs=-1, required=True)
@click.option("--name", default=DEFAULT_MARKER_NAME, show_default=True)
@click.option("--spacing", type=float, default=1.0, show_default=True,
              help="Seconds between successive markers.")
def markers_send(events: tuple[str, ...], name: str, spacing: float) -> None:
    """Push EVENT markers, one per second by default."""
    from .markers import push_markers

    push_markers(events=events, spacing_s=spacing, name=name)


@markers_cmd.command("listen")
@click.option("--name", default=DEFAULT_MARKER_NAME, show_default=True,
              help="Markers stream name (or omit --name to take any Markers stream).")
def markers_listen(name: str) -> None:
    """Print incoming markers as they arrive."""
    from .markers import listen

    for label, ts in listen(name=name):
        click.echo(f"{ts:.4f}\t{label}")


# ----------------------------------------------------------------------- gui
@main.command("gui")
def gui_cmd() -> None:
    """Open the unified PyQt6 control panel (Connect/Plot/Record/Markers/Impedance)."""
    from .gui import run

    run()


# ---------------------------------------------------------------- impedance
@main.command("impedance")
@click.option("--name", default=DEFAULT_IMPEDANCE_NAME, show_default=True)
@click.option("--good", type=float, default=5.0, show_default=True,
              help="kΩ threshold below which a channel is shown green.")
@click.option("--ok", type=float, default=10.0, show_default=True,
              help="kΩ threshold below which a channel is shown amber.")
def impedance_cmd(name: str, good: float, ok: float) -> None:
    """Live per-channel impedance bar chart."""
    from .impedance import show

    show(stream_name=name, good_threshold_kohm=good, ok_threshold_kohm=ok)


if __name__ == "__main__":
    main()
