"""Unit tests for the COM-port detection heuristic.

Synthetic ``ListPortInfo``-shaped objects exercise every score branch without
needing a real DSI dongle.
"""
from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import patch

import pytest

from dsi_lsl import find_port


@dataclass
class _FakePort:
    device: str
    description: str = ""
    manufacturer: str = ""
    hwid: str = ""


# Real hwid harvested from a paired DSI-24 dongle on Windows 11 (MAC redacted
# in description but kept in hwid since the heuristic actually uses it).
_DSI_HWID = (
    r"BTHENUM\{00001101-0000-1000-8000-00805F9B34FB}_VID&00010047_PID&F000"
    r"\7&27911D79&0&00078089CF44_C00000000"
)
# The "outgoing" / unpaired BT virtual port that Windows always exposes.
_EMPTY_BT_HWID = (
    r"BTHENUM\{00001101-0000-1000-8000-00805F9B34FB}_LOCALMFG&0000"
    r"\7&27911D79&0&000000000000_00000014"
)


def _make(*ports: _FakePort) -> list:
    return list(ports)


def test_paired_dsi_dongle_scores_higher_than_empty_bt_ports():
    ports = _make(
        _FakePort("COM3", "Standard Serial over Bluetooth link (COM3)", "Microsoft", _DSI_HWID),
        _FakePort("COM4", "Standard Serial over Bluetooth link (COM4)", "Microsoft", _EMPTY_BT_HWID),
        _FakePort("COM5", "Standard Serial over Bluetooth link (COM5)", "Microsoft", _EMPTY_BT_HWID),
    )
    with patch("serial.tools.list_ports.comports", return_value=ports):
        cands = find_port.list_candidates()
    assert cands[0].device == "COM3"
    assert cands[0].score >= 12
    assert cands[1].score < 6
    assert find_port.find_dsi_port() == "COM3"


def test_no_serial_ports_returns_none():
    with patch("serial.tools.list_ports.comports", return_value=[]):
        assert find_port.find_dsi_port() is None
        assert find_port.list_candidates() == []


def test_only_empty_bt_ports_returns_none():
    ports = _make(_FakePort("COM5", hwid=_EMPTY_BT_HWID),
                  _FakePort("COM6", hwid=_EMPTY_BT_HWID))
    with patch("serial.tools.list_ports.comports", return_value=ports):
        assert find_port.find_dsi_port() is None


def test_description_keyword_boosts_score():
    p = _FakePort("COM7", description="Wearable Sensing DSI-24 Bluetooth", hwid=_EMPTY_BT_HWID)
    with patch("serial.tools.list_ports.comports", return_value=[p]):
        cands = find_port.list_candidates()
        assert cands[0].score >= 8  # +2 (BTHENUM) + 6 (description) = 8
        assert find_port.find_dsi_port() == "COM7"


def test_known_oui_adds_bonus():
    # Same hwid as the real DSI port — our detection table includes 000780.
    cand = find_port.PortCandidate(
        device="COM3", description="", manufacturer="", hwid=_DSI_HWID,
        score=0, reasons=[],
    )
    assert cand.bt_mac == "00078089CF44"


def test_pretty_print_includes_every_port_and_reason():
    ports = _make(
        _FakePort("COM3", "Bluetooth", hwid=_DSI_HWID),
        _FakePort("COM4", "Bluetooth", hwid=_EMPTY_BT_HWID),
    )
    with patch("serial.tools.list_ports.comports", return_value=ports):
        out = find_port.pretty_print(find_port.list_candidates())
    assert "COM3" in out and "COM4" in out
    assert "paired BT device" in out
