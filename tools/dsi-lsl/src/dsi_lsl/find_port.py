"""Auto-detect the COM port that a Wearable Sensing DSI Bluetooth dongle is on.

The DSI dongle pairs as a Bluetooth Serial device. On Windows, pyserial reports
each such port with a hwid that looks like::

    BTHENUM\\{00001101-0000-1000-8000-00805F9B34FB}_VID&xxxx_PID&xxxx
        \\7&...&0&<BT_MAC>_C0000...

Empty / unpaired Bluetooth virtual ports show up with ``LOCALMFG&0000`` and an
all-zero MAC suffix instead. The presence of ``VID&``, ``PID&``, and a non-zero
MAC is a strong signal that a real remote device — i.e. the DSI headset's BT
module — is paired to this port.

Public API:
    :func:`find_dsi_port` — best single guess (str | None)
    :func:`list_candidates` — all candidates ranked

CLI: ``dsi-lsl find-port`` (see :mod:`dsi_lsl.cli`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


# Known OUIs (first 3 bytes of BT MAC) seen on DSI dongles. Optional bonus —
# absence is fine. Add to this list as we encounter more in the wild.
_KNOWN_DSI_OUIS = {"000780", "000666"}


@dataclass
class PortCandidate:
    device: str          # e.g. "COM3"
    description: str
    manufacturer: str
    hwid: str
    score: int           # higher = more likely to be the DSI dongle
    reasons: list[str]   # human-readable reason fragments

    @property
    def bt_mac(self) -> Optional[str]:
        """Best-effort extraction of the paired BT MAC from a Windows hwid."""
        m = re.search(r"&0&([0-9A-Fa-f]{12})_", self.hwid)
        return m.group(1).upper() if m else None


def _score(p) -> tuple[int, list[str]]:
    score = 0
    reasons: list[str] = []
    desc = (p.description or "").lower()
    hwid = (p.hwid or "").upper()

    if "bthenum" in hwid.lower() or "bluetooth" in desc:
        score += 2
        reasons.append("bluetooth serial port")

    # A paired remote BT device exposes VID&xxxx and PID&xxxx in its hwid.
    # Local outbound services have LOCALMFG&0000 instead.
    if re.search(r"VID&[0-9A-F]{4,8}", hwid) and re.search(r"PID&[0-9A-F]{4,8}", hwid):
        score += 4
        reasons.append("paired BT device (VID/PID present)")

    # The MAC follows "&0&" in the hwid. All-zero means an unpaired stub.
    m = re.search(r"&0&([0-9A-F]{12})_", hwid)
    if m:
        mac = m.group(1)
        if mac != "000000000000":
            score += 3
            reasons.append(f"non-zero BT MAC {mac[:2]}:{mac[2:4]}:{mac[4:6]}:{mac[6:8]}:{mac[8:10]}:{mac[10:12]}")
            if mac[:6] in _KNOWN_DSI_OUIS:
                score += 5
                reasons.append("MAC OUI matches a known DSI dongle")

    if "dsi" in desc or "wearable" in desc:
        score += 6
        reasons.append("description mentions DSI / Wearable Sensing")

    return score, reasons


def list_candidates() -> list[PortCandidate]:
    """Enumerate serial ports and rank them by DSI-dongle likelihood (best first)."""
    from serial.tools.list_ports import comports  # lazy import

    out: list[PortCandidate] = []
    for p in comports():
        score, reasons = _score(p)
        out.append(PortCandidate(
            device=p.device,
            description=p.description or "",
            manufacturer=p.manufacturer or "",
            hwid=p.hwid or "",
            score=score,
            reasons=reasons,
        ))
    out.sort(key=lambda c: c.score, reverse=True)
    return out


def find_dsi_port(min_score: int = 6) -> Optional[str]:
    """Return the most likely DSI Bluetooth COM port, or ``None``.

    A score of 6 corresponds to "a paired BT device with a real MAC" — the
    minimum signature we trust without an explicit device probe.
    """
    cands = list_candidates()
    if not cands:
        return None
    best = cands[0]
    return best.device if best.score >= min_score else None


def pretty_print(candidates: list[PortCandidate]) -> str:
    rows = ["PORT    SCORE  DESCRIPTION"]
    for c in candidates:
        rows.append(f"{c.device:<7} {c.score:<5}  {c.description}")
        for r in c.reasons:
            rows.append(f"          - {r}")
    return "\n".join(rows)
