"""Small helpers shared across the package."""
from __future__ import annotations

import logging
import os
import sys
from typing import Iterable

logger = logging.getLogger("dsi_lsl")


def setup_logging(verbose: bool = False) -> None:
    """Configure a single stderr handler with a sensible format."""
    level = logging.DEBUG if verbose else logging.INFO
    if logger.handlers:
        logger.setLevel(level)
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)-7s %(name)s: %(message)s",
                                           datefmt="%H:%M:%S"))
    logger.addHandler(handler)
    logger.setLevel(level)


def env_default(env_var: str, fallback: str) -> str:
    """Read an env var or return the fallback."""
    return os.environ.get(env_var, fallback)


def fmt_channels(names: Iterable[str], max_width: int = 80) -> str:
    """Pretty print channel labels on a single (wrapped) line."""
    out, line = [], ""
    for n in names:
        chunk = (", " if line else "") + n
        if len(line) + len(chunk) > max_width:
            out.append(line)
            line = n
        else:
            line += chunk
    if line:
        out.append(line)
    return "\n".join(out)
