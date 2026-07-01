"""Structured logging configuration.

A single ``configure_logging`` helper gives every CLI command and library call a
consistent, timestamped log format without any hidden global state beyond the
standard :mod:`logging` module.
"""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: int | str = logging.INFO) -> None:
    """Configure root logging once, idempotently.

    Parameters
    ----------
    level:
        Logging level (name or numeric). Defaults to ``INFO``.
    """
    global _CONFIGURED
    if isinstance(level, str):
        level = logging.getLevelName(level.upper())
    root = logging.getLogger()
    if not _CONFIGURED:
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(logging.Formatter(_FMT, datefmt=_DATEFMT))
        root.addHandler(handler)
        _CONFIGURED = True
    root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """Return a module logger, ensuring logging is configured."""
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(name)
