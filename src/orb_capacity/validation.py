"""Defensive data-quality validation.

Validation is separated from loading: the loader fixes representational issues;
the validator *detects and reports* substantive data-quality problems and emits
per-bar quality flags without silently mutating prices.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data_providers import REQUIRED_COLUMNS
from .logging_config import get_logger

log = get_logger(__name__)


class DataValidationError(Exception):
    """Raised for fatal, structural data problems (e.g. missing columns)."""


@dataclass
class ValidationReport:
    """Summary of validation findings."""

    n_bars: int
    n_sessions: int
    issues: dict[str, int] = field(default_factory=dict)
    fatal: list[str] = field(default_factory=list)

    @property
    def is_ok(self) -> bool:
        return not self.fatal

    def summary(self) -> str:
        lines = [
            f"Validation over {self.n_bars} bars / {self.n_sessions} sessions",
            f"  status: {'OK' if self.is_ok else 'FATAL'}",
        ]
        for k, v in sorted(self.issues.items()):
            lines.append(f"  issue[{k}]: {v}")
        for f in self.fatal:
            lines.append(f"  FATAL: {f}")
        return "\n".join(lines)


def _bar_quality_flags(df: pd.DataFrame) -> pd.Series:
    """Return a per-bar semicolon-joined string of quality flags (empty if clean)."""
    flags = [""] * len(df)
    o, h, lo_, c, v = (df[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))

    def mark(mask: np.ndarray, tag: str) -> None:
        idx = np.nonzero(mask)[0]
        for i in idx:
            flags[i] = f"{flags[i]};{tag}" if flags[i] else tag

    mark(v < 0, "neg_volume")
    mark(v == 0, "zero_volume")
    mark(~np.isfinite(o) | ~np.isfinite(h) | ~np.isfinite(lo_) | ~np.isfinite(c), "nan_price")
    mark(h < lo_, "high_lt_low")
    mark(h < np.maximum(o, c) - 1e-9, "high_below_body")
    mark(lo_ > np.minimum(o, c) + 1e-9, "low_above_body")
    mark((o <= 0) | (c <= 0) | (h <= 0) | (lo_ <= 0), "nonpositive_price")
    return pd.Series(flags, index=df.index, name="data_quality_flags")


def validate_bars(df: pd.DataFrame, raise_on_fatal: bool = False) -> tuple[ValidationReport, pd.Series]:
    """Validate normalized bars.

    Returns a :class:`ValidationReport` and a per-bar ``data_quality_flags`` Series.
    Missing required columns and empty input are fatal; bad OHLC relationships,
    zero/negative volume, and duplicates are reported as (non-fatal) issues so the
    strategy can flag or skip affected sessions.
    """
    report = ValidationReport(n_bars=len(df), n_sessions=0)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        report.fatal.append(f"missing_columns:{missing}")
        if raise_on_fatal:
            raise DataValidationError(f"Missing required columns: {missing}")
        return report, pd.Series([], dtype=object)

    if len(df) == 0:
        report.fatal.append("empty_dataset")
        if raise_on_fatal:
            raise DataValidationError("Empty dataset.")
        return report, pd.Series([], dtype=object)

    ts = pd.to_datetime(df["timestamp"])
    report.n_sessions = int(pd.Series(ts.dt.date).nunique())

    # Ordering / duplicates.
    if not ts.is_monotonic_increasing:
        report.issues["unsorted_timestamps"] = int((ts.diff().dt.total_seconds() < 0).sum())
    dup = int(ts.duplicated().sum())
    if dup:
        report.issues["duplicate_timestamps"] = dup

    flags = _bar_quality_flags(df)
    counts: dict[str, int] = {}
    for f in flags:
        if not f:
            continue
        for tag in f.split(";"):
            counts[tag] = counts.get(tag, 0) + 1
    report.issues.update(counts)

    log.info("\n%s", report.summary())
    return report, flags


def attach_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with a ``data_quality_flags`` column attached."""
    _, flags = validate_bars(df)
    out = df.copy()
    out["data_quality_flags"] = flags.values if len(flags) else ""
    return out
