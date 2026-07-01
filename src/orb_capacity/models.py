"""Typed data models used across the pipeline.

Dataclasses keep the intent explicit and give tests stable field names. Heavy
tabular data stays in pandas DataFrames; these dataclasses describe single
records (one trade, one execution result, one opening range).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any


class Direction(StrEnum):
    LONG = "long"
    SHORT = "short"


class ExitReason(StrEnum):
    TARGET = "target"
    STOP = "stop"
    TIME = "time"          # end-of-day / forced exit
    GAP_STOP = "gap_stop"  # gapped through stop at bar open
    GAP_TARGET = "gap_target"
    NO_EXIT_BAR = "no_exit_bar"


class Partition(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"


@dataclass(frozen=True)
class OpeningRange:
    """Extracted opening range for a single session."""

    start: datetime
    end: datetime
    high: float
    low: float
    n_bars: int

    @property
    def width(self) -> float:
        return self.high - self.low

    @property
    def is_valid(self) -> bool:
        return self.n_bars > 0 and self.width > 0 and self.high >= self.low


@dataclass
class Trade:
    """One backtested ORB trade (pre-execution, theoretical prices).

    Field names mirror the required trade-log columns so serialization is a
    straight ``asdict``.
    """

    date: str
    symbol: str
    direction: str
    opening_range_start: str
    opening_range_end: str
    opening_range_high: float
    opening_range_low: float
    opening_range_width: float
    signal_time: str
    signal_price: float
    entry_time: str
    theoretical_entry_price: float
    stop_price: float
    target_price: float
    exit_time: str
    theoretical_exit_price: float
    exit_reason: str
    entry_bar_volume: float
    exit_bar_volume: float
    initial_risk_per_share: float
    gross_pnl_per_share: float
    gross_r_multiple: float
    same_bar_ambiguity: bool
    gap_flag: bool
    incomplete_fill_flag: bool
    data_quality_flags: str
    development_or_test_partition: str
    # Auxiliary fields for regime / decay analysis (not part of the minimal spec).
    session_volume: float = 0.0
    overnight_gap: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionResult:
    """Execution-adjusted outcome for a single trade at a given order size."""

    requested_qty: float
    filled_qty: float
    rejected_qty: float
    fill_rate: float
    entry_vwap: float
    exit_vwap: float
    entry_slippage_per_share: float
    exit_slippage_per_share: float
    total_cost: float                 # total dollar execution cost (all-in)
    net_pnl: float                    # total dollar net P&L on filled quantity
    net_pnl_per_requested_share: float
    net_pnl_per_filled_share: float
    net_r: float                      # net P&L expressed in R (per filled share / initial risk)
    execution_duration_bars: int
    entry_child_fills: int
    exit_child_fills: int
    participation_rate: float         # requested / entry-bar volume (pre-cap)
    incomplete_fill_flag: bool = False
    forced_liquidation_flag: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScenarioSpec:
    """A single deterministic execution scenario."""

    order_size: float
    impact_scale_bps: float
    half_spread_dollars: float
    max_participation: float
    entry_delay_bars: int
    commission_per_share: float
    fees_per_share: float
    fill_model: str = "simple"

    def as_key(self) -> tuple:
        return (
            self.order_size,
            self.impact_scale_bps,
            self.half_spread_dollars,
            self.max_participation,
            self.entry_delay_bars,
            self.fill_model,
        )


# Canonical trade-log column order (the minimal required schema first).
TRADE_LOG_COLUMNS: list[str] = [
    "date",
    "symbol",
    "direction",
    "opening_range_start",
    "opening_range_end",
    "opening_range_high",
    "opening_range_low",
    "opening_range_width",
    "signal_time",
    "signal_price",
    "entry_time",
    "theoretical_entry_price",
    "stop_price",
    "target_price",
    "exit_time",
    "theoretical_exit_price",
    "exit_reason",
    "entry_bar_volume",
    "exit_bar_volume",
    "initial_risk_per_share",
    "gross_pnl_per_share",
    "gross_r_multiple",
    "same_bar_ambiguity",
    "gap_flag",
    "incomplete_fill_flag",
    "data_quality_flags",
    "development_or_test_partition",
    "session_volume",
    "overnight_gap",
]
