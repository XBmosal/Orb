"""The FROZEN New York opening-range breakout (ORB) strategy.

This module contains *only* the strategy rules, expressed as pure functions over
a single session's bars. It never looks at future sessions and, within a session,
never uses information that would be unavailable at the simulated decision time:

- The opening range is built from 09:30–09:44 bars.
- The first eligible signal bar is 09:45 (a *completed* candle).
- A signal is a completed candle closing STRICTLY beyond the opening range.
- Entry is the NEXT bar's open (never the signal close).
- Stop = opposite side of the opening range; target = 2R.
- At most one trade per day (the first valid signal).
- Exit scanning uses each bar's own OHLC; intrabar stop/target ambiguity is
  resolved conservatively (stop first) and flagged.

The rules are configuration-driven via :class:`~orb_capacity.config.BaselineConfig`
but the *logic* is fixed and frozen.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import BaselineConfig
from .models import Direction, ExitReason, OpeningRange
from .sessions import _parse_hhmm, eod_exit_index, extract_opening_range


@dataclass
class SessionTrade:
    """Result of simulating the strategy on one session (or ``None`` fields when
    no trade occurred)."""

    direction: Direction
    signal_idx: int
    signal_time: pd.Timestamp
    signal_price: float
    entry_idx: int
    entry_time: pd.Timestamp
    entry_price: float
    stop_price: float
    target_price: float
    risk_per_share: float
    exit_idx: int
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: ExitReason
    same_bar_ambiguity: bool
    gap_flag: bool
    opening_range: OpeningRange


def find_first_signal(
    session: pd.DataFrame, opening_range: OpeningRange, first_signal_time: str
) -> tuple[int, Direction] | None:
    """Return ``(signal_idx, direction)`` for the first completed candle that
    closes strictly beyond the opening range at/after ``first_signal_time``.

    Returns ``None`` if no signal occurs. Only *completed* candles at/after the
    first signal time are eligible, so no look-ahead into the opening range.
    """
    t_first = _parse_hhmm(first_signal_time)
    ts = pd.to_datetime(session["timestamp"])
    eligible = session.index[ts.dt.time >= t_first]
    for i in eligible:
        close = float(session.at[i, "close"])
        if close > opening_range.high:
            return int(i), Direction.LONG
        if close < opening_range.low:
            return int(i), Direction.SHORT
    return None


def _simulate_exit(
    session: pd.DataFrame,
    direction: Direction,
    entry_idx: int,
    entry_price: float,
    stop_price: float,
    target_price: float,
    eod_idx: int,
    gap_policy: str,
    same_bar_policy: str,
) -> tuple[int, float, ExitReason, bool, bool]:
    """Scan bars from entry to the forced-exit bar and determine the exit.

    Returns ``(exit_idx, exit_price, exit_reason, same_bar_ambiguity, gap_flag)``.

    Event ordering rules (documented policy):
    - Gaps: if a bar *opens* beyond the stop/target, fill at the achievable open
      price (``achievable_open``), not the theoretical level.
    - Same-bar ambiguity: if a bar's range spans both stop and target and minute
      data cannot order the events, assume the stop occurred first.
    - Forced exit: on the end-of-day bar the position is liquidated at that bar's
      open (time exit) if neither stop nor target has triggered earlier.
    """
    is_long = direction == Direction.LONG
    same_bar = False
    gap = False

    # Scan strictly before the forced-exit bar; the eod bar is a time exit.
    i = entry_idx
    while i < eod_idx:
        o = float(session.at[i, "open"])
        h = float(session.at[i, "high"])
        low = float(session.at[i, "low"])

        # Gap-at-open handling for bars *after* the entry bar (the entry bar's
        # open is the entry price itself, so it cannot gap relative to entry).
        if i > entry_idx:
            if is_long:
                if o <= stop_price:
                    gap = True
                    return i, o, ExitReason.GAP_STOP, same_bar, gap
                if o >= target_price:
                    gap = True
                    return i, o, ExitReason.GAP_TARGET, same_bar, gap
            else:
                if o >= stop_price:
                    gap = True
                    return i, o, ExitReason.GAP_STOP, same_bar, gap
                if o <= target_price:
                    gap = True
                    return i, o, ExitReason.GAP_TARGET, same_bar, gap

        if is_long:
            hit_target = h >= target_price
            hit_stop = low <= stop_price
        else:
            hit_target = low <= target_price
            hit_stop = h >= stop_price

        if hit_target and hit_stop:
            # Ambiguous: minute data cannot establish ordering -> stop first.
            same_bar = True
            if same_bar_policy == "stop_first":
                return i, stop_price, ExitReason.STOP, same_bar, gap
            return i, target_price, ExitReason.TARGET, same_bar, gap
        if hit_target:
            return i, target_price, ExitReason.TARGET, same_bar, gap
        if hit_stop:
            return i, stop_price, ExitReason.STOP, same_bar, gap
        i += 1

    # Forced time exit at the end-of-day bar's open.
    eod_open = float(session.at[eod_idx, "open"])
    return eod_idx, eod_open, ExitReason.TIME, same_bar, gap


def simulate_session(session: pd.DataFrame, cfg: BaselineConfig) -> SessionTrade | None:
    """Run the frozen ORB strategy on one session; return a trade or ``None``.

    ``None`` is returned when the opening range is incomplete/invalid, no signal
    occurs, the entry bar is missing, or the geometry is degenerate (non-positive
    risk).
    """
    sess = cfg.session
    require_complete = bool(cfg.raw["edge_case_policy"]["require_complete_opening_range"])
    orr = extract_opening_range(
        session, sess.opening_range_start, sess.opening_range_end,
        require_complete=require_complete,
    )
    if orr is None:
        return None

    sig = find_first_signal(session, orr, sess.first_signal_time)
    if sig is None:
        return None
    signal_idx, direction = sig

    # Entry is the NEXT bar's open. Missing next bar -> skip (documented policy).
    entry_idx = signal_idx + 1
    if entry_idx >= len(session):
        return None

    eod_idx = eod_exit_index(session, sess.eod_exit_time)
    if eod_idx is None or entry_idx > eod_idx:
        return None

    entry_price = float(session.at[entry_idx, "open"])

    if direction == Direction.LONG:
        stop_price = orr.low
        risk = entry_price - stop_price
        target_price = entry_price + cfg.reward_risk_ratio * risk
    else:
        stop_price = orr.high
        risk = stop_price - entry_price
        target_price = entry_price - cfg.reward_risk_ratio * risk

    if risk <= 0:
        # Degenerate geometry (e.g. entry gapped through the far side of the OR).
        return None

    gap_policy = cfg.raw["edge_case_policy"]["gap_fill"]
    same_bar_policy = cfg.raw["edge_case_policy"]["same_bar_ambiguity"]
    exit_idx, exit_price, exit_reason, same_bar, gap = _simulate_exit(
        session, direction, entry_idx, entry_price, stop_price, target_price,
        eod_idx, gap_policy, same_bar_policy,
    )

    return SessionTrade(
        direction=direction,
        signal_idx=signal_idx,
        signal_time=session.at[signal_idx, "timestamp"],
        signal_price=float(session.at[signal_idx, "close"]),
        entry_idx=entry_idx,
        entry_time=session.at[entry_idx, "timestamp"],
        entry_price=entry_price,
        stop_price=float(stop_price),
        target_price=float(target_price),
        risk_per_share=float(risk),
        exit_idx=exit_idx,
        exit_time=session.at[exit_idx, "timestamp"],
        exit_price=float(exit_price),
        exit_reason=exit_reason,
        same_bar_ambiguity=same_bar,
        gap_flag=gap,
        opening_range=orr,
    )
