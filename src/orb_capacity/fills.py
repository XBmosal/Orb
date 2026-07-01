"""Partial-fill models (simple and advanced multi-bar VWAP).

Both models are pure functions over an explicit sequence of ``(price, volume)``
bars, so they are exhaustively testable without any market-data dependency and
can never accidentally consult a bar before it occurs (the caller supplies bars
in time order and the models only ever move forward through them).

Impact is applied per child fill using the transparent, SIMPLIFIED model:

    participation_rate = child_qty / bar_volume
    impact_bps         = impact_scale_bps * sqrt(participation_rate)
    impact_dollars     = base_price * impact_bps / 10_000

Buys pay half-spread + impact above the reference; sells receive half-spread +
impact below it. Minute-bar volume is NOT order-book liquidity; see the paper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Bar:
    """A minimal bar for fill simulation: a reference price and a share volume."""

    price: float
    volume: float


@dataclass
class FillResult:
    """Outcome of filling a requested quantity."""

    requested_qty: float
    filled_qty: float
    rejected_qty: float
    vwap: float                       # volume-weighted average fill price (all-in per share)
    n_child_fills: int
    n_bars_used: int
    child_qtys: list[float] = field(default_factory=list)
    child_prices: list[float] = field(default_factory=list)
    forced_liquidation: bool = False

    @property
    def fill_rate(self) -> float:
        return self.filled_qty / self.requested_qty if self.requested_qty > 0 else 0.0


def impact_bps(participation_rate: float, impact_scale_bps: float) -> float:
    """Square-root market-impact model in basis points (>= 0)."""
    if participation_rate <= 0:
        return 0.0
    return impact_scale_bps * math.sqrt(participation_rate)


def _fill_price(base_price: float, half_spread: float, impact_dollars: float, is_buy: bool) -> float:
    """All-in per-share fill price for one child fill."""
    adverse = half_spread + impact_dollars
    return base_price + adverse if is_buy else base_price - adverse


def simple_fill(
    requested_qty: float,
    bar: Bar,
    max_participation: float,
    impact_scale_bps: float,
    half_spread: float,
    is_buy: bool,
) -> FillResult:
    """Simple mode: fill up to ``max_participation * bar.volume`` on a single bar;
    reject the remainder.

    The filled quantity's impact is computed from its own participation rate.
    """
    if requested_qty <= 0:
        return FillResult(requested_qty, 0.0, 0.0, bar.price, 0, 0)
    cap = max(0.0, max_participation * max(bar.volume, 0.0))
    filled = min(requested_qty, cap)
    rejected = requested_qty - filled
    if filled <= 0:
        return FillResult(requested_qty, 0.0, requested_qty, bar.price, 0, 0)
    part = filled / bar.volume if bar.volume > 0 else 1.0
    imp = bar.price * impact_bps(part, impact_scale_bps) / 10_000.0
    price = _fill_price(bar.price, half_spread, imp, is_buy)
    return FillResult(
        requested_qty=requested_qty,
        filled_qty=filled,
        rejected_qty=rejected,
        vwap=price,
        n_child_fills=1,
        n_bars_used=1,
        child_qtys=[filled],
        child_prices=[price],
    )


def advanced_fill(
    requested_qty: float,
    bars: list[Bar],
    max_participation: float,
    impact_scale_bps: float,
    half_spread: float,
    is_buy: bool,
    force_complete_on_last: bool = False,
) -> FillResult:
    """Advanced mode: carry unfilled quantity across subsequent bars.

    Each bar fills at most ``max_participation * bar.volume``; impact is applied
    per child fill from that child's participation rate; the all-in VWAP is
    returned. If quantity remains after the last bar it is rejected — unless
    ``force_complete_on_last`` (forced end-of-day liquidation), in which case the
    remainder is filled on the final bar at its (higher-participation) impact.

    ``bars`` must be supplied in strict time order; the function only advances
    forward, so it cannot use a bar before it occurs.
    """
    if requested_qty <= 0 or not bars:
        base = bars[0].price if bars else 0.0
        return FillResult(requested_qty, 0.0, requested_qty, base, 0, 0)

    remaining = float(requested_qty)
    notional = 0.0
    child_qtys: list[float] = []
    child_prices: list[float] = []
    bars_used = 0
    forced = False

    n = len(bars)
    for j, bar in enumerate(bars):
        if remaining <= 1e-12:
            break
        bars_used += 1
        cap = max(0.0, max_participation * max(bar.volume, 0.0))
        is_last = j == n - 1
        take = min(remaining, cap)
        if is_last and force_complete_on_last and remaining > cap:
            take = remaining  # forced liquidation absorbs the remainder
            forced = True
        if take <= 0:
            continue
        part = take / bar.volume if bar.volume > 0 else 1.0
        imp = bar.price * impact_bps(part, impact_scale_bps) / 10_000.0
        price = _fill_price(bar.price, half_spread, imp, is_buy)
        notional += price * take
        child_qtys.append(take)
        child_prices.append(price)
        remaining -= take

    filled = float(requested_qty) - remaining
    vwap = notional / filled if filled > 0 else bars[0].price
    return FillResult(
        requested_qty=float(requested_qty),
        filled_qty=filled,
        rejected_qty=max(remaining, 0.0),
        vwap=vwap,
        n_child_fills=len(child_qtys),
        n_bars_used=bars_used,
        child_qtys=child_qtys,
        child_prices=child_prices,
        forced_liquidation=forced,
    )
