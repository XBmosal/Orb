"""Deterministic execution model.

Combines the partial-fill models (:mod:`orb_capacity.fills`) with a transparent
per-share cost stack (half-spread + square-root market impact + commissions +
fees + optional execution noise) to turn a *theoretical* trade log into an
*execution-adjusted* one, at a configurable order size and scenario.

Modeling choices (all documented in the paper's Execution-model section):

- Entry child fills reference the theoretical entry price; exit child fills
  reference the theoretical exit price. This isolates modeled execution COST
  (spread + impact + fees) from incidental price drift during liquidation.
- A trade can only exit the quantity it managed to enter. Exit uses forced
  end-of-day liquidation on the final available bar of the exit window.
- Minute-bar volume is used as a proxy for available liquidity — a SIMPLIFYING
  assumption; it is not order-book depth.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import BaselineConfig
from .fills import Bar, advanced_fill, simple_fill
from .logging_config import get_logger
from .models import ExecutionResult, ScenarioSpec
from .sessions import eod_exit_index, iter_sessions
from .strategy import simulate_session

log = get_logger(__name__)


@dataclass
class TradeExecContext:
    """Forward bar volumes for one trade's entry and exit windows."""

    direction: str
    entry_ref_price: float
    exit_ref_price: float
    entry_volumes: list[float]
    exit_volumes: list[float]
    entry_bar_volume: float
    exit_bar_volume: float
    risk_per_share: float


class ExecutionContext:
    """Maps a trade key (date string) to its :class:`TradeExecContext`.

    Built by replaying the frozen strategy over the bars, so the advanced
    multi-bar fill model has real forward volumes without bloating the trade log.
    """

    def __init__(self, mapping: dict[str, TradeExecContext]) -> None:
        self._map = mapping

    def get(self, date_key: str) -> TradeExecContext | None:
        return self._map.get(date_key)

    def __len__(self) -> int:
        return len(self._map)


def build_execution_context(bars: pd.DataFrame, cfg: BaselineConfig) -> ExecutionContext:
    """Replay the strategy to capture per-trade forward volume windows."""
    mapping: dict[str, TradeExecContext] = {}
    for day, session in iter_sessions(bars):
        st = simulate_session(session, cfg)
        if st is None:
            continue
        eod_idx = eod_exit_index(session, cfg.session.eod_exit_time)
        entry_slice = session.iloc[st.entry_idx : eod_idx + 1]
        exit_slice = session.iloc[st.exit_idx : eod_idx + 1]
        mapping[str(day)] = TradeExecContext(
            direction=st.direction.value,
            entry_ref_price=st.entry_price,
            exit_ref_price=st.exit_price,
            entry_volumes=entry_slice["volume"].astype(float).tolist() or [0.0],
            exit_volumes=exit_slice["volume"].astype(float).tolist() or [0.0],
            entry_bar_volume=float(session.at[st.entry_idx, "volume"]),
            exit_bar_volume=float(session.at[st.exit_idx, "volume"]),
            risk_per_share=st.risk_per_share,
        )
    log.info("Built execution context for %d trades.", len(mapping))
    return ExecutionContext(mapping)


def _fill_entry_exit(
    scenario: ScenarioSpec,
    is_long: bool,
    entry_ref: float,
    exit_ref: float,
    entry_bars: list[Bar],
    exit_bars: list[Bar],
    noise_cost_per_share: float,
    risk_per_share: float,
) -> ExecutionResult:
    """Core fill + cost calculation shared by the simple and advanced paths."""
    order = scenario.order_size

    if scenario.fill_model == "advanced":
        entry_fr = advanced_fill(
            order, entry_bars, scenario.max_participation,
            scenario.impact_scale_bps, scenario.half_spread_dollars, is_buy=is_long,
        )
    else:
        entry_fr = simple_fill(
            order, entry_bars[0], scenario.max_participation,
            scenario.impact_scale_bps, scenario.half_spread_dollars, is_buy=is_long,
        )

    filled = entry_fr.filled_qty
    if filled <= 0:
        return ExecutionResult(
            requested_qty=order, filled_qty=0.0, rejected_qty=order, fill_rate=0.0,
            entry_vwap=entry_ref, exit_vwap=exit_ref,
            entry_slippage_per_share=0.0, exit_slippage_per_share=0.0,
            total_cost=0.0, net_pnl=0.0, net_pnl_per_requested_share=0.0,
            net_pnl_per_filled_share=0.0, net_r=0.0, execution_duration_bars=0,
            entry_child_fills=0, exit_child_fills=0,
            participation_rate=order / entry_bars[0].volume if entry_bars[0].volume > 0 else float("inf"),
            incomplete_fill_flag=True,
        )

    # Exit only what we entered; force liquidation by end of day.
    if scenario.fill_model == "advanced":
        exit_fr = advanced_fill(
            filled, exit_bars, scenario.max_participation,
            scenario.impact_scale_bps, scenario.half_spread_dollars,
            is_buy=not is_long, force_complete_on_last=True,
        )
    else:
        exit_fr = simple_fill(
            filled, exit_bars[0], max(scenario.max_participation, 1.0),  # forced liquidation
            scenario.impact_scale_bps, scenario.half_spread_dollars, is_buy=not is_long,
        )

    entry_vwap = entry_fr.vwap
    exit_vwap = exit_fr.vwap
    per_side_fixed = scenario.commission_per_share + scenario.fees_per_share

    if is_long:
        gross_ps = exit_ref - entry_ref
        net_ps = (exit_vwap - entry_vwap) - 2 * per_side_fixed - noise_cost_per_share
        entry_slip = entry_vwap - entry_ref
        exit_slip = exit_ref - exit_vwap
    else:
        gross_ps = entry_ref - exit_ref
        net_ps = (entry_vwap - exit_vwap) - 2 * per_side_fixed - noise_cost_per_share
        entry_slip = entry_ref - entry_vwap
        exit_slip = exit_vwap - exit_ref

    risk = max(risk_per_share, 1e-9)
    net_pnl = net_ps * filled
    total_cost = (gross_ps - net_ps) * filled

    return ExecutionResult(
        requested_qty=order,
        filled_qty=filled,
        rejected_qty=entry_fr.rejected_qty,
        fill_rate=entry_fr.fill_rate,
        entry_vwap=entry_vwap,
        exit_vwap=exit_vwap,
        entry_slippage_per_share=entry_slip,
        exit_slippage_per_share=exit_slip,
        total_cost=total_cost,
        net_pnl=net_pnl,
        net_pnl_per_requested_share=net_pnl / order if order > 0 else 0.0,
        net_pnl_per_filled_share=net_ps,
        net_r=net_ps / risk,
        execution_duration_bars=entry_fr.n_bars_used + exit_fr.n_bars_used,
        entry_child_fills=entry_fr.n_child_fills,
        exit_child_fills=exit_fr.n_child_fills,
        participation_rate=(order / entry_bars[0].volume) if entry_bars[0].volume > 0 else float("inf"),
        incomplete_fill_flag=entry_fr.rejected_qty > 1e-9,
        forced_liquidation_flag=getattr(exit_fr, "forced_liquidation", False),
    )


def execute_trade(
    trade_row: dict,
    scenario: ScenarioSpec,
    ctx: TradeExecContext | None = None,
    noise_cost_per_share: float = 0.0,
) -> ExecutionResult:
    """Execute a single trade at ``scenario``.

    If a :class:`TradeExecContext` is supplied, the advanced multi-bar model can
    use real forward volumes; otherwise the single-bar entry/exit volumes from
    the trade row are used (simple mode).
    """
    is_long = str(trade_row["direction"]) == "long"
    risk = float(trade_row["initial_risk_per_share"])

    if ctx is not None:
        entry_ref = ctx.entry_ref_price
        exit_ref = ctx.exit_ref_price
        entry_bars = [Bar(entry_ref, v) for v in ctx.entry_volumes] or [Bar(entry_ref, 0.0)]
        exit_bars = [Bar(exit_ref, v) for v in ctx.exit_volumes] or [Bar(exit_ref, 0.0)]
    else:
        entry_ref = float(trade_row["theoretical_entry_price"])
        exit_ref = float(trade_row["theoretical_exit_price"])
        entry_bars = [Bar(entry_ref, float(trade_row["entry_bar_volume"]))]
        exit_bars = [Bar(exit_ref, float(trade_row["exit_bar_volume"]))]

    return _fill_entry_exit(
        scenario, is_long, entry_ref, exit_ref, entry_bars, exit_bars,
        noise_cost_per_share, risk,
    )


def execute_trades(
    trade_log: pd.DataFrame,
    scenario: ScenarioSpec,
    ctx: ExecutionContext | None = None,
) -> pd.DataFrame:
    """Execute every trade in ``trade_log`` at ``scenario``; return a merged frame.

    The output contains the trade identity columns plus all execution-result
    fields, one row per trade.
    """
    records = []
    for _, row in trade_log.iterrows():
        tctx = ctx.get(str(row["date"])) if ctx is not None else None
        res = execute_trade(row.to_dict(), scenario, ctx=tctx)
        rec = {
            "date": row["date"],
            "direction": row["direction"],
            "development_or_test_partition": row["development_or_test_partition"],
            "gross_r_multiple": row["gross_r_multiple"],
            "initial_risk_per_share": row["initial_risk_per_share"],
            "order_size": scenario.order_size,
            "impact_scale_bps": scenario.impact_scale_bps,
            "half_spread_dollars": scenario.half_spread_dollars,
            "max_participation": scenario.max_participation,
            "fill_model": scenario.fill_model,
            **res.to_dict(),
        }
        records.append(rec)
    return pd.DataFrame.from_records(records)


def scenario_from_baseline(cfg: BaselineConfig, order_size: float | None = None) -> ScenarioSpec:
    """Build a :class:`ScenarioSpec` from the frozen baseline execution block."""
    be = cfg.raw["baseline_execution"]
    return ScenarioSpec(
        order_size=float(order_size if order_size is not None else be["order_size_shares"]),
        impact_scale_bps=float(be["impact_scale_bps"]),
        half_spread_dollars=float(be["half_spread_dollars"]),
        max_participation=float(be["max_participation"]),
        entry_delay_bars=int(be["entry_delay_bars"]),
        commission_per_share=float(be["commission_per_share"]),
        fees_per_share=float(be["fees_per_share"]),
        fill_model=str(be["fill_model"]),
    )
