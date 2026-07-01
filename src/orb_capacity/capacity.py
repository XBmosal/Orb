"""Deterministic capacity analysis.

Runs the execution model over an order-size grid (and an assumption grid) and
summarizes each scenario, then computes several *distinct* capacity definitions.
Every scenario is retained — profitable or not — so nothing is cherry-picked.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BaselineConfig
from .execution import ExecutionContext, execute_trades
from .logging_config import get_logger
from .metrics import max_drawdown, profit_factor
from .models import ScenarioSpec

log = get_logger(__name__)


def summarize_execution(exec_df: pd.DataFrame) -> dict:
    """Aggregate one executed scenario into a single summary row."""
    n = len(exec_df)
    order = float(exec_df["order_size"].iloc[0]) if n else float("nan")
    net = exec_df["net_pnl"].to_numpy(dtype=float)
    net_r = exec_df["net_r"].to_numpy(dtype=float)
    filled = exec_df["filled_qty"].to_numpy(dtype=float)
    requested = exec_df["requested_qty"].to_numpy(dtype=float)
    slip = (exec_df["entry_slippage_per_share"] + exec_df["exit_slippage_per_share"]).to_numpy(float)
    return {
        "order_size": order,
        "impact_scale_bps": float(exec_df["impact_scale_bps"].iloc[0]) if n else float("nan"),
        "half_spread_dollars": float(exec_df["half_spread_dollars"].iloc[0]) if n else float("nan"),
        "max_participation": float(exec_df["max_participation"].iloc[0]) if n else float("nan"),
        "fill_model": str(exec_df["fill_model"].iloc[0]) if n else "",
        "trade_count": n,
        "total_net_profit": float(net.sum()),
        "net_profit_per_requested_share": float(net.sum() / requested.sum()) if requested.sum() else float("nan"),
        "net_profit_per_filled_share": float(net.sum() / filled.sum()) if filled.sum() else float("nan"),
        "mean_net_r": float(np.nanmean(net_r)) if n else float("nan"),
        "median_net_r": float(np.nanmedian(net_r)) if n else float("nan"),
        "profit_factor": profit_factor(net),
        "max_drawdown_r": max_drawdown(net_r),
        "mean_fill_rate": float(exec_df["fill_rate"].mean()) if n else float("nan"),
        "rejection_rate": float(exec_df["rejected_qty"].sum() / requested.sum()) if requested.sum() else float("nan"),
        "avg_slippage_per_share": float(np.nanmean(slip)) if n else float("nan"),
        "avg_execution_duration_bars": float(exec_df["execution_duration_bars"].mean()) if n else float("nan"),
        "avg_participation_rate": float(np.nanmean(np.minimum(exec_df["participation_rate"].to_numpy(float), 1e6))) if n else float("nan"),
        "incomplete_fill_share": float((exec_df["incomplete_fill_flag"]).mean()) if n else float("nan"),
    }


def run_capacity_grid(
    trade_log: pd.DataFrame,
    ctx: ExecutionContext | None,
    order_sizes: list[float],
    base_scenario: ScenarioSpec,
    partition: str | None = None,
) -> pd.DataFrame:
    """Execute the base scenario across ``order_sizes`` (optionally on one partition)."""
    tl = trade_log
    if partition is not None:
        tl = tl[tl["development_or_test_partition"] == partition]
    rows = []
    for size in order_sizes:
        scen = ScenarioSpec(
            order_size=float(size),
            impact_scale_bps=base_scenario.impact_scale_bps,
            half_spread_dollars=base_scenario.half_spread_dollars,
            max_participation=base_scenario.max_participation,
            entry_delay_bars=base_scenario.entry_delay_bars,
            commission_per_share=base_scenario.commission_per_share,
            fees_per_share=base_scenario.fees_per_share,
            fill_model=base_scenario.fill_model,
        )
        ex = execute_trades(tl, scen, ctx)
        rows.append(summarize_execution(ex))
    return pd.DataFrame(rows)


def run_sensitivity_grid(
    trade_log: pd.DataFrame,
    ctx: ExecutionContext | None,
    order_sizes: list[float],
    impact_scales: list[float],
    half_spreads: list[float],
    participations: list[float],
    commission_per_share: float,
    fees_per_share: float,
    fill_model: str = "simple",
    partition: str | None = None,
) -> pd.DataFrame:
    """Full deterministic assumption sweep. Returns one summary row per
    (order_size, impact_scale, half_spread, participation) combination."""
    tl = trade_log
    if partition is not None:
        tl = tl[tl["development_or_test_partition"] == partition]
    rows = []
    combos = list(itertools.product(order_sizes, impact_scales, half_spreads, participations))
    log.info("Running deterministic sensitivity grid: %d scenarios.", len(combos))
    for size, imp, hs, part in combos:
        scen = ScenarioSpec(
            order_size=float(size), impact_scale_bps=float(imp), half_spread_dollars=float(hs),
            max_participation=float(part), entry_delay_bars=0,
            commission_per_share=commission_per_share, fees_per_share=fees_per_share,
            fill_model=fill_model,
        )
        ex = execute_trades(tl, scen, ctx)
        rows.append(summarize_execution(ex))
    return pd.DataFrame(rows)


# --- Capacity definitions ---------------------------------------------------

@dataclass
class CapacityEstimates:
    profit_maximizing: float
    zero_alpha_requested: float
    zero_alpha_filled: float
    liquidity: float
    risk_adjusted: float

    def as_dict(self) -> dict[str, float]:
        return {
            "profit_maximizing_capacity": self.profit_maximizing,
            "zero_alpha_capacity_requested": self.zero_alpha_requested,
            "zero_alpha_capacity_filled": self.zero_alpha_filled,
            "liquidity_capacity": self.liquidity,
            "risk_adjusted_capacity": self.risk_adjusted,
        }


def _zero_crossing(sizes: np.ndarray, values: np.ndarray) -> float:
    """Interpolate (in log-order space) the order size where ``values`` first
    crosses from positive to non-positive. Returns the last size if it never
    crosses, or the first size if it starts non-positive.
    """
    if len(sizes) == 0:
        return float("nan")
    if values[0] <= 0:
        return float(sizes[0])
    for i in range(1, len(sizes)):
        if values[i] <= 0:
            x0, x1 = np.log10(sizes[i - 1]), np.log10(sizes[i])
            y0, y1 = values[i - 1], values[i]
            if y1 == y0:
                return float(sizes[i])
            xc = x0 + (0 - y0) * (x1 - x0) / (y1 - y0)
            return float(10**xc)
    return float(sizes[-1])


def capacity_estimates(
    grid: pd.DataFrame,
    min_fill_rate: float = 0.90,
    min_profit_factor: float = 1.0,
    min_mean_net_r: float = 0.0,
    max_drawdown_r: float | None = None,
) -> CapacityEstimates:
    """Compute the deterministic capacity definitions from a single-scenario grid
    (one row per order size, sorted ascending)."""
    g = grid.sort_values("order_size").reset_index(drop=True)
    sizes = g["order_size"].to_numpy(dtype=float)

    profit_max = float(g.loc[g["total_net_profit"].idxmax(), "order_size"]) if len(g) else float("nan")

    zero_req = _zero_crossing(sizes, g["net_profit_per_requested_share"].to_numpy(float))
    zero_fill = _zero_crossing(sizes, g["net_profit_per_filled_share"].to_numpy(float))

    liq = g[g["mean_fill_rate"] >= min_fill_rate]
    liquidity = float(liq["order_size"].max()) if len(liq) else float("nan")

    ok = (g["profit_factor"] >= min_profit_factor) & (g["mean_net_r"] >= min_mean_net_r)
    if max_drawdown_r is not None:
        ok &= g["max_drawdown_r"] <= max_drawdown_r
    ra = g[ok]
    risk_adj = float(ra["order_size"].max()) if len(ra) else float("nan")

    return CapacityEstimates(profit_max, zero_req, zero_fill, liquidity, risk_adj)


def default_order_grid_from_config(cfg: BaselineConfig, exec_cfg: dict) -> list[float]:
    """The order-size grid from the execution-scenarios config."""
    return [float(x) for x in exec_cfg["order_size_grid"]]
