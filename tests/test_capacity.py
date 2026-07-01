import numpy as np
import pandas as pd

from orb_capacity.capacity import _zero_crossing, capacity_estimates, summarize_execution


def test_zero_crossing_interpolates():
    sizes = np.array([100.0, 1000.0, 10000.0])
    vals = np.array([1.0, 0.5, -0.5])  # crosses zero between 1000 and 10000
    xc = _zero_crossing(sizes, vals)
    assert 1000.0 < xc < 10000.0


def test_zero_crossing_never_crosses_returns_last():
    sizes = np.array([100.0, 1000.0])
    vals = np.array([1.0, 0.5])
    assert _zero_crossing(sizes, vals) == 1000.0


def test_capacity_definitions_controlled_grid():
    # Controlled single-scenario grid.
    grid = pd.DataFrame({
        "order_size": [100, 1000, 10000, 100000],
        "total_net_profit": [100, 900, 5000, 4000],           # max at 10000
        "net_profit_per_requested_share": [1.0, 0.9, 0.5, -0.1],  # zero-alpha ~ between 10k,100k
        "net_profit_per_filled_share": [1.0, 0.95, 0.8, 0.7],
        "mean_fill_rate": [1.0, 1.0, 0.95, 0.4],              # liquidity (>=0.9) -> 10000
        "profit_factor": [2.0, 1.8, 1.3, 0.8],
        "mean_net_r": [0.3, 0.25, 0.15, -0.05],
        "max_drawdown_r": [5, 6, 8, 20],
    })
    caps = capacity_estimates(grid, min_fill_rate=0.90, min_profit_factor=1.0,
                              min_mean_net_r=0.0, max_drawdown_r=None)
    assert caps.profit_maximizing == 10000.0
    assert caps.liquidity == 10000.0            # last size with fill_rate >= 0.9
    assert caps.risk_adjusted == 10000.0        # last size with PF>=1 and mean R>=0
    assert 10000.0 < caps.zero_alpha_requested <= 100000.0


def test_summarize_execution_basic():
    ex = pd.DataFrame({
        "order_size": [1000, 1000],
        "impact_scale_bps": [10, 10],
        "half_spread_dollars": [0.01, 0.01],
        "max_participation": [0.1, 0.1],
        "fill_model": ["simple", "simple"],
        "net_pnl": [100.0, -50.0],
        "net_r": [0.2, -0.1],
        "filled_qty": [1000.0, 1000.0],
        "requested_qty": [1000.0, 1000.0],
        "rejected_qty": [0.0, 0.0],
        "fill_rate": [1.0, 1.0],
        "entry_slippage_per_share": [0.01, 0.01],
        "exit_slippage_per_share": [0.01, 0.01],
        "execution_duration_bars": [2, 2],
        "participation_rate": [0.001, 0.001],
        "incomplete_fill_flag": [False, False],
    })
    s = summarize_execution(ex)
    assert s["total_net_profit"] == 50.0
    assert s["trade_count"] == 2
    assert s["mean_fill_rate"] == 1.0
