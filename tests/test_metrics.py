import numpy as np
import pandas as pd

from orb_capacity.metrics import (
    compute_metrics,
    expectancy,
    max_drawdown,
    profit_factor,
    win_rate,
)


def test_profit_factor_hand_calc():
    pnl = [2.0, -1.0, 3.0, -2.0]  # gross profit 5, gross loss 3
    assert profit_factor(pnl) == 5.0 / 3.0


def test_profit_factor_no_losses_is_inf():
    assert profit_factor([1.0, 2.0]) == float("inf")


def test_max_drawdown_hand_calc():
    # equity: 1, 3, 0, 2 -> peak 3 at idx1, trough 0 -> drawdown 3
    pnl = [1.0, 2.0, -3.0, 2.0]
    assert max_drawdown(pnl) == 3.0


def test_max_drawdown_monotonic_is_zero():
    assert max_drawdown([1.0, 1.0, 1.0]) == 0.0


def test_win_rate():
    assert win_rate([1, -1, 2, 0, -3]) == 2 / 5


def test_expectancy():
    assert expectancy([1.0, 2.0, 3.0]) == 2.0


def test_compute_metrics_long_short_split():
    df = pd.DataFrame({
        "direction": ["long", "long", "short", "short"],
        "gross_r_multiple": [2.0, -1.0, 1.0, -1.0],
    })
    m = compute_metrics(df)
    assert m["trade_count"] == 4
    assert m["long_trade_count"] == 2
    assert m["short_trade_count"] == 2
    assert np.isclose(m["long_mean_r"], 0.5)
    assert np.isclose(m["short_mean_r"], 0.0)
