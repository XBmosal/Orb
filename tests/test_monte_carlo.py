import numpy as np
import pandas as pd

from orb_capacity.bootstrap import moving_block_indices, resample_indices
from orb_capacity.config import load_yaml
from orb_capacity.monte_carlo import (
    MCConfig,
    monte_carlo_confidence_capacity,
    pivot_surface,
    run_monte_carlo,
    run_surface_grid,
    sample_distribution,
    summarize_trials,
)


def _mc():
    return MCConfig.from_yaml(load_yaml("monte_carlo.yaml"))


def test_same_seed_identical(synthetic_trade_log):
    tl, _b, _c = synthetic_trade_log
    mc = _mc()
    a = run_monte_carlo(tl, 10000, mc, n_trials=300, seed=42)
    b = run_monte_carlo(tl, 10000, mc, n_trials=300, seed=42)
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)


def test_different_seed_differs(synthetic_trade_log):
    tl, _b, _c = synthetic_trade_log
    mc = _mc()
    a = run_monte_carlo(tl, 10000, mc, n_trials=300, seed=42)
    b = run_monte_carlo(tl, 10000, mc, n_trials=300, seed=7)
    assert not np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)


def test_probabilities_in_unit_interval(synthetic_trade_log):
    tl, _b, _c = synthetic_trade_log
    mc = _mc()
    trials = run_monte_carlo(tl, 50000, mc, n_trials=500, seed=42)
    s = summarize_trials(trials, mc.confidence)
    for k, v in s.items():
        if k.startswith("prob_"):
            assert 0.0 <= v <= 1.0


def test_percentiles_ordered(synthetic_trade_log):
    tl, _b, _c = synthetic_trade_log
    mc = _mc()
    trials = run_monte_carlo(tl, 10000, mc, n_trials=500, seed=42)
    s = summarize_trials(trials, mc.confidence)
    assert s["p5_total_net_profit"] <= s["median_total_net_profit"] <= s["p95_total_net_profit"]
    assert s["p5_net_r"] <= s["median_net_r"] <= s["p95_net_r"]


def test_sampled_spread_never_negative():
    rng = np.random.default_rng(0)
    spec = load_yaml("monte_carlo.yaml")["uncertainty"]["half_spread_dollars"]
    x = sample_distribution(spec, 10000, rng)
    assert (x >= 0).all()


def test_sampled_volume_multiplier_positive():
    rng = np.random.default_rng(0)
    spec = load_yaml("monte_carlo.yaml")["uncertainty"]["volume_multiplier"]
    x = sample_distribution(spec, 10000, rng)
    assert (x > 0).all()


def test_fill_probability_in_unit_interval():
    rng = np.random.default_rng(0)
    spec = load_yaml("monte_carlo.yaml")["uncertainty"]["fill_probability"]
    x = sample_distribution(spec, 10000, rng)
    assert (x >= 0).all() and (x <= 1).all()


def test_impact_lognormal_bounded():
    rng = np.random.default_rng(0)
    spec = load_yaml("monte_carlo.yaml")["uncertainty"]["impact_scale_bps"]
    x = sample_distribution(spec, 10000, rng)
    assert (x >= spec["min_bps"]).all() and (x <= spec["max_bps"]).all()


def test_surface_grid_dimensions(synthetic_trade_log):
    tl, _b, _c = synthetic_trade_log
    mc = _mc()
    orders = [1000, 10000, 100000]
    impacts = [2.5, 10, 30]
    surf = run_surface_grid(tl, orders, impacts, mc, n_trials=200,
                            fixed={"participation": 1.0})
    assert len(surf) == len(orders) * len(impacts)
    o, i, z = pivot_surface(surf, "prob_positive_profit")
    assert z.shape == (len(impacts), len(orders))


def test_surface_values_match_summary(synthetic_trade_log):
    tl, _b, _c = synthetic_trade_log
    mc = _mc()
    orders = [1000, 100000]
    impacts = [2.5, 50]
    surf = run_surface_grid(tl, orders, impacts, mc, n_trials=200,
                            fixed={"participation": 1.0})
    o, i, z = pivot_surface(surf, "prob_positive_profit")
    # z[row=impact, col=order] must equal the long-form row value.
    for r, imp in enumerate(i):
        for c, size in enumerate(o):
            row = surf[(surf["order_size"] == size) & (surf["impact_scale_bps"] == imp)]
            assert np.isclose(z[r, c], row["prob_positive_profit"].iloc[0])


def test_block_bootstrap_retains_contiguous_blocks():
    rng = np.random.default_rng(0)
    idx = moving_block_indices(100, block_size=5, rng=rng, target_n=100)
    # first block must be 5 consecutive indices
    first = idx[:5]
    assert np.all(np.diff(first) == 1)


def test_resample_indices_valid_range(synthetic_trade_log):
    tl, _b, _c = synthetic_trade_log
    rng = np.random.default_rng(0)
    for method in ["iid", "day", "week", "moving_block", "stationary_block", "regime"]:
        idx = resample_indices(tl, method, rng, block_size=5)
        assert idx.min() >= 0 and idx.max() < len(tl)


def test_confidence_capacity_controlled():
    curve = pd.DataFrame({
        "order_size": [100, 1000, 10000, 100000],
        "prob_positive_profit": [1.0, 0.9, 0.7, 0.3],       # >=0.6 up to 10000
        "prob_positive_mean_r": [1.0, 0.9, 0.6, 0.2],       # >=0.75 up to 1000
        "prob_profit_factor_gt1": [1.0, 0.8, 0.5, 0.1],     # >=0.75 up to 1000
    })
    conf = {"prob_positive_profit": 0.6, "prob_positive_mean_r": 0.75,
            "prob_profit_factor_gt1": 0.75}
    caps = monte_carlo_confidence_capacity(curve, conf)
    assert caps["capacity_prob_positive_profit"] == 10000.0
    assert caps["capacity_prob_positive_mean_r"] == 1000.0
    assert caps["capacity_prob_profit_factor_gt1"] == 1000.0
