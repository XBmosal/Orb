from orb_capacity.models import TRADE_LOG_COLUMNS


def test_backtest_produces_expected_columns(synthetic_trade_log):
    tl, _bars, _cfg = synthetic_trade_log
    for col in TRADE_LOG_COLUMNS:
        assert col in tl.columns


def test_one_trade_per_day(synthetic_trade_log):
    tl, _bars, _cfg = synthetic_trade_log
    assert tl["date"].is_unique  # at most one trade per trading date


def test_partitions_are_chronological(synthetic_trade_log):
    import pandas as pd

    tl, _bars, _cfg = synthetic_trade_log
    dev = pd.to_datetime(tl.loc[tl["development_or_test_partition"] == "development", "date"])
    test = pd.to_datetime(tl.loc[tl["development_or_test_partition"] == "test", "date"])
    assert dev.max() < test.min()  # no leakage across the split


def test_risk_positive_and_r_consistent(synthetic_trade_log):
    tl, _bars, _cfg = synthetic_trade_log
    assert (tl["initial_risk_per_share"] > 0).all()
    # gross R = gross pnl / risk
    recomputed = tl["gross_pnl_per_share"] / tl["initial_risk_per_share"]
    assert (recomputed - tl["gross_r_multiple"]).abs().max() < 1e-6


def test_exit_reasons_valid(synthetic_trade_log):
    tl, _bars, _cfg = synthetic_trade_log
    valid = {"target", "stop", "time", "gap_stop", "gap_target", "no_exit_bar"}
    assert set(tl["exit_reason"].unique()).issubset(valid)


def test_reproducible_backtest(synthetic_trade_log):
    from orb_capacity.backtest import run_backtest as rb
    from orb_capacity.data_loader import load_bars
    from orb_capacity.validation import attach_quality_flags

    tl, _bars, cfg = synthetic_trade_log
    bars2 = attach_quality_flags(load_bars(source="synthetic", seed=42))
    tl2 = rb(bars2, cfg)
    assert (tl["gross_r_multiple"].values == tl2["gross_r_multiple"].values).all()
