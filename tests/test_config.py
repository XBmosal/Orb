import pytest

from orb_capacity.config import (
    ConfigError,
    config_hash,
    load_baseline_config,
    load_yaml,
    write_config_snapshot,
)


def test_baseline_config_loads():
    cfg = load_baseline_config()
    assert cfg.symbol == "SPY"
    assert cfg.reward_risk_ratio == 2.0
    assert cfg.max_trades_per_day == 1
    assert cfg.session.opening_range_start == "09:30"
    assert cfg.session.opening_range_end == "09:44"
    assert cfg.session.first_signal_time == "09:45"


def test_split_fractions_sum_to_one():
    cfg = load_baseline_config()
    assert abs(cfg.development_fraction + cfg.test_fraction - 1.0) < 1e-9


def test_config_hash_is_order_invariant():
    a = {"x": 1, "y": 2}
    b = {"y": 2, "x": 1}
    assert config_hash(a) == config_hash(b)


def test_config_hash_changes_with_content():
    assert config_hash({"x": 1}) != config_hash({"x": 2})


def test_missing_config_raises():
    with pytest.raises(ConfigError):
        load_yaml("does_not_exist_12345.yaml")


def test_write_config_snapshot(tmp_path):
    p = write_config_snapshot({"a": 1}, tmp_path, "thing")
    assert p.exists()
    assert "thing.config.json" in str(p)
