"""Configuration loading and deterministic hashing.

Every result artifact is stamped with a hash of the configuration that produced
it, so any table or chart can be traced back to its exact assumptions. Configs
are plain dictionaries loaded from YAML; small typed accessors are provided for
the most-used values.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Project root is three levels up from this file: src/orb_capacity/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


class ConfigError(Exception):
    """Raised when a configuration file is missing or structurally invalid."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary.

    Raises
    ------
    ConfigError
        If the file is missing or does not parse to a mapping.
    """
    p = Path(path)
    if not p.is_absolute():
        # Resolve relative paths against the config directory first, then the root.
        candidate = CONFIG_DIR / p
        p = candidate if candidate.exists() else (PROJECT_ROOT / p)
    if not p.exists():
        raise ConfigError(f"Configuration file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration file did not parse to a mapping: {p}")
    return data


def config_hash(config: dict[str, Any], length: int = 12) -> str:
    """Return a short, stable hash of a configuration dictionary.

    The dictionary is serialized with sorted keys so the hash is invariant to
    key ordering. Used to stamp result artifacts with their assumptions.
    """
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]


@dataclass(frozen=True)
class SessionConfig:
    """Session timing parameters (strings are ``HH:MM`` local exchange time)."""

    regular_open: str
    regular_close: str
    opening_range_start: str
    opening_range_end: str
    first_signal_time: str
    eod_exit_time: str


@dataclass(frozen=True)
class BaselineConfig:
    """Typed view over ``baseline_strategy.yaml``."""

    raw: dict[str, Any]
    symbol: str
    timezone: str
    session: SessionConfig
    reward_risk_ratio: float
    max_trades_per_day: int
    development_fraction: float
    test_fraction: float

    @property
    def hash(self) -> str:
        return config_hash(self.raw)


def load_baseline_config(path: str | Path = "baseline_strategy.yaml") -> BaselineConfig:
    """Load and lightly validate the frozen baseline strategy configuration."""
    raw = load_yaml(path)
    try:
        sess = raw["session"]
        session = SessionConfig(
            regular_open=sess["regular_open"],
            regular_close=sess["regular_close"],
            opening_range_start=sess["opening_range_start"],
            opening_range_end=sess["opening_range_end"],
            first_signal_time=sess["first_signal_time"],
            eod_exit_time=sess["eod_exit_time"],
        )
        split = raw["split"]
        cfg = BaselineConfig(
            raw=raw,
            symbol=raw["symbol"],
            timezone=raw["timezone"],
            session=session,
            reward_risk_ratio=float(raw["strategy"]["reward_risk_ratio"]),
            max_trades_per_day=int(raw["strategy"]["max_trades_per_day"]),
            development_fraction=float(split["development_fraction"]),
            test_fraction=float(split["test_fraction"]),
        )
    except KeyError as exc:  # explicit, not silent
        raise ConfigError(f"Missing required key in baseline config: {exc}") from exc
    if abs(cfg.development_fraction + cfg.test_fraction - 1.0) > 1e-9:
        raise ConfigError("development_fraction + test_fraction must equal 1.0")
    return cfg


def write_config_snapshot(config: dict[str, Any], out_dir: str | Path, name: str) -> Path:
    """Copy a config dict next to results as ``<name>.config.json`` for traceability.

    Returns the path written.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.config.json"
    stamped = {"_config_hash": config_hash(config), **config}
    with path.open("w", encoding="utf-8") as fh:
        json.dump(stamped, fh, indent=2, sort_keys=True, default=str)
    return path
