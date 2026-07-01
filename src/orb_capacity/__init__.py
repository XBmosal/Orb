"""orb_capacity — a reproducible simulation study of the New York opening-range
breakout (ORB) strategy focused on capacity, market impact, and Monte Carlo
robustness.

The package is organized as a set of small, importable, testable modules:

- ``config``        : YAML config loading + deterministic config hashing
- ``models``        : typed dataclasses (Bar sets, Trade, ExecutionResult, ...)
- ``data_providers``: market-data provider abstraction + synthetic generator
- ``data_loader``   : CSV ingestion and normalization
- ``validation``    : defensive data-quality validation
- ``sessions``      : session slicing, opening-range extraction, splits
- ``strategy``      : the FROZEN ORB signal/entry/stop/target rules
- ``backtest``      : event-driven, look-ahead-free backtester -> trade log
- ``fills``         : simple + advanced (multi-bar VWAP) partial-fill models
- ``execution``     : spread/impact/fees/participation execution model
- ``capacity``      : deterministic capacity sweeps + capacity definitions
- ``monte_carlo``   : Monte Carlo robustness engine + 3D surfaces
- ``bootstrap``     : dependence-preserving resamplers
- ``regimes``       : volatility/volume regime labeling
- ``statistics``    : confidence intervals + uncertainty summaries
- ``metrics``       : trade-level and portfolio-level performance metrics
- ``plots``         : publication-quality chart generators
- ``reporting``     : result tables + report assets
- ``cli``           : command-line entry point
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
