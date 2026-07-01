# Strategy Crowding, Market Impact, and Capacity: A Simulation Study of the New York Opening-Range Breakout

A fully reproducible research framework that quantifies how **increasing
participation, transaction costs, limited liquidity, partial fills, and market
impact** affect the **capacity** and **net profitability** of a fixed New York
opening-range breakout (ORB) strategy on SPY.

> ⚠️ **Simulation study — not investment advice.** The headline numbers below were
> produced on **real SPY 1-minute data, 2008–2021** (Interactive Brokers, ~1.30 M
> regular-hours bars over 3,347 sessions). The deterministic **synthetic** dataset
> is retained *only* for unit tests, edge-case fixtures, and development when real
> data is unavailable. The real vendor data is **not redistributed** here (rights
> not confirmed); supply your own licensed file and run
> `python -m orb_capacity.cli ingest-data` to reproduce (see
> [Real-data setup](#real-data-setup)).

## Headline finding (real SPY 2008–2021)

**The fixed 2:1 opening-range breakout has no reliable gross edge on SPY over this
period, so it has effectively no positive capacity.** Mean **−0.022 R per trade**
(95% bootstrap CI **[−0.062, +0.020]**, includes zero), win rate **38.2%**, profit
factor **0.96** over **3,340 trades** — i.e. break-even-to-slightly-negative
*before* any costs. Because there is no gross alpha to protect, adding spread,
impact, and partial fills only deepens losses: the Monte Carlo probability of
positive net profit is **≈ 0 across the entire order-size × impact grid**, and
per-share net profit is negative at every order size. There is **no evidence of
alpha decay** (early-half vs late-half mean-R difference +0.022 R, CI [−0.062,
+0.107], includes zero); performance is year- and regime-dependent rather than
monotonically declining. Full numbers below and in
[`results/final/report_tables.md`](results/final/report_tables.md).

---

## Research question

> How do increasing participation, transaction costs, limited liquidity, partial
> fills, and market impact affect the capacity and net profitability of a New York
> opening-range breakout strategy?

The study deliberately separates three *distinct* questions that are often
conflated:

| Concept | What varies | What it measures |
|---|---|---|
| **Capacity / crowding** | requested order size | how much size the edge can absorb before costs erode it |
| **Historical alpha decay** | calendar time (frozen strategy) | whether the fixed edge changed over the sample |
| **Monte Carlo robustness** | uncertain execution assumptions | how sensitive profitability/capacity are to modeling choices |

Increasing order size tests **capacity**. Comparing a frozen strategy across
periods tests **alpha decay**. Monte Carlo tests **sensitivity/uncertainty**.
These are not treated as the same thing.

---

## Strategy specification (frozen)

The exact rules are frozen in [`config/baseline_strategy.yaml`](config/baseline_strategy.yaml)
and every result is stamped with that file's config hash.

- **Opening range:** one-minute bars from **09:30 through 09:44** (15 bars). OR
  high = max high; OR low = min low. A complete, positive-width range is required.
- **Signal:** the first **completed** candle at/after **09:45** that closes
  *strictly* above the OR high (long) or *strictly* below the OR low (short).
- **Entry:** the **next** bar's open after the signal candle (never the signal
  close, never a price unavailable at decision time).
- **Stop:** opposite side of the opening range. **Target:** 2R (`entry ± 2 × risk`).
- **End-of-day:** any open position is force-liquidated at the first bar at/after
  **15:55**.
- **One trade per day**; the first valid signal wins.
- **Intrabar ambiguity:** if a single bar spans both stop and target, the **stop
  is assumed first** and the trade is flagged ambiguous.
- **Gaps:** a bar that opens beyond the stop/target fills at the **achievable
  open**, not the theoretical level.

Chronological out-of-sample split **by trading date**: first **70%** development,
final **30%** untouched test. The strategy is frozen before the test set is read.

---

## Execution model

A modular, fully configurable execution subsystem
([`execution.py`](src/orb_capacity/execution.py), [`fills.py`](src/orb_capacity/fills.py))
applies a transparent per-share cost stack:

```
participation_rate = requested_qty / observed_bar_volume
impact_bps         = impact_scale_bps × sqrt(participation_rate)   # simplified, documented
impact_dollars     = price × impact_bps / 10,000
per_share_cost     = half_spread + impact_dollars + commission + fees + noise
```

Two partial-fill models:

- **Simple** — fill up to `max_participation × bar_volume` on one bar; reject the
  remainder (a sharp, conservative capacity limit).
- **Advanced** — carry unfilled quantity across subsequent bars, cap each bar by
  participation, apply impact per child fill, compute VWAP, force end-of-day
  liquidation (capacity bounded by absorbable volume, not a single bar).

> **Simplifying assumption:** minute-bar volume is used as a proxy for available
> liquidity. It is **not** order-book depth. See *Limitations*.

---

## Monte Carlo robustness

The engine ([`monte_carlo.py`](src/orb_capacity/monte_carlo.py)) resamples the
historical trade ledger with **dependence-preserving bootstraps** (day, week,
moving-block, stationary-block, regime-conditioned) and perturbs execution
assumptions with **bounded, financially valid distributions** (triangular spread,
lognormal impact, beta fill probability, categorical delays, empirical volume).
Everything flows from `numpy.default_rng(seed=42)` and is bit-for-bit
reproducible. The 3D **robustness surfaces** run a full Monte Carlo trial set at
*every* grid cell — the Z values are simulated, not interpolated or decorative.

---

## Main results (real SPY 1-minute, 2008–2021)

### Baseline (frozen ORB, gross of costs)

| metric | value |
|---|---|
| trades | 3,340 |
| win rate | 38.2% |
| mean gross R | −0.022 (95% CI [−0.062, +0.020]) |
| median R | −1.0 |
| profit factor | 0.96 |
| max drawdown | 126 R |
| long vs short mean R | +0.025 vs −0.070 |
| exit reasons | stop 1,837 · time 800 · target 701 · gap 2 |

The cumulative-R curve rose during the high-volatility 2008–2010 window (peak
≈ +26 R) and bled thereafter, ending ≈ −73 R. Long breakouts are ~break-even;
short breakouts lose (SPY's secular drift works against short signals).

![Cumulative gross R (real)](charts/baseline/01_cumulative_gross_r.png)

### Historical alpha decay — none detected

Early-half mean R **−0.033** vs late-half **−0.011**; difference **+0.022 R**, 95%
CI **[−0.062, +0.107]** (**includes zero**). Profitable years are *scattered*
(2008 +0.09, 2010 +0.01, 2017 +0.03, 2020 +0.05, 2021 +0.08) rather than front-
loaded, so the data show **no evidence of alpha decay**. Popularity/crowding is
not observed and is not invoked.

### Out-of-sample

Development mean R **−0.037** vs untouched test mean R **+0.014**; the test point
estimate is marginally positive but well within noise (the full-sample mean-R CI
includes zero). A positive average is not proof of alpha.

### Regime dependence

By volatility regime (relative opening-range width), mean R is **−0.033 / −0.013 /
−0.017** (low/medium/high). High-volatility days have the best win rate (40.1%)
but still profit factor < 1 — the edge is weakly regime-dependent and **negative
in every regime**.

### Capacity & robustness

Because the strategy lacks a gross edge, **all profitability-based capacity
definitions collapse to ~1 share** and the risk-adjusted capacity is undefined
(no size satisfies profit factor ≥ 1). Net profit per requested share is negative
at every order size, and the Monte Carlo probability of positive net profit is
**≈ 0 across the whole order-size × impact grid** — a flat floor rather than a
transition. The *median-net-profit* robustness surface still shows the loss
deepening sharply with size and impact (from ≈ −$28 M to < −$10¹² under the
immediate-execution stress), which is the informative view here:

![Median-profit robustness surface (real)](charts/monte_carlo/27_surface_median_profit.png)
![Matching heatmap (real)](charts/monte_carlo/29_heatmap_median_profit.png)

Capacity is **model-dependent**, but the qualitative conclusion is robust: with no
gross alpha, execution costs and size can only make a negative expectancy worse.
See [`results/final/report_tables.md`](results/final/report_tables.md).

---

## Real-data setup

The study's real dataset is **SPY 1-minute OHLCV, 2008-01-22 to 2021-05-06**, from
**Interactive Brokers** (identified by the `barCount`/`average` WAP fields). It
arrived as a `.7z` archive containing a single `1_min_SPY_2008-2021.csv`.

| property | value |
|---|---|
| symbol | SPY |
| frequency | 1 minute |
| rows (raw) | 2,070,834 → 1,432,780 after removing exact duplicates |
| RTH bars | 1,300,717 across 3,347 sessions (3,320 full, 25 early-close, 2 incomplete) |
| date range | 2008-01-22 … 2021-05-06 |
| timezone | **inferred America/Denver → converted to America/New_York** (see below) |
| volume | reported in **round lots**; scaled ×100 → shares (~88 M/day median) |
| bar label | bar **start** |
| adjusted | no (dividends not back-adjusted) |
| provider | Interactive Brokers (inferred) |
| license | proprietary; **not redistributed** — supply your own file |

**Timezone was inferred, not given.** The raw timestamps carry no timezone.
Interpreting them as `America/Denver` wall-clock and converting to
`America/New_York` places the intraday volume peaks exactly at 09:30 and 15:59 ET
and yields a clean 390-bar regular session; a fixed UTC−7 offset does not, and the
raw peak minute (13:59) is stable across January and July, confirming DST-aware
local time. Evidence and every cleaning action are recorded in
[`results/data_validation/validation_report.md`](results/data_validation/validation_report.md),
[`data/dataset_manifest.json`](data/dataset_manifest.json), and
`data/processed/spy_1min_rth.metadata.json`.

To reproduce on real data, place your licensed CSV under
`data/raw/spy_1min_2008_2021/` (matching the column map in
[`config/data_sources.yaml`](config/data_sources.yaml)) and run:

```bash
python -m orb_capacity.cli ingest-data          # -> data/processed/spy_1min_rth.parquet + manifests
python -m orb_capacity.cli run-all --source real --seed 42
```

## Reproduce it

```bash
# 1. Environment (Python ≥ 3.11)
make setup                     # creates .venv and installs the package + dev deps
# or manually:
python -m venv .venv && . .venv/bin/activate
pip install -e ".[plot,parquet,dev]"

# 2a. Real data (primary): ingest your licensed file, then run everything
python -m orb_capacity.cli ingest-data
python -m orb_capacity.cli run-all --source real --seed 42

# 2b. Synthetic data (no license needed; tests/dev/demo only)
python -m orb_capacity.cli run-all --seed 42
#   or: make all

# 3. Individual steps
python -m orb_capacity.cli generate-synthetic   # deterministic SPY-like data
python -m orb_capacity.cli validate-data
python -m orb_capacity.cli run-baseline
python -m orb_capacity.cli run-capacity
python -m orb_capacity.cli run-monte-carlo --seed 42
python -m orb_capacity.cli generate-surfaces --seed 42
python -m orb_capacity.cli run-decay
python -m orb_capacity.cli run-final
python -m orb_capacity.cli generate-charts

# 4. Tests & lint
make test                      # 89 deterministic tests
make lint
```

Outputs land in `results/` (tables + JSON, each with a config snapshot),
`charts/` (29 publication-quality figures), and `docs/assets/` (interactive HTML
surface). To use **real** data, add `data/raw/SPY_1min.csv` and pass
`--source raw`.

---

## Repository layout

```
config/       frozen YAML configs (strategy, execution, monte_carlo, plotting)
src/orb_capacity/   importable library (data, strategy, execution, capacity, MC, plots, cli)
tests/        89 deterministic tests incl. no-look-ahead guarantees
notebooks/    thin notebooks that call library functions (01–07)
charts/       generated figures (baseline, capacity, historical_decay, monte_carlo)
results/      deterministic / monte_carlo / final result tables (+ config snapshots)
report/       research paper (paper.md, references.bib)
docs/         GitHub Pages site + interactive surface
```

Core logic lives in `src/`; notebooks and the CLI are thin wrappers.

---

## Limitations (read before drawing conclusions)

Minute bars do not reconstruct order-book events; intrabar event ordering may be
unknown; historical spread assumptions may be inaccurate; **market impact is
simplified** and **bar volume is not immediately available liquidity**; partial
fills, execution delay, and slippage are **modeled**, not observed; Monte Carlo
results depend on the chosen distributions and resampling cannot create
information absent from the sample; a 3D robustness surface is **not a
future-price forecast**; **strategy popularity is not directly observed**, so
historical deterioration **does not prove crowding caused decay**; SPY findings
may not generalize to other instruments; parameter exploration risks data-mining
bias; and **capacity estimates are model-dependent**. Past/simulated performance
does not guarantee future results. Full discussion in
[`report/paper.md`](report/paper.md).

---

## Paper & citation

- Research paper: [`report/paper.md`](report/paper.md) (§ methodology, results,
  limitations, reproducibility).
- Cite via [`CITATION.cff`](CITATION.cff). A DOI placeholder is included for a
  future Zenodo archive of the `v1.0.0` release.

This work has **not** undergone peer review.

## License

[MIT](LICENSE). Research/educational use; not investment advice.
