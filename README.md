# Strategy Crowding, Market Impact, and Capacity: A Simulation Study of the New York Opening-Range Breakout

A fully reproducible research framework that quantifies how **increasing
participation, transaction costs, limited liquidity, partial fills, and market
impact** affect the **capacity** and **net profitability** of a fixed New York
opening-range breakout (ORB) strategy on SPY.

> ⚠️ **Simulation study — not investment advice.** The headline numbers in this
> README were produced on a **deterministic synthetic dataset** (seed 42), not on
> real market data, so that the pipeline runs end-to-end for anyone. Synthetic
> results are labeled as such throughout. To reproduce on real SPY data, drop a
> licensed vendor file into `data/raw/` and re-run with `--source raw`
> (see [`data/raw/README.md`](data/raw/README.md)).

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

## Main results (synthetic dataset, seed 42)

**These are illustrative results on synthetic data**, included to demonstrate the
full analysis. They are not empirical claims about SPY.

### Baseline (frozen ORB)

| metric | value |
|---|---|
| trades | 503 |
| win rate | 47.7% |
| mean gross R | 0.245 |
| median R | −0.125 |
| profit factor | 1.53 |
| max drawdown | 10.8 R |
| ambiguous trades | 0 |

### Historical alpha decay

Early-half mean R **0.36** → late-half **0.131**; difference **−0.229 R**, 95%
bootstrap CI **[−0.452, −0.006]** (excludes zero). By year: 2022 mean R **0.362**,
2023 **0.128**. This is **consistent with alpha decay** under the frozen strategy
— but regime analysis shows 2023 also had a **lower-volatility, narrower-opening-
range** regime, and the strategy is far stronger in high-volatility regimes
(mean R **0.46** high vs **0.04** low). So the decline **does not establish** that
crowding caused it; a regime shift is a plausible alternative explanation.

### Out-of-sample

Development mean R **0.294** vs untouched test mean R **0.133**. The test-set
point estimate is positive but its 95% bootstrap CI **includes zero**, so on this
synthetic sample the out-of-sample edge is *not statistically distinguishable from
zero* — a positive average is not proof of alpha.

### Capacity & robustness

Under participation-throttled execution on SPY-scale liquidity (~60 M ADV), the
edge is **capacity-rich**: it stays profitable to the top of the default grid
(100,000 shares), with fill rate ~1.0 and Monte Carlo `P(profit>0) = 1.0` at
10,000 shares. Under an **immediate-execution stress** (working the full size
against a single bar), the robustness surface shows profitability **collapsing**
as order size approaches bar volume at higher impact — e.g. `P(profit>0)` falls
below 0.5 around **50–100k shares at 20 bps** and around **25k shares at 30 bps**.

![Monte Carlo robustness surface](charts/monte_carlo/26_surface_prob_profit.png)
![Matching heatmap](charts/monte_carlo/28_heatmap_prob_profit.png)

Capacity is **model-dependent**: there is no single universally correct capacity
number. See [`results/final/report_tables.md`](results/final/report_tables.md).

---

## Reproduce it

```bash
# 1. Environment (Python ≥ 3.11)
make setup                     # creates .venv and installs the package + dev deps
# or manually:
python -m venv .venv && . .venv/bin/activate
pip install -e ".[plot,parquet,dev]"

# 2. Run the whole pipeline (data → baseline → capacity → MC → surfaces → charts)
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
