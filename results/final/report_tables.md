# ORB capacity study — consolidated results

- Source: `real` | seed: 42 | version: 1.0.0
- Config hash (frozen baseline): `e5c1be2a6dc6`

## Baseline (frozen ORB)

| metric | value |
|---|---|
| trades | 3340 |
| win rate | 0.382 |
| mean gross R | -0.022 |
| median R | -1 |
| profit factor | 0.962 |
| max drawdown (R) | 126 |
| development mean R | -0.0373 |
| test mean R | 0.0137 |
| ambiguous trades | 0 |

## Deterministic capacity (shares)

| definition | simple model | advanced model |
|---|---|---|
| profit_maximizing_capacity | 1 | 1 |
| zero_alpha_capacity_requested | 1 | 1 |
| zero_alpha_capacity_filled | 1 | 1 |
| liquidity_capacity | 10000 | 100000 |
| risk_adjusted_capacity | n/a | n/a |

## Historical alpha decay (early vs late)

- Early-half mean R: -0.0329
- Late-half mean R: -0.0112
- Difference (late-early): 0.0217, 95% CI [-0.0617, 0.107]
- CI excludes zero: False

_A decline is consistent with alpha decay under the frozen strategy; it does not,
by itself, establish that crowding caused it._

## Out-of-sample

- Development mean R: -0.0373
- Test mean R: 0.0137
