# ORB capacity study — consolidated results

- Source: `synthetic` | seed: 42 | version: 1.0.0
- Config hash (frozen baseline): `e5c1be2a6dc6`

## Baseline (frozen ORB)

| metric | value |
|---|---|
| trades | 503 |
| win rate | 0.477 |
| mean gross R | 0.245 |
| median R | -0.125 |
| profit factor | 1.53 |
| max drawdown (R) | 10.8 |
| development mean R | 0.294 |
| test mean R | 0.133 |
| ambiguous trades | 0 |

## Deterministic capacity (shares)

| definition | simple model | advanced model |
|---|---|---|
| profit_maximizing_capacity | 100000 | 100000 |
| zero_alpha_capacity_requested | 100000 | 100000 |
| zero_alpha_capacity_filled | 100000 | 100000 |
| liquidity_capacity | 10000 | 100000 |
| risk_adjusted_capacity | 100000 | 100000 |

## Historical alpha decay (early vs late)

- Early-half mean R: 0.36
- Late-half mean R: 0.131
- Difference (late-early): -0.229, 95% CI [-0.452, -0.00551]
- CI excludes zero: True

_A decline is consistent with alpha decay under the frozen strategy; it does not,
by itself, establish that crowding caused it._

## Out-of-sample

- Development mean R: 0.294
- Test mean R: 0.133
