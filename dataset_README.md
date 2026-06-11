# Dataset README — Online Gaming Player Profiles

## Domain
**Online competitive gaming** — profiling 300 players across a popular multiplayer
title to discover natural playstyle segments.

## Features

| Feature | Description | Range |
|---|---|---|
| `hours_per_week` | Average weekly hours played | ~0.5 – 45 hrs |
| `kd_ratio` | Kill-to-death ratio (performance proxy) | ~0.1 – 6.0 |
| `monthly_spend_usd` | In-game purchases per month | $0 – $250 |
| `social_score` | Composite score for team/party play (0 = solo, 100 = always social) | 0 – 100 |

**Note:** Features span very different scales (e.g., `kd_ratio` ~ 0–6 vs
`monthly_spend_usd` ~ 0–250), making StandardScaler essential before clustering.

## Generation Method
Data were generated in `generate_dataset.py` using `numpy.random.normal` to draw
from three Gaussian clusters, then additional Gaussian noise was injected
(σ ≈ 5–10% of feature range) to blur boundaries and create realistic overlap.
Finally, values were clipped to physically plausible ranges.

## Embedded Clusters (ground truth — not told to K-Means)

| Cluster Name | Archetype | Key Traits |
|---|---|---|
| The Grinders | High-hours, skilled, frugal | ~30 hrs/wk, KD ~1.8, spend ~$20, solo |
| The Whales | Moderate hours, big spenders, social | ~15 hrs/wk, KD ~1.2, spend ~$140, social ~75 |
| The Casuals | Low engagement, budget | ~5 hrs/wk, KD ~0.7, spend ~$5, moderate social |

**Expected K = 3**, but this was not given to the model — let the analysis reveal it.
