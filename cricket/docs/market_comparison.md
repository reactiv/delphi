# Market Comparison: Model vs Closing Odds

Cross-league comparison of the LR-lean model against closing market odds,
plus a deep investigation into why the model trails in BBL.

## Data Sources

| Source | League | Matches | Period |
|---|---|---|---|
| OddsPortal | IPL | 533 | 2018-2026 |
| OddsPortal | T20 Blast | 683 | 2018-2025 |
| AusSportsBetting | BBL | 419 | 2018-2026 |
| OddsPortal | SA20 | 120 | 2023-2026 |

Odds are converted to implied probabilities with overround removed
(multiplicative normalisation). OddsPortal uses `united-kingdom/vitality-blast`
slug (not `england/t20-blast`). CPL and PSL are not available on OddsPortal.

## Overall Results

### AUC (discrimination — ranking ability)

| League | n | Model | Market | Elo | Model vs Market |
|---|---|---|---|---|---|
| T20 Blast | 683 | **0.599** | 0.597 | 0.588 | +0.001 |
| IPL | 533 | **0.536** | 0.531 | 0.501 | +0.006 |
| BBL | 419 | 0.563 | **0.600** | 0.565 | -0.037 |
| SA20 | 120 | 0.473 | 0.474 | 0.478 | -0.001 |
| **Weighted** | **1,755** | **0.563** | **0.569** | **0.548** | **-0.007** |

### Log Loss (calibration — probability accuracy)

| League | n | Raw Model | Calibrated | Market | Cal vs Market |
|---|---|---|---|---|---|
| T20 Blast | 683 | 0.688 | 0.683 | **0.682** | +0.002 |
| IPL | 533 | 0.700 | **0.692** | 0.692 | -0.000 |
| BBL | 419 | 0.691 | 0.692 | **0.677** | +0.016 |
| SA20 | 120 | 0.729 | **0.710** | 0.712 | -0.003 |

Per-league calibration (shrinkage toward 0.5) closes the LL gap with the
market almost entirely for IPL and SA20. Implemented in `model.py` as
walk-forward league-specific shrinkage on prior seasons' OOF predictions.

## Per-Season Breakdown

### IPL (model beats market 5 of 9 seasons)

| Season | n | Model | Market | Elo |
|---|---|---|---|---|
| 2018 | 60 | **0.573** | 0.513 | 0.535 |
| 2019 | 57 | 0.501 | **0.606** | 0.527 |
| 2020 | 56 | 0.548 | **0.554** | 0.544 |
| 2021 | 59 | 0.531 | **0.552** | 0.522 |
| 2022 | 74 | **0.438** | 0.379 | 0.413 |
| 2023 | 73 | **0.542** | 0.497 | 0.489 |
| 2024 | 70 | **0.629** | 0.531 | 0.463 |
| 2025 | 70 | 0.480 | **0.536** | 0.485 |
| 2026 | 14 | **0.600** | 0.533 | 0.444 |

Recent trend favours the model: 2023-2026 model AUC 0.555 vs market 0.518.

### T20 Blast (model beats market 4 of 8 seasons)

| Season | n | Model | Market | Elo |
|---|---|---|---|---|
| 2018 | 65 | **0.590** | 0.514 | 0.543 |
| 2019 | 76 | **0.552** | 0.505 | 0.481 |
| 2020 | 80 | 0.635 | **0.671** | 0.644 |
| 2021 | 82 | **0.593** | 0.580 | 0.542 |
| 2022 | 49 | 0.595 | 0.601 | **0.645** |
| 2023 | 96 | 0.615 | 0.645 | **0.674** |
| 2024 | 112 | **0.587** | 0.570 | 0.563 |
| 2025 | 123 | 0.610 | **0.631** | 0.600 |

### BBL (market wins 6 of 8 seasons)

| Season | n | Model | Market | Elo |
|---|---|---|---|---|
| 2018 | 58 | 0.301 | **0.452** | 0.399 |
| 2019 | 58 | 0.435 | **0.519** | 0.473 |
| 2020 | 60 | **0.578** | 0.496 | 0.546 |
| 2021 | 60 | 0.719 | **0.743** | 0.657 |
| 2022 | 60 | 0.643 | **0.670** | 0.650 |
| 2023 | 39 | **0.595** | 0.568 | 0.698 |
| 2024 | 41 | 0.455 | **0.552** | 0.466 |
| 2025 | 43 | 0.669 | **0.765** | 0.621 |

2018 is catastrophic (AUC 0.301, anti-predictive). Excluding 2018, the model
averages 0.585 vs market 0.616.

## Disagreement Analysis

When model and market disagree on the favourite, bet the model at market odds:

| League | Games | Model Correct | P&L | ROI |
|---|---|---|---|---|
| T20 Blast | 141 / 683 (21%) | 81 / 141 (57.4%) | +35.4u | **+25.1%** |
| IPL | 160 / 533 (30%) | 77 / 160 (48.1%) | +5.3u | +3.3% |
| BBL | 101 / 419 (24%) | 46 / 101 (45.5%) | -5.2u | -5.1% |
| SA20 | 33 / 120 (28%) | 15 / 33 (45.5%) | -1.5u | -4.5% |

The Blast result (+25% ROI) is striking but small-sample. The IPL result
(+3.3%) is marginal. BBL and SA20 are negative.

## Per-League Calibration

The model is overconfident in high-parity leagues because training is dominated
by wider-spread leagues (T20 Blast 23%, Syed Mushtaq Ali 14% of club data).

Fitted shrinkage alphas (`calibrated = alpha * raw + (1 - alpha) * 0.5`):

| League | Alpha | Interpretation |
|---|---|---|
| T20 Blast | 0.65 | Mild shrinkage — confidence mostly justified |
| CPL | 0.90 | Minimal shrinkage |
| PSL | 0.70-0.90 | Light shrinkage |
| IPL | 0.35-0.40 | Heavy — half the deviation from 0.5 is noise |
| BBL | 0.45-0.55 | Heavy shrinkage |
| SA20 | 0.10 | Extreme — predictions barely distinguishable from 0.5 |

## BBL Deep Dive: Why Does the Model Trail?

### 1. Bowl Elo is dead in BBL

Per-feature univariate AUC (2018+):

| Feature | BBL | Blast | Gap |
|---|---|---|---|
| bowl_elo_diff | 0.511 | 0.575 | **-0.064** |
| bat_elo_diff | 0.553 | 0.595 | -0.042 |
| elo_prob | 0.565 | 0.595 | -0.030 |
| nrr_diff_10 | 0.565 | 0.583 | -0.018 |
| win_pct_diff_10 | 0.564 | 0.577 | -0.012 |
| venue_bat_first_pct | 0.462 | 0.521 | -0.059 |
| venue_avg_score | 0.476 | 0.501 | -0.026 |
| toss_venue_advantage | **0.536** | 0.489 | **+0.047** |
| team1_home | 0.545 | 0.526 | +0.019 |

Bowl Elo is the biggest deficit. BBL bowling talent spread is the lowest of
any league (std 3.33 vs 4.06 Blast, 3.81 IPL). Only 34-52% of BBL bowlers
get any deliveries between seasons (vs 70-89% for IPL) — most are domestic
Australians absent from Cricsheet data for 10 months.

### 2. Venue features are anti-predictive

When `venue_bat_first_pct > 55%`, does batting first actually help?

| League | High bf% venues | Low bf% venues | Signal |
|---|---|---|---|
| **T20 Blast** | 54.3% team1 wins | 48.5% | Correct |
| **BBL** | 46.2% | 50.0% | **Reversed** |
| **IPL** | 45.5% | 48.0% | **Reversed** |

BBL venue stats are 2.5x more variable across seasons than IPL (cross-season
std 0.052 vs 0.020). Drop-in pitches and weather variability make expanding-
window venue stats unreliable. Dropping venue features improves BBL by +0.006
AUC while being roughly neutral overall.

### 3. Market's edge is structural, not informational

AusSportsBetting has both opening and closing odds:

| Source | AUC |
|---|---|
| **Opening odds** | **0.609** |
| Closing odds | 0.600 |
| Model | 0.563 |
| Elo | 0.565 |

The opening line — set before squad announcements — already beats the model
by 0.046 AUC. Line movement from open to close is not predictive (moved-to-
team1: 48.1% win, moved-to-team2: 47.1% win, no move: 48.3% win). The
market's advantage is pre-game knowledge, likely form from Australian domestic
cricket that Cricsheet doesn't cover.

### 4. Squad churn is NOT the issue

| League | Mean Retention | Median |
|---|---|---|
| T20 Blast | 64.2% | 62.5% |
| BBL | 62.0% | 63.2% |
| IPL | 51.9% | 54.5% |

BBL squads are more stable than IPL. The problem isn't who's on the team —
it's that the players are invisible to the model between seasons. Between BBL
seasons, 55-68% of players have zero T20 games in our data (vs 6-27% for IPL).

### 5. The market edge is diffuse

The market beats the model by roughly the same margin regardless of:
- Whether they agree on favourite (+0.031 gap) vs disagree (+0.063 gap)
- Market more confident (+0.013) vs model more confident (+0.014)
- Group stage (+0.036) vs knockout (+0.063)

No single game type explains the gap. The market is uniformly better.

### 6. Hobart and Perth are disproportionate failure cases

Of the 20 games where the model was worst relative to the market, Hobart
appears in 8 and Perth in 4. The model consistently misprices these teams.

## Improvement Opportunities (Cross-League)

### Venue reliability weighting
Venues with unstable bat-first stats (high cross-season variance) should be
shrunk more toward the global mean. Currently all venues use the same
expanding-window estimator, but BBL venues are 2.5x noisier than IPL.
Measuring cross-season std and applying venue-specific shrinkage would stop
venue features from hurting in BBL/IPL while preserving signal in Blast.

### Player Elo freshness signal
A "team data freshness" feature — e.g. average days since last delivery for
the XI — would let the LR learn to discount player Elo when ratings are stale.
This would help BBL (most players frozen 10 months) and any league where
players have gaps between appearances.

### Bowl Elo in compressed leagues
`bowl_elo_diff` is the second most important feature overall but essentially
noise in BBL (AUC 0.511). The compressed talent pool means small Elo
differences don't translate to outcome differences. Per-league calibration
partially handles this, but a more targeted approach (e.g. scaling bowl Elo
by league bowling talent spread) could help.
