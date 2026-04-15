# BBL Investigation: Why the Model Trails the Market

**Date**: 2026-04-12

The model loses to closing market odds in BBL by -0.037 AUC — the largest
gap of any league. BBL is the most predictable league we have odds for
(market AUC 0.600), yet we trail. This investigation identifies why.

## The Gap

| League | n | Model AUC | Market AUC | Gap |
|---|---|---|---|---|
| **BBL** | 419 | 0.569 | **0.600** | **-0.037** |
| T20 Blast | 683 | **0.599** | 0.597 | +0.001 |
| IPL | 533 | **0.536** | 0.531 | +0.006 |
| SA20 | 120 | 0.473 | 0.474 | -0.001 |

BBL is the only league where the model meaningfully loses. The market's
opening odds (before squad announcements) already achieve AUC 0.609 —
higher than closing odds (0.600) and far above the model. Line movement
is anti-predictive in BBL.

## Root Cause 1: Anti-Predictive Venue Features

BBL has undergone a structural shift from balanced to chase-dominant:

| Period | Bat-first win rate |
|---|---|
| 2019-2021 | 58% |
| 2022-2025 | **40%** (2024: 34%, 2025: 35%) |

The expanding-window `venue_bat_first_pct` averages **0.496** for
2022-2025 matches, while the actual rate is **0.399** — a 10pp gap
pointing the model in the wrong direction. This affects all BBL venues;
Docklands hit 17.6% bat-first win rate in 2022-2025.

Per-feature univariate AUC confirms the damage:

| Feature | BBL | Blast | Gap |
|---|---|---|---|
| venue_bat_first_pct | **0.462** | 0.521 | -0.059 |
| venue_avg_score | **0.476** | 0.501 | -0.026 |

Both venue features are anti-predictive in BBL. Dropping them plus
`bowl_elo_diff` (see below) improves BBL AUC from 0.569 to 0.599,
nearly matching the market — but costs -0.022 AUC in IPL.

## Root Cause 2: Bowl Elo Collapses Within-Season

Bowl_elo_diff has AUC 0.511 in BBL (noise). But the per-phase breakdown
reveals the real story:

| Feature | BBL Early (games 1-20) | BBL Late (21+) | Gap |
|---|---|---|---|
| **bowl_elo_diff** | **0.576** | **0.472** | **-0.104** |
| bat_elo_diff | 0.509 | 0.580 | +0.071 |

Bowl Elo **starts** the BBL season at AUC 0.576 (decent signal from
pre-season ratings), then degrades to 0.472 (anti-predictive) by late
season. Batting Elo goes the opposite direction — improves within-season.

The same pattern exists in Blast (bowl_elo: 0.644 early → 0.538 late,
gap -0.106), but Blast starts high enough that it stays above 0.5.

**Interpretation**: K=4/ball updates trust noisy within-season bowling
data and overwrite the valuable pre-season signal. Bowling in T20 is
high-variance — a bowler can concede 50 one game, take 4-for the next.
With BBL's compressed talent, noisy updates push Elo away from true
quality rather than toward it.

## Root Cause 3: Compressed Signal, Not Compressed Talent

Initial hypothesis was that BBL's 8 salary-capped teams have genuinely
equal bowling, making prediction impossible. **This is wrong.** The
market achieves 0.600 — the highest of any league.

Comparing ball-Elo's lift over simple stats reveals where the model fails:

| | Bowling: simple stat AUC | Bowl Elo AUC | Lift |
|---|---|---|---|
| **Blast** | 0.505 | 0.575 | **+0.070** |
| **IPL** | 0.516 | 0.541 | +0.025 |
| **BBL** | 0.500 | 0.511 | **+0.011** |

| | Batting: simple stat AUC | Bat Elo AUC | Lift |
|---|---|---|---|
| **Blast** | 0.549 | 0.595 | **+0.046** |
| **IPL** | 0.486 | 0.530 | +0.044 |
| **BBL** | 0.539 | 0.553 | **+0.014** |

Simple career stats (SR, economy from playing XI) are noise in all
leagues (~0.50 AUC). Ball-Elo's opponent-quality adjustment adds massive
value in Blast (+0.070 for bowling) but almost nothing in BBL (+0.011).

The 18-team Blast provides a wider quality spectrum for the opponent
adjustment: bowling against a strong county vs a weak one creates Elo
contrast. BBL's 8 closely-matched teams mean every opponent is roughly
equal, so the adjustment is near-zero for everyone.

**Key stat**: team bowl_elo_diff in BBL has std of 3.3 Elo points. A
3-point Elo difference implies ~50.5% win probability — indistinguishable
from noise with 50 games per season.

## What Doesn't Explain the Gap

### Data freshness is NOT the issue

| | BBL | Blast |
|---|---|---|
| Bowlers invisible between seasons | 57% | **68%** |
| Median between-season T20 balls | **238** | 160 |
| Career balls (median, 2018+ bowlers) | **1,108** | 832 |
| Multi-league bowlers | 64% | 55% |

BBL bowlers have **better** data coverage than Blast bowlers. They play
more cross-league cricket and have longer careers in our data. The
staleness narrative is wrong.

### Bowling stat persistence is the same

| | BBL | Blast |
|---|---|---|
| Prior economy → season economy (r) | 0.390 | 0.412 |
| Prior wkt rate → season wkt rate (r) | 0.157 | 0.129 |

Good bowlers stay good at similar rates in both leagues. The rankings
are correct — they just don't translate to match predictions in BBL.

### Squad churn is similar

BBL retention (62.0%) is between Blast (64.2%) and IPL (51.9%). Squad
churn is not the differentiator.

### BBL-only training is catastrophic

Training the LR on BBL data alone gives AUC 0.509 (coin flip). BBL has
only ~580 training games with wildly unstable feature relationships:
`bat_elo_diff` gets a **negative** coefficient; `venue_bat_first_pct`
also goes negative (correctly learning the chase shift, but from too
small a sample). The all-franchise model (0.569) works because it borrows
signal from Blast/SMAT where features are stable.

## Feature Ablation

| Config | BBL | Blast | IPL | All Franchise |
|---|---|---|---|---|
| Baseline (9 features) | 0.569 | **0.605** | **0.533** | **0.619** |
| Replace venue_bf + drop venue_avg (8) | 0.577 | 0.607 | 0.535 | 0.616 |
| Drop venue_bf + venue_avg + bowl_elo (6) | **0.599** | 0.605 | 0.511 | 0.612 |
| Market | 0.600 | 0.597 | 0.531 | — |

Dropping the 3 features that hurt BBL (venue_bat_first_pct, venue_avg_score,
bowl_elo_diff) closes the market gap entirely — but costs -0.022 in IPL
where those features help. There's no free lunch with a single global model.

## Where the Market's Edge Comes From

The market's opening odds (AUC 0.609) are set before squad announcements,
meaning their edge is in **team quality assessment**, not late-breaking
information. The most likely source is Australian domestic cricket form
(Sheffield Shield, Marsh Cup) — data not available in Cricsheet.

This is confirmed by the diffuse nature of the gap: the market beats the
model by roughly the same margin regardless of match type, disagreement
level, or tournament phase. No single game type explains the gap.

## Improvement Opportunities

### 1. Replace `venue_bat_first_pct` with league-level bat-first rate
A rolling 30-game league-level window adapts within a single season,
capturing the BBL chase shift. Helps BBL (+0.006) and IPL (+0.006)
without hurting Blast. Clean expanding-window feature, no leakage.

### 2. Drop `venue_avg_score` from the lean model
Anti-predictive in BBL (AUC 0.476), near-noise in Blast/IPL. Venue par
is already captured inside ball-Elo via `venue_par_map`, making this
feature redundant. Combined with (1), gives +0.008 BBL AUC.

### 3. Reduce bowling K-factor within-season
Bowl Elo starts predictive (AUC 0.576) and degrades. A lower bowling
K (e.g., K=2 vs K=4) would preserve pre-season signal and reduce
within-season noise. Needs testing: may help BBL/Blast bowling while
being neutral for batting.

### 4. Per-league feature gating
bowl_elo_diff helps in Blast (+0.032 correct direction) but is noise in
BBL. A league-specific feature weight or interaction term would help,
but adds model complexity. The per-league calibration already partially
handles this by shrinking BBL predictions toward 0.5 (alpha 0.45-0.55).

### 5. Accept the structural information gap
Opening odds already beat the model by 0.046 AUC. After fixing venue
features (+0.008), the remaining gap (~0.015 AUC) is likely from
Australian domestic form data we can't access from Cricsheet. This
matches the pattern: the model is competitive or ahead in leagues where
Cricsheet has good coverage of contributing leagues (IPL, Blast) and
trails where it doesn't (BBL).
