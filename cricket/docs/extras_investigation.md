# Extras Processing Investigation

## Background

The ball-by-ball Elo system skips wides and no-balls (~8% of all deliveries).
This investigation tested whether processing them improves predictions.

## The experiment

Update **only** the bowler's Elo on illegal deliveries (not the batter, since
extras aren't batter skill):

```python
bowl_elo[bowler] += K * (elo_expected - fixed_outcome)
```

Where `elo_expected` is the standard Elo expected score from the batter-bowler
rating difference, and `fixed_outcome` is a tunable parameter.

## Results by outcome value

| fixed_outcome | Meaning for bowler | ΔAUC (All) | ΔAUC (Franchise) | ΔAUC (Intl) |
|---|---|---|---|---|
| 0.9 | Very bad (wide = batter wins) | -0.028 | -0.017 | -0.039 |
| 0.7 | Moderate penalty | -0.020 | -0.011 | -0.031 |
| 0.5 | Neutral | +0.003 | +0.001 | +0.004 |
| 0.4 | Slightly rewards bowler | +0.009 | +0.004 | +0.015 |
| 0.3 | Rewards bowler | +0.012 | +0.006 | +0.019 |
| 0.2 | Strongly rewards bowler | +0.012 | +0.006 | +0.019 |
| 0.1 | Very strongly rewards bowler | +0.011 | +0.006 | +0.019 |

**The optimal setting rewards the bowler for bowling a wide.** This is backwards
from cricket logic.

## Per-season consistency

The +0.012 improvement (outcome=0.2) is positive in all 8 meaningful test
seasons (2018-2025):

| Season | n | Baseline AUC | + Extras AUC | Δ |
|---|---|---|---|---|
| 2018 | 700 | 0.6631 | 0.6738 | +0.011 |
| 2019 | 693 | 0.6497 | 0.6727 | +0.023 |
| 2020 | 435 | 0.6630 | 0.6691 | +0.006 |
| 2021 | 837 | 0.6722 | 0.6974 | +0.025 |
| 2022 | 985 | 0.6553 | 0.6624 | +0.007 |
| 2023 | 935 | 0.6753 | 0.6873 | +0.012 |
| 2024 | 1029 | 0.6922 | 0.6986 | +0.006 |
| 2025 | 1081 | 0.7024 | 0.7181 | +0.016 |

8/8 seasons positive. Average per-season improvement ~+0.013.

## Diagnostic experiments

### 1. Symmetric updates (both batter and bowler)

Updating both batter and bowler on extras **kills the improvement** (ΔAUC =
-0.004). The effect requires asymmetric bowler-only updates.

### 2. "Inflate only" (fixed Elo bump, no matchup info)

Adding a fixed +0.2 Elo per extra to the bowler (ignoring who they're facing)
gives ΔAUC = +0.011 — nearly identical to the full Elo-based approach (+0.012).
The batter-bowler matchup information on extras is irrelevant; only the
inflation matters.

### 3. K-factor scan (without extras)

Increasing K from 4 to 5 or 6 (without extras processing) gives zero
improvement. The effect is not about "more updates = better convergence."

### 4. Bowling aggregation (topN by career balls bowled)

An opus subagent hypothesised that non-bowlers stuck at 1500 dilute
`team_bowl_elo`, and extras inflate active bowlers away from the anchor.

Tested by changing aggregation to only include active bowlers:

| Aggregation | ΔAUC |
|---|---|
| Mean of all 11 (baseline) | 0.000 |
| Top 5 by career balls bowled | +0.000 |
| Top 6 | +0.000 |
| Top 7 | +0.001 |
| Active only (>10 balls) | +0.000 |

**Does not reproduce the effect.** Non-bowler dilution is not the mechanism.

### 5. StandardScaler interaction

The downstream LR model uses StandardScaler, which normalizes all features to
zero mean and unit variance. This means **scaling bowl_elo_diff by any constant
has zero effect** — confirmed by testing scale factors 1.0, 1.3, 2.0 (all
identical AUC). The extras improvement is not a scale effect.

### 6. Correlation analysis

| Metric | Without extras | With extras |
|---|---|---|
| Correlation(bat_elo_diff, bowl_elo_diff) | 0.276 | 0.504 |
| Std of bowl_elo_diff | 3.50 | 4.60 |
| Std of bat_elo_diff | 5.03 | 6.95 |

Extras *increase* the correlation between bat and bowl diffs (opposite of
decorrelation hypothesis). The std increase is real but irrelevant given
StandardScaler.

### 7. Clean feature alternative: extras_rate_diff

Computed expanding-window bowling extras rate per team (last 20 matches), added
the difference as a 10th feature to the lean model:

- ΔAUC: +0.003 overall, +0.006 international
- Coefficient: -0.17 (negative = more extras → worse, correct cricket logic)
- Per-season: positive in 5/8 seasons, strongest in 2024-2025

Captures ~25% of the Elo-embedded effect. The remaining 75% comes from
per-bowler-level effects that a team-level feature cannot express.

## Theories considered

### Theory A: Non-bowler dilution (opus subagent #1)

Non-bowlers at 1500 compress `bowl_elo_diff`. Extras inflate active bowlers away
from the anchor, increasing dispersion and signal.

**Status: Disproven.** TopN aggregation (which directly addresses dilution)
shows zero improvement.

### Theory B: Scale deflation correction (opus subagent #2)

Skipping 8% of deliveries (the worst bowling) systematically deflates bowling
Elo scale. Extras correct this.

**Status: Disproven.** StandardScaler normalizes scale differences. Manually
scaling bowl_elo_diff has zero effect.

### Theory C: Decorrelation (opus subagent #2)

Bowler-only extras updates decorrelate `bat_elo_diff` and `bowl_elo_diff`,
giving the LR model more effective dimensions.

**Status: Disproven.** Correlation actually *increases* from 0.28 to 0.50.

### Theory D: Per-bowler extras rate as embedded feature

The non-uniform inflation (proportional to extras bowled per bowler) embeds
per-bowler extras rate into `bowl_elo`. Team-level `bowl_elo_diff` then carries
information about bowling discipline composition. The clean feature
(`extras_rate_diff`) captures 25% of this at the team level.

**Status: Partially supported.** Explains 25% of the effect. The remaining 75%
is from per-bowler granularity that the team-level feature can't express, but the
exact mechanism by which per-bowler extras rates improve match prediction is
unclear.

### Theory E: Bowler variance signal (opus subagent #2)

Wild bowlers (many extras) get inflated, creating separation between disciplined
and undisciplined attacks. The LR coefficient adjusts for the shifted scale.

**Status: Plausible but untested independently.** Hard to separate from
Theory D.

## Decision

**Not committed.** Despite consistent +0.012 AUC across all 8 seasons, the
mechanism is unclear:

1. The optimal setting rewards bowlers for wides (backwards cricket logic)
2. The matchup info is irrelevant (fixed inflation works equally well)
3. The dominant mechanism hasn't been identified — four hypotheses tested and
   disproven or only partially supported
4. Unclear mechanisms tend to be fragile under distribution shift

If a clean per-bowler extras rate feature (rather than Elo embedding) can be
shown to capture most of the effect, that would be the preferred approach. The
team-level version (+0.003) is too weak to justify a 10th feature.

## Reproduction

```python
# In experiments/test_ball_elo.py:
results = evaluate_experiment({
    'k_per_ball': 4, 'par_score': 160,
    'outcome_fn': 'sigmoid', 'sigmoid_scale': 0.5,
    'target_aware': True,
    'process_extras': True, 'extras_penalty': 0.8,
    'extras_mode': 'bowler_only',
})
# Expected: All T20 AUC ~0.689, +0.012 over baseline 0.677
```
