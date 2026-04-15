# Paired Bayesian Ratings: Research Summary

## Discovery

An Elo-style paired decomposition of plate appearance outcomes into batter quality + pitcher effect produces the single largest incremental improvement over Elo found in this project: **+0.0098 AUC** from three stacked channels.

## The Mechanism

Standard EWMA rates each player independently: a batter's wOBA is averaged across all PAs regardless of opponent. This confounds individual skill with opponent quality — a batter who faced three aces looks worse than they are.

The paired system processes each PA chronologically and maintains separate batter ratings and pitcher effects:

```
expected = bat_rating[batter_id] + pit_effect[pitcher_id]
residual = observed_value - expected
bat_rating[batter_id] += α_bat * residual
pit_effect[pitcher_id] += α_pit * residual
```

Ratings entering each game are snapshotted before that game's PAs update them (walk-forward safe, no leakage).

At season boundaries, ratings regress toward priors:
```
bat_rating = league_mean + (bat_rating - league_mean) * season_regress
pit_effect *= season_regress
```

## Key Findings

### 1. The right objective is incremental AUC over Elo, not standalone correlation

With standalone r(run_diff), the paired system at very low alpha (0.0005) showed r=0.175 vs raw EWMA 0.112 — a seemingly dramatic +55% improvement. But this was **~75% team signal that Elo already captures**. The team-mean paired rating correlates r=0.75 with Elo.

Using ΔAUC over Elo as the objective reveals the actual incremental value and shifts all optimal parameters.

### 2. Optimal parameters (maximizing ΔAUC over Elo)

| Parameter | Optimal | Notes |
|-----------|---------|-------|
| α_bat | 0.01 | Higher than standalone-optimal (0.0005). Captures individual form Elo misses. |
| α_pit | 0.003 | Lower than batter — pitchers change teams less, so high alpha mirrors Elo faster. |
| season_regress | 0.9 | High (keep 90%). Preserves cross-season individual memory. |

### 3. Pairing genuinely helps vs independent EWMA

Same targets, paired vs independent EWMA:

| Approach | avg ΔAUC |
|----------|---------|
| Independent EWMA (barrel + K/BB, hl=15/10) | +0.0036 |
| **Paired decomposition (barrel + K/BB)** | **+0.0092** |

The paired system is 2.5x better and consistent across all 4 test folds. The shared expectation model (`expected = bat_rating + pit_effect`) adjusts for opponent quality — this is the mechanism that makes the decomposition valuable.

### 4. Split targets: different signals for batters vs pitchers

The optimal target for the batter update is different from the pitcher update:

- **Batters**: barrel-weighted contact quality (EV-based, their controllable skill)
- **Pitchers**: K/BB outcomes (what they actually control, independent of defense)

Using the same target (wOBA) for both sides gives +0.0046. Split targets give +0.0092 — double.

### 5. Three stacked channels capture orthogonal skills

Running separate paired decompositions on different signals, each adds incremental value:

| Channel | Skill captured | ΔAUC alone | Stacks? |
|---------|---------------|-----------|---------|
| Barrel-weighted | Contact power (batter EV) | +0.0076 | Yes |
| K flag | Whiff/stuff (pitcher K ability) | +0.0062 | Yes |
| BB flag | Discipline/command | +0.0021 | Yes |
| **Combined** | | **+0.0098** | |

### 6. Only discrete outcome stats benefit from pairing

| Signal type | Paired helps? | Why |
|-------------|:---:|-----|
| K flag (binary per PA) | Yes (3x) | Clean batter-pitcher interaction, high information |
| BB flag (binary per PA) | Yes (5x) | Same |
| Barrel flag (binary per BIP) | Yes (2.5x) | Same |
| Chase rate (per-pitch rate) | No | Too noisy per PA (1-3 out-of-zone pitches), amplifies noise |
| Whiff rate (per-pitch rate) | No | Same issue |
| Won the AB (derived binary) | Yes (+0.006) | But redundant with barrel+K+BB stack |

### 7. Effects tested and discarded

| Effect | Result | Why |
|--------|--------|-----|
| Park factors | +0.01 bat, -0.005 pit | Net small positive, but adds complexity |
| Platoon splits | ~0 | Already implicit in individual ratings |
| Home advantage | ~0 | Washes out over 81/81 home/away |
| Adaptive alpha | ~0 to negative | Noise from aggressive early updates |

### 8. Target variable comparison (ΔAUC over Elo)

| Target | avg ΔAUC | Notes |
|--------|---------|-------|
| wOBA standard | +0.0046 | Baseline |
| xwOBA composite | +0.0067 | Strips BABIP luck, better than wOBA |
| **Barrel-weighted** | **+0.0076** | Best single target. Weights by reliability, not run value. |
| K/BB only | +0.0053 | Best for pitcher side |
| Future-wOBA model prediction | +0.0009 | Compressed predictions lose signal |

The barrel-weighted mapping (crude but effective):
```
barrel (EV≥98 + sweet spot LA) → 1.80
hard hit (EV≥95) → 0.65
medium (EV≥85) → 0.25
soft (EV<85) → 0.05
K/BB/HBP → standard wOBA weights
```

This works because it weights by **reliability as an indicator of individual quality**, not by run value. A barrel is the most informative single event about batter skill.

## Why It Works

The paired decomposition is mathematically equivalent to stochastic gradient descent on `Y = batter_i + pitcher_j + ε` — a two-factor random effects model estimated online. It works because:

1. **Opponent adjustment**: Each rating converges to the player's marginal contribution across all opponents, automatically controlling for schedule strength.

2. **Credit splitting**: Unlike EWMA which assigns 100% of the outcome to one entity, the paired system splits credit proportionally. A batter who homers off a bad pitcher gets less credit than one who homers off an ace.

3. **Appropriate signal selection**: Using barrel-weighted for batters (their controllable skill) and K/BB for pitchers (their controllable skill) gives each side the signal with highest reliability.

## Architecture for Implementation

```
For each PA in chronological order:
    # Three independent paired channels:
    
    Channel 1 — Barrel-weighted:
        expected = bat_barrel_rating + pit_barrel_effect
        residual = barrel_weighted_value - expected
        bat_barrel_rating += 0.01 * residual
        pit_barrel_effect += 0.003 * residual
    
    Channel 2 — K flag:
        expected = bat_k_rating + pit_k_effect
        residual = is_strikeout - expected
        bat_k_rating += 0.01 * residual
        pit_k_effect += 0.003 * residual
    
    Channel 3 — BB flag:
        expected = bat_bb_rating + pit_bb_effect
        residual = is_walk - expected
        bat_bb_rating += 0.01 * residual
        pit_bb_effect += 0.003 * residual
    
    At season boundary:
        All ratings regress 10% toward priors (season_regress=0.9)

Output per player per game (entering):
    Batter: [bat_barrel_rating, bat_k_rating, bat_bb_rating]
    Pitcher: [pit_barrel_effect, pit_k_effect, pit_bb_effect]

Aggregation:
    Batter features: mean of starting 9 → home/away differential
    Pitcher features: starting pitcher → home/away differential
    → 6 features total for logistic regression alongside Elo
```

## Files

| File | Purpose |
|------|---------|
| `scripts/diagnostic_paired_ratings.py` | Core paired rating implementation + sanity checks |
| `scripts/diagnostic_paired_effects.py` | Park/platoon/home/adaptive alpha investigation |
| `scripts/diagnostic_opponent_adjust.py` | Explicit opponent adjustment (showed no gain, motivated paired approach) |
| `scripts/diagnostic_future_target.py` | Future-wOBA model (option B target, promising but not yet better) |
| `scripts/diagnostic_ewma_deltas.py` | EWMA shift(1) baseline for all submodel features |
| `scripts/diagnostic_feature_quality.py` | Baseline EWMA feature quality + correlation helpers |
| `scripts/diagnostic_denoising.py` | Bayesian shrinkage / skill-luck decomposition experiments |

## Next Steps

1. **Integrate into walkforward pipeline**: Add the three paired channels as features alongside existing EWMA features and Elo.
2. **Calibrate barrel-weighted mapping**: The current 4-bucket mapping was hand-tuned. An empirically calibrated EV/LA lookup table could improve the barrel channel.
3. **Bat speed channel (2024+ only)**: Bat speed is the most repeatable batting metric (r≈0.90 y/y) and available on all swings (not just BIP). A paired bat_speed channel could add signal for 2024+ games.
4. **Alpha grid search per channel**: Each channel may have a different optimal α. Currently all use 0.01/0.003.
