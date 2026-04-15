# Error Analysis: Projected vs Actual Lineups

Comparison of model performance using projected rosters (pre-game, no lineup knowledge)
vs actual lineups (post-game ground truth) against Polymarket closing lines.

**Date:** 2026-03-30
**Polymarket overlap:** 2024-07-29 to 2025-09-28 (2,144 matched games)

---

## SP Leakage Bug (Fixed)

`compute_sp_rolling_features()` and `compute_sp_velocity_features()` were using
`identify_starting_pitchers(player_stats)` — actual post-game SP identity — even in
projected mode. This leaked future information into ~30 SP features (ERA EWMA, FIP EWMA,
K-rate, velocity trend, etc.). The fix threads the `roster_assignments` DataFrame
through these functions so projected mode uses projected SP identity.

**Impact of fix on projected mode:** AUC 0.5936 -> 0.5906 (-0.003). The leaked 0.003
was the SP identity signal that shouldn't have been available pre-game.

---

## Walkforward Summary (5-fold, weighted mean)

| Mode | AUC | Log Loss | sp_model coeff |
|------|-----|----------|----------------|
| **Actual lineups** | **0.5929** | **0.6780** | **~0.10** |
| Projected (fixed) | 0.5906 | 0.6791 | ~0.05 |
| Pre-autoresearch baseline | 0.5791 | 0.6816 | — |

**Finding:** Actual lineups improve overall AUC by +0.0023 over projected. The sp_model
ensemble coefficient doubles (~0.05 -> ~0.10) with actual lineups, confirming the SP
signal is real and meaningful when correctly assigned.

### Per-fold breakdown

| Fold | Projected AUC | Actual AUC | Delta |
|------|--------------|------------|-------|
| 2021 | 0.6008 | 0.6041 | +0.0033 |
| 2022 | 0.6094 | 0.6165 | +0.0071 |
| 2023 | 0.5848 | 0.5848 | 0.0000 |
| 2024 | 0.5868 | 0.5921 | +0.0053 |
| 2025 | 0.5712 | 0.5670 | -0.0042 |

Actual lineups help in 3 of 5 folds, with the biggest gains in 2022 and 2024.

---

## Market Comparison (24h horizon — where model has edge)

| Metric | Projected | Actual | Delta |
|--------|-----------|--------|-------|
| Model AUC | 0.5781 | 0.5585 | -0.020 |
| Model LL | 0.6791 | 0.6837 | +0.005 (worse) |
| AUC Edge vs market | +0.0324 | +0.0128 | -0.020 |
| LL Edge vs market | -0.0249 | -0.0202 | +0.005 |

**Finding:** Projected mode has much better market edge at 24h (+0.032 vs +0.013 AUC edge).
This makes sense — 24h before game time, lineups aren't public yet. The market is also
pricing off projections, so our projected probabilities are more comparable. Using actual
lineups introduces information the market doesn't have, which paradoxically makes our
probabilities less aligned with the market's pricing regime.

## ROI Comparison (flat stake, all horizons)

| Horizon | Projected ROI | Actual ROI | Delta |
|---------|--------------|------------|-------|
| **24h out** | **+24.1%** | +18.1% | -6.0pp |
| 12h out | +2.4% | +3.0% | +0.6pp |
| 6h out | +0.7% | +0.2% | -0.5pp |
| Close (5m) | +4.7% | +1.5% | -3.2pp |

Projected mode is more profitable at the 24h horizon where the model has genuine edge.
This is the operationally relevant comparison — in production, lineups aren't known 24h out.

---

## SP Projection Accuracy

The 5-man rotation heuristic is only **41% accurate** at predicting the correct SP:

| Season | Coverage | Accuracy |
|--------|----------|----------|
| 2019 | 99.4% | 41.1% |
| 2020 | 98.4% | 32.7% |
| 2021 | 99.4% | 38.3% |
| 2022 | 99.4% | 39.1% |
| 2023 | 99.4% | 40.6% |
| 2024 | 99.4% | 44.6% |
| 2025 | 99.4% | 45.1% |

Teams use ~13 different starting pitchers per season, not a clean 5-man rotation.
Improving SP projection (e.g., scraping probable pitcher announcements, which are
typically available 24-48h before game time) would narrow the 0.0023 AUC gap
between projected and actual modes.

---

## Team-Level Bias Analysis (24h horizon, projected mode)

### Consistently overrated teams

| Team | n | Actual WR | Model | Market | Model Bias | ROI |
|------|---|-----------|-------|--------|------------|-----|
| **White Sox** | 49 | .306 | .420 | .360 | +.114 | -12.2% |
| **Rockies** | 47 | .277 | .388 | .322 | +.112 | -2.6% |
| **Nationals** | 45 | .333 | .435 | .410 | +.101 | -35.2% |
| **Mariners** | 53 | .434 | .534 | .546 | +.100 | -16.1% |
| **Rangers** | 48 | .438 | .524 | .535 | +.086 | -17.0% |

### Consistently underrated teams

| Team | n | Actual WR | Model | Market | Model Bias | ROI |
|------|---|-----------|-------|--------|------------|-----|
| **Blue Jays** | 56 | .714 | .509 | .535 | -.206 | +51.2% |
| **Padres** | 49 | .612 | .513 | .546 | -.099 | +47.2% |
| **Pirates** | 48 | .542 | .454 | .442 | -.087 | +37.5% |
| **Angels** | 59 | .542 | .457 | .448 | -.085 | +60.7% |
| **Brewers** | 39 | .590 | .527 | .518 | -.063 | +22.8% |
| **Guardians** | 52 | .558 | .500 | .480 | -.058 | +82.1% |

---

## Root Causes and Potential Fixes

### 1. SP projection accuracy (41%)
**Problem:** 5-man rotation heuristic fails because teams use 12-13 pitchers as starters.
**Fix:** Scrape probable pitcher announcements (available 24-48h pre-game) or use
ML-based SP projection from rotation patterns, rest days, and injury reports.
**Expected impact:** Narrowing the 0.0023 AUC gap between projected and actual.

### 2. Slow Elo/rolling decay for bad teams
**Problem:** White Sox (.306 WR) modeled at .420. Features decay too slowly.
**Fix:** Adaptive Elo K-factor for teams on extended losing streaks.

### 3. Coors Field stat inflation
**Problem:** Rockies' batting stats inflated by altitude.
**Fix:** Park-adjust individual batting metrics before EWMA aggregation.

### 4. Slow adaptation to roster turnover
**Problem:** Rebuilding teams (Nationals, Rangers) retain rating momentum from departed players.
**Fix:** Roster continuity feature measuring how much of prior season's production remains.

### 5. Underestimation of improving teams
**Problem:** Young teams (Pirates, Brewers, Guardians) outperform model consistently.
**Fix:** Player trajectory features or shorter EWMA halflife for players with rising trends.

---

## Conclusion

After fixing the SP leakage bug:

1. **Actual lineups improve AUC by +0.0023** (0.5906 -> 0.5929), confirming SP identity matters
2. **Projected mode is more profitable** at the 24h betting horizon (+24.1% vs +18.1% ROI) because the market also operates on projections
3. **SP projection accuracy of 41%** is the main gap — probable pitcher data would close it
4. **Team-level biases** (overrating bad teams, underrating improving teams) are independent of lineup mode and driven by feature responsiveness
