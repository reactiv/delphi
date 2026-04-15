# FiveThirtyEight MLB Elo Baseline

## Summary

We replaced our custom Elo (K=2.85, HOME_ADV=19.5, 60% carry) with FiveThirtyEight's
published parameters and added their starting pitcher adjustment. This is now the
foundation for all downstream modeling.

## Parameters

| Parameter | Old | 538 Published | Tuned | Source |
|-----------|-----|---------------|-------|--------|
| K factor | 2.85 | 4.25 | **6.0** | Grid search: higher K = faster adaptation, +0.0014 AUC |
| Home advantage | 19.5 | 20.0 | **20.0** | HFA insensitive (20-28 all similar) |
| Season carry-over | 60% | 70% | **80%** | Grid search: retain more signal, +0.0004 AUC |
| MOV formula | `log(rd+1)*damp` | **538 poly** | **538 poly** | Footnote 2 of their 2016 writeup |
| SP adjustment | None | 4.7 | **3.5** | Re-tuned for K=6: lower coeff optimal |
| Postseason in Elo | No | Yes | **Yes** | +0.0002 AUC from postseason rating updates |

## MOV Formula (538)

```
expected_margin = |elo_margin|^3 * 5.47e-8 + |elo_margin|^2 * 8.96e-6 + |elo_margin| * 2.45e-3 + 3.4
adjusted_margin = (|run_diff| + 1)^0.7 * 1.41
mov_multiplier  = adjusted_margin / expected_margin
elo_shift       = K * mov_multiplier * (outcome - win_prob)
```

## Starting Pitcher Adjustment

Each pitcher has a rolling Game Score (rGS) updated via EWMA after each start:

```
Game Score = 47.4 + 1.5*outs + K - 2*BB - 2*H - 3*R_est - 4*HR
R_est = 0.13*(H + BB) + 0.37*HR  (approximation — we don't have play-by-play run scoring)

pitcher_rGS = (1 - α) * pitcher_rGS + α * game_score    (α = 0.15)
team_rGS    = (1 - α_t) * team_rGS + α_t * game_score   (α_t = 0.08)

Pre-game adjustment = 4.7 * (pitcher_rGS - team_rGS)
```

The adjustment is a **pre-game overlay** — it shifts the win probability for that game but
does NOT modify the team Elo update. Team Elo absorbs everything (pitching + hitting +
fielding), matching 538's design.

New pitchers default to rGS=45 (below average). Between seasons, pitcher rGS regresses
40% toward 50 (league average).

## Benchmarks (2021-2025, 12,148 regular season games)

| Model | 2021 | 2022 | 2023 | 2024 | 2025 | Mean AUC |
|-------|------|------|------|------|------|----------|
| Old Elo (K=2.85, no SP) | .583 | .597 | .583 | .576 | .559 | **.580** |
| 538 Elo (team only, K=4.25) | .600 | .609 | .588 | .589 | .577 | **.593** |
| 538 Elo + SP rGS (K=4.25) | .602 | .613 | .592 | .598 | .574 | **.596** |
| Tuned Elo + SP (K=6, c=0.80) | .605 | .615 | .593 | .597 | .578 | **.598** |
| **Tuned + SP + Bullpen** | **.607** | **.619** | **.593** | **.596** | **.578** | **.599** |
| Market closing odds | .607 | .621 | .593 | .596 | .577 | **.601** |

The full baseline is **0.002 AUC from closing market odds** with no machine learning.

## 538 Feature Ablation (Apr 2026)

All features tested on top of tuned K=6, carry=0.80, RGS_COEFF=3.5:

| Feature | ΔAUC | Verdict | Notes |
|---------|------|---------|-------|
| Parameter tuning (K=6, carry=80%) | **+0.0020** | **KEEP** | Consistent across all 5 seasons |
| Postseason in Elo updates | **+0.0002** | **KEEP** | Free improvement |
| Rest days (2.3 pts/day, cap 3) | -0.0001 | Skip | 91% of games both teams same rest |
| Travel distance (cube-root miles) | +0.0000 | Skip | Collinear with home advantage |
| Opener detection (team rGS swap) | -0.0001 | Skip | Only 192/31k starts flagged |
| Park-adjusted Game Score | +0.0000 | Skip | Too small vs EWMA smoothing |

### Novel Overlay Experiments (Apr 2026)

Tested 10 additional overlays on top of tuned baseline. All use pre-game information only.

| Feature | ΔAUC | Verdict | Notes |
|---------|------|---------|-------|
| **Bullpen fatigue (reliever outs, 3d)** | **+0.0007** | **KEEP** | Depleted pen = worse outcomes. Coeff=-0.7 |
| **Bullpen quality rGS** | **+0.0007** | **KEEP** | Rolling reliever quality. Coeff=0.75, α=0.06 |
| **Stacked: BP fatigue + quality** | **+0.0012** | **KEEP** | AUC 0.5992, gap to market = 0.0016 |
| Offense rolling wOBA | -0.0012 | Skip | Collinear with Elo (wins track offense) |
| SP rest days | -0.0000 | Skip | Most SPs on standard 5-day rest |
| Platoon advantage | -0.0005 | Skip | Too noisy at game level |
| Elo residual momentum | -0.0000 | Skip | Elo already adapts fast enough with K=6 |
| Blowout dampening (cap run diff) | -0.0002 | Skip | MOV formula already handles this |
| SP volatility penalty | -0.0002 | Skip | Mean rGS captures enough |
| Roster continuity | -0.0030 | Skip | Very noisy — many false positives |
| Adaptive rGS decay | +0.0000 | Skip | No measurable effect |

### End-to-End Gradient Descent (Apr 2026)

Implemented the full Elo overlay as a differentiable PyTorch model (`scripts/elo_torch_tune.py`).
The Elo loop is unrolled like an RNN — Game Score weights, EWMA alphas, and overlay coefficients
are optimized end-to-end via BCE loss on win probability. Team Elo trajectory is fixed.

**V1: In-sample (150 epochs, Adam lr=0.02, cosine schedule):**
- AUC: 0.5982 → **0.6006** (+0.0024)
- Smooth convergence, loss monotonically decreasing

**V1: Leave-one-year-out CV (5 folds × 100 epochs):**
- Mean CV AUC: **0.5989** (vs hand-tuned 0.5992)
- Overfit per fold: ~0.001 AUC (small, 15 params / 12k games)
- Conclusion: **no meaningful OOS gain** — Bill James weights are near-optimal already

**V2: Proper train/val/test with early stopping (`scripts/elo_torch_tune_v2.py`):**

V1 had two bugs: (1) K initialized via softplus(log(6))≈1.95, not 6.0, (2) K and season_carry
detached via .item() so they received zero gradient and were frozen at wrong values.

V2 fixes: K and season_carry fixed as constants (non-differentiable team Elo), 7 learnable
params (3 EWMA alphas, 3 overlay coefficients, RGS season regression). 1-season val set
for early stopping, 1-season test set.

| Test Year | Val AUC | Test AUC | Baseline | ΔAUC | Best Epoch |
|-----------|---------|----------|----------|------|------------|
| 2021 | 0.5869 | 0.6058 | 0.6064 | -0.0006 | 19 |
| 2022 | 0.6063 | 0.6184 | 0.6185 | -0.0001 | 3 |
| 2023 | 0.6185 | 0.5919 | 0.5921 | -0.0002 | 2 |
| 2024 | 0.5919 | 0.5939 | 0.5938 | +0.0001 | 1 |
| 2025 | 0.5946 | 0.5796 | 0.5781 | +0.0015 | 30 |
| **Mean** | | **0.5979** | **0.5982** | **-0.0003** | |

Val set correctly prevents overfitting — 3 of 5 folds stop at epoch 1-3 (init is near-optimal).
**Conclusion: hand-tuned parameters are at the val-optimum. Gradient descent cannot improve them OOS.**

**V1 EWMA alphas applied to baseline (grid search validation):**

V1 found SP α→0.077, team SP α→0.020, BP α→0.132. Applied all three: AUC 0.5985 (+0.0003).
Individual sweeps confirmed the directions but the gains are in the noise floor (±0.0001-0.0003).
Not actionable — hand-tuned values are in the flat part of the loss landscape.

**Learned Game Score reweighting (directionally interesting, not actionable):**

| Component | Bill James | Optimized | Change |
|-----------|-----------|-----------|--------|
| Strikeouts | +1.0 | +2.04 | +104% — Ks most predictive (no defense) |
| Walks | -2.39 | -3.59 | +50% — walks hurt more |
| Hits | -2.39 | -1.89 | -21% — weak contact less damaging |
| Home Runs | -5.11 | -4.29 | -16% — HRs slightly less bad |
| SP EWMA α | 0.15 | 0.077 | Slower — don't overreact to single starts |
| Team SP α | 0.08 | 0.020 | Much slower — rotation quality is stable |
| BP EWMA α | 0.06 | 0.132 | Faster — bullpen composition is volatile |

**Per-venue HFA (L2-regularized):**
- With L2=0.01: all offsets collapse to zero
- With L2=0.0001: range [-1.0, +1.3] Elo pts (vs HOME_ADV=20), AUC unchanged
- Coors Field strongest HFA (+1.3), Nationals Park weakest (-1.0)
- Conclusion: **no per-venue signal** worth extracting beyond global HOME_ADV

### Lineup Quality Deviation Overlay (Apr 2026)

Tested quality-weighted lineup deviation: per-batter rolling wOBA (EWMA), compute
today's starting lineup quality vs team's typical lineup quality. This is a DEVIATION
feature (orthogonal to team Elo), not a level feature (which was collinear, -0.0012).

**Initial result (all-game PAs): +0.0020 AUC** — consistent across all 5 seasons.
**After fixing lineup leakage (inning-1 starters only): -0.0044 AUC.**
**Walk-forward CV: mean ΔAUC = -0.0025.**

The +0.0020 was entirely driven by pinch-hitter leakage — pinch-hitters are correlated
with game outcome (managers bring in better hitters when losing). Once restricted to the
actual starting 9 (which is what you'd know pre-game), the signal vanishes.

Also confirmed: star absence detection (top-3 batter missing) has zero signal (ΔAUC ≈ 0.0000).
The previous roster continuity feature failed for the same reason (-0.0030).

**Conclusion: daily lineup variation is too small to be predictive at game level.**

### Career-Average Pitcher Regression (Apr 2026)

Inspired by nfeloqb (NFL): regress pitcher rGS toward rolling career average instead of
league average (50) between seasons and for initialization.

| Variant | ΔAUC | Notes |
|---------|------|-------|
| Career-avg initialization | +0.0000 | EWMA converges away from default within 2 starts |
| Career-avg season regression | +0.0002 | Tiny, consistent, but not actionable |
| Both combined | +0.0002 | Same — regression target washed out by α=0.15 |

**Why it doesn't transfer from NFL:** NFL QBs play 17 games → regression target matters for months.
MLB SPs make 30-33 starts → EWMA effective memory is ~7 starts → mid-April, the between-season
anchor is already overwritten.

## Key Finding: Don't Wrap Elo in LightGBM

Wrapping elo_prob in a LightGBM with rest/platoon/bullpen/streak features produces
**worse** AUC than the raw formula (0.586 vs 0.596). The LGB adds noise. The raw formula
is already well-calibrated — the LGB can't improve it with limited training data, only
degrade it.

**Correct architecture:** Use 538 elo_prob as a direct input to the meta-learner alongside
other base models that capture genuinely orthogonal signals (Statcast, RE player ratings,
rolling box scores).

## Files

| File | Description |
|------|-------------|
| `scripts/elo_538_baseline.py` | Standalone 538 Elo + SP + BP implementation |
| `scripts/elo_experiments.py` | Systematic feature ablation (16 features tested) |
| `scripts/elo_torch_tune.py` | V1 differentiable Elo (in-sample, 15 params) |
| `scripts/elo_torch_tune_v2.py` | V2 with train/val/test split (7 params, early stopping) |
| `scripts/elo_lineup_experiment.py` | Lineup deviation overlay (leakage found, signal is zero) |
| `scripts/elo_career_avg_experiment.py` | Career-avg regression + EWMA alpha sweeps |
| `elo_538_predictions.csv` | Game-by-game predictions from the baseline |
| `sportsbook_odds_all.csv` | Market closing odds for comparison (2021-2025) |

## Sportsbook Odds Data

Sourced from SportsBookReview via `mlb_odds_dataset.json` (GitHub: ArnavSaraogi/mlb-odds-scraper).
Median implied probability across 6 books, vig-removed. Coverage: 2021 ~90%, 2022-2024 ~97%, 2025 ~70%.

**Critical cleaning note:** Must convert moneylines to implied probability per-book before
taking the median. Taking median of raw American odds produces garbage when lines mix positive
and negative values (e.g., median of [-107, -106, +100, +130] = -3).

## Elo Ceiling Analysis

The 538 Elo baseline is **at its ceiling** at AUC 0.5992. Extensive experimentation confirms:

- **16 features tested, 12 rejected.** Only SP rGS, BP quality, and BP fatigue add signal.
- **Torch gradient descent can't improve on hand-tuned params** (v2 with proper val: -0.0003).
- **Lineup/batter overlays have no signal** once leakage is fixed (-0.0025 walk-forward).
- **Career-avg regression: +0.0002** — not actionable.
- **EWMA alpha adjustments: +0.0003** — noise floor.
- **Gap to market: 0.0016 AUC** — likely from information Elo fundamentally can't see.

### Best Final Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| K factor | 6.0 | Grid search (+0.0014 vs 538's 4.25) |
| Home advantage | 20.0 | 538 published (insensitive in 20-28 range) |
| Season carry-over | 80% | Grid search (+0.0004 vs 538's 70%) |
| MOV formula | 538 polynomial | 538 footnote 2 |
| SP rGS coefficient | 3.5 | Grid search (re-tuned for K=6) |
| SP EWMA α | 0.15 | 538 published (torch confirmed near-optimal) |
| Team SP EWMA α | 0.08 | 538 published (torch confirmed near-optimal) |
| SP default rGS | 45.0 | 538 published |
| SP season regression | 40% toward 50 | 538 published |
| BP quality coefficient | 0.75 | Grid search (+0.0007) |
| BP quality EWMA α | 0.06 | Grid search |
| BP fatigue coefficient | -0.7 | Grid search (+0.0007) |
| Postseason in Elo | Yes | +0.0002 |

## What's Next

The remaining 0.0016 gap to market comes from information Elo fundamentally cannot capture.
Further gains require **orthogonal base models** stacked with elo_prob in a meta-learner:

1. **Probability calibration** — shrinkage toward 50% (cheapest remaining win, per Birdland Metrics)
2. **Statcast / pitch-level signals** — stuff quality, contact quality, command metrics
3. **Player ratings** — RE-based EWMA ratings, PandaSkill FFA
4. **Whole History Rating** — Bayesian MAP over full rating history (strictly dominates incremental Elo)

Do NOT add more features to the Elo model itself — it is converged.
