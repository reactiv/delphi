# RE Pipeline Optimization Review (47 experiments, 2026-04-04)

## What Worked (5 improvements, +0.0082 standalone AUC on 2024)

| # | Change | AUC Gain | Why |
|---|--------|----------|-----|
| 1 | Batting median + bottom-3 aggregation | +0.0011 | Lineup floor quality matters |
| 2 | Bullpen depth (bp_max, bp_count, pitch_total) | +0.0008 | Distinguishes ace closer vs deep bullpen |
| 3 | Batter EWMA halflife 50→75 PA | +0.0017 | Noisy PAs need longer smoothing |
| 4 | Season regression 0.6→0.5 | +0.0033 | Players regress more between seasons than 0.6 implied |
| 5 | PA normalization 4→3 | +0.0013 | Even 1-PA pinch hits carry skill signal |

## What Didn't Work

**EWMA tuning**: All halflifes tuned to optimum (bat=75, SP=5, RP=15). Season regression 0.5 optimal.

**Credit assignment**: Full 100%/100% attribution optimal. Runner-scaled (-0.004) and result-type splits (-0.001) both hurt.

**Home/park adjustments**: Three attempts all hurt (-0.003 to -0.005). RE model's `is_top` handles average home advantage; explicit park adjustments double-count.

**Count-aware RE**: Implemented 288-state pitch-level RE. Signal too weak — expected runs varies only ~5% across counts vs 10x across base-out states. Pitch RV std=0.02.

**Feature engineering**: Most additions hurt. HB depth, experience, form EWMA, interactions, more Statcast — all noise.

**Statcast EWMA tuning**: +0.005 standalone but reverted — was optimizing overlap with statcast model, hurting ensemble diversity.

## Critical Evaluation

### Claims That May Be Wrong

**"Home effects are already residualized"** — Partially correct but oversimplified. `is_top` is binary, learns one average home advantage. Does NOT learn park-specific effects (Coors vs Petco). The failed experiments prove the implementations were flawed (double-counting), not that park adjustment is impossible. Better approach: venue_id as categorical in RE model, or separate high/low run environment models.

**"Count-aware RE signal is too weak"** — The implementation was flawed. Using `re_target` (half-inning runs remaining) as target for count states is wrong — that target barely varies with count because base-out state dominates. The correct target should be **expected PA outcome given the count** (predicted wOBA or run value of the completed PA conditional on current count). The 5% variation finding is an artifact of wrong target, not a fundamental limitation.

**"Pipeline well-optimized, approaching ceiling"** — Premature after single test season.

### Overfitting Risk: HIGH

47 experiments on a **single test season (2024)** is the biggest methodological concern. With effect sizes of ~0.001 and noise floor ~0.002, some "improvements" are likely random. The 5 kept changes should be validated on 2021-2023 before trusting.

### Missed Directions

1. **Proper count-aware approach**: Predict P(K), P(BB), P(hit) at each count, derive count-skill rating from deviations. This IS state-value-delta if value = "expected wOBA delta per pitch."
2. **Opponent-adjusted EWMA**: Weight RV by lagged opponent Elo. Not circular if using prior ratings.
3. **Multi-season validation**: Should test on 2021-2024 folds, not just 2024.
4. **Nonlinear team aggregation**: Shape of rating distribution matters beyond mean/std.
5. **Remove Statcast from RE, measure ensemble AUC**: The right test for the user's diversity concern.
6. **Venue as categorical in RE model**: Better than continuous park_factor for learning park-specific state values.

### Methodology Issues

- No multi-fold validation despite having 4 test seasons available
- `only_models={'re_model'}` measures standalone AUC, but RE model's value is in the ensemble. Standalone improvements may hurt ensemble diversity.
- Statcast features (sc_exit_velo, sc_whiff_rate) in the RE model overlap conceptually with the separate statcast base model.
