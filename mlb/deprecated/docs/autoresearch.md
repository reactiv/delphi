# Autoresearch: RE Pipeline — Multi-Season State-Value-Delta

## Objective
Optimize the RE (run expectancy) pipeline's game prediction AUC across 4 test seasons (2021-2024) using a fixed training cutoff (<2021). The RE pipeline measures how individual players generate value through game state changes: CatBoost RE(state) → run values per PA → credit assignment → EWMA player ratings → team aggregation.

**Conceptual constraint**: Keep this model purely about state-value-delta. No Statcast physical metrics (that's the statcast model's job), no pitch characteristics (command/sequence models), no team-level rolling stats (baseline/advanced models). Ensemble diversity requires each model to capture a distinct signal.

## Metrics
- **Primary**: `auc` (unitless, higher is better) — weighted-mean AUC across 2021-2024 test seasons
- **Secondary**: `log_loss` — weighted-mean log loss (lower is better)

## How to Run
`./autoresearch.sh` — fixed train <2021, test 2021-2024, re_model only, actual lineups.

## Evaluation Design
- **Train**: seasons < 2021 (2019-2020, ~3300 games)
- **Test**: 2021-2024 (~9700 games across 4 seasons)
- **RE model**: trained once on <2021, cached, reused for all test seasons
- **HB features**: computed once with cutoff=2021
- **Player EWMA ratings**: computed from all historical data, no leakage (shifted by 1 game)
- **LightGBM**: trained on <test_season for each fold (uses RE features, not raw PAs)

This design is fast (~2 min) and robust (4 independent test seasons).

## Files in Scope
- `src/mlb/run_expectancy.py` — CatBoost V(s) model, state features
- `src/mlb/run_value.py` — RV = runs + V(after) - V(before), credit assignment
- `src/mlb/player_ratings.py` — EWMA of run values → player ratings (NOT Statcast ratings)
- `src/mlb/game_predict.py` — team aggregation features
- `src/mlb/hierarchical_bayes.py` — James-Stein shrinkage ratings
- `src/mlb/config.py` — hyperparameters
- `src/mlb/walkforward.py` — `compute_re_features()`, RE_FEATURE_COLS, evaluation loop

## Off Limits
- `data/`, `models/*.cbm`, `tests/`
- Statcast features (sc_exit_velo, sc_whiff_rate) — belong to statcast model
- Pitch-level physical features (command, sequence, stuff+) — belong to other models
- Rolling box score features — belong to baseline/advanced models
- Must not break ensemble diversity

## Constraints
- Tests must pass: `uv run pytest tests/ -x -q`
- No new dependencies
- Pure state-value-delta paradigm only
- No features that conceptually belong to other ensemble members

## Key Learnings from Previous Session (RE_PIPELINE_REVIEW.md)
1. **Single-season testing is unreliable** — 47 experiments on 2024 only, high overfitting risk
2. **Count-aware RE implementation was flawed** — Used remaining-runs target (barely varies with count). Correct target: expected PA outcome (wOBA) conditional on count.
3. **Home effects already handled** by RE model's `is_top` feature — don't double-adjust
4. **EWMA noise reduction > feature engineering** — Most feature additions hurt
5. **Statcast tuning was optimizing wrong signal** — Reverted +0.005 that was just statcast overlap

## What's Been Tried (51 experiments)
### Baseline
- AUC: 0.5687 (no Statcast, fixed train <2021, 4-season test)

### Kept (12 experiments)
1. **Count-skill via wOBA-delta per pitch** (+0.0068): E[wOBA|count] varies 2.7x. Biggest single win.
2. **Bullpen count-management skill** (+0.0010): Extends count-skill to relievers.
3. **LightGBM regularization** (2 steps, +0.0021): depth 3, lr 0.02, stronger L1/L2.
4. **Count-skill halflife 30→50** (+0.0022): More stable signal for slow-changing trait.
5. **Recency weighting 2yr→1yr** (+0.0006): Recent training games more relevant.
6. **Count-bat-max** (+0.0012): Top hitter's plate discipline matters.
7. **Count-bat-top3** (+0.0003): Core lineup discipline (good LL improvement).
8. **Simpler CatBoost RE** (500 iters, depth 5, +0.0004): Less overfit V(state).
9. **Month feature** (+0.0010): Helps discount early-season EWMA noise.
10. **CatBoost Huber loss** (delta=1.0, +0.0022): Robust to fat-tailed run targets. 2023 jumped +0.012.
11. **CatBoost ensemble** (3 seeds, +0.0004): Smoother V(state) via averaging.
12. **LightGBM ensemble** (3 seeds, +0.0003): Reduced prediction variance.

### Key failures (45 discards)
- ALL single-season "wins" failed to replicate (4/4)
- PA-level aggregation variants never work (median, bot3, bp_max, interactions)
- Feature removal always hurts (bat_std, HB features, state features)
- More CatBoost complexity always hurts (venue, L2_leaf_reg, random_strength, MAE)
- Extreme LightGBM changes always hurt (no early stopping, num_leaves, large val)

### Current State (57 experiments)
- **AUC: 0.5687 → 0.5871 (+0.0184, +3.2%)**
- Per-season: 2021=0.5761, 2022=0.6136, 2023=0.5675, 2024=0.5913
- 30+ features (27 RE + HB features)
- Both CatBoost (3 seeds) and LightGBM (3 seeds) use ensemble averaging
- Model well-optimized across 57 experiments
