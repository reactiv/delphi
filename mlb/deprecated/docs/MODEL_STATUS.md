# MLB Game Prediction Model — Status Report

**Date**: 2026-03-29
**Performance**: AUC 0.5791, LL 0.6816 (5-fold walkforward, 2021-2025, leakage-free)
**vs Polymarket**: Beats market by +0.023 AUC at 24h-out (our target regime)

---

## Architecture

```
Raw Data (4.6M pitches, 1.2M PAs, 15K games, 2019-2025)
    │
    ├─ Projected Rosters (built once, fed to all models)
    │   ├─ Batting: top 9 by exponential PA decay per team
    │   └─ SP: 5-man rotation cycle projection
    │
    ├─ Feature Engineering (computed once)
    │   ├─ Elo ratings (tuned: K=2.85, HOME_ADV=19.5, MOV dampening)
    │   ├─ Rest days, park factors
    │   ├─ OpenSkill team ratings (outcome, MOV, FFA + off/def splits)
    │   ├─ Rolling box score stats (wOBA, FIP, Pythagorean, season-bounded)
    │   ├─ SP rolling features (EWMA with season regression toward league means)
    │   ├─ Platoon advantage, bullpen availability
    │   ├─ Statcast pitch-level features (chase rate, EV, barrel, command)
    │   ├─ Pitch command (expanding-window centroids, no future leakage)
    │   └─ Pitch sequence (entropy, tunneling with fixed normalization)
    │
    ├─ Per-Fold Features (retrained each walk-forward fold)
    │   ├─ RE model → run values → EWMA player ratings
    │   ├─ Stuff+ (arsenal-aware, training-set reference stats for scoring)
    │   ├─ xwOBA (XGBoost: EV + launch angle → expected contact quality)
    │   ├─ Hierarchical Bayes (multi-season pooled shrinkage, projected rosters)
    │   └─ PandaSkill player ratings
    │
    ├─ 8 LightGBM Base Models
    │   ├─ elo:       Elo + rest + park + platoon + bullpen          (23 features)
    │   ├─ tskill:    OpenSkill team ratings                          (35 features)
    │   ├─ baseline:  Core rolling box score stats                    (60 features)
    │   ├─ advanced:  Rolling overflow + xwOBA                        (189 features)
    │   ├─ sp_model:  SP stats + Stuff+ + command + sequence          (69 features)
    │   ├─ pskill:    PandaSkill FFA ratings                          (16 features)
    │   ├─ re_model:  EWMA player ratings + HB shrunk wOBA            (30 features) ← DOMINANT
    │   └─ statcast:  Plate discipline, contact quality               (33 features)
    │
    └─ LogisticRegression Meta-Learner (C=0.1, on log-odds)
        → Final prediction (home win probability)
```

## Performance (Leakage-Free Baseline)

### Per-Fold Results

| Season | AUC | LL | N Games |
|--------|-----|-----|---------|
| 2021 | 0.561 | 0.684 | 2,429 |
| 2022 | 0.605 | 0.675 | 2,430 |
| 2023 | 0.572 | 0.687 | 2,430 |
| 2024 | 0.591 | 0.681 | 2,429 |
| 2025 | 0.567 | 0.682 | 2,430 |
| **Weighted** | **0.5791** | **0.6816** | **12,148** |

### vs Polymarket (2,012 matched games, 2024-2025)

| Horizon | n | Poly AUC | Model AUC | AUC Edge | LL Edge |
|---------|---|----------|-----------|----------|---------|
| **24h out** | 702 | 0.547 | **0.569** | **+0.023** | **-0.022** |
| 12h out | 1,864 | **0.583** | 0.563 | -0.020 | +0.006 |
| 6h out | 1,943 | **0.588** | 0.561 | -0.027 | +0.008 |
| Close (5m) | 1,658 | **0.581** | 0.565 | -0.016 | +0.005 |

**Key insight**: We beat Polymarket at 24h-out pricing (before lineups are announced), which is our target regime with projected rosters. The gap at closer horizons reflects real-time information (actual lineups, weather, day-of health) that we intentionally don't use.

### Performance Progression

| Step | AUC | LL | Key Change |
|------|-----|-----|-----------|
| Original baseline | 0.587 | 0.680 | Before SOTA stack work |
| + Denoised integration | 0.590 | 0.679 | xwOBA/command/sequence folded into models |
| + Multi-season HB | 0.591 | 0.679 | 5-year pooled shrinkage |
| + Arsenal-aware Stuff+ | 0.591 | 0.679 | pitch_type as #1 Stuff+ feature |
| *Above numbers were inflated by leakage* | | | |
| **Leakage-free baseline** | **0.5791** | **0.6816** | 13 bug fixes + 4 leakage fixes |
| + OpenSkill improvements | *pending* | *pending* | Home adv, tuned params, off/def splits |

The -0.012 AUC drop from the leakage fixes is the cost of honesty. The old numbers were inflated by: command centroids using future data, Stuff+ arsenal features from future data, HB using actual lineups, and platoon splits from all-time data.

## Bug Fixes Applied (commit 2a2b5b3)

### Data Correctness (8 fixes)
- **Rest days**: home/away rest were scrambled after sort (iloc bug)
- **HR wOBA weight**: 1.38 → 2.01 in hierarchical_bayes and xwoba_model
- **Roster projection**: clear PA accumulator at season boundaries
- **EWMA season regression**: use regressed prior in update, not raw
- **SP EWMA**: add season boundary regression toward league means
- **SP EWMA init**: NaN instead of 0 (ERA=0 is elite, not average)
- **Rolling features**: groupby(season) so windows don't span offseasons
- **Tunnel distance**: fixed MLB-wide normalization instead of per-game
- **Elo MOV**: match grid search dampening formula
- **Release consistency**: compute std within pitch type, then average

### Leakage Elimination (4 fixes)
- **Hierarchical Bayes**: use projected lineups, not actual PA-derived
- **Platoon SP splits**: expanding-window cumulative, not all-time
- **Command centroids**: expanding-window per-pitcher, not global career
- **Stuff+ scoring**: training-set arsenal/type stats saved on model

### Architecture
- **Projected rosters as primitive**: built once, passed to all 6 consumer models (xwOBA, command, sequence, stuff+, hierarchical_bayes, platoon)
- **28 unit tests** covering all fixes

## Meta-Learner Weights (typical fold)

| Model | Meta Coeff | Role |
|-------|-----------|------|
| **re_model** | **+0.16 to +0.24** | Player quality (EWMA + hierarchical Bayes) — dominates |
| sp_model | +0.09 to +0.12 | Starting pitcher process + stuff + deception |
| advanced | +0.06 to +0.12 | Rolling stats + xwOBA luck signal |
| pskill | +0.03 to +0.12 | Player-level skill ratings |
| statcast | +0.03 to +0.08 | Contact quality + plate discipline |
| tskill | +0.02 to +0.06 | Team skill ratings (independent method) |
| elo | -0.07 to +0.06 | Team strength + schedule + park (variable) |
| baseline | -0.00 to +0.07 | Core box score stats |

## Key Architectural Insights

### 1. Denoising layers, not standalone models
New analytics (xwOBA, command, sequence, HB) are **denoising layers** that make existing features more accurate — not independent predictors.

### 2. The re_model dominance
RE pipeline → EWMA player ratings → hierarchical Bayes is the single most informative signal. Meta coefficient is 2-3x any other model.

### 3. Leakage was hiding real performance
The old AUC of 0.5914 included signal from future data and actual lineups. The honest number (0.5791) is lower but trustworthy. The 24h-out Polymarket comparison (+0.023 AUC edge) validates we have real predictive power.

### 4. Projected lineups are the right regime
We explicitly price games before lineups are announced. This means we can never match Polymarket at close-to-game pricing, but we can find edge at early pricing where the market hasn't incorporated real-time info.

## Next Steps

See `PLAN_OPENSKILL.md` for the highest-leverage improvement cluster.
See `PLAN_IMPROVEMENTS.md` for the full backlog (~30 items across 4 tiers).

## Data Scale

- **Games**: 15,772 (2019-2025, 7 seasons)
- **Plate Appearances**: 1,166,534
- **Pitches**: 4,570,709
- **Players**: 1,882 batters, 1,993 pitchers
- **Training per fold**: ~3,300-13,000 games
- **Test per fold**: ~2,430 games

## Hyperparameters

### LightGBM (all base models)
```
n_estimators=300, max_depth=4, learning_rate=0.05
subsample=0.8, colsample_bytree=0.8
reg_alpha=0.1, reg_lambda=1.0, min_child_samples=30
```

### Elo (tuned via grid search)
```
K=2.85, HOME_ADV=19.5, MEAN_REVERT=0.6
MOV multiplier: log(max(rd, 1) + 1) * (2.2 / (2.2 + 0.001 * |gap|))
```

### OpenSkill (tuned via grid search)
```
mu=25, sigma=6, beta=18, tau=0.015
home_adv=1.0, season_regress=0.8
```

### EWMA Halflifes
```
Batters: 50 PAs (~25 games)
Starting pitchers: 5 starts
Relievers: 15 appearances
Statcast discipline metrics: 12 games
Statcast process metrics: 15 games
Statcast pitcher metrics: 8 games
Command/sequence: 8-10 games
xwOBA: 15 games
Stuff+: 8 games
```

### Hierarchical Bayes
```
Multi-season pooling: up to 5 seasons
Season halflife: 1.5 years (exponential decay)
Shrinkage: James-Stein (k estimated from data)
Min PA for rating: 10
```

### Run Expectancy (CatBoost)
```
iterations=800, depth=6, learning_rate=0.03
18 state features (base-out, inning, score, handedness, lag)
```

### Meta-Learner
```
LogisticRegression(C=0.1, penalty="l2")
Input: log-odds from 8 base models, standardized
OOF: KFold(n_splits=5, shuffle=True)
```
