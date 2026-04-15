# Outstanding Improvements Backlog

All items from the initial 5-agent parallel review, minus bugs/leakage already fixed in commit `2a2b5b3`. Ranked by estimated AUC gain within each tier.

Baseline after bug fixes: **AUC 0.5791, LL 0.6816** (honest, leakage-free).
Beats Polymarket 24h-out by +0.023 AUC.

---

## Tier 1 — OpenSkill Cluster (+0.008–0.025 combined)

See `PLAN_OPENSKILL.md` for detailed implementation plan.

| # | Description | Est. AUC | Effort | File |
|---|-------------|----------|--------|------|
| 1 | **Tune OpenSkill hyperparameters** — tau, beta, sigma floor are video game defaults | +0.005–0.015 | Med | `skill.py` |
| 3 | **Add home advantage to OpenSkill** — treats home/away symmetrically | +0.003–0.008 | Low | `skill.py` |
| 4 | **Separate offensive/defensive OpenSkill** — monolithic rating can't decompose pitching vs hitting | +0.003–0.008 | Med | `skill.py` |
| 35 | **Prune redundant OpenSkill features** — 27 features, many collinear | +0.000–0.002 | Low | `skill.py` |

---

## Tier 2 — Quick Wins (low effort, +0.002–0.005 each)

| # | Description | Est. AUC | Effort | File |
|---|-------------|----------|--------|------|
| 6 | **Add early stopping to LightGBM** — all 8 base models use fixed 300 rounds regardless of feature count; use last 10% of training temporally as validation | +0.002–0.005 | Low | `walkforward.py` |
| 7 | **Temporal sample weighting** in base model training — exponential decay so recent games count more (halflife ~2 seasons) via `sample_weight` | +0.002–0.005 | Low | `walkforward.py` |
| 8 | **Elo velocity/momentum features** — rate of Elo change over last 10–20 games (hot streaks) + Elo volatility (variance of recent changes) from existing time series | +0.002–0.005 | Low | `game_predict.py` |
| 10 | **SP rest days feature** — days since last start is public pre-game info; ~0.15 ERA effect documented in literature; difference from the team rest-days feature already computed | +0.002–0.004 | Low | `starting_pitcher.py` |
| 33 | **xwOBA early stopping** — XGBoost 200 trees with no validation split | +0.001–0.002 | Low | `xwoba_model.py` |
| 34 | **Remove/evaluate PandaSkill** — weak PScore model on 18-player games, likely noise; check meta coefficient | +0.000–0.002 | Low | `player_skill.py` |

---

## Tier 3 — Medium Effort, Solid Returns

| # | Description | Est. AUC | Effort | File |
|---|-------------|----------|--------|------|
| 9 | **Consolidate 8 base models to 3–4** diverse ones — reduces OOF noise in meta-learner; e.g. Fundamentals (Elo+skill+rest+park), Team Form (rolling+platoon+bullpen), Player Quality (RE+HB+PandaSkill), Pitching Depth (SP+statcast+stuff+command+sequence+xwOBA) | +0.002–0.005 | Med | `walkforward.py` |
| 11 | **Count-conditional sequence entropy** — pitcher's predictability in 2-strike counts vs behind-in-count; currently only overall entropy | +0.002–0.004 | Med | `pitch_sequence.py` |
| 14 | **Time-varying Elo home advantage** — declined from ~54% to ~52% since 2015; venue-specific effects (Coors, domes); rolling 2-year home win rate or per-venue adjustment | +0.002–0.005 | Med | `game_predict.py` |
| 15 | **Command GMM upgrade** — centroid-only misses bimodal targeting (pitchers who paint two spots look like they aim at the middle); full xCTRL paper uses GMM per pitcher-type-count | +0.002–0.005 | High | `pitch_command.py` |
| 16 | **RE model: add count (balls/strikes)** — 3-2 vs 0-0 is ~0.5 runs RE difference; biggest omission in the state features; traditional RE288 matrix uses 24 states x 12 counts | +0.001–0.003 | Med | `run_expectancy.py` |
| 18 | **Handedness-split Stuff+** — same pitch has different "stuff" against LHH vs RHH (e.g. sweeping slider from RHP elite vs RHH, mediocre vs LHH); weight LHH-Stuff+ and RHH-Stuff+ by projected lineup L/R split | +0.001–0.003 | Med | `stuff_model.py` |
| 20 | **Opponent-adjusted rolling stats** — 8-2 against bad teams ≠ 8-2 against good teams; divide rolling stats by opponent season average | +0.001–0.003 | Med | `features.py` |
| 21 | **Top-reliever-weighted bullpen availability** — closer + setup matter more than mop-up relievers; weight availability by pitcher EWMA quality | +0.001–0.003 | Med | `bullpen.py` |
| 26 | **Offensive/defensive OpenSkill** is covered in the OpenSkill plan but the concept also applies to Elo — a separate offensive/defensive Elo channel | +0.001–0.003 | Med | `game_predict.py` |

---

## Tier 4 — Lower Impact / Speculative

| # | Description | Est. AUC | Effort | File |
|---|-------------|----------|--------|------|
| 17 | **PA-volume-weighted EWMA** — a 5-PA game should weight more than a 1-PA pinch hit in the player ratings EWMA | +0.001–0.003 | Low | `player_ratings.py` |
| 19 | **xwOBA spray angle** — pull-side fly balls become HR at much higher rates; add horizontal launch angle if available in data | +0.001–0.003 | Low | `xwoba_model.py` |
| 23 | **OpenSkill season reset tuning** — copied Elo's 0.6 without independent optimization; will be handled by the OpenSkill grid search | +0.001–0.003 | Low | `skill.py` |
| 27 | **Command H/V split** — separate horizontal and vertical command error; H-command prevents barrels, V-command gets called strikes | +0.001–0.002 | Low | `pitch_command.py` |
| 28 | **Stuff+ better pitch-level target** — equal-weight across all pitches in a PA is crude; count-weighted or use pitch-level outcomes (whiff/BIP) | +0.001–0.002 | Med | `stuff_model.py` |
| 29 | **SP EWMA halflife 5→8–10** — too reactive for high-variance stats like ERA; literature suggests ~15 starts for stabilization | +0.001–0.002 | Low | `starting_pitcher.py` |
| 31 | **HB platoon-split shrunk ratings** — batter vs LHP and vs RHP wOBA can differ by 30+ points | +0.001–0.002 | Med | `hierarchical_bayes.py` |
| 32 | **Day-of-week feature** — weekday afternoon getaway games have different dynamics than night/weekend | +0.001–0.002 | Low | `walkforward.py` |
| 37 | **Prior-season park factor as prior** — use last year's park factor instead of flat 1.0 as the Bayesian prior for early-season estimates | +0.001–0.002 | Low | `game_predict.py` |
| 40 | **Switch hitters in platoon model** — switch hitters always get platoon advantage regardless of SP hand; track separately | +0.0005–0.001 | Low | `platoon.py` |

---

## Recommended Sequencing

**Phase 1 — OpenSkill** (biggest single opportunity):
Items 1, 3, 4, 35. See `PLAN_OPENSKILL.md`.

**Phase 2 — Quick wins** (best effort/reward):
Items 6, 7, 8, 10. All low effort, can be done in a single session.

**Phase 3 — Ensemble architecture**:
Items 9, 34. Rethink the 8-model structure, remove noise sources.

**Phase 4 — Pitching depth**:
Items 11, 15, 18, 28. Improve the sp_model base model inputs.

**Phase 5 — Polish**:
Items 14, 16, 17, 20, 21 and Tier 4 items. Diminishing returns but each adds signal.

---

## What We're NOT Doing (and why)

| Idea | Why not |
|------|---------|
| Get actual lineups | Violates projected-lineup regime; we price games 24h+ out |
| Weather data | Requires external data source; marginal for projected-lineup pricing |
| Per-batter matchup features | Projected lineups don't have batting order; team-level aggregation is the ceiling |
| Deeper LightGBM trees | Already tested (depth 5, 6); no improvement over depth 4 |
| Different meta-learner (XGBoost, neural) | Already tested isotonic calibration, Platt scaling; LogReg on log-odds is at ceiling for 8 inputs |
| Temporal OOF | Already tested; no improvement since all training data is pre-test-season |
