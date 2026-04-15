# Generative Baseball Model — Status

## Overview

Autoregressive PA-level game simulation. A CatBoost classifier predicts one
of 13 plate appearance outcomes conditioned on game state and player identity.
Win probability emerges from Monte Carlo simulation (~1024 games per matchup).

## Architecture

```
CatBoost PA Predictor (14 features, no runner state)
    ↓ predict P(outcome | state, batter, pitcher)
State Machine (probabilistic transitions)
    ↓ advance_state(outcome) → new game state
Monte Carlo Loop (1024 sims)
    ↓ fraction of home wins
P(home_win)
```

### Key design decisions

- **No runner features in predictor**: Runner state (R1/R2/R3) causes exponential
  scoring feedback in autoregressive simulation. The model correctly predicts
  lower out rates with runners on, but simplified transitions can't dampen this,
  creating a cascade (38 runs/game with runners → 8.6 without). The state machine
  handles runner-dependent outcomes (DP, SF) through sampling instead.

- **Probabilistic transitions**: Singles, doubles, groundouts use coin flips for
  ambiguous runner advancement (e.g., R1→3B 40% on single, R2 scores 60%).
  With marginal outcome rates, produces 8.8 runs/game (real: ~9.0).

- **Start-of-half-inning score_diff**: Training data has score at half-inning
  start. Simulation must match — using live score creates train/inference mismatch.

- **CatBoost over MLP**: CatBoost handles categorical player IDs natively,
  trains faster, and produces well-calibrated conditional distributions without
  bias initialization tricks.

## Training Metrics (walk-forward: train 2019-2023, test 2024)

```
Train PAs:  799,643 (5 seasons)
Test PAs:   181,996 (2024)
Iterations: 275 (early-stopped from 1000, patience=50)
Depth: 6, LR: 0.03, loss: MultiClass

Train CE: 1.856
Test CE:  1.867 (OOS, <0.8% max per-class error)

Feature importance:
  outs_before         : 37.8%
  batter_id           : 23.6%
  pitcher_id          : 10.6%
  pit_hand            :  5.7%
  pit_games           :  5.3%
  bat_games           :  5.0%
  bat_hand            :  3.5%
  inning              :  2.2%
  bat_ewma            :  1.5%
  park_factor          :  1.5%
  pit_ewma            :  1.4%
  batting_order_pos   :  1.2%
  score_diff          :  0.3%
  is_home_batting     :  0.3%
```

Player identity (batter_id + pitcher_id) accounts for 34% of model importance.

## Per-Class Calibration (2024 OOS)

```
Class               Predicted  Actual   Error
STRIKEOUT           0.229      0.223    +0.006
GROUNDOUT           0.191      0.183    +0.008
FLYOUT              0.216      0.224    -0.008
DOUBLE_PLAY         0.019      0.019    +0.000
SAC_FLY             0.007      0.007    +0.000
SAC_BUNT            0.002      0.003    -0.001
WALK                0.095      0.103    -0.008
SINGLE              0.147      0.149    -0.002
DOUBLE              0.045      0.040    +0.005
TRIPLE              0.004      0.004    +0.000
HOME_RUN            0.033      0.029    +0.004
FIELDERS_CHOICE     0.002      0.003    -0.001
OTHER               0.000      0.000     0.000
```

## Simulation Quality

Across 15 test games (2024, all players seen in training):
- Mean total runs/game: 8.6 (real MLB avg: ~9.0)
- Win probabilities: 34%–66% range, directionally correct for team quality

Example predictions (known-player 2024 games):
```
MIN@CHW:  P(CHW)=0.394  (CHW worst team 2024, model knows)
NYY@BAL:  P(BAL)=0.587  (good team at home)
LAA@HOU:  P(HOU)=0.617  (strong home team)
PHI@COL:  P(COL)=0.339  (strong visitor favored)
CHW@MIA:  P(MIA)=0.383  (both bad, close to 50/50)
```

## Known Limitations

- **430/2472** 2024 games have all players seen in 2019-2023 training data.
  Unseen players (rookies, callups) fall back to CatBoost's default categorical
  handling — may produce poorly calibrated predictions.
- Simulation uses starting pitcher for all PAs (no bullpen model yet).
  Generic reliever (SP ID + league-avg stats) used after 27 batters faced.
- Walk-forward AUC evaluation not yet run. Need to compare against Elo baseline.
- Score_diff has low importance (0.3%) — may need richer encoding.

## Files

```
src/mlb/generative/
  __init__.py      — Package init
  data.py          — PA taxonomy (13 classes), GameState, advance_state(),
                     probabilistic transitions, GameSequenceDataset
  predictor.py     — CatBoostPredictor, feature builder, PAPredictor interface
  simulate.py      — Monte Carlo game simulation, predict_games()
  model.py         — BaseballMLP (unused baseline, kept for reference)
  train.py         — MLP training loop (unused baseline)
  evaluate.py      — Walk-forward evaluation harness (needs update for CatBoost)
  diagnostics.py   — Component-level sanity checks
  STATUS.md        — This file
```

## Next Steps

1. Walk-forward AUC evaluation on all 430 known-player 2024 games
2. Handle unseen players (fallback to position-average embeddings)
3. Richer player features (K%, BB%, ISO from box scores)
4. Bullpen modeling (real reliever pool instead of generic)
5. Multi-fold walk-forward (2021-2025 test seasons)
