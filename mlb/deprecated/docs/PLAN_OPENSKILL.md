# OpenSkill Improvements Plan

## Current State

`skill.py` runs three PlackettLuce rating methods (outcome, MOV, daily FFA) producing 27 features for the `tskill` base model. The meta-learner gives `tskill` coefficients of +0.02 to +0.06 — positive but weak.

**The core problem**: every hyperparameter is a PlackettLuce library default designed for video game matchmaking, never tuned for MLB.

| Parameter | Current | What it controls |
|-----------|---------|-----------------|
| mu | 25.0 | Starting rating (arbitrary scale) |
| sigma | 10.0 | Starting uncertainty |
| beta | 6.25 | Performance noise per game |
| tau | 0.083 | Dynamics factor (uncertainty growth between games) |
| season regression | 0.6 | Copied from Elo (not independently tuned) |
| sigma floor | 8.0 (0.8 * default) | Minimum uncertainty after reset |
| home advantage | none | Home/away treated symmetrically |

## Changes (in implementation order)

### 1. Add home advantage to predictions

**Problem**: `predict_win` and rating updates treat home and away symmetrically. Home teams win ~53% in MLB — ignoring this biases ratings (home wins inflate the home team's mu, away wins deflate away teams extra).

**Fix**: Before calling `predict_win`, create a temporary home rating with `mu + home_adv_mu`. For updates, add the offset before rating, remove after. Start with `home_adv_mu = 1.0` (on the mu=25 scale, roughly matching the Elo 19.5/400 = 4.9% edge, scaled to OpenSkill units).

**Where**: Add `home_adv_mu` parameter to `TeamRatingTracker.__init__`. Apply in `_update_outcome`, `_update_mov`, and the `predict_win` call in the main loop.

```python
# In snapshot/predict: temporarily boost home mu
home_effective = model.rating(mu=r_home.mu + home_adv_mu, sigma=r_home.sigma)
probs = model.predict_win([[home_effective], [r_away]])

# In updates: same boost, then strip it back after
```

**Validation**: The `win_prob` features for evenly-matched teams should be ~0.53, not 0.50.

### 2. Hyperparameter grid search

**Problem**: Defaults are for a generic matchmaking context. MLB has specific properties:
- 30 teams (not thousands of players)
- ~162 games/season (high volume, each game is noisy)
- Run differentials available (not just W/L)
- Strong season-to-season continuity with roster churn

**Fix**: Grid search over key parameters, evaluated on the `tskill` base model's AUC in the existing walkforward folds (2021-2025). Only tune the MOV method since it's the strongest of the three.

**Parameter grid**:
```python
tau_vals    = [0.01, 0.02, 0.05, 0.08, 0.12]  # current: 0.083
beta_vals   = [3.0, 5.0, 6.25, 8.0, 12.0]     # current: 6.25
sigma_vals  = [6.0, 8.0, 10.0, 12.0]           # current: 10.0
regress_vals = [0.4, 0.5, 0.6, 0.7, 0.8]       # current: 0.6
home_adv_vals = [0.0, 0.5, 1.0, 1.5, 2.0]      # current: 0.0
```

That's 5 * 5 * 4 * 5 * 5 = 2,500 combinations. Each run is fast (just iterating games and computing ratings), so this should complete in a few minutes.

**Evaluation metric**: AUC of `mov_win_prob` alone against `home_win` on the test seasons. No need to retrain the full ensemble — we just want the rating system that best separates winners from losers.

**Where**: New script `src/mlb/scripts/openskill_grid_search.py`. Save best params to `config.py`.

### 3. Separate offensive/defensive ratings

**Problem**: The current system rates teams as monolithic units. A team with elite pitching but weak hitting gets one blended rating. This loses information — the opponent's strength should be decomposed: beating a team with great pitching says more about your offense than your defense.

**Fix**: Run two additional `TeamRatingTracker` instances:
- **Offense tracker**: Updated with `scores=[home_runs, away_runs]` — higher runs = better offense
- **Defense tracker**: Updated with `scores=[-away_runs, -home_runs]` — fewer runs allowed = better defense

The FFA method already has `score_type="offense"` and `score_type="defense"` variants (lines 68-76) but only uses `"margin"`. We extend the pairwise MOV method similarly.

**New features** (per game):
```
off_mu_home, off_mu_away, off_mu_diff    # offensive strength
def_mu_home, def_mu_away, def_mu_diff    # defensive strength
matchup_off_def                          # home offense vs away defense
matchup_def_off                          # home defense vs away offense
```

This adds ~8 features. The key insight: `matchup_off_def = off_mu_home - def_mu_away` tells you "how does the home team's offense compare against the away team's run prevention?" — which is more predictive than the blended rating difference.

**Where**: Add `"off"` and `"def"` to the methods list, with custom update logic. Or cleaner: add an `OffDefTracker` that maintains two internal trackers and produces the matchup features.

### 4. Prune redundant features

**Problem**: 3 methods * 9 features = 27 features. Many are collinear (`ordinal = mu - 3*sigma`, `win_prob` is a nonlinear transform of `mu_diff`). The 8 new off/def features push total to 35. Feature bloat in the `tskill` model can hurt via overfitting.

**Fix**: After tuning, evaluate feature importance and drop low-value columns. Expected survivors:
- `mov_mu_diff`, `mov_win_prob` (strongest method)
- `mov_sigma_home`, `mov_sigma_away` (uncertainty matters)
- `off_mu_diff`, `def_mu_diff`, `matchup_off_def`, `matchup_def_off` (new)
- Maybe keep `outcome_mu_diff` for diversity

Target: ~10-12 features instead of 35.

**Where**: Update `get_skill_feature_columns` to filter, or prune after grid search shows which features carry weight.

## Implementation Order

```
Step 1: Home advantage (30 min)
  - Modify TeamRatingTracker + update functions
  - Verify win_prob for equal teams ≈ 0.53
  - Run walkforward, compare tskill AUC

Step 2: Grid search script (1 hour)
  - Write openskill_grid_search.py
  - Tune tau, beta, sigma, regression, home_adv
  - Update config.py with best params

Step 3: Off/def split (45 min)
  - Add offensive and defensive trackers
  - Compute matchup features
  - Add to tskill feature set

Step 4: Feature pruning (15 min)
  - Check feature importance from LightGBM
  - Drop redundant columns
  - Final walkforward + market comparison
```

## Expected Impact

| Change | Est. AUC Gain | Confidence |
|--------|--------------|------------|
| Home advantage | +0.003-0.008 | High (free signal) |
| Hyperparameter tuning | +0.005-0.015 | High (defaults are arbitrary) |
| Off/def split | +0.003-0.008 | Medium (depends on feature interaction with re_model) |
| Feature pruning | +0.000-0.002 | Medium (reduces overfitting) |
| **Combined** | **+0.008-0.025** | |

The combined improvement could be substantial because these changes are all to the same model and compound. The `tskill` base model currently contributes +0.02-0.06 in the meta-learner — if we can make it a +0.08-0.12 contributor, the ensemble benefits.

## Risks

- **Overfitting the grid search**: Tuning on 5 walkforward folds (~12K games) with 2,500 combos risks finding noise. Mitigate by using a coarse grid first, then fine-tuning the top 5 configs.
- **Off/def features overlap with re_model**: The RE pipeline already captures offensive/defensive player quality. The off/def OpenSkill features might be redundant. If tskill AUC improves but ensemble AUC doesn't, this is the reason.
- **Home advantage double-counting**: Elo already has home advantage, and the meta-learner sees both. This is fine — the meta-learner can learn to use whichever home-advantage signal is more informative, or blend them.
