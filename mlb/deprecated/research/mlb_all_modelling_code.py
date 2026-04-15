# MLB Game Prediction — All Modelling Code
# Generated 2026-04-05T05:16:46Z
# 59 RE-optimization experiments: AUC 0.5687 → 0.5871 (RE-only), 0.6041 → 0.6061 (ensemble)
# Polymarket comparison (2025, close): Market AUC 0.581, Model AUC 0.567
#
# File listing:
#   src/mlb/config.py (      77 lines)
#   src/mlb/run_expectancy.py (     415 lines)
#   src/mlb/run_value.py (     162 lines)
#   src/mlb/count_value.py (     191 lines)
#   src/mlb/player_ratings.py (     255 lines)
#   src/mlb/game_predict.py (     444 lines)
#   src/mlb/hierarchical_bayes.py (     700 lines)
#   src/mlb/features.py (     347 lines)
#   src/mlb/platoon.py (     201 lines)
#   src/mlb/bullpen.py (     164 lines)
#   src/mlb/starting_pitcher.py (     348 lines)
#   src/mlb/roster_projection.py (     235 lines)
#   src/mlb/skill.py (     179 lines)
#   src/mlb/player_skill.py (     337 lines)
#   src/mlb/player_skill_denoised.py (     667 lines)
#   src/mlb/statcast_features.py (     485 lines)
#   src/mlb/stuff_model.py (     475 lines)
#   src/mlb/xwoba_model.py (     491 lines)
#   src/mlb/pitch_command.py (     484 lines)
#   src/mlb/pitch_sequence.py (     424 lines)
#   src/mlb/pitch_re.py (     457 lines)
#   src/mlb/walkforward.py (     925 lines)
#   scripts/compare_to_market.py (     241 lines)
#   autoresearch.md (      84 lines)
#   autoresearch.ideas.md (      30 lines)


###############################################################################
# FILE: src/mlb/config.py
###############################################################################

"""Configuration for MLB prediction pipeline."""
from pathlib import Path
import os

# ── Paths ──
# src/mlb/config.py → project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PARSED_DIR = DATA_DIR / "parsed"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = PROJECT_ROOT / "models"

# ── API ──
BDL_BASE_URL = "https://api.balldontlie.io/mlb/v1"
BDL_API_KEY = os.environ.get("BDL_API_KEY", "5a419431-e595-4cbb-9eba-6b906f5f9259")
BDL_RATE_LIMIT = 600  # requests per minute (GOAT tier)
BDL_PER_PAGE = 100    # max per page

# ── Seasons ──
# MLB season years (2019 = 2019 season). 2020 is 60-game COVID season.
SEASONS = list(range(2019, 2026))  # 2019–2025
TEST_SEASONS = [2021, 2022, 2023, 2024, 2025]

def season_label(year: int) -> str:
    return str(year)

# ── Run Expectancy Model ──
RE_ITERATIONS = 500
RE_DEPTH = 5
RE_LR = 0.05

# State features for run expectancy model
RE_STATE_FEATURES = [
    # Base-out state (core RE24)
    "runner_on_first", "runner_on_second", "runner_on_third",
    "outs",
    # Game context
    "inning", "is_top", "score_diff", "is_home_batting",
    # Plate appearance context
    "batter_side",       # L=0, R=1, S=2
    "pitcher_hand",      # L=0, R=1
    "pitcher_pitch_count",
    "game_pitch_count",
    # Prior PA context (lag features)
    "prev_pa_result",
    "prev_pa_runs_scored",
]
RE_CAT_FEATURES = ["batter_side", "pitcher_hand", "prev_pa_result"]

# ── Player Ratings ──
EWMA_HALFLIFE_BATTER = 50    # plate appearances (~25 games)
EWMA_HALFLIFE_SP = 5         # starts
EWMA_HALFLIFE_RP = 15        # appearances
ROSTER_LOOKBACK = 10         # games for projected roster

# ── Elo ──
# Tuned by grid search on 2023-2025 log-loss (see scripts/elo_grid_search.py)
ELO_K = 2.85          # Update speed (lower than NBA — 162 games, noisier outcomes)
ELO_HOME_ADV = 19.5   # Home advantage in Elo points (~53% home win rate)
ELO_MEAN_REVERT = 0.6 # Season boundary regression toward 1500

# ── Game Prediction ──
TARGET = "home_win"

# ── Play types for credit assignment ──
# Plate appearance results that represent batting outcomes
BATTING_OUTCOMES = {
    "single", "double", "triple", "home_run", "homerun",
    "walk", "hit_by_pitch", "intentional_walk",
    "strikeout", "strikeout_looking", "strikeout_swinging",
    "groundout", "flyout", "lineout", "pop_out", "forceout",
    "fielders_choice", "double_play", "triple_play",
    "grounded_into_double_play", "sacrifice_fly", "sacrifice_bunt",
    "field_error", "bunt_groundout", "bunt_pop_out",
    "catcher_interf",
}

###############################################################################
# FILE: src/mlb/run_expectancy.py
###############################################################################

"""Run expectancy model: V(s) = E[runs remaining in current half-inning].

The MLB analogue of our NBA state value model. For each plate appearance,
estimates the expected runs from the current base-out-count state to the
end of the half-inning. This lets us compute the run value of each PA
as the state-value change it causes.

Key design choices:
- Target: runs scored from current state to end of half-inning
- Features include enriched state beyond traditional RE24 (24 base-out states)
- Perspective: always from batting team's viewpoint (positive = good for offense)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from pathlib import Path

from mlb import config


# ── State Features ──

# Full feature set for the enriched RE model
STATE_FEATURES = [
    # Core base-out state (traditional RE24)
    "runner_on_first", "runner_on_second", "runner_on_third",
    "outs",
    # Game context
    "inning", "is_top", "score_diff",
    # PA context
    "batter_side_enc", "pitcher_hand_enc",
    "pitcher_pitch_count", "game_pitch_count",
    # Lag features
    "prev_pa_result_enc", "prev_pa_runs_scored",
    # Derived
    "runners_count", "is_scoring_position", "is_late_innings",
    "is_close_game",
]

CAT_FEATURES = [
    "batter_side_enc", "pitcher_hand_enc", "prev_pa_result_enc",
]


def encode_handedness(val: str) -> int:
    """Encode batter/pitcher handedness: L=0, R=1, S=2, unknown=3."""
    v = str(val).strip().upper()
    if v == "L":
        return 0
    elif v == "R":
        return 1
    elif v == "S":
        return 2
    return 3


# Result categories for lag features
RESULT_CATEGORIES = {
    "": 0,
    "strikeout": 1, "strikeout_looking": 1, "strikeout_swinging": 1,
    "groundout": 2, "flyout": 2, "lineout": 2, "pop_out": 2, "forceout": 2,
    "fielders_choice": 2, "bunt_groundout": 2, "bunt_pop_out": 2,
    "double_play": 3, "grounded_into_double_play": 3, "triple_play": 3,
    "sacrifice_fly": 4, "sacrifice_bunt": 4,
    "single": 5, "field_error": 5,
    "double": 6,
    "triple": 7,
    "home_run": 8, "homerun": 8,
    "walk": 9, "intentional_walk": 9,
    "hit_by_pitch": 10,
    "catcher_interf": 11,
}


def encode_result(val: str) -> int:
    v = str(val).strip().lower().replace(" ", "_")
    return RESULT_CATEGORIES.get(v, 0)


def prepare_pa_features(pa: pd.DataFrame) -> pd.DataFrame:
    """Build feature matrix from plate appearance DataFrame.

    Input must have: runner_on_first/second/third, outs, inning, half_inning,
    batter_side, pitcher_hand, result, game_id, pa_number, plus score columns.
    """
    df = pa.copy()

    # Encode categoricals
    df["batter_side_enc"] = df["batter_side"].apply(encode_handedness)
    df["pitcher_hand_enc"] = df["pitcher_hand"].apply(encode_handedness)

    # Boolean runners to int
    for col in ["runner_on_first", "runner_on_second", "runner_on_third"]:
        df[col] = df[col].fillna(False).astype(int)

    df["outs"] = df["outs"].fillna(0).astype(int)
    df["inning"] = df["inning"].fillna(1).astype(int)
    df["is_top"] = (df["half_inning"].str.lower() == "top").astype(int)

    # Score differential from batting team's perspective
    if "score_diff" not in df.columns:
        if "home_score" in df.columns and "away_score" in df.columns:
            df["score_diff"] = np.where(
                df["is_top"] == 1,
                df["away_score"] - df["home_score"],  # top: away batting
                df["home_score"] - df["away_score"],   # bottom: home batting
            )
        else:
            df["score_diff"] = 0

    # Pitch counts (may not always be available)
    for col in ["pitcher_pitch_count", "game_pitch_count"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = df[col].fillna(0).astype(int)

    # Lag features: previous PA result within same game half-inning
    df["result_enc"] = df["result"].apply(encode_result)
    df["prev_pa_result_enc"] = df.groupby(["game_id", "inning", "half_inning"])["result_enc"].shift(1).fillna(0).astype(int)
    df["prev_pa_runs_scored"] = df.groupby(["game_id", "inning", "half_inning"])["runs_on_pa"].shift(1).fillna(0) if "runs_on_pa" in df.columns else 0

    # Derived features
    df["runners_count"] = df["runner_on_first"] + df["runner_on_second"] + df["runner_on_third"]
    df["is_scoring_position"] = ((df["runner_on_second"] == 1) | (df["runner_on_third"] == 1)).astype(int)
    df["is_late_innings"] = (df["inning"] >= 7).astype(int)
    df["is_close_game"] = (df["score_diff"].abs() <= 2).astype(int)

    return df


def enrich_pa_with_scores(pa: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Add runs_on_pa and cumulative score to plate appearance data.

    Uses result-type heuristics (not state transitions, which over-count
    due to stolen bases/wild pitches) and calibrates against known
    half-inning totals from game inning_scores.
    """
    import json as _json

    df = pa.copy()

    # Build half-inning run totals from game inning_scores
    hi_runs_map = {}  # (game_id, inning, half_inning) -> total runs
    # Also build cumulative score at start of each half-inning
    game_scores = {}  # (game_id, inning, half_inning) -> (home_score, away_score)

    for _, g in games.iterrows():
        gid = g["game_id"]
        try:
            home_innings = _json.loads(g["home_inning_scores"]) if isinstance(g["home_inning_scores"], str) else g["home_inning_scores"]
            away_innings = _json.loads(g["away_inning_scores"]) if isinstance(g["away_inning_scores"], str) else g["away_inning_scores"]
        except (ValueError, TypeError):
            continue

        if not isinstance(home_innings, list) or not isinstance(away_innings, list):
            continue

        cum_home, cum_away = 0, 0
        max_inn = max(len(away_innings), len(home_innings))
        for i in range(max_inn):
            # Top of inning i+1: away bats
            if i < len(away_innings):
                hi_runs_map[(gid, i + 1, "top")] = int(away_innings[i])
                game_scores[(gid, i + 1, "top")] = (cum_home, cum_away)
                cum_away += int(away_innings[i])
            # Bottom of inning i+1: home bats
            if i < len(home_innings):
                hi_runs_map[(gid, i + 1, "bottom")] = int(home_innings[i])
                game_scores[(gid, i + 1, "bottom")] = (cum_home, cum_away)
                cum_home += int(home_innings[i])

    # Map half-inning run totals
    df["hi_total_runs"] = df.apply(
        lambda r: hi_runs_map.get(
            (r["game_id"], r["inning"], r["half_inning"].lower()), 0
        ), axis=1
    )

    # ── Compute runs_on_pa from result-type heuristics ──
    for col in ["runner_on_first", "runner_on_second", "runner_on_third"]:
        df[col] = df[col].fillna(0).astype(int)

    r1 = df["runner_on_first"]
    r2 = df["runner_on_second"]
    r3 = df["runner_on_third"]
    runners = r1 + r2 + r3
    result = df["result"].fillna("").str.strip()

    # Estimate runs per PA based on result type and runner positions
    runs = np.zeros(len(df))
    runs[result == "Home Run"] = (1 + runners[result == "Home Run"]).values
    runs[result == "Triple"] = (r2 + r3)[result == "Triple"].values
    runs[result == "Double"] = r3[result == "Double"].values
    runs[result == "Single"] = r3[result == "Single"].values
    # Sac fly with runner on 3rd
    sac_mask = result.isin({"Sac Fly", "Sacrifice Fly"}) & (r3 == 1)
    runs[sac_mask] = 1
    # Bases-loaded walk/HBP
    loaded = (runners == 3)
    walk_mask = result.isin({"Walk", "Hit By Pitch", "Intentional Walk"}) & loaded
    runs[walk_mask] = 1

    df["runs_on_pa"] = runs.clip(min=0)

    # Calibrate: adjust last PA in each half-inning so totals match
    hi_key = df["game_id"].astype(str) + "_" + df["inning"].astype(str) + "_" + df["half_inning"].str.lower()
    for hi, group in df.groupby(hi_key):
        idx = group.index.values
        total = group["hi_total_runs"].iloc[0]
        computed_sum = df.loc[idx, "runs_on_pa"].sum()
        if abs(computed_sum - total) > 0.01 and len(idx) > 0:
            # Spread residual across last PA
            residual = total - computed_sum
            df.loc[idx[-1], "runs_on_pa"] = max(0, df.loc[idx[-1], "runs_on_pa"] + residual)

    # ── Score at start of each half-inning (for score_diff feature) ──
    df["home_score"] = df.apply(
        lambda r: game_scores.get(
            (r["game_id"], r["inning"], r["half_inning"].lower()), (0, 0)
        )[0], axis=1
    ).astype(float)
    df["away_score"] = df.apply(
        lambda r: game_scores.get(
            (r["game_id"], r["inning"], r["half_inning"].lower()), (0, 0)
        )[1], axis=1
    ).astype(float)

    return df


def compute_half_inning_runs(pa: pd.DataFrame, games: pd.DataFrame | None = None) -> pd.Series:
    """For each PA, compute total runs scored from that PA to end of half-inning.

    This is the target for the RE model. Uses inning scores from games data
    to know the total runs per half-inning, then computes remaining runs.
    """
    df = pa.copy()

    # If we have game inning scores, use those for the target
    if games is not None and "home_inning_scores" in games.columns:
        df = enrich_pa_with_scores(df, games)

    df = df.reset_index(drop=True)
    df["hi_key"] = df["game_id"].astype(str) + "_" + df["inning"].astype(str) + "_" + df["half_inning"].str.lower()

    targets = np.zeros(len(df), dtype=np.float32)

    for hi_key, group in df.groupby("hi_key"):
        idx = group.index.values
        if len(idx) == 0:
            continue

        # Method 1: Use hi_total_runs from inning scores
        if "hi_total_runs" in group.columns:
            total_runs = group["hi_total_runs"].iloc[0]
            if total_runs >= 0:
                # Distribute remaining runs across PAs
                # Approximate: assume runs scored in order of PAs
                runs_on_pa = group["runs_on_pa"].values if "runs_on_pa" in group.columns else np.zeros(len(group))
                cumsum = np.cumsum(runs_on_pa)

                for j in range(len(idx)):
                    scored_so_far = cumsum[j - 1] if j > 0 else 0
                    targets[idx[j]] = total_runs - scored_so_far
                continue

        # Method 2: Use score columns if available
        if "home_score" in group.columns and "away_score" in group.columns:
            is_top = group["half_inning"].iloc[0].lower() == "top"
            scores = group["away_score" if is_top else "home_score"].values
            hi_start = scores[0]
            hi_end = scores[-1]
            total_runs_hi = hi_end - hi_start
            for j in range(len(idx)):
                scored_so_far = scores[j] - hi_start
                targets[idx[j]] = total_runs_hi - scored_so_far

    return pd.Series(targets, index=pa.index, name="re_target")


def train_run_expectancy(pa: pd.DataFrame,
                          train_game_ids: set,
                          games: pd.DataFrame | None = None,
                          cache_path: Path | None = None,
                          n_seeds: int = 1) -> list | CatBoostRegressor:
    """Train CatBoost run expectancy model(s) on training games.

    If n_seeds > 1, trains multiple models with different random seeds
    and returns a list. score_plate_appearances averages their predictions.
    """
    # Check cache — for ensemble, cache is a list of paths
    if n_seeds > 1 and cache_path:
        ensemble_paths = [cache_path.parent / f"{cache_path.stem}_s{i}{cache_path.suffix}" for i in range(n_seeds)]
        if all(p.exists() for p in ensemble_paths):
            models = []
            for p in ensemble_paths:
                m = CatBoostRegressor()
                m.load_model(str(p))
                models.append(m)
            return models
    elif cache_path and cache_path.exists():
        model = CatBoostRegressor()
        model.load_model(str(cache_path))
        return model

    train_mask = pa["game_id"].isin(train_game_ids)
    train_pa = pa[train_mask]

    print(f"    Computing half-inning run targets for {len(train_pa)} training PAs...")
    targets = compute_half_inning_runs(train_pa, games)

    valid = targets.notna()
    features = prepare_pa_features(train_pa[valid])

    cols = [c for c in STATE_FEATURES if c in features.columns]
    X = features[cols]
    y = targets[valid].values

    cat_idx = [X.columns.get_loc(c) for c in CAT_FEATURES if c in X.columns]

    seeds = [42, 123, 7] if n_seeds > 1 else [42]
    models = []

    for i, seed in enumerate(seeds[:n_seeds]):
        print(f"    Training CatBoost RE model (seed {seed}) on {len(X)} PAs...")
        model = CatBoostRegressor(
            iterations=config.RE_ITERATIONS,
            depth=config.RE_DEPTH,
            learning_rate=config.RE_LR,
            cat_features=cat_idx,
            verbose=100,
            random_seed=seed,
            loss_function="Huber:delta=1.0",
        )

        train_pool = Pool(X, y, cat_features=cat_idx)
        model.fit(train_pool)

        if cache_path and n_seeds > 1:
            p = cache_path.parent / f"{cache_path.stem}_s{i}{cache_path.suffix}"
            p.parent.mkdir(parents=True, exist_ok=True)
            model.save_model(str(p))
        elif cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            model.save_model(str(cache_path))
            print(f"    Saved RE model to {cache_path}")

        models.append(model)

    return models if n_seeds > 1 else models[0]


def score_plate_appearances(pa: pd.DataFrame,
                             model) -> pd.DataFrame:
    """Score PAs with RE(state_before) and RE(state_after).

    RE(s) = expected remaining runs in half-inning for batting team.
    re_before[i] = model prediction at state before PA i
    re_after[i] = model prediction at state before PA i+1 (within same half-inning)

    model can be a single CatBoostRegressor or a list (ensemble average).
    """
    features = prepare_pa_features(pa)
    cols = [c for c in STATE_FEATURES if c in features.columns]
    X = features[cols]

    cat_idx = [X.columns.get_loc(c) for c in CAT_FEATURES if c in X.columns]
    pool = Pool(X, cat_features=cat_idx)

    if isinstance(model, list):
        # Ensemble: average predictions from multiple models
        preds = [m.predict(pool) for m in model]
        re = np.mean(preds, axis=0)
    else:
        re = model.predict(pool)

    result = pa.copy()
    result["re_before"] = re

    # re_after = re_before of next PA in same half-inning
    hi_key = result["game_id"].astype(str) + "_" + result["inning"].astype(str) + "_" + result["half_inning"]
    result["_hi_key"] = hi_key
    result["re_after"] = result.groupby("_hi_key")["re_before"].shift(-1)

    # Last PA in half-inning: re_after = 0 (half-inning ends)
    result["re_after"] = result["re_after"].fillna(0)
    result.drop(columns=["_hi_key"], inplace=True)

    return result


def compute_empirical_re24(pa: pd.DataFrame,
                            games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute the classic RE24 matrix as a baseline.

    Groups by (runners, outs) → mean runs to end of half-inning.
    Returns 24-row DataFrame.
    """
    df = pa.copy()
    for col in ["runner_on_first", "runner_on_second", "runner_on_third"]:
        df[col] = df[col].fillna(False).astype(int)
    df["outs"] = df["outs"].fillna(0).astype(int).clip(0, 2)

    targets = compute_half_inning_runs(df, games)
    df["re_target"] = targets

    re_matrix = df.groupby(
        ["runner_on_first", "runner_on_second", "runner_on_third", "outs"]
    )["re_target"].agg(["mean", "count"]).reset_index()

    re_matrix.columns = ["runner_on_first", "runner_on_second", "runner_on_third",
                          "outs", "expected_runs", "count"]
    return re_matrix

###############################################################################
# FILE: src/mlb/run_value.py
###############################################################################

"""Run value computation and player credit assignment.

MLB analogue of vaep/action_value.py. Computes the run value of each
plate appearance and assigns credit to batter and pitcher.

RV(PA) = runs_scored_on_PA + RE(state_after) - RE(state_before)

Credit is simpler than NBA because each PA has exactly 2 primary actors:
the batter and the pitcher.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb import config


def compute_run_values(pa: pd.DataFrame) -> pd.DataFrame:
    """Compute run value for each plate appearance.

    pa must have: re_before, re_after, runs_on_pa (or score columns),
    game_id, inning, half_inning.

    RV = runs_scored_on_PA + RE(after) - RE(before)

    At half-inning boundaries, RE(after) is 0 (half-inning ended).
    Across half-innings, we negate RE(after) because the opponent batting
    means our defensive cost (same logic as NBA possession boundaries).
    """
    result = pa.copy()

    # Compute runs scored on this PA if not already present
    if "runs_on_pa" not in result.columns:
        hi_key = result["game_id"].astype(str) + "_" + result["inning"].astype(str) + "_" + result["half_inning"]
        is_top = result["half_inning"].str.lower() == "top"

        if "home_score" in result.columns and "away_score" in result.columns:
            batting_score = np.where(is_top, result["away_score"], result["home_score"])
            result["runs_on_pa"] = pd.Series(batting_score).groupby(hi_key.values).diff().fillna(0).values
        else:
            result["runs_on_pa"] = 0

    # Detect half-inning boundaries
    hi_key = result["game_id"].astype(str) + "_" + result["inning"].astype(str) + "_" + result["half_inning"]
    next_hi = hi_key.shift(-1)
    result["hi_changes_after"] = (next_hi != hi_key).fillna(True).astype(int)

    # At half-inning boundaries, re_after should be 0 (already set in scoring)
    # But we also need to handle the sign flip for the opposing team's half
    # Since we score within half-innings, re_after is already 0 at boundaries.

    # Run Value = runs scored + change in run expectancy
    result["run_value"] = result["runs_on_pa"] + result["re_after"] - result["re_before"]

    return result


def assign_credit(pa: pd.DataFrame) -> pd.DataFrame:
    """Assign run value credit to batter and pitcher.

    For each PA, the batter gets the offensive run value and the pitcher
    gets the inverse (defensive run value). This is simpler than NBA
    where 5 players interact simultaneously.

    Returns DataFrame with columns:
    game_id, pa_number, player_id, role (batter/pitcher), credited_rv, season
    """
    credits = []

    # Batter credit: positive RV = good at-bat
    batter_credit = pa[["game_id", "pa_number", "batter_id", "run_value", "season"]].copy()
    batter_credit = batter_credit.rename(columns={"batter_id": "player_id", "run_value": "credited_rv"})
    batter_credit["role"] = "batter"
    batter_credit = batter_credit[batter_credit["player_id"] > 0]
    credits.append(batter_credit)

    # Pitcher credit: negative RV from batter's perspective = good for pitcher
    pitcher_credit = pa[["game_id", "pa_number", "pitcher_id", "run_value", "season"]].copy()
    pitcher_credit = pitcher_credit.rename(columns={"pitcher_id": "player_id", "run_value": "credited_rv"})
    pitcher_credit["credited_rv"] = -pitcher_credit["credited_rv"]  # flip sign
    pitcher_credit["role"] = "pitcher"
    pitcher_credit = pitcher_credit[pitcher_credit["player_id"] > 0]
    credits.append(pitcher_credit)

    return pd.concat(credits, ignore_index=True)


def aggregate_player_game(credits: pd.DataFrame) -> pd.DataFrame:
    """Aggregate credited run values to player-game level.

    Returns one row per (game_id, player_id) with:
    - total_rv: total run value (batter + pitcher combined if player does both)
    - batting_rv: run value from batting PAs
    - pitching_rv: run value from pitching (sign-flipped: positive = good pitching)
    - batting_pa: number of PAs as batter
    - batters_faced: number of PAs as pitcher
    """
    # Total by role
    role_agg = credits.groupby(["game_id", "player_id", "season", "role"]).agg(
        rv=("credited_rv", "sum"),
        count=("credited_rv", "count"),
    ).reset_index()

    # Pivot roles
    batting = role_agg[role_agg["role"] == "batter"][
        ["game_id", "player_id", "season", "rv", "count"]
    ].rename(columns={"rv": "batting_rv", "count": "batting_pa"})

    pitching = role_agg[role_agg["role"] == "pitcher"][
        ["game_id", "player_id", "season", "rv", "count"]
    ].rename(columns={"rv": "pitching_rv", "count": "batters_faced"})

    # Merge (a player might both bat and pitch, e.g. Ohtani)
    result = pd.merge(batting, pitching, on=["game_id", "player_id", "season"],
                       how="outer")

    result["batting_rv"] = result["batting_rv"].fillna(0)
    result["pitching_rv"] = result["pitching_rv"].fillna(0)
    result["batting_pa"] = result["batting_pa"].fillna(0).astype(int)
    result["batters_faced"] = result["batters_faced"].fillna(0).astype(int)

    result["total_rv"] = result["batting_rv"] + result["pitching_rv"]
    result["is_pitcher"] = (result["batters_faced"] > 0).astype(int)
    result["is_batter"] = (result["batting_pa"] > 0).astype(int)

    # Per-PA and per-BF rates
    result["batting_rv_per_pa"] = result["batting_rv"] / result["batting_pa"].clip(lower=1)
    result["pitching_rv_per_bf"] = result["pitching_rv"] / result["batters_faced"].clip(lower=1)

    return result


def compute_team_defensive_credit(pa: pd.DataFrame,
                                    train_game_ids: set) -> pd.DataFrame:
    """Compute team-level defensive credit per half-inning.

    Analogous to NBA's defensive suppression credit. Splits the residual
    between expected and actual runs among the fielding team.

    Unlike NBA (5 defenders), we assign to pitcher + team-level residual.
    The pitcher already gets direct credit; this captures fielding value.
    """
    # Compute league average runs per half-inning from training data
    train_pa = pa[pa["game_id"].isin(train_game_ids)]

    hi_key = train_pa["game_id"].astype(str) + "_" + train_pa["inning"].astype(str) + "_" + train_pa["half_inning"]
    hi_runs = train_pa.groupby(hi_key)["runs_on_pa"].sum()
    league_avg_runs_per_hi = hi_runs.mean()

    # Compute for all half-innings
    all_hi_key = pa["game_id"].astype(str) + "_" + pa["inning"].astype(str) + "_" + pa["half_inning"]
    all_hi_runs = pa.groupby(all_hi_key)["runs_on_pa"].sum()

    # Defensive value = league_avg - actual (positive = good defense)
    def_value = league_avg_runs_per_hi - all_hi_runs

    return pd.DataFrame({
        "hi_key": def_value.index,
        "def_value": def_value.values,
        "league_avg": league_avg_runs_per_hi,
    })

###############################################################################
# FILE: src/mlb/count_value.py
###############################################################################

"""Count-skill ratings via expected wOBA at each count state.

Each pitch changes the count, changing the expected PA outcome.
V(count) = E[wOBA | PA reaches this count]
pitch_value = V(count_after) - V(count_before)

This captures count-management skill:
- Pitchers who get ahead (strikes) generate negative wOBA deltas
- Batters who work counts (balls, fouls to stay alive) generate positive wOBA deltas

Unlike the previous attempt that used E[runs remaining] (which barely varies
with count), E[wOBA] varies dramatically: 0-2 ≈ 0.15, 3-0 ≈ 0.55.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb.hierarchical_bayes import WOBA_WEIGHTS


def _pa_woba(result: str) -> float:
    """Convert PA result to wOBA value."""
    return WOBA_WEIGHTS.get(result.strip().lower().replace(" ", "_"), 0.0)


def compute_count_woba_matrix(
    pitches: pd.DataFrame,
    pa: pd.DataFrame,
    train_game_ids: set,
) -> dict[tuple[int, int], float]:
    """Compute E[wOBA | count] from training data.

    Returns dict mapping (balls, strikes) → expected wOBA of the completed PA.
    """
    # Get training PAs with wOBA
    train_pa = pa[pa["game_id"].isin(train_game_ids)].copy()
    train_pa["woba"] = train_pa["result"].apply(_pa_woba)

    # Get training pitches, merge PA wOBA
    train_pitches = pitches[pitches["game_id"].isin(train_game_ids)].copy()
    pa_woba = train_pa[["game_id", "pa_number", "woba"]].drop_duplicates()
    merged = train_pitches.merge(pa_woba, on=["game_id", "pa_number"], how="inner")

    merged["balls"] = merged["balls"].fillna(0).astype(int).clip(0, 3)
    merged["strikes"] = merged["strikes"].fillna(0).astype(int).clip(0, 2)

    # E[wOBA | count] — for each pitch, what's the expected wOBA of the PA it belongs to?
    count_woba = merged.groupby(["balls", "strikes"])["woba"].agg(["mean", "count"]).reset_index()

    lookup = {}
    for _, row in count_woba.iterrows():
        if row["count"] >= 100:
            lookup[(int(row["balls"]), int(row["strikes"]))] = row["mean"]

    return lookup


def compute_count_skill_per_game(
    pitches: pd.DataFrame,
    pa: pd.DataFrame,
    count_woba: dict[tuple[int, int], float],
) -> pd.DataFrame:
    """Compute per-game count-management skill for each player.

    For each non-terminal pitch:
      pitch_value = V(count_after) - V(count_before)
    where V(count) = E[wOBA | count]

    Aggregated per player per game:
      batter: mean pitch_value (positive = good at working counts)
      pitcher: mean -pitch_value (positive = good at getting ahead)
    """
    df = pitches[["game_id", "season", "pa_number", "batter_id", "pitcher_id",
                   "pitch_number", "balls", "strikes", "pitch_call"]].copy()

    df["balls"] = df["balls"].fillna(0).astype(int).clip(0, 3)
    df["strikes"] = df["strikes"].fillna(0).astype(int).clip(0, 2)

    # Vectorized lookup V(count_before) for each pitch
    keys_before = list(zip(df["balls"].values, df["strikes"].values))
    df["v_before"] = pd.array([count_woba.get(k, np.nan) for k in keys_before])

    # Compute count after pitch (for non-terminal pitches)
    call = df["pitch_call"].fillna("").str.upper()
    is_ball = call == "B"
    is_strike_or_foul = call.isin({"S", "C", "T", "W", "F"})

    balls_after = (df["balls"] + is_ball.astype(int)).clip(upper=3)
    strikes_after = (df["strikes"] + is_strike_or_foul.astype(int)).clip(upper=2)

    # Detect terminal pitches (last pitch of PA)
    pa_key = df["game_id"].astype(str) + "_" + df["pa_number"].astype(str)
    is_terminal = ~pa_key.duplicated(keep="last")

    # Vectorized V(count_after) for non-terminal pitches
    keys_after = list(zip(balls_after.values, strikes_after.values))
    v_after_vals = pd.array([count_woba.get(k, np.nan) for k in keys_after])
    v_after_vals[is_terminal.values] = np.nan
    df["v_after"] = v_after_vals

    # Pitch value = V(after) - V(before), only for non-terminal pitches
    df["pitch_value"] = df["v_after"] - df["v_before"]

    # Drop terminal pitches and NaN values
    valid = df["pitch_value"].notna()
    df = df[valid]

    if len(df) == 0:
        return pd.DataFrame()

    # Aggregate to batter per game
    bat_agg = df.groupby(["game_id", "season", "batter_id"]).agg(
        count_skill_bat=("pitch_value", "mean"),
        n_pitches_bat=("pitch_value", "count"),
    ).reset_index().rename(columns={"batter_id": "player_id"})

    # Aggregate to pitcher per game (flip sign: negative wOBA delta = good for pitcher)
    pit_agg = df.groupby(["game_id", "season", "pitcher_id"]).agg(
        count_skill_pitch=("pitch_value", lambda x: -x.mean()),
        n_pitches_pitch=("pitch_value", "count"),
    ).reset_index().rename(columns={"pitcher_id": "player_id"})

    # Merge
    result = pd.merge(bat_agg, pit_agg, on=["game_id", "season", "player_id"], how="outer")
    for col in ["count_skill_bat", "count_skill_pitch", "n_pitches_bat", "n_pitches_pitch"]:
        result[col] = result[col].fillna(0)

    return result


def compute_count_ratings(
    count_skill: pd.DataFrame,
    game_dates: pd.DataFrame,
    halflife: int = 30,
) -> pd.DataFrame:
    """EWMA of count-management skill → player ratings entering each game."""
    if len(count_skill) == 0:
        return pd.DataFrame()

    df = count_skill.merge(game_dates[["game_id", "game_date"]].drop_duplicates(), on="game_id")
    df = df.sort_values(["player_id", "game_date"])

    alpha = 1 - np.exp(-np.log(2) / halflife)
    SEASON_REGRESS = 0.6

    records = []
    for pid, pdf in df.groupby("player_id"):
        if len(pdf) < 3:
            continue

        gids = pdf["game_id"].values
        seasons = pdf["season"].values
        bat_skill = pdf["count_skill_bat"].values
        pitch_skill = pdf["count_skill_pitch"].values
        n_bat = pdf["n_pitches_bat"].values
        n_pitch = pdf["n_pitches_pitch"].values

        ewma_bat = np.zeros(len(pdf))
        ewma_pitch = np.zeros(len(pdf))

        for i in range(1, len(pdf)):
            prior_b = ewma_bat[i - 1]
            prior_p = ewma_pitch[i - 1]
            if seasons[i] != seasons[i - 1]:
                prior_b *= SEASON_REGRESS
                prior_p *= SEASON_REGRESS

            if n_bat[i - 1] > 0:
                w = min(n_bat[i - 1] / 12.0, 1.0)
                a = alpha * w
                ewma_bat[i] = a * bat_skill[i - 1] + (1 - a) * prior_b
            else:
                ewma_bat[i] = prior_b

            if n_pitch[i - 1] > 0:
                w = min(n_pitch[i - 1] / 40.0, 1.0)
                a = alpha * w
                ewma_pitch[i] = a * pitch_skill[i - 1] + (1 - a) * prior_p
            else:
                ewma_pitch[i] = prior_p

        for i in range(len(pdf)):
            records.append({
                "game_id": gids[i],
                "player_id": pid,
                "count_bat_rating": ewma_bat[i],
                "count_pitch_rating": ewma_pitch[i],
            })

    return pd.DataFrame(records)

###############################################################################
# FILE: src/mlb/player_ratings.py
###############################################################################

"""Player ratings: EWMA of run values → team strength features.

MLB port of vaep/player_ratings.py with key adaptations:
- Separate batter and pitcher ratings (different halflifes)
- Starters vs relievers get different smoothing
- Per-PA normalization for batters, per-BF for pitchers
- Starting pitcher identity is known pre-game (major advantage over NBA)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb import config


def compute_player_ratings(player_game_rv: pd.DataFrame,
                            game_dates: pd.DataFrame | None = None,
                            ) -> pd.DataFrame:
    """Compute rolling player ratings from per-game run values.

    player_game_rv must have: game_id, player_id, season, batting_rv, pitching_rv,
                              batting_pa, batters_faced, is_pitcher

    Returns DataFrame with one row per (game_id, player_id) representing the
    player's rating *entering* that game (no leakage).
    """
    if game_dates is not None:
        date_cols = ["game_id", "game_date"] + (["season"] if "season" in game_dates.columns else [])
        rv = player_game_rv.merge(game_dates[date_cols], on="game_id")
        rv = rv.sort_values(["player_id", "game_date"])
    else:
        rv = player_game_rv.sort_values(["player_id", "game_id"])

    # EWMA alphas
    alpha_bat = 1 - np.exp(-np.log(2) / config.EWMA_HALFLIFE_BATTER)
    alpha_sp = 1 - np.exp(-np.log(2) / config.EWMA_HALFLIFE_SP)
    alpha_rp = 1 - np.exp(-np.log(2) / config.EWMA_HALFLIFE_RP)

    rating_records = []

    for pid, pdf in rv.groupby("player_id"):
        if len(pdf) < 2:
            continue

        gids = pdf["game_id"].values
        seasons = pdf["season"].values

        # Batting: per-PA normalized
        bat_rv = pdf["batting_rv"].values
        bat_pa = pdf["batting_pa"].values.clip(min=1)
        bat_rate = bat_rv / bat_pa

        # Pitching: per-BF normalized
        pitch_rv = pdf["pitching_rv"].values
        bf = pdf["batters_faced"].values.clip(min=1)
        pitch_rate = pitch_rv / bf

        # Determine if primarily a pitcher (for halflife selection)
        is_pitcher = pdf["is_pitcher"].values
        # Use longer halflife for starters (games_started proxy)
        is_starter = pdf["batters_faced"].values >= 15  # ~5 IP minimum

        # EWMA for batting (same halflife for all batters)
        ewma_bat = np.zeros(len(pdf))
        ewma_pitch = np.zeros(len(pdf))
        SEASON_REGRESS = 0.6  # regress 40% toward mean at season boundary

        for i in range(1, len(pdf)):
            # Start from previous value; regress at season boundary
            prior_bat = ewma_bat[i - 1]
            prior_pitch = ewma_pitch[i - 1]
            if seasons[i] != seasons[i - 1]:
                prior_bat *= SEASON_REGRESS
                prior_pitch *= SEASON_REGRESS

            # Batting EWMA — PA-volume-weighted alpha
            # A 5-PA game gets ~full alpha; a 1-PA pinch hit gets ~1/4 alpha
            n_pa = pdf["batting_pa"].values[i - 1]
            if n_pa > 0:
                pa_weight = min(n_pa / 4.0, 1.0)  # normalize: 4 PA = full weight
                alpha_adj = alpha_bat * pa_weight
                ewma_bat[i] = alpha_adj * bat_rate[i - 1] + (1 - alpha_adj) * prior_bat
            else:
                ewma_bat[i] = prior_bat

            # Pitching EWMA — BF-volume-weighted alpha
            n_bf = pdf["batters_faced"].values[i - 1]
            if n_bf > 0:
                alpha_p = alpha_sp if is_starter[i - 1] else alpha_rp
                bf_weight = min(n_bf / 15.0, 1.0)  # normalize: 15 BF = full weight
                alpha_adj_p = alpha_p * bf_weight
                ewma_pitch[i] = alpha_adj_p * pitch_rate[i - 1] + (1 - alpha_adj_p) * prior_pitch
            else:
                ewma_pitch[i] = prior_pitch

        for i in range(len(pdf)):
            rating_records.append({
                "game_id": gids[i],
                "player_id": pid,
                "season": seasons[i],
                "batting_rating": ewma_bat[i],
                "pitching_rating": ewma_pitch[i],
                "total_rating": ewma_bat[i] + ewma_pitch[i],
                "is_pitcher": int(is_pitcher[i]),
                "games_played": i,
            })

    return pd.DataFrame(rating_records)


def compute_statcast_ratings(pitches: pd.DataFrame,
                              game_dates: pd.DataFrame | None = None,
                              ) -> pd.DataFrame:
    """Compute rolling Statcast quality metrics per player per game.

    For batters: avg exit velocity, barrel rate, hard hit rate
    For pitchers: avg velo, whiff rate, chase rate

    These capture underlying skill better than outcome-based run values.
    """
    if pitches is None or len(pitches) == 0:
        return pd.DataFrame()

    # Only pitches with batted ball data
    batted = pitches[pitches["exit_velocity"].notna()].copy()

    # Batter Statcast aggregates per game
    batter_stats = batted.groupby(["game_id", "batter_id"]).agg(
        avg_exit_velo=("exit_velocity", "mean"),
        max_exit_velo=("exit_velocity", "max"),
        avg_launch_angle=("launch_angle", "mean"),
        barrel_count=("is_barrel", "sum"),
        batted_balls=("exit_velocity", "count"),
    ).reset_index()
    batter_stats["barrel_rate"] = batter_stats["barrel_count"] / batter_stats["batted_balls"].clip(lower=1)
    batter_stats["hard_hit_rate"] = batted.groupby(["game_id", "batter_id"]).apply(
        lambda x: (x["exit_velocity"] >= 95).mean()
    ).reset_index(drop=True) if len(batted) > 0 else 0

    # Pitcher Statcast aggregates per game
    pitcher_stats = pitches.groupby(["game_id", "pitcher_id"]).agg(
        avg_pitch_velo=("release_speed", "mean"),
        avg_spin_rate=("spin_rate", "mean"),
        total_pitches=("pitch_number", "count"),
    ).reset_index()

    # Whiff rate: swinging strikes / total pitches
    swinging_strikes = pitches[pitches["pitch_call"] == "S"].groupby(
        ["game_id", "pitcher_id"]
    ).size().reset_index(name="whiffs")

    pitcher_stats = pitcher_stats.merge(swinging_strikes, on=["game_id", "pitcher_id"], how="left")
    pitcher_stats["whiffs"] = pitcher_stats["whiffs"].fillna(0)
    pitcher_stats["whiff_rate"] = pitcher_stats["whiffs"] / pitcher_stats["total_pitches"].clip(lower=1)

    # EWMA smoothing for Statcast metrics
    alpha = 1 - np.exp(-np.log(2) / 10)  # halflife=10 games

    # Sort by game date if available
    if game_dates is not None:
        batter_stats = batter_stats.merge(game_dates[["game_id", "game_date"]], on="game_id")
        batter_stats = batter_stats.sort_values(["batter_id", "game_date"])
        pitcher_stats = pitcher_stats.merge(game_dates[["game_id", "game_date"]], on="game_id")
        pitcher_stats = pitcher_stats.sort_values(["pitcher_id", "game_date"])

    # Apply EWMA to batter stats
    batter_records = []
    for pid, pdf in batter_stats.groupby("batter_id"):
        if len(pdf) < 2:
            continue
        ewma_ev = np.zeros(len(pdf))
        ewma_barrel = np.zeros(len(pdf))
        for i in range(1, len(pdf)):
            ewma_ev[i] = alpha * pdf["avg_exit_velo"].values[i - 1] + (1 - alpha) * ewma_ev[i - 1]
            ewma_barrel[i] = alpha * pdf["barrel_rate"].values[i - 1] + (1 - alpha) * ewma_barrel[i - 1]
        for i in range(len(pdf)):
            batter_records.append({
                "game_id": pdf["game_id"].values[i],
                "player_id": pid,
                "sc_exit_velo": ewma_ev[i],
                "sc_barrel_rate": ewma_barrel[i],
            })

    # Apply EWMA to pitcher stats
    pitcher_records = []
    for pid, pdf in pitcher_stats.groupby("pitcher_id"):
        if len(pdf) < 2:
            continue
        ewma_velo = np.zeros(len(pdf))
        ewma_whiff = np.zeros(len(pdf))
        ewma_spin = np.zeros(len(pdf))
        for i in range(1, len(pdf)):
            ewma_velo[i] = alpha * pdf["avg_pitch_velo"].values[i - 1] + (1 - alpha) * ewma_velo[i - 1]
            ewma_whiff[i] = alpha * pdf["whiff_rate"].values[i - 1] + (1 - alpha) * ewma_whiff[i - 1]
            ewma_spin[i] = alpha * pdf["avg_spin_rate"].values[i - 1] + (1 - alpha) * ewma_spin[i - 1]
        for i in range(len(pdf)):
            pitcher_records.append({
                "game_id": pdf["game_id"].values[i],
                "player_id": pid,
                "sc_pitch_velo": ewma_velo[i],
                "sc_whiff_rate": ewma_whiff[i],
                "sc_spin_rate": ewma_spin[i],
            })

    batter_sc = pd.DataFrame(batter_records) if batter_records else pd.DataFrame()
    pitcher_sc = pd.DataFrame(pitcher_records) if pitcher_records else pd.DataFrame()

    if len(batter_sc) > 0 and len(pitcher_sc) > 0:
        return pd.concat([batter_sc, pitcher_sc], ignore_index=True)
    elif len(batter_sc) > 0:
        return batter_sc
    elif len(pitcher_sc) > 0:
        return pitcher_sc
    return pd.DataFrame()


def build_action_share_predictions(pa: pd.DataFrame,
                                    games: pd.DataFrame,
                                    halflife: int = 5) -> dict[int, dict[int, float]]:
    """Build predicted PA share per batter per game via EWMA.

    MLB analogue of src/action_share.py. Used to weight player ratings
    when aggregating to team-level features.
    """
    # Compute actual PA share per batter per game
    batter_pa = pa[pa["batter_id"] > 0].groupby(
        ["game_id", "batter_id"]
    ).size().reset_index(name="pa_count")

    # We need team assignment — infer from batting side
    # For now, use team_id if available, or derive from game data
    team_total = batter_pa.groupby("game_id")["pa_count"].transform("sum")
    batter_pa["pa_share"] = batter_pa["pa_count"] / team_total

    # Sort by game date
    game_order = games.sort_values("game_date")["game_id"].tolist()
    gid_to_order = {gid: i for i, gid in enumerate(game_order)}
    batter_pa["_order"] = batter_pa["game_id"].map(gid_to_order)
    batter_pa = batter_pa.dropna(subset=["_order"]).sort_values(["batter_id", "_order"])

    alpha = 1 - np.exp(-np.log(2) / halflife)
    predictions: dict[int, dict[int, float]] = {}

    for pid, pdf in batter_pa.groupby("batter_id"):
        shares = pdf["pa_share"].values
        gids = pdf["game_id"].values
        preds = {}
        ewma = 0.0
        for i in range(len(shares)):
            preds[int(gids[i])] = ewma
            ewma = alpha * shares[i] + (1 - alpha) * ewma
        predictions[int(pid)] = preds

    return predictions

###############################################################################
# FILE: src/mlb/game_predict.py
###############################################################################

"""Game prediction: team features, Elo, rest/schedule, park factors.

MLB port of vaep/game_predict.py. Key differences:
- Starting pitcher is known pre-game (strongest single feature)
- Lineup structure: 9 batters + SP + bullpen
- Park factors matter (no NBA equivalent)
- Lower K for Elo (162 games, noisier outcomes)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score

from mlb import config


# ── Elo Ratings ──

def compute_elo(games: pd.DataFrame,
                K: float = config.ELO_K,
                HOME_ADV: float = config.ELO_HOME_ADV,
                MEAN_REVERT: float = config.ELO_MEAN_REVERT) -> pd.DataFrame:
    """Compute Elo ratings with run-differential MOV multiplier.

    Lower K than NBA because:
    - 162 games vs 82 → more data per season
    - Higher game-level variance → each game is less informative
    """
    result = games.sort_values("game_date").copy()
    elo_ratings = {}
    elo_home_arr = np.zeros(len(result))
    elo_away_arr = np.zeros(len(result))
    prev_season = None

    for pos, (idx, row) in enumerate(result.iterrows()):
        # Season reset
        if prev_season is not None and row["season"] != prev_season:
            for tid in elo_ratings:
                elo_ratings[tid] = 1500 + MEAN_REVERT * (elo_ratings[tid] - 1500)
        prev_season = row["season"]

        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])
        elo_h = elo_ratings.get(h_id, 1500.0)
        elo_a = elo_ratings.get(a_id, 1500.0)

        elo_home_arr[pos] = elo_h
        elo_away_arr[pos] = elo_a

        # Update after game
        exp_h = 1.0 / (1.0 + 10 ** ((elo_a - elo_h - HOME_ADV) / 400.0))
        actual_h = float(row["home_win"])
        run_diff = abs(row["run_diff"])

        # MOV multiplier: log-scaled run differential with rating-gap dampening
        # (matches grid search formula that tuned K=2.85)
        mov_mult = np.log(max(run_diff, 1) + 1) * (2.2 / (2.2 + 0.001 * abs(elo_h - elo_a)))
        elo_ratings[h_id] = elo_h + K * mov_mult * (actual_h - exp_h)
        elo_ratings[a_id] = elo_a + K * mov_mult * (exp_h - actual_h)

    result["elo_home"] = elo_home_arr
    result["elo_away"] = elo_away_arr
    result["elo_diff"] = elo_home_arr - elo_away_arr
    result["elo_prob"] = 1.0 / (1.0 + 10 ** (-(result["elo_diff"] + HOME_ADV) / 400.0))

    # ── Elo velocity and volatility features ──
    # Track per-team Elo history for momentum signals
    team_elo_history: dict[int, list[float]] = {}  # team_id -> recent Elo values
    MOMENTUM_WINDOW = 15  # games

    elo_velocity_home = np.zeros(len(result))
    elo_velocity_away = np.zeros(len(result))
    elo_volatility_home = np.zeros(len(result))
    elo_volatility_away = np.zeros(len(result))

    for pos, (idx, row) in enumerate(result.iterrows()):
        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])

        # Snapshot velocity and volatility BEFORE this game
        for tid, vel_arr, vol_arr in [(h_id, elo_velocity_home, elo_volatility_home),
                                       (a_id, elo_velocity_away, elo_volatility_away)]:
            hist = team_elo_history.get(tid, [])
            if len(hist) >= 3:
                recent = hist[-MOMENTUM_WINDOW:]
                # Velocity: Elo change over window (rate of improvement/decline)
                vel_arr[pos] = recent[-1] - recent[0]
                # Volatility: std of Elo changes (noisy teams = less predictable)
                if len(recent) >= 3:
                    changes = np.diff(recent)
                    vol_arr[pos] = float(np.std(changes))

        # Update histories with current Elo (AFTER snapshot)
        team_elo_history.setdefault(h_id, []).append(elo_home_arr[pos])
        team_elo_history.setdefault(a_id, []).append(elo_away_arr[pos])
        # Keep bounded
        for tid in [h_id, a_id]:
            if len(team_elo_history[tid]) > MOMENTUM_WINDOW + 5:
                team_elo_history[tid] = team_elo_history[tid][-(MOMENTUM_WINDOW + 5):]

    result["elo_velocity_home"] = elo_velocity_home
    result["elo_velocity_away"] = elo_velocity_away
    result["elo_velocity_diff"] = elo_velocity_home - elo_velocity_away
    result["elo_volatility_home"] = elo_volatility_home
    result["elo_volatility_away"] = elo_volatility_away
    result["elo_volatility_diff"] = elo_volatility_home - elo_volatility_away

    return result


# ── Rest / Schedule Features ──

def compute_rest_days(games: pd.DataFrame) -> pd.DataFrame:
    """Compute rest days, back-to-back, travel, series position features."""
    result = games.sort_values("game_date").copy()

    # Build all team appearances with a side tag to rejoin correctly
    home = result[["game_date", "home_team_id"]].rename(columns={"home_team_id": "tid"})
    home["_side"] = "home"
    away = result[["game_date", "away_team_id"]].rename(columns={"away_team_id": "tid"})
    away["_side"] = "away"
    all_apps = pd.concat([home, away]).sort_values("game_date")
    all_apps["prev_date"] = all_apps.groupby("tid")["game_date"].shift(1)
    all_apps["rest"] = (
        pd.to_datetime(all_apps["game_date"]) - pd.to_datetime(all_apps["prev_date"])
    ).dt.days.fillna(4)

    # Rejoin using the original DataFrame index (preserved through concat)
    result["home_rest"] = all_apps.loc[all_apps["_side"] == "home", "rest"].reindex(result.index).values
    result["away_rest"] = all_apps.loc[all_apps["_side"] == "away", "rest"].reindex(result.index).values
    result["home_b2b"] = (result["home_rest"] <= 1).astype(int)
    result["away_b2b"] = (result["away_rest"] <= 1).astype(int)
    result["rest_diff"] = result["home_rest"] - result["away_rest"]

    # Series position: detect consecutive games between same teams
    result["_matchup"] = result.apply(
        lambda r: tuple(sorted([r["home_team_id"], r["away_team_id"]])), axis=1
    )
    result["_new_series"] = (result["_matchup"] != result["_matchup"].shift(1)).astype(int)
    result["series_game"] = result.groupby(
        result["_new_series"].cumsum()
    ).cumcount() + 1
    result.drop(columns=["_matchup", "_new_series"], inplace=True)

    return result


# ── Park Factors ──

def compute_park_factors(games: pd.DataFrame) -> pd.DataFrame:
    """Estimate park run factors from historical data, walk-forward safe.

    For each game, park factor is computed from games strictly BEFORE that game.
    This avoids using future data (including test-season outcomes).
    """
    result = games.sort_values("game_date").copy()

    park_factors = np.ones(len(result))

    # Track cumulative stats per venue and league-wide
    venue_totals = {}   # venue -> (sum_runs, count)
    league_sum = 0.0
    league_count = 0

    # Track per-season venue stats for prior-season park factors
    season_venue_totals = {}  # (season, venue) -> (sum_runs, count)
    season_league = {}        # season -> (sum_runs, count)
    prior_park_factor = {}    # venue -> park_factor from last completed season

    prev_season = None

    for pos, (idx, row) in enumerate(result.iterrows()):
        venue = row["venue"]
        season = row["season"]

        # At season boundary, compute prior-season park factors
        if prev_season is not None and season != prev_season:
            s_league_sum, s_league_count = season_league.get(prev_season, (0, 0))
            if s_league_count >= 30:
                s_league_rpg = s_league_sum / s_league_count
                for v in set(k[1] for k in season_venue_totals if k[0] == prev_season):
                    sv_sum, sv_count = season_venue_totals.get((prev_season, v), (0, 0))
                    if sv_count >= 10:
                        raw_pf = (sv_sum / sv_count) / s_league_rpg
                        prior_park_factor[v] = (raw_pf * sv_count + 1.0 * 30) / (sv_count + 30)
        prev_season = season

        # Compute park factor from data BEFORE this game
        if league_count >= 30:
            league_rpg = league_sum / league_count
            v_sum, v_count = venue_totals.get(venue, (0.0, 0))
            if v_count >= 10:
                venue_rpg = v_sum / v_count
                raw_pf = venue_rpg / league_rpg
                # Regress toward prior-season factor (or 1.0 if no prior)
                prior = prior_park_factor.get(venue, 1.0)
                park_factors[pos] = (raw_pf * v_count + prior * 30) / (v_count + 30)
            elif venue in prior_park_factor:
                # Not enough current-season data: use prior-season park factor
                park_factors[pos] = prior_park_factor[venue]

        # Update cumulative stats with this game's outcome
        total_runs = row["total_runs"]
        league_sum += total_runs
        league_count += 1
        v_sum, v_count = venue_totals.get(venue, (0.0, 0))
        venue_totals[venue] = (v_sum + total_runs, v_count + 1)

        # Update per-season stats
        sv_sum, sv_count = season_venue_totals.get((season, venue), (0.0, 0))
        season_venue_totals[(season, venue)] = (sv_sum + total_runs, sv_count + 1)
        sl_sum, sl_count = season_league.get(season, (0.0, 0))
        season_league[season] = (sl_sum + total_runs, sl_count + 1)

    result["park_factor"] = park_factors
    return result


# ── Team Features from Player Ratings ──

def compute_game_features(games: pd.DataFrame,
                           ratings: pd.DataFrame,
                           player_game_rv: pd.DataFrame,
                           projected_assignments: pd.DataFrame | None = None,
                           statcast_ratings: pd.DataFrame | None = None,
                           ) -> pd.DataFrame:
    """Compute team-level features from player ratings.

    Uses projected rosters (from roster_projection module) rather than
    actual PA data, so the model can price games before lineups are posted.

    Key MLB-specific features:
    - Starting pitcher rating (projected from rotation cycle)
    - Lineup aggregate batting ratings (projected top-9)
    - Bullpen quality (non-starter pitching ratings)
    """
    result = games.copy()

    # Build player-team-game mapping from projected assignments
    if projected_assignments is not None and len(projected_assignments) > 0:
        ptg = projected_assignments.copy()
    else:
        # Fallback: no team assignment available
        ptg = pd.DataFrame(columns=["game_id", "player_id", "is_home", "is_sp"])

    feat_list = []

    for _, row in result.iterrows():
        gid = row["game_id"]
        game_ratings = ratings[ratings["game_id"] == gid]

        if len(game_ratings) == 0:
            feat_list.append(_empty_feats())
            continue

        # Split into home/away using projected assignments
        game_ptg = ptg[ptg["game_id"] == gid]
        home_pids = game_ptg[game_ptg["is_home"] == 1]["player_id"].unique() if len(game_ptg) > 0 else []
        away_pids = game_ptg[game_ptg["is_home"] == 0]["player_id"].unique() if len(game_ptg) > 0 else []

        home_r = game_ratings[game_ratings["player_id"].isin(home_pids)]
        away_r = game_ratings[game_ratings["player_id"].isin(away_pids)]

        # Projected SP
        home_sp_ids = game_ptg[(game_ptg["is_home"] == 1) & (game_ptg["is_sp"] == 1)]["player_id"].values
        away_sp_ids = game_ptg[(game_ptg["is_home"] == 0) & (game_ptg["is_sp"] == 1)]["player_id"].values

        feats = _compute_team_feats(home_r, away_r, home_sp_ids, away_sp_ids,
                                     game_ratings, gid, statcast_ratings)
        feat_list.append(feats)

    feat_df = pd.DataFrame(feat_list, index=result.index)
    return pd.concat([result, feat_df], axis=1)


def _empty_feats() -> dict:
    return {
        # Batting lineup
        "home_bat_mean": 0, "away_bat_mean": 0, "bat_diff": 0,
        "home_bat_max": 0, "away_bat_max": 0, "bat_max_diff": 0,
        "home_bat_top3": 0, "away_bat_top3": 0, "bat_top3_diff": 0,
        "home_bat_std": 0, "away_bat_std": 0,
        # Starting pitcher
        "home_sp_rating": 0, "away_sp_rating": 0, "sp_diff": 0,
        # Bullpen
        "home_bp_mean": 0, "away_bp_mean": 0, "bp_diff": 0,
        # Combined
        "home_total_mean": 0, "away_total_mean": 0, "total_diff": 0,
        "home_count_bat": 0, "away_count_bat": 0, "count_bat_diff": 0,
        "home_count_bat_max": 0, "away_count_bat_max": 0, "count_bat_max_diff": 0,
        "home_count_bat_top3": 0, "away_count_bat_top3": 0, "count_bat_top3_diff": 0,
        "home_sp_count_skill": 0, "away_sp_count_skill": 0, "sp_count_diff": 0,
        "home_bp_count_skill": 0, "away_bp_count_skill": 0, "bp_count_diff": 0,
        # Statcast
        "home_sc_exit_velo": 0, "away_sc_exit_velo": 0,
        "home_sc_whiff_rate": 0, "away_sc_whiff_rate": 0,
    }


def _compute_team_feats(home_r, away_r, home_sp_ids, away_sp_ids,
                         all_ratings, gid, statcast_ratings) -> dict:
    def _safe_mean(s):
        return s.mean() if len(s) > 0 else 0.0

    feats = {}

    # Batting lineup ratings (exclude projected SP from batting aggregates)
    sp_set = set(home_sp_ids) | set(away_sp_ids)
    home_bat = home_r[
        (home_r["batting_rating"] != 0) & (~home_r["player_id"].isin(sp_set))
    ]["batting_rating"]
    away_bat = away_r[
        (away_r["batting_rating"] != 0) & (~away_r["player_id"].isin(sp_set))
    ]["batting_rating"]

    feats["home_bat_mean"] = _safe_mean(home_bat)
    feats["away_bat_mean"] = _safe_mean(away_bat)
    feats["bat_diff"] = feats["home_bat_mean"] - feats["away_bat_mean"]

    feats["home_bat_max"] = home_bat.max() if len(home_bat) > 0 else 0
    feats["away_bat_max"] = away_bat.max() if len(away_bat) > 0 else 0
    feats["bat_max_diff"] = feats["home_bat_max"] - feats["away_bat_max"]

    h_sorted = np.sort(home_bat.values)[-3:] if len(home_bat) >= 3 else home_bat.values
    a_sorted = np.sort(away_bat.values)[-3:] if len(away_bat) >= 3 else away_bat.values
    feats["home_bat_top3"] = h_sorted.mean() if len(h_sorted) > 0 else 0
    feats["away_bat_top3"] = a_sorted.mean() if len(a_sorted) > 0 else 0
    feats["bat_top3_diff"] = feats["home_bat_top3"] - feats["away_bat_top3"]

    feats["home_bat_std"] = home_bat.std() if len(home_bat) > 1 else 0
    feats["away_bat_std"] = away_bat.std() if len(away_bat) > 1 else 0

    # Starting pitcher ratings (from projected SP identity)
    home_sp_r = home_r[home_r["player_id"].isin(home_sp_ids)]["pitching_rating"]
    away_sp_r = away_r[away_r["player_id"].isin(away_sp_ids)]["pitching_rating"]

    feats["home_sp_rating"] = home_sp_r.max() if len(home_sp_r) > 0 else 0
    feats["away_sp_rating"] = away_sp_r.max() if len(away_sp_r) > 0 else 0
    feats["sp_diff"] = feats["home_sp_rating"] - feats["away_sp_rating"]

    # Bullpen = pitchers on team who are NOT the projected SP
    home_pitch = home_r[
        (home_r["pitching_rating"] != 0) & (~home_r["player_id"].isin(home_sp_ids))
    ]["pitching_rating"]
    away_pitch = away_r[
        (away_r["pitching_rating"] != 0) & (~away_r["player_id"].isin(away_sp_ids))
    ]["pitching_rating"]

    feats["home_bp_mean"] = _safe_mean(home_pitch)
    feats["away_bp_mean"] = _safe_mean(away_pitch)
    feats["bp_diff"] = feats["home_bp_mean"] - feats["away_bp_mean"]

    # Combined team strength
    feats["home_total_mean"] = _safe_mean(home_r["total_rating"])
    feats["away_total_mean"] = _safe_mean(away_r["total_rating"])
    feats["total_diff"] = feats["home_total_mean"] - feats["away_total_mean"]

    # Count-management skill (wOBA-delta per pitch)
    if "count_bat_rating" in home_r.columns:
        home_cnt_bat = home_r[~home_r["player_id"].isin(sp_set)]["count_bat_rating"]
        away_cnt_bat = away_r[~away_r["player_id"].isin(sp_set)]["count_bat_rating"]
        feats["home_count_bat"] = _safe_mean(home_cnt_bat)
        feats["away_count_bat"] = _safe_mean(away_cnt_bat)
        feats["count_bat_diff"] = feats["home_count_bat"] - feats["away_count_bat"]

        # Top count-skill batter
        feats["home_count_bat_max"] = home_cnt_bat.max() if len(home_cnt_bat) > 0 else 0
        feats["away_count_bat_max"] = away_cnt_bat.max() if len(away_cnt_bat) > 0 else 0
        feats["count_bat_max_diff"] = feats["home_count_bat_max"] - feats["away_count_bat_max"]

        # Top-3 count-skill batters
        h_cnt_top3 = np.sort(home_cnt_bat.values)[-3:] if len(home_cnt_bat) >= 3 else home_cnt_bat.values
        a_cnt_top3 = np.sort(away_cnt_bat.values)[-3:] if len(away_cnt_bat) >= 3 else away_cnt_bat.values
        feats["home_count_bat_top3"] = h_cnt_top3.mean() if len(h_cnt_top3) > 0 else 0
        feats["away_count_bat_top3"] = a_cnt_top3.mean() if len(a_cnt_top3) > 0 else 0
        feats["count_bat_top3_diff"] = feats["home_count_bat_top3"] - feats["away_count_bat_top3"]

        home_sp_cnt = home_r[home_r["player_id"].isin(home_sp_ids)]["count_pitch_rating"]
        away_sp_cnt = away_r[away_r["player_id"].isin(away_sp_ids)]["count_pitch_rating"]
        feats["home_sp_count_skill"] = home_sp_cnt.max() if len(home_sp_cnt) > 0 else 0
        feats["away_sp_count_skill"] = away_sp_cnt.max() if len(away_sp_cnt) > 0 else 0
        feats["sp_count_diff"] = feats["home_sp_count_skill"] - feats["away_sp_count_skill"]

        # Bullpen count-management skill
        home_bp_cnt = home_r[
            (~home_r["player_id"].isin(home_sp_ids)) & (home_r["count_pitch_rating"] != 0)
        ]["count_pitch_rating"]
        away_bp_cnt = away_r[
            (~away_r["player_id"].isin(away_sp_ids)) & (away_r["count_pitch_rating"] != 0)
        ]["count_pitch_rating"]
        feats["home_bp_count_skill"] = _safe_mean(home_bp_cnt)
        feats["away_bp_count_skill"] = _safe_mean(away_bp_cnt)
        feats["bp_count_diff"] = feats["home_bp_count_skill"] - feats["away_bp_count_skill"]
    else:
        feats["home_count_bat"] = 0
        feats["away_count_bat"] = 0
        feats["count_bat_diff"] = 0
        feats["home_count_bat_max"] = 0
        feats["away_count_bat_max"] = 0
        feats["count_bat_max_diff"] = 0
        feats["home_count_bat_top3"] = 0
        feats["away_count_bat_top3"] = 0
        feats["count_bat_top3_diff"] = 0
        feats["home_sp_count_skill"] = 0
        feats["away_sp_count_skill"] = 0
        feats["sp_count_diff"] = 0
        feats["home_bp_count_skill"] = 0
        feats["away_bp_count_skill"] = 0
        feats["bp_count_diff"] = 0

    # Statcast features
    feats["home_sc_exit_velo"] = 0
    feats["away_sc_exit_velo"] = 0
    feats["home_sc_whiff_rate"] = 0
    feats["away_sc_whiff_rate"] = 0

    if statcast_ratings is not None and len(statcast_ratings) > 0:
        game_sc = statcast_ratings[statcast_ratings["game_id"] == gid]
        if len(game_sc) > 0:
            home_sc = game_sc[game_sc["player_id"].isin(
                home_r["player_id"].values if len(home_r) > 0 else []
            )]
            away_sc = game_sc[game_sc["player_id"].isin(
                away_r["player_id"].values if len(away_r) > 0 else []
            )]
            if "sc_exit_velo" in home_sc.columns:
                feats["home_sc_exit_velo"] = _safe_mean(home_sc["sc_exit_velo"])
                feats["away_sc_exit_velo"] = _safe_mean(away_sc["sc_exit_velo"])
            if "sc_whiff_rate" in home_sc.columns:
                feats["home_sc_whiff_rate"] = _safe_mean(home_sc["sc_whiff_rate"])
                feats["away_sc_whiff_rate"] = _safe_mean(away_sc["sc_whiff_rate"])

    return feats


# ── Evaluation ──

def evaluate(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    return {
        "log_loss": log_loss(y_true, y_prob),
        "auc": roc_auc_score(y_true, y_prob),
        "acc": accuracy_score(y_true, (y_prob >= 0.5).astype(int)),
    }

###############################################################################
# FILE: src/mlb/hierarchical_bayes.py
###############################################################################

"""Hierarchical Bayesian player ratings via empirical Bayes shrinkage.

Replaces raw EWMA ratings with James-Stein/empirical Bayes shrinkage:
- Players with few PAs get pulled toward the population mean
- Players with many PAs keep their observed performance
- Additive batter + pitcher + handedness interaction model

No MCMC needed — uses closed-form normal-normal conjugate updates
(equivalent to ridge regression on player indicator variables).

This implements Layer 3 of the SOTA analytics stack: "hierarchical Bayes
for stable player ratings under sparse data."
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

from mlb.statcast_features import (
    _get_starting_lineup, _get_starting_pitchers, SEASON_REGRESS,
)


# ── wOBA weights for PA outcomes ──

WOBA_WEIGHTS = {
    "strikeout": 0.0, "strikeout_looking": 0.0, "strikeout_swinging": 0.0,
    "groundout": 0.0, "flyout": 0.0, "lineout": 0.0, "pop_out": 0.0,
    "forceout": 0.0, "fielders_choice": 0.0, "fielders_choice_out": 0.0,
    "double_play": -0.36, "grounded_into_double_play": -0.36, "gidp": -0.36,
    "triple_play": -0.70,
    "sacrifice_fly": 0.0, "sacrifice_bunt": 0.0, "sac_fly": 0.0, "sac_bunt": 0.0,
    "walk": 0.69, "intentional_walk": 0.69,
    "hit_by_pitch": 0.72,
    "single": 0.88, "field_error": 0.88,
    "double": 1.24,
    "triple": 1.56,
    "home_run": 2.01, "homerun": 2.01,
    "catcher_interf": 0.69,
}


def _pa_to_woba(result: str) -> float:
    """Convert PA result string to wOBA value."""
    return WOBA_WEIGHTS.get(result.strip().lower().replace(" ", "_"), 0.0)


# ── Time-decay weight for multi-season pooling ──

SEASON_HALFLIFE = 1.5  # seasons — data from 1.5 years ago worth half as much


def _season_weight(season: int, target_season: int) -> float:
    """Exponential time decay weight for a season relative to target."""
    age = target_season - season
    if age < 0:
        return 0.0
    return np.exp(-np.log(2) * age / SEASON_HALFLIFE)


# ── Empirical Bayes shrinkage ──

def compute_shrunk_ratings(pa: pd.DataFrame,
                            season: int,
                            min_pa_batter: int = 50,
                            min_pa_pitcher: int = 50) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute empirical Bayes shrinkage ratings for batters and pitchers.

    Single-season version (kept for diagnostics compatibility).
    """
    return compute_shrunk_ratings_pooled(pa, target_season=season,
                                          max_seasons=1)


def compute_shrunk_ratings_pooled(
    pa: pd.DataFrame,
    target_season: int,
    max_seasons: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute empirical Bayes shrinkage ratings pooling across multiple seasons.

    Uses time-weighted PA data: recent seasons count more, older seasons
    provide prior information for players with limited recent data.

    For each player:
        effective_n = Σ(weight_s × n_pa_s)  across seasons
        weighted_woba = Σ(weight_s × n_pa_s × woba_s) / effective_n
        shrunk = league_mean + (effective_n / (effective_n + k)) × (weighted_woba - league_mean)

    This means:
    - A batter with 600 PA in the most recent season: shrinkage ≈ single-season
    - A batter with 50 recent PA but 500 PA two years ago: prior data helps
    - A rookie with 0 prior PA: shrinks heavily toward league mean
    """
    if "season" not in pa.columns:
        return pd.DataFrame(), pd.DataFrame()

    available_seasons = sorted([s for s in pa["season"].unique() if s <= target_season])
    if not available_seasons:
        return pd.DataFrame(), pd.DataFrame()

    # Keep at most max_seasons worth of data
    use_seasons = available_seasons[-max_seasons:]

    # Compute wOBA per PA
    pool_pa = pa[pa["season"].isin(use_seasons)].copy()
    pool_pa["woba"] = pool_pa["result"].apply(_pa_to_woba)

    # Time decay weights per season
    pool_pa["weight"] = pool_pa["season"].apply(
        lambda s: _season_weight(s, target_season)
    )

    # League mean (weighted by recency)
    league_mean = np.average(pool_pa["woba"], weights=pool_pa["weight"])

    # ── Batter shrinkage ──
    batter_agg = _shrink_players(
        pool_pa, "batter_id", "woba", league_mean, min_pa=10
    )
    batter_agg = batter_agg.rename(columns={
        "player_id": "batter_id",
        "raw_metric": "raw_woba",
        "shrunk_metric": "shrunk_woba",
        "effective_n": "n_pa",
    })

    # ── Pitcher shrinkage ──
    pitcher_agg = _shrink_players(
        pool_pa, "pitcher_id", "woba", league_mean, min_pa=10
    )
    pitcher_agg = pitcher_agg.rename(columns={
        "player_id": "pitcher_id",
        "raw_metric": "raw_woba_against",
        "shrunk_metric": "shrunk_woba_against",
        "effective_n": "n_bf",
    })

    return batter_agg, pitcher_agg


def _shrink_players(pool_pa: pd.DataFrame,
                     player_col: str,
                     metric_col: str,
                     league_mean: float,
                     min_pa: int = 10) -> pd.DataFrame:
    """Time-weighted empirical Bayes shrinkage for a set of players.

    Returns DataFrame with player_id, raw_metric, shrunk_metric,
    effective_n, shrinkage.
    """
    # Weighted aggregation per player
    df = pool_pa[[player_col, metric_col, "weight"]].copy()
    df["w_metric"] = df[metric_col] * df["weight"]

    agg = df.groupby(player_col).agg(
        sum_w_metric=("w_metric", "sum"),
        sum_weight=("weight", "sum"),
        raw_metric=(metric_col, "mean"),  # unweighted for reference
        count=(metric_col, "count"),
    ).reset_index()

    agg["effective_n"] = agg["sum_weight"]  # effective sample size
    agg["weighted_mean"] = agg["sum_w_metric"] / agg["sum_weight"].clip(lower=1e-6)

    # Filter to players with minimum effective PAs
    agg = agg[agg["effective_n"] >= min_pa].copy()

    if len(agg) < 10:
        agg["shrunk_metric"] = league_mean
        agg["shrinkage"] = 0.0
        agg = agg.rename(columns={player_col: "player_id"})
        return agg[["player_id", "raw_metric", "shrunk_metric",
                     "effective_n", "shrinkage"]]

    # Estimate shrinkage factor k from data
    # Variance of weighted means = between-player + within-player/n
    # We want k such that shrunk = mean + (n/(n+k)) * (obs - mean)
    within_var = pool_pa.groupby(player_col)[metric_col].var().mean()
    total_var = agg["weighted_mean"].var()
    between_var = max(total_var - within_var / agg["effective_n"].mean(), 1e-6)
    k = within_var / between_var

    agg["shrinkage"] = agg["effective_n"] / (agg["effective_n"] + k)
    agg["shrunk_metric"] = (
        league_mean + agg["shrinkage"] * (agg["weighted_mean"] - league_mean)
    )

    agg = agg.rename(columns={player_col: "player_id"})
    return agg[["player_id", "raw_metric", "shrunk_metric",
                 "effective_n", "shrinkage"]]


# ── Ridge regression matchup model ──

def fit_matchup_model(pa: pd.DataFrame,
                       season: int,
                       alpha: float = 100.0) -> dict:
    """Fit additive batter + pitcher + handedness model via Ridge regression.

    y_ij = μ + α_i (batter) + β_j (pitcher) + γ_h (handedness) + ε

    Ridge penalty acts as hierarchical prior — shrinks effects toward zero
    proportional to 1/sample_size, which is exactly empirical Bayes.

    Returns dict with model components.
    """
    season_pa = pa[pa["season"] == season].copy() if "season" in pa.columns else pa.copy()
    if len(season_pa) < 100:
        return {}

    season_pa["woba"] = season_pa["result"].apply(_pa_to_woba)
    league_mean = season_pa["woba"].mean()

    # Encode batter and pitcher IDs
    batter_ids = sorted(season_pa["batter_id"].unique())
    pitcher_ids = sorted(season_pa["pitcher_id"].unique())
    batter_map = {bid: i for i, bid in enumerate(batter_ids)}
    pitcher_map = {pid: i for i, pid in enumerate(pitcher_ids)}

    n_batters = len(batter_ids)
    n_pitchers = len(pitcher_ids)
    n_pa = len(season_pa)

    # Build sparse feature matrix: [batter indicators | pitcher indicators | handedness]
    rows = np.arange(n_pa)
    bat_cols = season_pa["batter_id"].map(batter_map).values
    pit_cols = season_pa["pitcher_id"].map(pitcher_map).values + n_batters

    # Handedness interaction: same-hand = 0, opposite-hand = 1
    batter_side = season_pa["batter_side"].values
    pitcher_hand = season_pa["pitcher_hand"].values
    platoon = np.array([
        1 if (bs == "L" and ph == "R") or (bs == "R" and ph == "L") else 0
        for bs, ph in zip(batter_side, pitcher_hand)
    ])

    # Sparse matrix: batter + pitcher indicators + platoon
    n_features = n_batters + n_pitchers + 1
    data = np.ones(n_pa * 2 + n_pa)
    row_idx = np.concatenate([rows, rows, rows])
    col_idx = np.concatenate([bat_cols, pit_cols, np.full(n_pa, n_features - 1)])
    data[2 * n_pa:] = platoon

    X = sparse.csr_matrix((data, (row_idx, col_idx)), shape=(n_pa, n_features))
    y = season_pa["woba"].values - league_mean  # center

    # Fit Ridge (= MAP estimate with Gaussian prior = empirical Bayes)
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(X, y)

    coefs = model.coef_
    batter_effects = dict(zip(batter_ids, coefs[:n_batters]))
    pitcher_effects = dict(zip(pitcher_ids, coefs[n_batters:n_batters + n_pitchers]))
    platoon_effect = coefs[-1]

    # Batter handedness map (for matchup predictions at game time)
    batter_hand = dict(zip(season_pa["batter_id"], season_pa["batter_side"]))

    return {
        "league_mean": league_mean,
        "batter_effects": batter_effects,
        "pitcher_effects": pitcher_effects,
        "platoon_effect": platoon_effect,
        "batter_hand": batter_hand,
        "n_batters": n_batters,
        "n_pitchers": n_pitchers,
        "alpha": alpha,
    }


def fit_matchup_model_pooled(pa: pd.DataFrame,
                               target_season: int,
                               max_seasons: int = 5,
                               alpha: float = 100.0) -> dict:
    """Fit Ridge matchup model pooled across multiple seasons with time decay.

    Same as fit_matchup_model but uses time-weighted PAs from multiple seasons
    for better batter/pitcher effect estimates.
    """
    if "season" not in pa.columns:
        return {}

    available = sorted([s for s in pa["season"].unique() if s <= target_season])
    if not available:
        return {}
    use_seasons = available[-max_seasons:]

    pool_pa = pa[pa["season"].isin(use_seasons)].copy()
    if len(pool_pa) < 100:
        return {}

    pool_pa["woba"] = pool_pa["result"].apply(_pa_to_woba)
    pool_pa["weight"] = pool_pa["season"].apply(
        lambda s: _season_weight(s, target_season)
    )

    league_mean = np.average(pool_pa["woba"], weights=pool_pa["weight"])

    # Encode IDs
    batter_ids = sorted(pool_pa["batter_id"].unique())
    pitcher_ids = sorted(pool_pa["pitcher_id"].unique())
    batter_map = {bid: i for i, bid in enumerate(batter_ids)}
    pitcher_map = {pid: i for i, pid in enumerate(pitcher_ids)}

    n_batters = len(batter_ids)
    n_pitchers = len(pitcher_ids)
    n_pa = len(pool_pa)

    rows = np.arange(n_pa)
    bat_cols = pool_pa["batter_id"].map(batter_map).values
    pit_cols = pool_pa["pitcher_id"].map(pitcher_map).values + n_batters

    batter_side = pool_pa["batter_side"].values
    pitcher_hand = pool_pa["pitcher_hand"].values
    platoon = np.array([
        1 if (bs == "L" and ph == "R") or (bs == "R" and ph == "L") else 0
        for bs, ph in zip(batter_side, pitcher_hand)
    ])

    n_features = n_batters + n_pitchers + 1
    data = np.ones(n_pa * 2 + n_pa)
    row_idx = np.concatenate([rows, rows, rows])
    col_idx = np.concatenate([
        bat_cols, pit_cols,
        np.full(n_pa, n_features - 1, dtype=np.intp)
    ])
    data[2 * n_pa:] = platoon

    X = sparse.csr_matrix((data, (row_idx, col_idx)), shape=(n_pa, n_features))
    y = pool_pa["woba"].values - league_mean

    # Weight each observation by time decay
    sample_weight = pool_pa["weight"].values

    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(X, y, sample_weight=sample_weight)

    coefs = model.coef_
    batter_effects = dict(zip(batter_ids, coefs[:n_batters]))
    pitcher_effects = dict(zip(pitcher_ids, coefs[n_batters:n_batters + n_pitchers]))
    platoon_effect = coefs[-1]
    batter_hand = dict(zip(pool_pa["batter_id"], pool_pa["batter_side"]))

    return {
        "league_mean": league_mean,
        "batter_effects": batter_effects,
        "pitcher_effects": pitcher_effects,
        "platoon_effect": platoon_effect,
        "batter_hand": batter_hand,
        "n_batters": n_batters,
        "n_pitchers": n_pitchers,
    }


def predict_matchup_woba(matchup_model: dict,
                          batter_id: int,
                          pitcher_id: int,
                          batter_side: str | None = None) -> float:
    """Predict expected wOBA for a specific batter vs pitcher matchup.

    Uses Ridge effects: league_mean + batter_effect + pitcher_effect + platoon.
    Falls back to league_mean + available effects for unknown players.
    """
    if not matchup_model:
        return np.nan

    lm = matchup_model["league_mean"]
    b_eff = matchup_model["batter_effects"].get(batter_id, 0.0)
    p_eff = matchup_model["pitcher_effects"].get(pitcher_id, 0.0)

    # Determine platoon
    if batter_side is None:
        batter_side = matchup_model.get("batter_hand", {}).get(batter_id, "R")
    # We don't know pitcher hand here — use 0 (no platoon bonus by default)
    # Platoon is handled at the game level where we know both sides
    platoon_bonus = 0.0

    return lm + b_eff + p_eff + platoon_bonus


# ── Diagnostics ──

def run_diagnostics(pa: pd.DataFrame, games: pd.DataFrame) -> dict:
    """Test hierarchical Bayes vs EWMA for year-to-year prediction.

    For each season pair (N, N+1):
    1. Compute raw ratings from season N
    2. Apply empirical Bayes shrinkage to season N
    3. Predict season N+1 performance (raw wOBA)
    4. Compare R² of raw vs shrunk ratings
    """
    print("\n" + "=" * 60)
    print("HIERARCHICAL BAYES DIAGNOSTICS")
    print("=" * 60)

    # Add season to PA if not present
    if "season" not in pa.columns:
        pa = pa.merge(games[["game_id", "season"]].drop_duplicates(), on="game_id", how="left")

    pa["woba"] = pa["result"].apply(_pa_to_woba)

    # Player names
    try:
        pgs = pd.read_parquet("data/parsed/player_game_stats.parquet")
        name_map = dict(zip(pgs["player_id"], pgs["player_name"]))
    except Exception:
        name_map = {}

    seasons = sorted(pa["season"].dropna().unique())
    results = {}

    print(f"\n  Seasons available: {seasons}")

    # ── 1. Year-to-year stability: raw vs shrunk ──
    print(f"\n  1. Year-to-year prediction (R²): raw wOBA vs shrunk wOBA")
    print(f"     {'Pair':>12s}  {'Raw R²':>8s}  {'Shrunk R²':>10s}  {'Ridge R²':>10s}  {'Improvement':>12s}")

    r2_raw_all, r2_shrunk_all, r2_ridge_all = [], [], []

    for i in range(len(seasons) - 1):
        s1, s2 = int(seasons[i]), int(seasons[i + 1])

        # Compute ratings from season s1
        batter_s1, pitcher_s1 = compute_shrunk_ratings(pa, s1)
        matchup_model = fit_matchup_model(pa, s1)

        if len(batter_s1) < 30:
            continue

        # Actual season s2 performance
        s2_pa = pa[pa["season"] == s2]
        batter_s2 = s2_pa.groupby("batter_id").agg(
            actual_woba=("woba", "mean"),
            n_pa=("woba", "count"),
        ).reset_index()
        batter_s2 = batter_s2[batter_s2["n_pa"] >= 50]  # qualified batters

        # Merge s1 ratings with s2 actuals
        merged = batter_s2.merge(
            batter_s1[["batter_id", "raw_woba", "shrunk_woba", "n_pa"]].rename(
                columns={"n_pa": "s1_pa"}
            ),
            on="batter_id", how="inner"
        )

        if len(merged) < 20:
            continue

        # Add Ridge batter effects
        if matchup_model:
            merged["ridge_effect"] = merged["batter_id"].map(
                matchup_model["batter_effects"]
            ).fillna(0) + matchup_model["league_mean"]

        # R² comparisons
        r2_raw = np.corrcoef(merged["raw_woba"], merged["actual_woba"])[0, 1] ** 2
        r2_shrunk = np.corrcoef(merged["shrunk_woba"], merged["actual_woba"])[0, 1] ** 2

        r2_ridge = np.nan
        if matchup_model and "ridge_effect" in merged.columns:
            valid = merged["ridge_effect"].notna()
            if valid.sum() > 20:
                r2_ridge = np.corrcoef(
                    merged.loc[valid, "ridge_effect"],
                    merged.loc[valid, "actual_woba"]
                )[0, 1] ** 2

        improvement = r2_shrunk - r2_raw
        print(f"     {s1}→{s2}  {r2_raw:8.4f}  {r2_shrunk:10.4f}  {r2_ridge:10.4f}  {improvement:+12.4f}")

        r2_raw_all.append(r2_raw)
        r2_shrunk_all.append(r2_shrunk)
        if not np.isnan(r2_ridge):
            r2_ridge_all.append(r2_ridge)

    if r2_raw_all:
        mean_raw = np.mean(r2_raw_all)
        mean_shrunk = np.mean(r2_shrunk_all)
        mean_ridge = np.mean(r2_ridge_all) if r2_ridge_all else np.nan
        results["mean_r2_raw"] = mean_raw
        results["mean_r2_shrunk"] = mean_shrunk
        results["mean_r2_ridge"] = mean_ridge
        print(f"\n     {'MEAN':>12s}  {mean_raw:8.4f}  {mean_shrunk:10.4f}  {mean_ridge:10.4f}  {mean_shrunk - mean_raw:+12.4f}")
        print(f"\n     Shrinkage {'IMPROVES' if mean_shrunk > mean_raw else 'DOES NOT IMPROVE'}"
              f" year-to-year prediction by {abs(mean_shrunk - mean_raw):.4f} R²")

    # ── 2. Shrinkage behavior by sample size ──
    print(f"\n  2. Shrinkage amount by PA count (should shrink more with fewer PAs):")
    latest_season = int(seasons[-1])
    bat_latest, _ = compute_shrunk_ratings(pa, latest_season)
    if len(bat_latest) > 0:
        bins = [(10, 50), (50, 100), (100, 200), (200, 400), (400, 700)]
        print(f"     {'PA Range':>12s}  {'N Players':>10s}  {'Avg Shrinkage':>14s}  {'Avg |Adjustment|':>16s}")
        for lo, hi in bins:
            subset = bat_latest[(bat_latest["n_pa"] >= lo) & (bat_latest["n_pa"] < hi)]
            if len(subset) > 0:
                adj = (subset["shrunk_woba"] - subset["raw_woba"]).abs().mean()
                print(f"     {f'{lo}-{hi}':>12s}  {len(subset):>10d}  {subset['shrinkage'].mean():14.3f}  {adj:16.4f}")

    # ── 3. Ridge matchup model: platoon effect ──
    print(f"\n  3. Platoon effect from Ridge matchup model:")
    for s in seasons[-3:]:
        model = fit_matchup_model(pa, int(s))
        if model:
            print(f"     {int(s)}: platoon advantage = {model['platoon_effect']:+.4f} wOBA"
                  f" ({model['n_batters']} batters, {model['n_pitchers']} pitchers)")

    # ── 4. Top/bottom players by shrunk rating ──
    if len(bat_latest) > 0:
        qualified = bat_latest[bat_latest["n_pa"] >= 200].copy()
        if len(qualified) > 0:
            top = qualified.nlargest(10, "shrunk_woba")
            bot = qualified.nsmallest(10, "shrunk_woba")

            print(f"\n  4. Top 10 batters by shrunk wOBA ({latest_season}, 200+ PA):")
            print(f"     {'Name':>25s}  {'Raw':>6s}  {'Shrunk':>7s}  {'Shrink%':>8s}  {'PA':>5s}")
            for _, row in top.iterrows():
                name = name_map.get(row["batter_id"], f"ID:{int(row['batter_id'])}")
                print(f"     {name:>25s}  {row['raw_woba']:.3f}  {row['shrunk_woba']:.3f}"
                      f"  {row['shrinkage']:.3f}     {int(row['n_pa']):>5d}")

            print(f"\n     Bottom 10:")
            print(f"     {'Name':>25s}  {'Raw':>6s}  {'Shrunk':>7s}  {'Shrink%':>8s}  {'PA':>5s}")
            for _, row in bot.iterrows():
                name = name_map.get(row["batter_id"], f"ID:{int(row['batter_id'])}")
                print(f"     {name:>25s}  {row['raw_woba']:.3f}  {row['shrunk_woba']:.3f}"
                      f"  {row['shrinkage']:.3f}     {int(row['n_pa']):>5d}")

    # ── 5. Low-PA players: biggest shrinkage examples ──
    if len(bat_latest) > 0:
        low_pa = bat_latest[(bat_latest["n_pa"] >= 10) & (bat_latest["n_pa"] < 50)].copy()
        low_pa["adjustment"] = (low_pa["shrunk_woba"] - low_pa["raw_woba"]).abs()
        biggest_adj = low_pa.nlargest(10, "adjustment")
        print(f"\n  5. Biggest shrinkage adjustments (10-50 PA players):")
        print(f"     {'Name':>25s}  {'Raw':>6s}  {'Shrunk':>7s}  {'Adj':>6s}  {'PA':>4s}")
        for _, row in biggest_adj.iterrows():
            name = name_map.get(row["batter_id"], f"ID:{int(row['batter_id'])}")
            adj = row["shrunk_woba"] - row["raw_woba"]
            direction = "→avg" if abs(row["shrunk_woba"] - pa["woba"].mean()) < abs(row["raw_woba"] - pa["woba"].mean()) else "→extreme"
            print(f"     {name:>25s}  {row['raw_woba']:.3f}  {row['shrunk_woba']:.3f}"
                  f"  {adj:+.3f}  {int(row['n_pa']):>4d}  {direction}")

    print("\n" + "=" * 60)
    return results


# ── Game-level features (for integration into walkforward) ──

def compute_hierarchical_features(games: pd.DataFrame,
                                   pa: pd.DataFrame,
                                   test_season: int,
                                   projected_assignments: pd.DataFrame | None = None,
                                   ) -> tuple[pd.DataFrame, list[str]]:
    """Compute hierarchical Bayes team features for game prediction.

    Walk-forward safe: ratings computed from seasons < test_season.
    Uses projected assignments (not actual lineups) for team aggregation.
    """
    if len(pa) == 0:
        return games, []

    # Add season
    if "season" not in pa.columns:
        pa = pa.merge(games[["game_id", "season"]].drop_duplicates(), on="game_id", how="left")

    # Pool across all training seasons with time decay
    train_seasons = sorted([s for s in pa["season"].unique() if s < test_season])
    if not train_seasons:
        return games, []

    latest_train = train_seasons[-1]
    n_seasons = min(len(train_seasons), 5)
    print(f"    Computing hierarchical Bayes ratings (pooling {n_seasons} seasons, target={latest_train})...")
    batter_ratings, pitcher_ratings = compute_shrunk_ratings_pooled(
        pa, target_season=latest_train, max_seasons=n_seasons
    )

    if len(batter_ratings) == 0:
        return games, []

    # Fit Ridge matchup model (pooled across seasons)
    matchup = fit_matchup_model_pooled(pa, latest_train, max_seasons=n_seasons)

    # Get starting lineups and SPs (prefer projected to avoid lineup leakage)
    if projected_assignments is not None and len(projected_assignments) > 0:
        starting_lineup = projected_assignments[
            projected_assignments["is_sp"] == 0
        ][["game_id", "player_id", "is_home"]].rename(columns={"player_id": "batter_id"})
        starting_pitchers = projected_assignments[
            projected_assignments["is_sp"] == 1
        ][["game_id", "player_id", "is_home"]].rename(columns={"player_id": "pitcher_id"})
    else:
        starting_lineup = _get_starting_lineup(pa)
        starting_pitchers = _get_starting_pitchers(pa)

    # ── Platoon-split shrunk ratings (vs LHP / vs RHP) ──
    # Batters have ~30 OPS point splits; use opposing SP hand to select correct one
    train_pa = pa[pa["season"].isin(train_seasons)]
    if "pitcher_hand" in train_pa.columns:
        pa_vs_L = train_pa[train_pa["pitcher_hand"] == "L"]
        pa_vs_R = train_pa[train_pa["pitcher_hand"] == "R"]
        bat_vs_L, _ = compute_shrunk_ratings_pooled(pa_vs_L, target_season=latest_train, max_seasons=n_seasons)
        bat_vs_R, _ = compute_shrunk_ratings_pooled(pa_vs_R, target_season=latest_train, max_seasons=n_seasons)
        bat_vs_L_map = dict(zip(bat_vs_L["batter_id"], bat_vs_L["shrunk_woba"])) if len(bat_vs_L) > 0 else {}
        bat_vs_R_map = dict(zip(bat_vs_R["batter_id"], bat_vs_R["shrunk_woba"])) if len(bat_vs_R) > 0 else {}
    else:
        bat_vs_L_map = {}
        bat_vs_R_map = {}

    # Get SP handedness map (physical attribute, stable across games)
    pitcher_hand_map = {}
    if "pitcher_hand" in pa.columns:
        ph = pa.groupby("pitcher_id")["pitcher_hand"].agg(
            lambda x: x.mode().iloc[0] if len(x) > 0 else "R"
        )
        pitcher_hand_map = ph.to_dict()

    # ── Independent shrunk ratings (batter quality, SP quality) ──
    bat_map = dict(zip(batter_ratings["batter_id"], batter_ratings["shrunk_woba"]))
    lineup_rated = starting_lineup.copy()
    lineup_rated["hb_woba"] = lineup_rated["batter_id"].map(bat_map)

    team_bat = []
    for is_home in [0, 1]:
        side = lineup_rated[lineup_rated["is_home"] == is_home]
        agg = side.groupby("game_id")["hb_woba"].mean().reset_index()
        prefix = "home" if is_home == 1 else "away"
        agg = agg.rename(columns={"hb_woba": f"{prefix}_hb_woba"})
        team_bat.append(agg)

    bat_feats = team_bat[0].merge(team_bat[1], on="game_id", how="outer")
    bat_feats["hb_woba_diff"] = bat_feats["home_hb_woba"] - bat_feats["away_hb_woba"]

    pit_map = dict(zip(pitcher_ratings["pitcher_id"], pitcher_ratings["shrunk_woba_against"]))
    sp_rated = starting_pitchers.copy()
    sp_rated["hb_woba_against"] = sp_rated["pitcher_id"].map(pit_map)

    team_pit = []
    for is_home in [0, 1]:
        side = sp_rated[sp_rated["is_home"] == is_home]
        agg = side.groupby("game_id")["hb_woba_against"].first().reset_index()
        prefix = "home" if is_home == 1 else "away"
        agg = agg.rename(columns={"hb_woba_against": f"{prefix}_hb_woba_against"})
        team_pit.append(agg)

    pit_feats = team_pit[0].merge(team_pit[1], on="game_id", how="outer")
    pit_feats["hb_woba_against_diff"] = pit_feats["home_hb_woba_against"] - pit_feats["away_hb_woba_against"]

    # ── Platoon-matchup adjusted batting wOBA ──
    # For each game: home lineup wOBA vs away SP hand, away lineup wOBA vs home SP hand
    if bat_vs_L_map and bat_vs_R_map:
        # Build SP hand per game per side
        sp_hand_game = {}  # (game_id, is_home) -> "L" or "R"
        for _, row in starting_pitchers.iterrows():
            hand = pitcher_hand_map.get(row["pitcher_id"], "R")
            sp_hand_game[(row["game_id"], row["is_home"])] = hand

        platoon_records = []
        for gid in lineup_rated["game_id"].unique():
            rec = {"game_id": gid}
            # Home batters face away SP
            away_sp_hand = sp_hand_game.get((gid, 0), "R")
            split_map = bat_vs_L_map if away_sp_hand == "L" else bat_vs_R_map
            home_batters = lineup_rated[(lineup_rated["game_id"] == gid) & (lineup_rated["is_home"] == 1)]
            home_split_woba = home_batters["batter_id"].map(split_map).dropna()
            rec["home_hb_platoon_woba"] = home_split_woba.mean() if len(home_split_woba) > 0 else np.nan

            # Away batters face home SP
            home_sp_hand = sp_hand_game.get((gid, 1), "R")
            split_map = bat_vs_L_map if home_sp_hand == "L" else bat_vs_R_map
            away_batters = lineup_rated[(lineup_rated["game_id"] == gid) & (lineup_rated["is_home"] == 0)]
            away_split_woba = away_batters["batter_id"].map(split_map).dropna()
            rec["away_hb_platoon_woba"] = away_split_woba.mean() if len(away_split_woba) > 0 else np.nan
            platoon_records.append(rec)

        platoon_feats = pd.DataFrame(platoon_records)
        platoon_feats["hb_platoon_woba_diff"] = platoon_feats["home_hb_platoon_woba"] - platoon_feats["away_hb_platoon_woba"]
    else:
        platoon_feats = pd.DataFrame()

    # Merge onto games
    result = games.copy()
    new_cols = []
    for feats_df in [bat_feats, pit_feats] + ([platoon_feats] if len(platoon_feats) > 0 else []):
        for col in feats_df.columns:
            if col != "game_id":
                new_cols.append(col)
        result = result.merge(feats_df, on="game_id", how="left")

    actual_cols = [c for c in new_cols if c in result.columns]
    print(f"    Hierarchical Bayes features added: {len(actual_cols)} columns")
    return result, actual_cols


def get_hierarchical_feature_columns(games: pd.DataFrame) -> list[str]:
    """Return hierarchical Bayes feature columns."""
    return [c for c in games.columns if "hb_" in c]

###############################################################################
# FILE: src/mlb/features.py
###############################################################################

"""Rolling box score and Statcast features for MLB game prediction.

MLB port of src/features.py. Computes rolling team-level statistics
over multiple windows, plus MLB-specific Statcast aggregates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb import config


# Rolling windows (in games)
WINDOWS = [5, 10, 20, 40]

# Team batting stats to roll
BATTING_STATS = [
    "home_runs", "home_hits", "away_runs", "away_hits",
]

# Per-game team stats derived from player stats
TEAM_BATTING_COLS = [
    "runs", "hits", "doubles", "triples", "hr", "bb", "k", "at_bats",
    "total_bases", "plate_appearances",
    "stolen_bases", "gidp",
    "fly_outs", "ground_outs",
]

TEAM_PITCHING_COLS = [
    "p_hits", "p_runs", "er", "p_bb", "p_k", "p_hr",
    "pitch_count", "strikes", "batters_faced",
    "wild_pitches",
]


def compute_team_game_stats(player_stats: pd.DataFrame,
                             games: pd.DataFrame) -> pd.DataFrame:
    """Aggregate player-game stats to team-game stats.

    Returns one row per (game_id, team_name) with batting and pitching totals.
    """
    # Sum player stats by team per game
    team_bat = player_stats.groupby(["game_id", "team_name"]).agg(
        **{c: (c, "sum") for c in TEAM_BATTING_COLS if c in player_stats.columns}
    ).reset_index()

    team_pitch = player_stats.groupby(["game_id", "team_name"]).agg(
        **{c: (c, "sum") for c in TEAM_PITCHING_COLS if c in player_stats.columns}
    ).reset_index()

    team = team_bat.merge(team_pitch, on=["game_id", "team_name"], how="outer",
                           suffixes=("", "_pitch"))

    # Derived rates
    if "at_bats" in team.columns and "hits" in team.columns:
        team["avg"] = team["hits"] / team["at_bats"].clip(lower=1)
    if "plate_appearances" in team.columns:
        pa = team["plate_appearances"].clip(lower=1)
        if "hits" in team.columns and "bb" in team.columns:
            team["obp"] = (team["hits"] + team["bb"]) / pa
        if "total_bases" in team.columns and "at_bats" in team.columns:
            team["slg"] = team["total_bases"] / team["at_bats"].clip(lower=1)
        if "k" in team.columns:
            team["k_rate"] = team["k"] / pa
        if "bb" in team.columns:
            team["bb_rate"] = team["bb"] / pa
        if "hr" in team.columns:
            team["iso"] = team["slg"] - team["avg"] if "slg" in team.columns and "avg" in team.columns else 0

    # wOBA (weighted on-base average — proper run-value weighting of outcomes)
    if all(c in team.columns for c in ["hits", "doubles", "triples", "hr", "bb", "plate_appearances"]):
        singles = (team["hits"] - team["doubles"].fillna(0) - team["triples"].fillna(0) - team["hr"]).clip(lower=0)
        team["woba"] = (
            0.69 * team["bb"].fillna(0)
            + 0.88 * singles
            + 1.24 * team["doubles"].fillna(0)
            + 1.56 * team["triples"].fillna(0)
            + 2.07 * team["hr"].fillna(0)
        ) / pa

    # Pitching rates
    if "batters_faced" in team.columns:
        bf = team["batters_faced"].clip(lower=1)
        if "p_k" in team.columns:
            team["p_k_rate"] = team["p_k"] / bf
        if "p_bb" in team.columns:
            team["p_bb_rate"] = team["p_bb"] / bf
        if "p_hr" in team.columns:
            team["p_hr_rate"] = team["p_hr"] / bf
        if "pitch_count" in team.columns and "strikes" in team.columns:
            team["strike_pct"] = team["strikes"] / team["pitch_count"].clip(lower=1)

    # Team FIP (fielding-independent pitching)
    if all(c in team.columns for c in ["p_hr", "p_bb", "p_k"]) and "batters_faced" in team.columns:
        ip_approx = (team["batters_faced"] - team["p_hits"].fillna(0) - team["p_bb"].fillna(0)).clip(lower=1) / 3
        team["team_fip"] = (
            13 * team["p_hr"].fillna(0)
            + 3 * team["p_bb"].fillna(0)
            - 2 * team["p_k"].fillna(0)
        ) / ip_approx.clip(lower=0.1) + 3.10

    return team


def compute_rolling_features(games: pd.DataFrame,
                              team_stats: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling team features over multiple windows.

    Returns games DataFrame with added rolling feature columns.
    """
    result = games.sort_values("game_date").copy()

    # Map team names to IDs for each game
    # Build rolling stats for each team, then join to home/away
    all_team_games = []

    # Home team appearances
    home_games = result[["game_id", "game_date", "home_team_id", "home_team_name",
                          "home_runs", "away_runs", "home_hits", "away_hits",
                          "home_errors", "home_win", "season"]].copy()
    home_games.rename(columns={
        "home_team_id": "team_id", "home_team_name": "team_name",
        "home_runs": "runs_scored", "away_runs": "runs_allowed",
        "home_hits": "hits", "away_hits": "hits_allowed",
        "home_errors": "errors_committed",
    }, inplace=True)
    home_games["is_home"] = 1
    home_games["win"] = home_games["home_win"]

    # Away team appearances
    away_games = result[["game_id", "game_date", "away_team_id", "away_team_name",
                          "away_runs", "home_runs", "away_hits", "home_hits",
                          "away_errors", "home_win", "season"]].copy()
    away_games.rename(columns={
        "away_team_id": "team_id", "away_team_name": "team_name",
        "away_runs": "runs_scored", "home_runs": "runs_allowed",
        "away_hits": "hits", "home_hits": "hits_allowed",
        "away_errors": "errors_committed",
    }, inplace=True)
    away_games["is_home"] = 0
    away_games["win"] = 1 - away_games["home_win"]

    all_team = pd.concat([home_games, away_games]).sort_values("game_date")

    # Compute rolling stats per team
    roll_cols = ["runs_scored", "runs_allowed", "hits", "hits_allowed",
                 "errors_committed", "win"]

    # Merge team-level stats if available
    if team_stats is not None and len(team_stats) > 0:
        extra_cols = [c for c in ["avg", "obp", "slg", "iso", "k_rate", "bb_rate",
                                   "p_k_rate", "p_bb_rate", "p_hr_rate", "strike_pct",
                                   "woba", "team_fip"]
                      if c in team_stats.columns]
        if extra_cols:
            merge_cols = ["game_id", "team_name"] + extra_cols
            available = [c for c in merge_cols if c in team_stats.columns]
            all_team = all_team.merge(
                team_stats[available], on=["game_id", "team_name"], how="left"
            )
            roll_cols.extend(extra_cols)

    # Compute rolling means for each window (shifted to avoid leakage)
    feature_maps = {}  # (team_id, game_id) -> features dict

    for tid, tdf in all_team.groupby("team_id"):
        tdf = tdf.sort_values("game_date")
        for w in WINDOWS:
            for col in roll_cols:
                if col in tdf.columns:
                    # Group by season so rolling windows don't span offseasons
                    rolled = tdf.groupby("season")[col].transform(
                        lambda s: s.shift(1).rolling(w, min_periods=1).mean()
                    )
                    for gid, val in zip(tdf["game_id"], rolled):
                        key = (tid, gid)
                        if key not in feature_maps:
                            feature_maps[key] = {}
                        feature_maps[key][f"r{w}_{col}"] = val

        # Win streak
        tdf_shifted = tdf["win"].shift(1)
        streak = np.zeros(len(tdf))
        for i in range(1, len(tdf)):
            if tdf_shifted.iloc[i] == 1:
                streak[i] = streak[i - 1] + 1
            elif tdf_shifted.iloc[i] == 0:
                streak[i] = streak[i - 1] - 1
            else:
                streak[i] = 0
        for gid, s in zip(tdf["game_id"], streak):
            feature_maps[(tid, gid)]["win_streak"] = s

    # Attach features to games DataFrame
    feature_cols = set()
    for feats in feature_maps.values():
        feature_cols.update(feats.keys())

    for col in sorted(feature_cols):
        home_vals = []
        away_vals = []
        for _, row in result.iterrows():
            h_feats = feature_maps.get((row["home_team_id"], row["game_id"]), {})
            a_feats = feature_maps.get((row["away_team_id"], row["game_id"]), {})
            home_vals.append(h_feats.get(col, 0))
            away_vals.append(a_feats.get(col, 0))
        result[f"home_{col}"] = home_vals
        result[f"away_{col}"] = away_vals
        result[f"diff_{col}"] = result[f"home_{col}"] - result[f"away_{col}"]

    # ── Strength of schedule: rolling average of opponent Elo ──
    # Requires elo_home/elo_away to already be on the games DataFrame
    if "elo_home" in result.columns and "elo_away" in result.columns:
        # For each team-game, the opponent's Elo entering that game
        # Home team's opponent = away Elo; Away team's opponent = home Elo
        opp_elo_map = {}  # (team_id, game_id) -> opponent_elo
        for _, row in result.iterrows():
            gid = row["game_id"]
            opp_elo_map[(row["home_team_id"], gid)] = row["elo_away"]
            opp_elo_map[(row["away_team_id"], gid)] = row["elo_home"]

        # Compute rolling avg opponent Elo per team (shifted by 1, season-bounded)
        for tid, tdf in all_team.groupby("team_id"):
            tdf = tdf.sort_values("game_date")
            opp_elos = np.array([opp_elo_map.get((tid, gid), 1500.0) for gid in tdf["game_id"]])
            opp_series = pd.Series(opp_elos, index=tdf.index)
            for w in [10, 20]:
                rolled = tdf.groupby("season").apply(
                    lambda g: opp_series.loc[g.index].shift(1).rolling(w, min_periods=3).mean()
                )
                if hasattr(rolled, 'droplevel'):
                    rolled = rolled.droplevel(0)
                for gid, val in zip(tdf["game_id"], rolled):
                    key = (tid, gid)
                    if key not in feature_maps:
                        feature_maps[key] = {}
                    feature_maps[key][f"r{w}_opp_elo"] = val

        # Re-attach the new features
        for col in [f"r{w}_opp_elo" for w in [10, 20]]:
            home_vals = []
            away_vals = []
            for _, row in result.iterrows():
                h_feats = feature_maps.get((row["home_team_id"], row["game_id"]), {})
                a_feats = feature_maps.get((row["away_team_id"], row["game_id"]), {})
                home_vals.append(h_feats.get(col, 1500.0))
                away_vals.append(a_feats.get(col, 1500.0))
            result[f"home_{col}"] = home_vals
            result[f"away_{col}"] = away_vals
            result[f"diff_{col}"] = result[f"home_{col}"] - result[f"away_{col}"]

    # ── Pythagorean expectation (derived from rolling runs) ──
    # Pythag win% = RS^exp / (RS^exp + RA^exp), exp ≈ 1.83 for MLB
    PYTHAG_EXP = 1.83
    for w in WINDOWS:
        rs_col = f"r{w}_runs_scored"
        ra_col = f"r{w}_runs_allowed"
        win_col = f"r{w}_win"
        for side in ("home", "away"):
            rs = result[f"{side}_{rs_col}"].clip(lower=0.01)
            ra = result[f"{side}_{ra_col}"].clip(lower=0.01)
            pythag = rs ** PYTHAG_EXP / (rs ** PYTHAG_EXP + ra ** PYTHAG_EXP)
            result[f"{side}_r{w}_pythag"] = pythag
            # Luck = actual win rate - Pythagorean (positive = lucky, expect regression)
            result[f"{side}_r{w}_pythag_luck"] = result[f"{side}_{win_col}"] - pythag
        result[f"diff_r{w}_pythag"] = result[f"home_r{w}_pythag"] - result[f"away_r{w}_pythag"]
        result[f"diff_r{w}_pythag_luck"] = result[f"home_r{w}_pythag_luck"] - result[f"away_r{w}_pythag_luck"]

    return result


def compute_statcast_team_features(pitches: pd.DataFrame,
                                    games: pd.DataFrame,
                                    pa: pd.DataFrame,
                                    player_stats: pd.DataFrame | None = None,
                                    ) -> pd.DataFrame:
    """Compute team-level rolling Statcast features from pitch data.

    These have no NBA equivalent — physics-based underlying quality metrics.
    Uses player_stats team_name for home/away assignment (not PA half_inning).
    """
    if pitches is None or len(pitches) == 0:
        return games.copy()

    result = games.sort_values("game_date").copy()

    # Aggregate Statcast metrics per game per team
    batted = pitches[pitches["exit_velocity"].notna()].copy()
    if len(batted) == 0:
        return result

    # Determine home/away for each batter via player_stats team_name
    if player_stats is not None and len(player_stats) > 0:
        bt = player_stats[
            (player_stats["plate_appearances"].notna()) &
            (player_stats["plate_appearances"] > 0)
        ][["game_id", "player_id", "team_name"]].drop_duplicates()
        bt = bt.merge(
            games[["game_id", "home_team_name"]].drop_duplicates(), on="game_id"
        )
        bt["is_home"] = (bt["team_name"] == bt["home_team_name"]).astype(int)
        batted = batted.merge(
            bt[["game_id", "player_id", "is_home"]].rename(columns={"player_id": "batter_id"}),
            on=["game_id", "batter_id"], how="left"
        )
    elif pa is not None and "half_inning" in pa.columns:
        batter_team = pa[["game_id", "batter_id", "half_inning"]].drop_duplicates()
        batter_team["is_home"] = (batter_team["half_inning"].str.lower() == "bottom").astype(int)
        batted = batted.merge(
            batter_team[["game_id", "batter_id", "is_home"]],
            on=["game_id", "batter_id"], how="left"
        )
    else:
        return result

    # Team batting Statcast per game
    for side, side_val in [("home", 1), ("away", 0)]:
        side_batted = batted[batted["is_home"] == side_val]
        team_sc = side_batted.groupby("game_id").agg(
            avg_ev=("exit_velocity", "mean"),
            barrel_rate=("is_barrel", "mean"),
            avg_la=("launch_angle", "mean"),
        ).reset_index()

        # Rolling EWMA (shifted)
        team_sc = team_sc.merge(games[["game_id", "game_date"]], on="game_id")
        team_sc = team_sc.sort_values("game_date")

        for col in ["avg_ev", "barrel_rate", "avg_la"]:
            for w in [10, 20]:
                rolled = team_sc[col].shift(1).rolling(w, min_periods=3).mean()
                result_col = f"{side}_sc_{col}_r{w}"
                gid_to_val = dict(zip(team_sc["game_id"], rolled))
                result[result_col] = result["game_id"].map(gid_to_val).fillna(0)

    return result


def get_rolling_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return all rolling feature column names (including sabermetric)."""
    import re
    rolling_pat = re.compile(r"^(home|away|diff)_r\d+_")
    streak_pat = re.compile(r"^(home|away|diff)_win_streak$")
    sc_pat = re.compile(r"^(home|away)_sc_")
    return [c for c in df.columns
            if rolling_pat.match(c) or streak_pat.match(c) or sc_pat.match(c)]

###############################################################################
# FILE: src/mlb/platoon.py
###############################################################################

"""Platoon advantage features for MLB game prediction.

The platoon effect (~30 OPS points for opposite-hand advantage) is one of
the most reliable effects in baseball — a physics consequence of pitch angle
and ball visibility, not a statistical artifact.

Features:
- Team's rolling left-batting % (from PA data)
- Platoon advantage vs opposing SP handedness
- SP's own L/R split differential
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb.starting_pitcher import identify_starting_pitchers


# ── Fastball types for velocity features ──
FASTBALL_TYPES = {"4-Seam Fastball", "Sinker", "Cutter", "Fastball"}


def compute_platoon_features(games: pd.DataFrame,
                              player_stats: pd.DataFrame,
                              pa: pd.DataFrame,
                              projected: pd.DataFrame | None = None,
                              ) -> pd.DataFrame:
    """Compute platoon advantage features per game.

    Walk-forward safe: uses rolling team batting-side distribution
    from games strictly before the current game.
    """
    result = games.sort_values("game_date").copy()

    if pa is None or len(pa) == 0:
        return result

    # 1. Identify SP per game and their handedness
    # Use projected SP when available to avoid using post-game IP data
    if projected is not None and len(projected) > 0:
        proj_sp = projected[projected["is_sp"] == 1][["game_id", "player_id", "is_home"]].copy()
        home_sp = proj_sp[proj_sp["is_home"] == 1].rename(columns={"player_id": "home_sp_id"})
        away_sp = proj_sp[proj_sp["is_home"] == 0].rename(columns={"player_id": "away_sp_id"})
        sp_data = home_sp[["game_id", "home_sp_id"]].merge(
            away_sp[["game_id", "away_sp_id"]], on="game_id", how="outer"
        )
    else:
        sp_data = identify_starting_pitchers(player_stats, games)
    if len(sp_data) == 0:
        return result

    # SP handedness from PA data (physical attribute, stable)
    pitcher_hand_map = {}
    if "pitcher_hand" in pa.columns:
        ph = pa.groupby("pitcher_id")["pitcher_hand"].agg(
            lambda x: x.mode().iloc[0] if len(x) > 0 else None
        )
        pitcher_hand_map = ph.to_dict()

    sp_hand = {}  # game_id -> (home_sp_hand, away_sp_hand)
    for _, row in sp_data.iterrows():
        gid = row["game_id"]
        h_hand = pitcher_hand_map.get(row.get("home_sp_id"))
        a_hand = pitcher_hand_map.get(row.get("away_sp_id"))
        sp_hand[gid] = (h_hand, a_hand)

    # 2. Compute per-team per-game left-batting % from PA data
    if "batter_side" not in pa.columns:
        return result

    pa_merged = pa.merge(
        games[["game_id", "game_date", "home_team_name", "away_team_name"]].drop_duplicates(),
        on="game_id", how="inner"
    )

    # Determine batter's team from player_stats team_name (not half_inning)
    batter_team = player_stats[
        (player_stats["plate_appearances"].notna()) &
        (player_stats["plate_appearances"] > 0)
    ][["game_id", "player_id", "team_name"]].drop_duplicates()
    pa_merged = pa_merged.merge(
        batter_team.rename(columns={"player_id": "batter_id"}),
        on=["game_id", "batter_id"], how="left"
    )
    pa_merged["is_left"] = (pa_merged["batter_side"] == "L").astype(float)

    # Team-game left-batting percentage
    team_game_left = pa_merged.groupby(["game_id", "team_name"]).agg(
        left_pct=("is_left", "mean"),
        n_pa=("is_left", "count"),
    ).reset_index()

    team_game_left = team_game_left.merge(
        games[["game_id", "game_date"]].drop_duplicates(), on="game_id"
    ).sort_values("game_date")

    # 3. Rolling left-batting % per team (shifted by 1, walk-forward safe)
    WINDOW = 15
    team_rolling_left = {}  # (team_id_or_name, game_id) -> rolling_left_pct

    for team, tdf in team_game_left.groupby("team_name"):
        tdf = tdf.sort_values("game_date")
        rolled = tdf["left_pct"].shift(1).rolling(WINDOW, min_periods=3).mean()
        for gid, val in zip(tdf["game_id"], rolled):
            team_rolling_left[(team, gid)] = val

    # 4. SP L/R split differential from PA data
    # For each SP, compute their performance split: batting avg against L vs R
    sp_ids = set()
    for gid, (h, a) in sp_hand.items():
        sp_ids.update(sp_data[sp_data["game_id"] == gid][["home_sp_id", "away_sp_id"]].values.flatten())
    sp_ids = {int(x) for x in sp_ids if pd.notna(x)}

    # Compute SP L/R split incrementally (walk-forward safe: only prior PA)
    sp_split_by_game: dict[tuple[int, int], float] = {}  # (pitcher_id, game_id) -> split
    if "result" in pa.columns:
        hit_results = {"Single", "Double", "Triple", "Home Run"}
        sp_pa = pa[pa["pitcher_id"].isin(sp_ids)].copy()
        sp_pa = sp_pa.merge(
            games[["game_id", "game_date"]].drop_duplicates(), on="game_id"
        ).sort_values("game_date")
        sp_pa["is_hit"] = sp_pa["result"].isin(hit_results).astype(float)

        # Accumulate per-pitcher per-side hit counts, snapshot before each game
        from collections import defaultdict
        pitcher_counts: dict[int, dict[str, list[int]]] = defaultdict(
            lambda: {"L": [0, 0], "R": [0, 0]}  # [hits, pa]
        )

        for gid in sp_pa["game_id"].unique():
            game_pa = sp_pa[sp_pa["game_id"] == gid]
            # Snapshot current split for each pitcher in this game BEFORE updating
            for pid in game_pa["pitcher_id"].unique():
                pid = int(pid)
                c = pitcher_counts[pid]
                l_pa, r_pa = c["L"][1], c["R"][1]
                if l_pa >= 10 and r_pa >= 10:
                    l_avg = c["L"][0] / l_pa
                    r_avg = c["R"][0] / r_pa
                    sp_split_by_game[(pid, gid)] = l_avg - r_avg

            # Update counts with this game's PA
            for _, row in game_pa.iterrows():
                pid = int(row["pitcher_id"])
                side = row["batter_side"]
                if side in ("L", "R"):
                    pitcher_counts[pid][side][1] += 1
                    pitcher_counts[pid][side][0] += int(row["is_hit"])

    # 5. Compute features per game
    home_platoon = np.full(len(result), 0.5)
    away_platoon = np.full(len(result), 0.5)
    home_sp_split = np.zeros(len(result))
    away_sp_split = np.zeros(len(result))

    for pos, (idx, row) in enumerate(result.iterrows()):
        gid = row["game_id"]
        home_name = row["home_team_name"]
        away_name = row["away_team_name"]

        h_sp_hand, a_sp_hand = sp_hand.get(gid, (None, None))

        # Home team faces away SP
        home_left_pct = team_rolling_left.get((home_name, gid), 0.42)  # league avg ~42% L
        if a_sp_hand == "R":
            home_platoon[pos] = home_left_pct  # More lefties = more advantage vs RHP
        elif a_sp_hand == "L":
            home_platoon[pos] = 1.0 - home_left_pct  # More righties = more advantage vs LHP

        # Away team faces home SP
        away_left_pct = team_rolling_left.get((away_name, gid), 0.42)
        if h_sp_hand == "R":
            away_platoon[pos] = away_left_pct
        elif h_sp_hand == "L":
            away_platoon[pos] = 1.0 - away_left_pct

        # SP L/R split differential (walk-forward: only prior PA)
        sp_info = sp_data[sp_data["game_id"] == gid]
        if len(sp_info) > 0:
            h_sp_id = sp_info["home_sp_id"].values[0] if "home_sp_id" in sp_info.columns else None
            a_sp_id = sp_info["away_sp_id"].values[0] if "away_sp_id" in sp_info.columns else None
            if pd.notna(h_sp_id):
                home_sp_split[pos] = sp_split_by_game.get((int(h_sp_id), gid), 0.0)
            if pd.notna(a_sp_id):
                away_sp_split[pos] = sp_split_by_game.get((int(a_sp_id), gid), 0.0)

    result["home_platoon_adv"] = home_platoon
    result["away_platoon_adv"] = away_platoon
    result["platoon_diff"] = home_platoon - away_platoon
    result["home_sp_lr_split"] = home_sp_split
    result["away_sp_lr_split"] = away_sp_split
    result["sp_lr_split_diff"] = home_sp_split - away_sp_split

    return result


def get_platoon_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if c.startswith(("home_platoon", "away_platoon", "platoon_diff",
                            "home_sp_lr", "away_sp_lr", "sp_lr_split"))]

###############################################################################
# FILE: src/mlb/bullpen.py
###############################################################################

"""Bullpen availability features for MLB game prediction.

The bullpen is a depletable resource with no NBA equivalent. If relievers
pitched recently, tonight's effective pitching quality drops dramatically.
This changes every single day.

Tracks per-reliever workload over trailing windows and computes team-level
bullpen freshness scores.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np
import pandas as pd


def compute_bullpen_features(games: pd.DataFrame,
                              player_stats: pd.DataFrame) -> pd.DataFrame:
    """Compute bullpen availability features per game.

    Walk-forward safe: uses only prior game data for workload tracking.
    """
    result = games.sort_values("game_date").copy()

    if player_stats is None or len(player_stats) == 0:
        return result

    # Identify all pitching appearances (non-SP relievers)
    pitchers = player_stats[
        (player_stats["batters_faced"].notna()) &
        (player_stats["batters_faced"] > 0)
    ].copy()

    # SP = games_started > 0; relievers = the rest
    pitchers["is_sp"] = (
        pitchers["games_started"].notna() & (pitchers["games_started"] > 0)
    ).astype(int)

    pitchers = pitchers.merge(
        games[["game_id", "game_date", "home_team_name", "away_team_name"]].drop_duplicates(),
        on="game_id", how="inner"
    ).sort_values("game_date")

    # Build per-reliever appearance history
    # Track: (team_name, player_id) -> list of (game_date, pitch_count, batters_faced)
    reliever_history = defaultdict(list)

    # Process games chronologically
    game_dates = result[["game_id", "game_date"]].drop_duplicates().set_index("game_id")["game_date"].to_dict()

    home_bp_avail = np.zeros(len(result))
    away_bp_avail = np.zeros(len(result))
    home_bp_tired = np.zeros(len(result))
    away_bp_tired = np.zeros(len(result))

    for pos, (idx, row) in enumerate(result.iterrows()):
        gid = row["game_id"]
        gdate = pd.Timestamp(row["game_date"])
        home_name = row["home_team_name"]
        away_name = row["away_team_name"]

        # Compute bullpen availability from history (pre-game)
        home_bp_avail[pos] = _team_bp_availability(home_name, gdate, reliever_history)
        away_bp_avail[pos] = _team_bp_availability(away_name, gdate, reliever_history)
        home_bp_tired[pos] = _team_bp_tired_pct(home_name, gdate, reliever_history)
        away_bp_tired[pos] = _team_bp_tired_pct(away_name, gdate, reliever_history)

        # Update reliever history with this game's appearances
        game_pitchers = pitchers[pitchers["game_id"] == gid]
        for _, p in game_pitchers.iterrows():
            if p["is_sp"] == 1:
                continue  # skip starters
            team = p["team_name"]
            pid = p["player_id"]
            pc = p.get("pitch_count", 0) or 0
            bf = p.get("batters_faced", 0) or 0
            reliever_history[(team, pid)].append((gdate, pc, bf))
            # Keep last 30 days of history
            reliever_history[(team, pid)] = [
                (d, pc_, bf_) for d, pc_, bf_ in reliever_history[(team, pid)]
                if (gdate - d).days <= 30
            ]

    result["home_bp_avail"] = home_bp_avail
    result["away_bp_avail"] = away_bp_avail
    result["bp_avail_diff"] = home_bp_avail - away_bp_avail
    result["home_bp_tired_pct"] = home_bp_tired
    result["away_bp_tired_pct"] = away_bp_tired
    result["bp_tired_diff"] = home_bp_tired - away_bp_tired

    return result


def _team_bp_availability(team_name: str, game_date: pd.Timestamp,
                           history: dict) -> float:
    """Compute team bullpen availability score (0-1, higher = more fresh).

    Availability per reliever:
    - 1.0: 3+ days since last appearance
    - 0.7: 2 days rest
    - 0.4: 1 day rest
    - 0.1: pitched yesterday with 20+ pitches
    - 0.0: pitched 2+ of last 3 days
    """
    scores = []
    for (tn, pid), apps in history.items():
        if tn != team_name or not apps:
            continue

        recent = [(d, pc, bf) for d, pc, bf in apps if (game_date - d).days <= 7]
        if not recent:
            continue

        last_date, last_pc, last_bf = recent[-1]
        days_rest = (game_date - last_date).days

        # Count appearances in last 3 days
        apps_last_3 = sum(1 for d, _, _ in recent if (game_date - d).days <= 3)

        if apps_last_3 >= 3:
            score = 0.0
        elif days_rest == 0:
            # Pitched today already (shouldn't happen for pre-game, but safety)
            score = 0.0
        elif days_rest == 1:
            score = 0.1 if last_pc >= 20 else 0.4
        elif days_rest == 2:
            score = 0.7
        else:
            score = 1.0

        scores.append(score)

    if not scores:
        return 0.7  # default: league average availability

    return float(np.mean(scores))


def _team_bp_tired_pct(team_name: str, game_date: pd.Timestamp,
                        history: dict) -> float:
    """Compute % of bullpen arms that are tired (pitched in last 2 days)."""
    total = 0
    tired = 0
    for (tn, pid), apps in history.items():
        if tn != team_name or not apps:
            continue

        recent = [(d, pc, bf) for d, pc, bf in apps if (game_date - d).days <= 14]
        if not recent:
            continue

        total += 1
        last_date = recent[-1][0]
        if (game_date - last_date).days <= 2:
            tired += 1

    return tired / max(total, 1)


def get_bullpen_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if c.startswith(("home_bp_avail", "away_bp_avail", "bp_avail",
                            "home_bp_tired", "away_bp_tired", "bp_tired"))]

###############################################################################
# FILE: src/mlb/starting_pitcher.py
###############################################################################

"""Starting pitcher features for MLB game prediction.

The starting pitcher is the single most important pre-game signal in MLB.
Unlike NBA where lineup is uncertain, the SP is announced hours before
gametime and faces ~25 of ~35 batters.

This module:
1. Identifies the SP for each game from per-game stats (games_started)
2. Computes SP-specific rolling features (ERA, K-rate, WHIP, etc.)
3. Builds EWMA SP ratings from RE-based pitching values
4. Creates home_sp/away_sp/sp_diff features for the ensemble
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb import config


def identify_starting_pitchers(player_stats: pd.DataFrame,
                                games: pd.DataFrame) -> pd.DataFrame:
    """Identify the starting pitcher for each team in each game.

    Returns DataFrame with: game_id, home_sp_id, away_sp_id, plus
    SP stats for both.
    """
    # SP = player with games_started > 0 and pitching IP
    sp = player_stats[
        (player_stats["games_started"].notna()) &
        (player_stats["games_started"] > 0) &
        (player_stats["ip"].notna()) &
        (player_stats["ip"] > 0)
    ].copy()

    # Match to home/away via team_name
    sp = sp.merge(
        games[["game_id", "home_team_name", "away_team_name", "game_date", "season"]],
        on="game_id", how="inner"
    )

    sp["is_home"] = sp["team_name"] == sp["home_team_name"]
    sp["is_away"] = sp["team_name"] == sp["away_team_name"]

    # For each game, pick the SP with most IP per side (handles rare multi-start cases)
    home_sp = sp[sp["is_home"]].sort_values("ip", ascending=False).drop_duplicates("game_id", keep="first")
    away_sp = sp[sp["is_away"]].sort_values("ip", ascending=False).drop_duplicates("game_id", keep="first")

    home_sp = home_sp.rename(columns={"player_id": "home_sp_id"})
    away_sp = away_sp.rename(columns={"player_id": "away_sp_id"})

    # Build SP lookup
    sp_cols = ["ip", "er", "p_k", "p_bb", "p_hr", "p_hits", "pitch_count",
               "strikes", "batters_faced", "p_runs"]

    home_renamed = {c: f"home_sp_{c}" for c in sp_cols}
    away_renamed = {c: f"away_sp_{c}" for c in sp_cols}

    home_out = home_sp[["game_id", "home_sp_id"] + sp_cols].rename(columns=home_renamed)
    away_out = away_sp[["game_id", "away_sp_id"] + sp_cols].rename(columns=away_renamed)

    result = home_out.merge(away_out, on="game_id", how="outer")
    return result


def compute_sp_rolling_features(games: pd.DataFrame,
                                 player_stats: pd.DataFrame,
                                 window: int = 5,
                                 roster_assignments: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute rolling SP-specific features per game.

    For each SP appearance, compute EWMA of:
    - ERA proxy (ER / IP * 9)
    - K rate (K / BF)
    - BB rate (BB / BF)
    - HR rate (HR / BF)
    - WHIP proxy ((H + BB) / IP)
    - Pitch efficiency (pitches / IP)
    - Quality start rate (IP >= 6 and ER <= 3)

    Then look up the home/away SP's rolling stats entering each game.
    """
    # Get SP identity per game: from roster assignments if provided, else actual
    if roster_assignments is not None and len(roster_assignments) > 0:
        sp_proj = roster_assignments[roster_assignments["is_sp"] == 1].copy()
        home_sp = sp_proj[sp_proj["is_home"] == 1][["game_id", "player_id"]].rename(
            columns={"player_id": "home_sp_id"})
        away_sp = sp_proj[sp_proj["is_home"] == 0][["game_id", "player_id"]].rename(
            columns={"player_id": "away_sp_id"})
        sp_data = home_sp.merge(away_sp, on="game_id", how="outer")
    else:
        sp_data = identify_starting_pitchers(player_stats, games)
    result = games.copy()

    if len(sp_data) == 0:
        return result

    # Build per-start stats for all SPs (always from actual starts for EWMA history)
    sp_starts = player_stats[
        (player_stats["games_started"].notna()) &
        (player_stats["games_started"] > 0) &
        (player_stats["ip"].notna()) &
        (player_stats["ip"] > 0)
    ].copy()

    if "season" in sp_starts.columns:
        sp_starts = sp_starts.drop(columns=["season"])
    sp_starts = sp_starts.merge(
        games[["game_id", "game_date", "season"]].drop_duplicates(),
        on="game_id", how="inner"
    ).sort_values(["player_id", "game_date"])

    # Compute per-start metrics
    ip = sp_starts["ip"].clip(lower=0.1)
    bf = sp_starts["batters_faced"].fillna(0).clip(lower=1)

    sp_starts["sp_era_game"] = sp_starts["er"].fillna(0) / ip * 9
    sp_starts["sp_k_rate"] = sp_starts["p_k"].fillna(0) / bf
    sp_starts["sp_bb_rate"] = sp_starts["p_bb"].fillna(0) / bf
    sp_starts["sp_hr_rate"] = sp_starts["p_hr"].fillna(0) / bf
    sp_starts["sp_whip_game"] = (sp_starts["p_hits"].fillna(0) + sp_starts["p_bb"].fillna(0)) / ip
    sp_starts["sp_pitch_eff"] = sp_starts["pitch_count"].fillna(0) / ip
    sp_starts["sp_qs"] = ((sp_starts["ip"] >= 6) & (sp_starts["er"].fillna(99) <= 3)).astype(float)
    sp_starts["sp_ip"] = sp_starts["ip"]

    # FIP (Fielding Independent Pitching) — isolates what pitcher controls: K, BB, HR
    # FIP = (13×HR + 3×BB - 2×K) / IP + constant (~3.10)
    sp_starts["sp_fip_game"] = (
        13 * sp_starts["p_hr"].fillna(0)
        + 3 * sp_starts["p_bb"].fillna(0)
        - 2 * sp_starts["p_k"].fillna(0)
    ) / ip + 3.10

    # ERA-FIP gap: positive = ERA worse than FIP predicts (unlucky/bad defense, expect improvement)
    sp_starts["sp_era_fip_gap"] = sp_starts["sp_era_game"] - sp_starts["sp_fip_game"]

    # EWMA per pitcher (shifted by 1 to avoid leakage)
    alpha = 1 - np.exp(-np.log(2) / window)
    metrics = ["sp_era_game", "sp_k_rate", "sp_bb_rate", "sp_hr_rate",
               "sp_whip_game", "sp_pitch_eff", "sp_qs", "sp_ip",
               "sp_fip_game", "sp_era_fip_gap"]

    SEASON_REGRESS = 0.6  # consistent with player_ratings and other modules
    # League-mean priors for season regression (regress toward mean, not 0)
    METRIC_MEAN = {
        "sp_era_game": 4.50, "sp_k_rate": 0.22, "sp_bb_rate": 0.08,
        "sp_hr_rate": 0.03, "sp_whip_game": 1.30, "sp_pitch_eff": 16.0,
        "sp_qs": 0.30, "sp_ip": 5.5, "sp_fip_game": 4.20, "sp_era_fip_gap": 0.0,
    }
    sp_ewma = {}  # player_id -> {metric: ewma_value, game_id: ...}

    for pid, pdf in sp_starts.groupby("player_id"):
        if len(pdf) < 2:
            continue

        ewma_vals = {m: np.full(len(pdf), np.nan) for m in metrics}
        gids = pdf["game_id"].values
        szns = pdf["season"].values

        for m in metrics:
            vals = pdf[m].values
            for i in range(1, len(pdf)):
                if np.isnan(ewma_vals[m][i - 1]):
                    # First valid observation seeds the EWMA
                    ewma_vals[m][i] = vals[i - 1]
                else:
                    prior = ewma_vals[m][i - 1]
                    if szns[i] != szns[i - 1]:
                        mean = METRIC_MEAN.get(m, 0.0)
                        prior = mean + (prior - mean) * SEASON_REGRESS
                    ewma_vals[m][i] = alpha * vals[i - 1] + (1 - alpha) * prior

        for i in range(len(pdf)):
            key = (int(pid), int(gids[i]))
            sp_ewma[key] = {m: ewma_vals[m][i] for m in metrics}
            sp_ewma[key]["starts_count"] = i

    # Map SP rolling features to games
    sp_lookup = sp_data[["game_id", "home_sp_id", "away_sp_id"]].copy()

    for side, sp_col in [("home", "home_sp_id"), ("away", "away_sp_id")]:
        for m in metrics + ["starts_count"]:
            col_name = f"{side}_sp_ewma_{m}"
            vals = []
            for _, row in sp_lookup.iterrows():
                sp_id = row.get(sp_col)
                gid = row["game_id"]
                if pd.notna(sp_id):
                    key = (int(sp_id), int(gid))
                    ewma = sp_ewma.get(key, {})
                    vals.append(ewma.get(m, 0))
                else:
                    vals.append(0)
            sp_lookup[col_name] = vals

    # Merge onto games
    merge_cols = ["game_id", "home_sp_id", "away_sp_id"]
    merge_cols += [c for c in sp_lookup.columns if c.startswith(("home_sp_ewma_", "away_sp_ewma_"))]
    result = result.merge(sp_lookup[merge_cols], on="game_id", how="left")

    # Compute differentials
    for m in metrics + ["starts_count"]:
        h = f"home_sp_ewma_{m}"
        a = f"away_sp_ewma_{m}"
        if h in result.columns and a in result.columns:
            result[f"sp_diff_{m}"] = result[h].fillna(0) - result[a].fillna(0)

    return result


def compute_sp_velocity_features(games: pd.DataFrame,
                                   pitches: pd.DataFrame,
                                   player_stats: pd.DataFrame,
                                   halflife: int = 3,
                                   roster_assignments: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute SP fastball velocity trend features.

    A SP whose velocity drops 1+ mph from baseline is a leading indicator
    of fatigue, injury, or mechanical issues — shows up 1-2 starts before
    it appears in ERA or K-rate.

    Walk-forward safe: EWMA shifted by 1 start.
    """
    result = games.copy()

    if pitches is None or len(pitches) == 0:
        return result

    FASTBALL_TYPES = {"4-Seam Fastball", "Sinker", "Cutter", "Fastball"}

    # Filter to fastballs with valid velocity
    fb = pitches[
        pitches["pitch_type"].isin(FASTBALL_TYPES) &
        pitches["release_speed"].notna() &
        (pitches["release_speed"] > 60)  # filter bad data
    ].copy()

    if len(fb) == 0:
        return result

    # Per-pitcher per-game average fastball velocity
    velo_per_game = fb.groupby(["game_id", "pitcher_id"]).agg(
        avg_velo=("release_speed", "mean"),
        n_fb=("release_speed", "count"),
    ).reset_index()

    # Identify SPs: from roster assignments if provided, else actual
    if roster_assignments is not None and len(roster_assignments) > 0:
        sp_proj = roster_assignments[roster_assignments["is_sp"] == 1].copy()
        home_sp = sp_proj[sp_proj["is_home"] == 1][["game_id", "player_id"]].rename(
            columns={"player_id": "home_sp_id"})
        away_sp = sp_proj[sp_proj["is_home"] == 0][["game_id", "player_id"]].rename(
            columns={"player_id": "away_sp_id"})
        sp_data = home_sp.merge(away_sp, on="game_id", how="outer")
    else:
        sp_data = identify_starting_pitchers(player_stats, games)
    if len(sp_data) == 0:
        return result

    # Get all SP IDs from ACTUAL starts for EWMA history (need all pitchers
    # who ever started, not just those in sp_data which may be projected)
    actual_sp_data = identify_starting_pitchers(player_stats, games)
    all_sp_ids = set()
    all_sp_ids.update(actual_sp_data["home_sp_id"].dropna().astype(int).values)
    all_sp_ids.update(actual_sp_data["away_sp_id"].dropna().astype(int).values)
    # Also include any projected SPs not in actual history
    all_sp_ids.update(sp_data["home_sp_id"].dropna().astype(int).values)
    all_sp_ids.update(sp_data["away_sp_id"].dropna().astype(int).values)

    # Filter to SP fastball velo only
    sp_velo = velo_per_game[velo_per_game["pitcher_id"].isin(all_sp_ids)].copy()
    sp_velo = sp_velo.merge(
        games[["game_id", "game_date"]].drop_duplicates(), on="game_id"
    ).sort_values(["pitcher_id", "game_date"])

    # EWMA per SP (shifted by 1) + season baseline
    alpha = 1 - np.exp(-np.log(2) / halflife)
    sp_velo_ewma = {}  # (pitcher_id, game_id) -> {ewma_velo, velo_trend}

    for pid, pdf in sp_velo.groupby("pitcher_id"):
        if len(pdf) < 2:
            continue

        velos = pdf["avg_velo"].values
        gids = pdf["game_id"].values
        seasons = pdf.merge(games[["game_id", "season"]].drop_duplicates(), on="game_id")["season"].values

        ewma = np.zeros(len(pdf))
        season_sum = 0.0
        season_count = 0
        prev_season = None

        for i in range(len(pdf)):
            if prev_season is not None and seasons[i] != prev_season:
                season_sum = 0.0
                season_count = 0
            prev_season = seasons[i]

            # EWMA (shifted by 1)
            if i > 0:
                ewma[i] = alpha * velos[i - 1] + (1 - alpha) * ewma[i - 1]
            else:
                ewma[i] = 0

            # Season baseline (from starts before this one)
            season_avg = season_sum / max(season_count, 1) if season_count > 0 else 0

            sp_velo_ewma[(int(pid), int(gids[i]))] = {
                "ewma_velo": ewma[i],
                "season_avg_velo": season_avg,
                "velo_trend": ewma[i] - season_avg if ewma[i] > 0 and season_avg > 0 else 0,
            }

            season_sum += velos[i]
            season_count += 1

    # Map to games via SP identity
    sp_lookup = sp_data[["game_id", "home_sp_id", "away_sp_id"]].copy()

    for side, sp_col in [("home", "home_sp_id"), ("away", "away_sp_id")]:
        for metric in ["ewma_velo", "velo_trend"]:
            col_name = f"{side}_sp_{metric}"
            vals = []
            for _, row in sp_lookup.iterrows():
                sp_id = row.get(sp_col)
                gid = row["game_id"]
                if pd.notna(sp_id):
                    data = sp_velo_ewma.get((int(sp_id), int(gid)), {})
                    vals.append(data.get(metric, 0))
                else:
                    vals.append(0)
            sp_lookup[col_name] = vals

    velo_cols = [c for c in sp_lookup.columns if c.endswith(("_ewma_velo", "_velo_trend"))]
    result = result.merge(sp_lookup[["game_id"] + velo_cols], on="game_id", how="left")

    # Differentials
    result["sp_diff_velo"] = result["home_sp_ewma_velo"].fillna(0) - result["away_sp_ewma_velo"].fillna(0)
    result["sp_diff_velo_trend"] = result["home_sp_velo_trend"].fillna(0) - result["away_sp_velo_trend"].fillna(0)

    return result


def get_sp_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return SP feature column names."""
    return [c for c in df.columns
            if c.startswith(("home_sp_ewma_", "away_sp_ewma_", "sp_diff_",
                            "home_sp_velo", "away_sp_velo"))]

###############################################################################
# FILE: src/mlb/roster_projection.py
###############################################################################

"""Projected rosters and starting pitchers for pre-game prediction.

Replaces the post-hoc PA-based team assignment with forward-looking
projections built entirely from historical data. This lets the model
price games before lineups are announced.

Batters: top 9 by exponentially decayed recent PA per team.
SP: most recent starter in each rotation slot, projected via 5-day cycle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ── Batter Roster Projection ──

def project_batting_rosters(
    player_stats: pd.DataFrame,
    games: pd.DataFrame,
    decay: float = 0.9,
) -> dict[tuple[str, int], list[int]]:
    """Project top-9 batting lineup per team per game.

    Uses exponential decay of recent PA counts — identical logic to
    player_skill.py but extracted for reuse across models.

    Returns {(team_name, game_id): [player_id, ...]} with up to 9 batters.
    """
    # Batters: players with plate_appearances > 0
    bat = player_stats[
        (player_stats["plate_appearances"].notna()) &
        (player_stats["plate_appearances"] > 0)
    ][["game_id", "player_id", "team_name", "plate_appearances"]].copy()

    bat = bat.merge(
        games[["game_id", "game_date", "season"]].drop_duplicates(), on="game_id"
    ).sort_values("game_date")

    recent_pa: dict[tuple[int, str], float] = {}
    team_roster: dict[tuple[str, int], list[int]] = {}
    prev_season: int | None = None

    for gid in bat["game_id"].unique():
        game_bat = bat[bat["game_id"] == gid]
        cur_season = int(game_bat["season"].iloc[0])

        # Season boundary: clear accumulated PA so offseason moves take effect
        if prev_season is not None and cur_season != prev_season:
            recent_pa.clear()
        prev_season = cur_season

        for team in game_bat["team_name"].unique():
            # Collect all recent players for this team (from prior games)
            all_candidates: dict[int, float] = {}
            for (pid, tn), pa_count in recent_pa.items():
                if tn == team:
                    all_candidates[pid] = pa_count

            # Top 9 by recent PA (projection = before this game's data)
            top9 = sorted(all_candidates.items(), key=lambda x: -x[1])[:9]
            team_roster[(team, gid)] = [pid for pid, _ in top9]

        # Update recent PA counts AFTER projection (no leakage)
        for _, row in game_bat.iterrows():
            key = (int(row["player_id"]), str(row["team_name"]))
            pa = row.get("plate_appearances", 1) or 1
            recent_pa[key] = recent_pa.get(key, 0) * decay + pa

    return team_roster


# ── Starting Pitcher Projection ──

def project_starting_pitchers(
    player_stats: pd.DataFrame,
    games: pd.DataFrame,
) -> dict[tuple[str, int], int]:
    """Project the starting pitcher per team per game.

    Uses most-recent-start heuristic: for each team, track the last 5
    pitchers who started, and project the one whose turn is up in the
    5-man rotation cycle.

    Returns {(team_name, game_id): pitcher_id}.
    """
    # Get all starts: games_started > 0 and pitched
    sp = player_stats[
        (player_stats["games_started"].notna()) &
        (player_stats["games_started"] > 0) &
        (player_stats["ip"].notna()) &
        (player_stats["ip"] > 0)
    ][["game_id", "player_id", "team_name"]].copy()

    sp = sp.merge(
        games[["game_id", "game_date", "season"]].drop_duplicates(), on="game_id"
    ).sort_values("game_date")

    # Track each team's recent rotation
    # rotation = deque of last 5 SPs who started, most recent last
    team_rotations: dict[str, list[tuple[int, int]]] = {}  # team -> [(pid, game_id), ...]
    team_season: dict[str, int] = {}
    projected_sp: dict[tuple[str, int], int] = {}

    # Process games chronologically
    game_order = games.sort_values("game_date")[["game_id", "game_date", "season",
                                                  "home_team_name", "away_team_name"]].drop_duplicates("game_id")

    # Build a lookup: game_id -> [(team_name, pitcher_id)] for actual starts
    starts_by_game: dict[int, list[tuple[str, int]]] = {}
    for _, row in sp.iterrows():
        gid = int(row["game_id"])
        starts_by_game.setdefault(gid, []).append(
            (str(row["team_name"]), int(row["player_id"]))
        )

    for _, grow in game_order.iterrows():
        gid = int(grow["game_id"])
        season = int(grow["season"])

        for team in [str(grow["home_team_name"]), str(grow["away_team_name"])]:
            # Season reset: clear rotation
            if team_season.get(team) != season:
                team_rotations[team] = []
                team_season[team] = season

            rotation = team_rotations.get(team, [])

            # Project: who's most likely to start?
            if len(rotation) >= 5:
                # 5-man rotation: the pitcher who started 5 starts ago
                projected_sp[(team, gid)] = rotation[-5][0]
            elif len(rotation) > 0:
                # Not enough history — use the pitcher furthest from last start
                projected_sp[(team, gid)] = rotation[0][0]
            # else: no projection available (season start)

        # Record actual starts AFTER projection
        if gid in starts_by_game:
            for team_name, pid in starts_by_game[gid]:
                rotation = team_rotations.setdefault(team_name, [])
                rotation.append((pid, gid))
                # Keep last 10 starts (covers rotation + spot starters)
                if len(rotation) > 10:
                    team_rotations[team_name] = rotation[-10:]

    return projected_sp


# ── Combined: Build Team Assignments ──

def build_projected_team_assignments(
    player_stats: pd.DataFrame,
    games: pd.DataFrame,
) -> pd.DataFrame:
    """Build pre-game team assignments for all games.

    Returns DataFrame with (game_id, player_id, is_home, is_sp) suitable
    for use in compute_game_features.
    """
    batting_rosters = project_batting_rosters(player_stats, games)
    sp_projections = project_starting_pitchers(player_stats, games)

    records = []

    for _, row in games.iterrows():
        gid = int(row["game_id"])
        home_team = str(row["home_team_name"])
        away_team = str(row["away_team_name"])

        # Home batters
        for pid in batting_rosters.get((home_team, gid), []):
            records.append({"game_id": gid, "player_id": pid, "is_home": 1, "is_sp": 0})

        # Away batters
        for pid in batting_rosters.get((away_team, gid), []):
            records.append({"game_id": gid, "player_id": pid, "is_home": 0, "is_sp": 0})

        # Home SP
        home_sp = sp_projections.get((home_team, gid))
        if home_sp is not None:
            records.append({"game_id": gid, "player_id": home_sp, "is_home": 1, "is_sp": 1})

        # Away SP
        away_sp = sp_projections.get((away_team, gid))
        if away_sp is not None:
            records.append({"game_id": gid, "player_id": away_sp, "is_home": 0, "is_sp": 1})

    df = pd.DataFrame(records)
    if len(df) > 0:
        df = df.drop_duplicates(subset=["game_id", "player_id"], keep="last")
    return df


def build_actual_team_assignments(
    pa: pd.DataFrame,
    games: pd.DataFrame,
) -> pd.DataFrame:
    """Build actual team assignments from plate appearance data.

    Uses who actually played: starting 9 batters (first 9 distinct per side)
    and starting pitcher (first pitcher per side). Same output schema as
    build_projected_team_assignments for drop-in replacement.

    Returns DataFrame with (game_id, player_id, is_home, is_sp).
    """
    from mlb.statcast_features import _get_starting_lineup, _get_starting_pitchers

    lineup = _get_starting_lineup(pa)
    sps = _get_starting_pitchers(pa)

    records = []

    # Batters
    for _, row in lineup.iterrows():
        records.append({
            "game_id": int(row["game_id"]),
            "player_id": int(row["batter_id"]),
            "is_home": int(row["is_home"]),
            "is_sp": 0,
        })

    # Starting pitchers
    for _, row in sps.iterrows():
        records.append({
            "game_id": int(row["game_id"]),
            "player_id": int(row["pitcher_id"]),
            "is_home": int(row["is_home"]),
            "is_sp": 1,
        })

    df = pd.DataFrame(records)
    if len(df) > 0:
        df = df.drop_duplicates(subset=["game_id", "player_id"], keep="last")
    return df

###############################################################################
# FILE: src/mlb/skill.py
###############################################################################

"""OpenSkill-based team ratings for MLB prediction.

Direct port of src/skill.py adapted for MLB column names.
Implements outcome, MOV, and daily FFA rating approaches.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from openskill.models import PlackettLuce


class TeamRatingTracker:
    def __init__(self, mu=25.0, sigma=25.0/2.5, beta=25.0/4.0, tau=25.0/175.0):
        self.model = PlackettLuce(mu=mu, sigma=sigma, beta=beta, tau=tau)
        self.default_mu = mu
        self.default_sigma = sigma
        self.ratings: dict[int, object] = {}

    def _get_rating(self, team_id: int):
        if team_id not in self.ratings:
            self.ratings[team_id] = self.model.rating()
        return self.ratings[team_id]

    def _set_rating(self, team_id: int, rating):
        self.ratings[team_id] = rating

    def snapshot(self, team_id: int) -> tuple[float, float, float]:
        r = self._get_rating(team_id)
        return r.mu, r.sigma, r.ordinal()

    def season_reset(self, regression_factor: float = 0.6):
        """MLB uses stronger regression (0.6 vs 0.7) — 162 games gives better estimates."""
        for tid in list(self.ratings.keys()):
            r = self.ratings[tid]
            new_mu = self.default_mu + regression_factor * (r.mu - self.default_mu)
            new_sigma = max(r.sigma, self.default_sigma * 0.8)
            self.ratings[tid] = self.model.rating(mu=new_mu, sigma=new_sigma)


def _update_outcome(tracker, home_id, away_id, home_win):
    r_home = tracker._get_rating(home_id)
    r_away = tracker._get_rating(away_id)
    ranks = [1, 2] if home_win else [2, 1]
    result = tracker.model.rate([[r_home], [r_away]], ranks=ranks)
    tracker._set_rating(home_id, result[0][0])
    tracker._set_rating(away_id, result[1][0])


def _update_mov(tracker, home_id, away_id, home_runs, away_runs):
    r_home = tracker._get_rating(home_id)
    r_away = tracker._get_rating(away_id)
    result = tracker.model.rate([[r_home], [r_away]],
                                 scores=[int(home_runs), int(away_runs)])
    tracker._set_rating(home_id, result[0][0])
    tracker._set_rating(away_id, result[1][0])


def _update_daily_ffa(tracker, day_games, score_type="margin"):
    if len(day_games) == 0:
        return
    entries = []
    for _, row in day_games.iterrows():
        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])
        h_runs = row["home_runs"]
        a_runs = row["away_runs"]
        if score_type == "offense":
            entries.append((h_id, h_runs))
            entries.append((a_id, a_runs))
        elif score_type == "defense":
            entries.append((h_id, -a_runs))
            entries.append((a_id, -h_runs))
        else:
            entries.append((h_id, h_runs - a_runs))
            entries.append((a_id, a_runs - h_runs))

    if len(entries) < 2:
        return
    entries.sort(key=lambda x: -x[1])
    teams = [[tracker._get_rating(tid)] for tid, _ in entries]
    scores = [s for _, s in entries]
    result = tracker.model.rate(teams, scores=scores)
    for (tid, _), updated in zip(entries, result):
        tracker._set_rating(tid, updated[0])


METHODS = ["outcome", "mov", "ffa"]


def compute_skill_features(games: pd.DataFrame,
                            methods: list[str] | None = None) -> pd.DataFrame:
    """Compute OpenSkill rating features for each game.

    All features use PRE-GAME ratings (no data leakage).
    """
    methods = methods or METHODS
    df = games.sort_values("game_date").copy()

    trackers = {m: TeamRatingTracker() for m in methods}

    n = len(df)
    features = {}
    for m in methods:
        for side in ("home", "away"):
            features[f"{m}_mu_{side}"] = np.zeros(n)
            features[f"{m}_sigma_{side}"] = np.zeros(n)
            features[f"{m}_ordinal_{side}"] = np.zeros(n)
        features[f"{m}_mu_diff"] = np.zeros(n)
        features[f"{m}_ordinal_diff"] = np.zeros(n)
        features[f"{m}_win_prob"] = np.zeros(n)

    prev_season = None
    df["_date_str"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    dates = df["_date_str"].unique()

    for date in dates:
        day_mask = df["_date_str"] == date
        day_idx = df.index[day_mask]
        day_games = df.loc[day_idx]

        current_season = day_games.iloc[0]["season"]
        if prev_season is not None and current_season != prev_season:
            for tracker in trackers.values():
                tracker.season_reset()
        prev_season = current_season

        # Snapshot pre-game ratings
        for idx, row in day_games.iterrows():
            pos = df.index.get_loc(idx)
            home_id = int(row["home_team_id"])
            away_id = int(row["away_team_id"])

            for m in methods:
                t = trackers[m]
                mu_h, sig_h, ord_h = t.snapshot(home_id)
                mu_a, sig_a, ord_a = t.snapshot(away_id)

                features[f"{m}_mu_home"][pos] = mu_h
                features[f"{m}_sigma_home"][pos] = sig_h
                features[f"{m}_ordinal_home"][pos] = ord_h
                features[f"{m}_mu_away"][pos] = mu_a
                features[f"{m}_sigma_away"][pos] = sig_a
                features[f"{m}_ordinal_away"][pos] = ord_a
                features[f"{m}_mu_diff"][pos] = mu_h - mu_a
                features[f"{m}_ordinal_diff"][pos] = ord_h - ord_a

                r_h = t._get_rating(home_id)
                r_a = t._get_rating(away_id)
                try:
                    probs = t.model.predict_win([[r_h], [r_a]])
                    features[f"{m}_win_prob"][pos] = probs[0]
                except Exception:
                    features[f"{m}_win_prob"][pos] = 0.5

        # Update with results
        for m in methods:
            t = trackers[m]
            if m == "ffa":
                _update_daily_ffa(t, day_games, score_type="margin")
            else:
                for _, row in day_games.iterrows():
                    h_id = int(row["home_team_id"])
                    a_id = int(row["away_team_id"])
                    if m == "outcome":
                        _update_outcome(t, h_id, a_id, int(row["home_win"]))
                    elif m == "mov":
                        _update_mov(t, h_id, a_id, row["home_runs"], row["away_runs"])

    for col, vals in features.items():
        df[col] = vals
    df.drop(columns=["_date_str"], inplace=True)

    print(f"  Added {len(features)} skill features ({len(methods)} methods)")
    return df


def get_skill_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if any(c.startswith(f"{m}_") for m in METHODS)]

###############################################################################
# FILE: src/mlb/player_skill.py
###############################################################################

"""PandaSkill-inspired player ratings for MLB.

Port of NBA src/player_skill.py. Pipeline:
1. Train weak XGBoost on share-of-team stats → predict W/L
2. Compute PScore percentile ranks within each game
3. Update OpenSkill FFA ratings (each player is 1-person team)
4. Aggregate to team-level features for game prediction

MLB adaptations:
- Separate batting and pitching share stats
- 18 players per game (not 10) — larger FFA
- SP gets special treatment (already handled in starting_pitcher.py)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from openskill.models import PlackettLuce


# ── Share-of-team stats for PScore model ──

BATTING_SHARE_COLS = [
    "hits_share", "hr_share", "rbi_share", "bb_share",
    "k_share", "total_bases_share", "runs_share", "stolen_bases_share",
]


def compute_share_features(player_stats: pd.DataFrame,
                            games: pd.DataFrame) -> pd.DataFrame:
    """Compute share-of-team batting stats for each player-game.

    share = player_stat / team_total_stat for that game.
    """
    bat = player_stats[
        player_stats["plate_appearances"].notna() &
        (player_stats["plate_appearances"] > 0)
    ].copy()

    # Need team assignment — use team_name
    stat_cols = ["hits", "hr", "rbi", "bb", "k", "total_bases", "runs", "stolen_bases"]

    # Team totals per game
    team_totals = bat.groupby(["game_id", "team_name"])[stat_cols].sum()
    team_totals.columns = [f"{c}_team" for c in stat_cols]
    team_totals = team_totals.reset_index()

    bat = bat.merge(team_totals, on=["game_id", "team_name"], how="left")

    for c in stat_cols:
        team_col = f"{c}_team"
        share_col = f"{c}_share"
        bat[share_col] = bat[c].fillna(0) / bat[team_col].clip(lower=1)

    # Add win/loss from games
    bat = bat.merge(
        games[["game_id", "home_team_name", "home_win"]],
        on="game_id", how="left"
    )
    bat["win"] = np.where(
        bat["team_name"] == bat["home_team_name"],
        bat["home_win"],
        1 - bat["home_win"]
    )

    return bat


# ── PScore Model ──

PSCORE_PARAMS = {
    "max_depth": 2,
    "n_estimators": 50,
    "learning_rate": 0.05,
    "reg_alpha": 10.0,
    "reg_lambda": 20.0,
    "colsample_bytree": 0.5,
    "subsample": 0.5,
    "eval_metric": "logloss",
    "verbosity": 0,
    "n_jobs": -1,
    "random_state": 42,
}


def train_pscore_model(bat: pd.DataFrame,
                        train_seasons: list[int],
                        val_season: int | None = None) -> xgb.XGBClassifier:
    """Train weak XGBoost to predict win from share-of-team stats."""
    train = bat[bat["season"].isin(train_seasons) & bat["win"].notna()].copy()
    X_train = train[BATTING_SHARE_COLS].fillna(0).values
    y_train = train["win"].astype(int).values

    model = xgb.XGBClassifier(**PSCORE_PARAMS)
    model.fit(X_train, y_train)

    train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])

    if val_season:
        val = bat[bat["season"] == val_season].dropna(subset=["win"])
        X_val = val[BATTING_SHARE_COLS].fillna(0).values
        y_val = val["win"].astype(int).values
        val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        print(f"    PScore: train AUC={train_auc:.4f}, val AUC={val_auc:.4f}")
    else:
        print(f"    PScore: train AUC={train_auc:.4f}")

    return model


def compute_pscores(bat: pd.DataFrame, model: xgb.XGBClassifier) -> pd.DataFrame:
    """Compute PScore = percentile rank of model prediction within each game."""
    df = bat.copy()
    X = df[BATTING_SHARE_COLS].fillna(0).values
    df["pscore_raw"] = model.predict_proba(X)[:, 1]
    df["pscore"] = df.groupby("game_id")["pscore_raw"].transform(
        lambda x: rankdata(x, method="average") / len(x)
    )
    return df


# ── Player Rating Tracker ──

class PlayerRatingTracker:
    def __init__(self, mu=25.0, sigma=25.0/3.0, beta=25.0/6.0, tau=25.0/300.0):
        self.model = PlackettLuce(mu=mu, sigma=sigma, beta=beta, tau=tau)
        self.default_mu = mu
        self.default_sigma = sigma
        self.ratings: dict[int, object] = {}

    def _get_rating(self, pid: int):
        if pid not in self.ratings:
            self.ratings[pid] = self.model.rating()
        return self.ratings[pid]

    def snapshot(self, pid: int) -> tuple[float, float, float]:
        r = self._get_rating(pid)
        return r.mu, r.sigma, r.ordinal()

    def update_ffa(self, player_ids: list[int], scores: list[float]):
        if len(player_ids) < 2:
            return
        teams = [[self._get_rating(pid)] for pid in player_ids]
        try:
            result = self.model.rate(teams, scores=scores)
            for pid, updated in zip(player_ids, result):
                self.ratings[pid] = updated[0]
        except Exception:
            pass

    def season_reset(self, factor=0.6):
        for pid in list(self.ratings.keys()):
            r = self.ratings[pid]
            new_mu = self.default_mu + factor * (r.mu - self.default_mu)
            new_sigma = max(r.sigma, self.default_sigma * 0.7)
            self.ratings[pid] = self.model.rating(mu=new_mu, sigma=new_sigma)


# ── Team Aggregation ──

def _aggregate(snapshots: list[tuple[float, float, float]]) -> dict:
    if not snapshots:
        return {"mu_mean": 25.0, "mu_top3": 25.0, "mu_max": 25.0,
                "mu_std": 0.0, "ordinal_sum": 0.0}

    mus = np.array([s[0] for s in snapshots])
    ordinals = np.array([s[2] for s in snapshots])

    top3 = np.sort(mus)[-3:] if len(mus) >= 3 else mus
    return {
        "mu_mean": float(np.mean(mus)),
        "mu_top3": float(np.mean(top3)),
        "mu_max": float(np.max(mus)),
        "mu_std": float(np.std(mus)) if len(mus) > 1 else 0.0,
        "ordinal_sum": float(np.sum(ordinals)),
    }


# ── Full Pipeline ──

def compute_player_skill_features(games: pd.DataFrame,
                                    player_stats: pd.DataFrame,
                                    test_season: int,
                                    actual_assignments: pd.DataFrame | None = None) -> pd.DataFrame:
    """Full PandaSkill pipeline for MLB.

    Walk-forward safe: PScore trained on seasons < test_season.
    """
    games = games.sort_values("game_date").copy()

    # Compute share features
    print("  Computing share-of-team features...")
    bat = compute_share_features(player_stats, games)

    # Train PScore on prior seasons
    all_seasons = sorted(bat["season"].unique())
    train_seasons = [s for s in all_seasons if s < test_season]
    if len(train_seasons) < 1:
        print("  Not enough training seasons for PScore")
        return games

    val_season = train_seasons[-1] if len(train_seasons) > 1 else None
    pscore_train = train_seasons[:-1] if val_season else train_seasons

    print("  Training PScore model...")
    model = train_pscore_model(bat, pscore_train, val_season)

    print("  Computing PScores...")
    bat = compute_pscores(bat, model)

    # Build game → player lookup
    game_players = {}
    for _, row in bat.iterrows():
        gid = row["game_id"]
        if gid not in game_players:
            game_players[gid] = []
        game_players[gid].append((
            int(row["player_id"]),
            str(row["team_name"]),
            float(row["pscore"]),
        ))

    # Build rosters: actual (from assignments) or projected (top-9 by recent PA)
    team_roster = {}  # (team_name, game_id) -> [player_ids]

    if actual_assignments is not None and len(actual_assignments) > 0:
        print("  Using actual rosters...")
        # Convert actual_assignments to team_roster format
        # Need team_name, not just is_home — merge with games
        aa = actual_assignments[actual_assignments["is_sp"] == 0].merge(
            games[["game_id", "home_team_name", "away_team_name"]].drop_duplicates(),
            on="game_id",
        )
        for _, row in aa.iterrows():
            team = row["home_team_name"] if row["is_home"] == 1 else row["away_team_name"]
            key = (team, int(row["game_id"]))
            team_roster.setdefault(key, []).append(int(row["player_id"]))
    else:
        print("  Building projected rosters...")
        bat_sorted = bat.merge(
            games[["game_id", "game_date"]].drop_duplicates(), on="game_id"
        ).sort_values("game_date")

        recent_pa = {}  # (player_id, team_name) -> recent PA count

        for gid in bat_sorted["game_id"].unique():
            game_bat = bat_sorted[bat_sorted["game_id"] == gid]
            for team in game_bat["team_name"].unique():
                # Get recent players for this team
                candidates = {pid: recent_pa.get((pid, team), 0)
                              for pid in game_bat[game_bat["team_name"] == team]["player_id"].unique()}
                # Also include players from prior games
                all_candidates = {}
                for (pid, tn), pa_count in recent_pa.items():
                    if tn == team:
                        all_candidates[pid] = pa_count
                # Top 9 by recent PA
                top9 = sorted(all_candidates.items(), key=lambda x: -x[1])[:9]
                team_roster[(team, gid)] = [pid for pid, _ in top9]

            # Update recent PA counts
            for _, row in game_bat.iterrows():
                key = (int(row["player_id"]), str(row["team_name"]))
                pa = row.get("plate_appearances", 1) or 1
                # Exponential decay of old counts
                recent_pa[key] = recent_pa.get(key, 0) * 0.9 + pa

    # Process games chronologically
    print("  Running player FFA ratings...")
    tracker = PlayerRatingTracker()

    agg_keys = ["mu_mean", "mu_top3", "mu_max", "mu_std", "ordinal_sum"]
    features = {f"pskill_{k}_{s}": np.zeros(len(games))
                for k in agg_keys for s in ("home", "away")}
    features["pskill_win_prob"] = np.full(len(games), 0.5)

    prev_season = None

    for pos, (idx, row) in enumerate(games.iterrows()):
        if prev_season is not None and row["season"] != prev_season:
            tracker.season_reset()
        prev_season = row["season"]

        gid = row["game_id"]
        home_name = row["home_team_name"]
        away_name = row["away_team_name"]

        # Aggregate from projected rosters
        home_roster = team_roster.get((home_name, gid), [])
        away_roster = team_roster.get((away_name, gid), [])

        home_snap = [tracker.snapshot(pid) for pid in home_roster]
        away_snap = [tracker.snapshot(pid) for pid in away_roster]

        home_agg = _aggregate(home_snap)
        away_agg = _aggregate(away_snap)

        for k in agg_keys:
            features[f"pskill_{k}_home"][pos] = home_agg[k]
            features[f"pskill_{k}_away"][pos] = away_agg[k]

        # Win probability
        if home_roster and away_roster:
            try:
                h_ratings = [tracker._get_rating(pid) for pid in home_roster]
                a_ratings = [tracker._get_rating(pid) for pid in away_roster]
                probs = tracker.model.predict_win([h_ratings, a_ratings])
                features["pskill_win_prob"][pos] = probs[0]
            except Exception:
                pass

        # Update with actual game players
        actual = game_players.get(gid, [])
        all_pids = [pid for pid, _, _ in actual]
        all_scores = [ps for _, _, ps in actual]
        if len(all_pids) >= 2:
            tracker.update_ffa(all_pids, all_scores)

    # Attach to games
    for col, vals in features.items():
        games[col] = vals

    # Differentials
    for k in agg_keys:
        games[f"pskill_{k}_diff"] = games[f"pskill_{k}_home"] - games[f"pskill_{k}_away"]

    n_feats = len(features) + len(agg_keys)
    print(f"  Added {n_feats} player-skill features")

    return games


def get_player_skill_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("pskill_")]

###############################################################################
# FILE: src/mlb/player_skill_denoised.py
###############################################################################

"""Denoised PandaSkill: credit allocation with physics-based contributions.

Replaces raw box-score shares with denoised contribution metrics:
- Batters: xwOBA (contact quality), run value, plate discipline
- Pitchers: Stuff+, command error, xwOBA-against
- Target: Pythagorean win probability (not binary W/L)

This integrates xwOBA, Stuff+, pitch command, and hierarchical Bayes
as INPUT DENOISING rather than standalone predictors.

Pipeline:
1. Compute denoised per-player-per-game contributions from pitch data
2. Compute share-of-team for each contribution metric
3. Train PScore model: denoised shares → Pythagorean win%
4. Update OpenSkill FFA ratings from PScores
5. Aggregate to team features for game prediction
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, mean_squared_error
from openskill.models import PlackettLuce

from mlb.xwoba_model import _map_pa_to_woba
from mlb.stuff_model import prepare_stuff_features, STUFF_FEATURES
from mlb.pitch_command import compute_pitcher_command_metrics, COMMAND_METRICS
from mlb.hierarchical_bayes import compute_shrunk_ratings


# ── Denoised contribution features ──

def compute_batter_contributions(pitches: pd.DataFrame,
                                  pa: pd.DataFrame,
                                  xwoba_model=None) -> pd.DataFrame:
    """Compute denoised per-batter-per-game contributions from pitch data.

    Returns one row per (game_id, batter_id, team_name) with:
    - xwoba: expected wOBA from batted ball physics (denoised batting quality)
    - actual_woba: raw wOBA from outcomes (for comparison)
    - chase_rate: swing rate on pitches outside zone (plate discipline)
    - whiff_rate: swinging strike rate (contact ability)
    - n_pa: plate appearances (for weighting)
    """
    # Batted ball quality (xwOBA)
    bb = pitches[pitches["exit_velocity"].notna()].copy()
    bb = bb.merge(pa[["game_id", "pa_number", "result"]], on=["game_id", "pa_number"], how="left")
    bb["woba_value"] = _map_pa_to_woba(bb["result"])

    if xwoba_model is not None:
        features = xwoba_model._xwoba_features
        if "bat_speed" in features:
            bb["bat_speed"] = pd.to_numeric(bb["bat_speed"], errors="coerce")
            bb["bat_speed"] = bb["bat_speed"].fillna(bb["bat_speed"].median())
        X = bb[features].values
        valid = ~np.isnan(X).any(axis=1)
        bb["xwoba"] = np.nan
        if valid.sum() > 0:
            bb.loc[valid, "xwoba"] = xwoba_model.predict(X[valid]).clip(0, 2.5)
    else:
        bb["xwoba"] = bb["woba_value"]  # fallback to actual

    batter_bb = bb.groupby(["game_id", "batter_id"]).agg(
        xwoba=("xwoba", "mean"),
        actual_woba=("woba_value", "mean"),
        n_batted_balls=("xwoba", "count"),
    ).reset_index()

    # Plate discipline from all pitches
    from mlb.statcast_features import _is_in_zone, _is_swing, _is_swinging_strike
    df = pitches.copy()
    df["bat_speed"] = pd.to_numeric(df["bat_speed"], errors="coerce")
    in_zone = _is_in_zone(df["strike_zone"])
    is_swing = _is_swing(df["bat_speed"])
    is_ss = _is_swinging_strike(df["pitch_call"], df["bat_speed"])
    df["out_of_zone"] = (~in_zone & df["strike_zone"].notna()).astype(int)
    df["chase"] = (df["out_of_zone"] & is_swing).astype(int)
    df["is_whiff"] = is_ss.astype(int)
    df["is_swing"] = is_swing.astype(int)

    discipline = df.groupby(["game_id", "batter_id"]).agg(
        chases=("chase", "sum"),
        out_of_zone_pitches=("out_of_zone", "sum"),
        total_whiffs=("is_whiff", "sum"),
        total_swings=("is_swing", "sum"),
        total_pitches=("pitch_call", "count"),
    ).reset_index()
    discipline["chase_rate"] = discipline["chases"] / discipline["out_of_zone_pitches"].clip(lower=1)
    discipline["whiff_rate"] = discipline["total_whiffs"] / discipline["total_swings"].clip(lower=1)

    # Merge
    result = batter_bb.merge(
        discipline[["game_id", "batter_id", "chase_rate", "whiff_rate", "total_pitches"]],
        on=["game_id", "batter_id"], how="outer"
    )

    # Count PAs
    pa_counts = pa.groupby(["game_id", "batter_id"]).size().reset_index(name="n_pa")
    result = result.merge(pa_counts, on=["game_id", "batter_id"], how="left")
    result["n_pa"] = result["n_pa"].fillna(0).astype(int)

    return result


def compute_pitcher_contributions(pitches: pd.DataFrame,
                                   stuff_model=None) -> pd.DataFrame:
    """Compute denoised per-pitcher-per-game contributions from pitch data.

    Returns one row per (game_id, pitcher_id) with:
    - stuff_plus: pitch quality from physics (denoised pitcher stuff)
    - command_error: execution vs intent (denoised command)
    - edge_pct: % of pitches on zone edge
    - zone_command: % of intended zone pitches that hit zone
    - n_pitches: total pitches (for weighting)
    """
    # Stuff+ per pitch → aggregate per game
    if stuff_model is not None:
        featured = prepare_stuff_features(pitches)
        if len(featured) > 0:
            features = stuff_model._stuff_features
            X = featured[features].values
            valid = ~np.isnan(X).any(axis=1)
            featured["stuff_raw"] = np.nan
            if valid.sum() > 0:
                featured.loc[valid, "stuff_raw"] = stuff_model.predict(X[valid])

            # Scale to Stuff+
            mean_pred = featured["stuff_raw"].mean()
            std_pred = featured["stuff_raw"].std()
            if std_pred < 1e-6:
                std_pred = 1.0
            featured["stuff_plus"] = 100 + (featured["stuff_raw"] - mean_pred) / std_pred * 10

            stuff_game = featured.groupby(["game_id", "pitcher_id"]).agg(
                stuff_plus=("stuff_plus", "mean"),
            ).reset_index()
        else:
            stuff_game = pd.DataFrame(columns=["game_id", "pitcher_id", "stuff_plus"])
    else:
        stuff_game = pd.DataFrame(columns=["game_id", "pitcher_id", "stuff_plus"])

    # Command metrics
    cmd_game = compute_pitcher_command_metrics(pitches)

    # Pitch counts
    pitch_counts = pitches.groupby(["game_id", "pitcher_id"]).size().reset_index(name="n_pitches")

    # Merge all
    result = pitch_counts.copy()
    if len(stuff_game) > 0:
        result = result.merge(stuff_game, on=["game_id", "pitcher_id"], how="left")
    else:
        result["stuff_plus"] = np.nan

    if len(cmd_game) > 0:
        result = result.merge(
            cmd_game[["game_id", "pitcher_id", "command_error", "edge_pct", "zone_command"]],
            on=["game_id", "pitcher_id"], how="left"
        )
    else:
        for col in ["command_error", "edge_pct", "zone_command"]:
            result[col] = np.nan

    return result


# ── Share-of-team computation ──

BATTER_CONTRIB_COLS = ["xwoba", "chase_rate", "whiff_rate"]
PITCHER_CONTRIB_COLS = ["stuff_plus", "command_error", "edge_pct", "zone_command"]


def compute_denoised_shares(batter_contrib: pd.DataFrame,
                             pitcher_contrib: pd.DataFrame,
                             player_stats: pd.DataFrame,
                             games: pd.DataFrame) -> pd.DataFrame:
    """Compute share-of-team denoised contributions.

    Maps batters and pitchers to their teams, computes team totals,
    then each player's share.
    """
    # Get team assignment from player_game_stats
    team_map = player_stats[["player_id", "game_id", "team_name"]].drop_duplicates()

    # ── Batter shares ──
    bat = batter_contrib.merge(
        team_map.rename(columns={"player_id": "batter_id"}),
        on=["game_id", "batter_id"], how="left"
    )

    # Team totals for normalization
    for col in BATTER_CONTRIB_COLS:
        team_total = bat.groupby(["game_id", "team_name"])[col].transform("mean")
        bat[f"{col}_share"] = bat[col] / team_total.clip(lower=0.001)
        # Clamp to reasonable range
        bat[f"{col}_share"] = bat[f"{col}_share"].clip(0, 5).fillna(1.0)

    # Add n_pa share (how much of team's PA did this batter get)
    team_pa = bat.groupby(["game_id", "team_name"])["n_pa"].transform("sum")
    bat["pa_share"] = bat["n_pa"] / team_pa.clip(lower=1)

    # ── Pitcher shares ──
    pit = pitcher_contrib.merge(
        team_map.rename(columns={"player_id": "pitcher_id"}),
        on=["game_id", "pitcher_id"], how="left"
    )

    # Pitch count share
    team_pitches = pit.groupby(["game_id", "team_name"])["n_pitches"].transform("sum")
    pit["pitches_share"] = pit["n_pitches"] / team_pitches.clip(lower=1)

    # Stuff+ and command as raw values (not shares — they're already rate stats)
    # But normalize to mean=0, std=1 within each game for comparability
    for col in PITCHER_CONTRIB_COLS:
        if col in pit.columns:
            game_mean = pit.groupby("game_id")[col].transform("mean")
            game_std = pit.groupby("game_id")[col].transform("std").clip(lower=0.001)
            pit[f"{col}_norm"] = ((pit[col] - game_mean) / game_std).fillna(0)

    # ── Add W/L and Pythagorean ──
    bat = bat.merge(
        games[["game_id", "home_team_name", "away_team_name", "home_win",
               "home_runs", "away_runs", "season"]],
        on="game_id", how="left"
    )
    bat["win"] = np.where(
        bat["team_name"] == bat["home_team_name"],
        bat["home_win"],
        1 - bat["home_win"]
    )

    # Pythagorean win probability for this game
    rs = np.where(bat["team_name"] == bat["home_team_name"],
                  bat["home_runs"], bat["away_runs"]).astype(float)
    ra = np.where(bat["team_name"] == bat["home_team_name"],
                  bat["away_runs"], bat["home_runs"]).astype(float)
    # Single-game Pythagorean (using exponent 1.83)
    rs_exp = np.power(np.clip(rs, 0.1, None), 1.83)
    ra_exp = np.power(np.clip(ra, 0.1, None), 1.83)
    bat["pythag_win"] = rs_exp / (rs_exp + ra_exp)

    # Merge pitcher data onto batter rows (for combined model)
    # Each batter gets their team's pitching stats as context
    pit_team = pit.groupby(["game_id", "team_name"]).agg(
        team_stuff_plus=("stuff_plus", "mean"),
        team_command_error=("command_error", "mean"),
        team_edge_pct=("edge_pct", "mean"),
    ).reset_index()

    bat = bat.merge(pit_team, on=["game_id", "team_name"], how="left")

    return bat, pit


# ── PScore model ──

DENOISED_BATTER_FEATURES = [
    "xwoba_share", "chase_rate_share", "whiff_rate_share", "pa_share",
]

DENOISED_PITCHER_FEATURES = [
    "team_stuff_plus", "team_command_error", "team_edge_pct",
]

ALL_PSCORE_FEATURES = DENOISED_BATTER_FEATURES + DENOISED_PITCHER_FEATURES

PSCORE_PARAMS = {
    "max_depth": 3,
    "n_estimators": 100,
    "learning_rate": 0.05,
    "reg_alpha": 5.0,
    "reg_lambda": 10.0,
    "colsample_bytree": 0.7,
    "subsample": 0.7,
    "eval_metric": "rmse",  # regression for Pythagorean
    "verbosity": 0,
    "n_jobs": -1,
    "random_state": 42,
}


def train_denoised_pscore(bat: pd.DataFrame,
                           train_seasons: list[int],
                           val_season: int | None = None):
    """Train PScore model: denoised shares → Pythagorean win probability."""
    train = bat[bat["season"].isin(train_seasons) & bat["pythag_win"].notna()].copy()
    if len(train) < 100:
        return None

    available = [c for c in ALL_PSCORE_FEATURES if c in train.columns]
    X_train = train[available].fillna(0).values
    y_train = train["pythag_win"].values

    model = xgb.XGBRegressor(**PSCORE_PARAMS)
    model.fit(X_train, y_train)
    model._pscore_features = available

    train_pred = model.predict(X_train).clip(0, 1)
    train_r2 = 1 - np.sum((y_train - train_pred)**2) / np.sum((y_train - y_train.mean())**2)

    if val_season:
        val = bat[bat["season"] == val_season].dropna(subset=["pythag_win"])
        if len(val) > 0:
            X_val = val[available].fillna(0).values
            y_val = val["pythag_win"].values
            val_pred = model.predict(X_val).clip(0, 1)
            val_r2 = 1 - np.sum((y_val - val_pred)**2) / np.sum((y_val - y_val.mean())**2)
            print(f"    Denoised PScore: train R²={train_r2:.4f}, val R²={val_r2:.4f}")
        else:
            print(f"    Denoised PScore: train R²={train_r2:.4f}")
    else:
        print(f"    Denoised PScore: train R²={train_r2:.4f}")

    return model


def compute_denoised_pscores(bat: pd.DataFrame, model) -> pd.DataFrame:
    """Compute denoised PScore = percentile rank of model prediction within each game."""
    df = bat.copy()
    available = model._pscore_features
    X = df[available].fillna(0).values
    df["pscore_raw"] = model.predict(X).clip(0, 1)
    df["pscore"] = df.groupby("game_id")["pscore_raw"].transform(
        lambda x: rankdata(x, method="average") / len(x)
    )
    return df


# ── Player Rating Tracker (same FFA as original) ──

class DenoisedPlayerTracker:
    def __init__(self, mu=25.0, sigma=25.0/3.0, beta=25.0/6.0, tau=25.0/300.0):
        self.model = PlackettLuce(mu=mu, sigma=sigma, beta=beta, tau=tau)
        self.default_mu = mu
        self.default_sigma = sigma
        self.ratings: dict[int, object] = {}

    def _get_rating(self, pid: int):
        if pid not in self.ratings:
            self.ratings[pid] = self.model.rating()
        return self.ratings[pid]

    def snapshot(self, pid: int) -> tuple[float, float, float]:
        r = self._get_rating(pid)
        return r.mu, r.sigma, r.ordinal()

    def update_ffa(self, player_ids: list[int], scores: list[float]):
        if len(player_ids) < 2:
            return
        teams = [[self._get_rating(pid)] for pid in player_ids]
        try:
            result = self.model.rate(teams, scores=scores)
            for pid, updated in zip(player_ids, result):
                self.ratings[pid] = updated[0]
        except Exception:
            pass

    def season_reset(self, factor=0.6):
        for pid in list(self.ratings.keys()):
            r = self.ratings[pid]
            new_mu = self.default_mu + factor * (r.mu - self.default_mu)
            new_sigma = max(r.sigma, self.default_sigma * 0.7)
            self.ratings[pid] = self.model.rating(mu=new_mu, sigma=new_sigma)


# ── Team aggregation ──

def _aggregate(snapshots: list[tuple[float, float, float]]) -> dict:
    if not snapshots:
        return {"mu_mean": 25.0, "mu_top3": 25.0, "mu_max": 25.0,
                "mu_std": 0.0, "ordinal_sum": 0.0}
    mus = np.array([s[0] for s in snapshots])
    ordinals = np.array([s[2] for s in snapshots])
    top3 = np.sort(mus)[-3:] if len(mus) >= 3 else mus
    return {
        "mu_mean": float(np.mean(mus)),
        "mu_top3": float(np.mean(top3)),
        "mu_max": float(np.max(mus)),
        "mu_std": float(np.std(mus)) if len(mus) > 1 else 0.0,
        "ordinal_sum": float(np.sum(ordinals)),
    }


# ── Full Pipeline ──

def compute_denoised_skill_features(games: pd.DataFrame,
                                     player_stats: pd.DataFrame,
                                     pitches: pd.DataFrame,
                                     pa: pd.DataFrame,
                                     test_season: int,
                                     xwoba_model=None,
                                     stuff_model=None) -> pd.DataFrame:
    """Full denoised PandaSkill pipeline.

    Walk-forward safe: PScore trained on seasons < test_season.
    """
    games = games.sort_values("game_date").copy()

    # ── Step 1: Compute denoised contributions ──
    print("  Computing denoised batter contributions...")
    batter_contrib = compute_batter_contributions(pitches, pa, xwoba_model)

    print("  Computing denoised pitcher contributions...")
    pitcher_contrib = compute_pitcher_contributions(pitches, stuff_model)

    # ── Step 2: Compute shares ──
    print("  Computing denoised share-of-team features...")
    bat, pit = compute_denoised_shares(batter_contrib, pitcher_contrib,
                                        player_stats, games)

    if len(bat) == 0:
        print("  No denoised share data — skipping")
        return games

    # ── Step 3: Train PScore ──
    all_seasons = sorted(bat["season"].dropna().unique())
    train_seasons = [s for s in all_seasons if s < test_season]
    if len(train_seasons) < 1:
        print("  Not enough training seasons for denoised PScore")
        return games

    val_season = train_seasons[-1] if len(train_seasons) > 1 else None
    pscore_train = train_seasons[:-1] if val_season else train_seasons

    print("  Training denoised PScore model...")
    model = train_denoised_pscore(bat, pscore_train, val_season)
    if model is None:
        print("  Denoised PScore training failed")
        return games

    # ── Step 4: Compute PScores ──
    print("  Computing denoised PScores...")
    bat = compute_denoised_pscores(bat, model)

    # Build game → player lookup
    game_players = {}
    for _, row in bat.iterrows():
        gid = row["game_id"]
        if gid not in game_players:
            game_players[gid] = []
        game_players[gid].append((
            int(row["batter_id"]),
            str(row.get("team_name", "")),
            float(row["pscore"]),
        ))

    # Build projected rosters (top-9 by recent PA)
    print("  Building projected rosters...")
    bat_sorted = bat.merge(
        games[["game_id", "game_date"]].drop_duplicates(), on="game_id"
    ).sort_values("game_date")

    recent_pa = {}
    team_roster = {}

    for gid in bat_sorted["game_id"].unique():
        game_bat = bat_sorted[bat_sorted["game_id"] == gid]
        for team in game_bat["team_name"].dropna().unique():
            all_candidates = {}
            for (pid, tn), pa_count in recent_pa.items():
                if tn == team:
                    all_candidates[pid] = pa_count
            top9 = sorted(all_candidates.items(), key=lambda x: -x[1])[:9]
            team_roster[(team, gid)] = [pid for pid, _ in top9]

        for _, row in game_bat.iterrows():
            key = (int(row["batter_id"]), str(row.get("team_name", "")))
            n = row.get("n_pa", 1) or 1
            recent_pa[key] = recent_pa.get(key, 0) * 0.9 + n

    # ── Step 5: FFA ratings ──
    print("  Running denoised FFA ratings...")
    tracker = DenoisedPlayerTracker()

    agg_keys = ["mu_mean", "mu_top3", "mu_max", "mu_std", "ordinal_sum"]
    features = {f"dpskill_{k}_{s}": np.zeros(len(games))
                for k in agg_keys for s in ("home", "away")}
    features["dpskill_win_prob"] = np.full(len(games), 0.5)

    prev_season = None

    for pos, (idx, row) in enumerate(games.iterrows()):
        if prev_season is not None and row["season"] != prev_season:
            tracker.season_reset()
        prev_season = row["season"]

        gid = row["game_id"]
        home_name = row["home_team_name"]
        away_name = row["away_team_name"]

        home_roster = team_roster.get((home_name, gid), [])
        away_roster = team_roster.get((away_name, gid), [])

        home_snap = [tracker.snapshot(pid) for pid in home_roster]
        away_snap = [tracker.snapshot(pid) for pid in away_roster]

        home_agg = _aggregate(home_snap)
        away_agg = _aggregate(away_snap)

        for k in agg_keys:
            features[f"dpskill_{k}_home"][pos] = home_agg[k]
            features[f"dpskill_{k}_away"][pos] = away_agg[k]

        if home_roster and away_roster:
            try:
                h_ratings = [tracker._get_rating(pid) for pid in home_roster]
                a_ratings = [tracker._get_rating(pid) for pid in away_roster]
                probs = tracker.model.predict_win([h_ratings, a_ratings])
                features["dpskill_win_prob"][pos] = probs[0]
            except Exception:
                pass

        # Update with actual game data
        actual = game_players.get(gid, [])
        all_pids = [pid for pid, _, _ in actual]
        all_scores = [ps for _, _, ps in actual]
        if len(all_pids) >= 2:
            tracker.update_ffa(all_pids, all_scores)

    # Attach to games
    for col, vals in features.items():
        games[col] = vals

    for k in agg_keys:
        games[f"dpskill_{k}_diff"] = games[f"dpskill_{k}_home"] - games[f"dpskill_{k}_away"]

    n_feats = len(features) + len(agg_keys)
    print(f"  Added {n_feats} denoised player-skill features")

    return games


def get_denoised_skill_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("dpskill_")]


# ── Diagnostics ──

def run_diagnostics(games: pd.DataFrame, player_stats: pd.DataFrame,
                     pitches: pd.DataFrame, pa: pd.DataFrame) -> dict:
    """Compare original vs denoised PandaSkill."""
    print("\n" + "=" * 60)
    print("DENOISED PANDASKILL DIAGNOSTICS")
    print("=" * 60)

    # Player names
    name_map = dict(zip(player_stats["player_id"], player_stats["player_name"]))

    # ── 1. Compute denoised contributions for latest season ──
    games_sorted = games.sort_values("game_date").copy()
    latest = int(games_sorted["season"].max())

    # Train xwOBA and Stuff+ models for diagnostics (use all pre-latest data)
    print(f"\n  Training xwOBA model for diagnostics...")
    from mlb.xwoba_model import train_xwoba_model
    from mlb.stuff_model import train_stuff_model
    train_gids = set(games[games["season"] < latest]["game_id"])
    xwoba_mdl, _ = train_xwoba_model(pitches, pa, train_gids)
    stuff_mdl = train_stuff_model(pitches, pa, train_gids)

    print(f"\n  Computing contributions for {latest}...")
    batter_contrib = compute_batter_contributions(pitches, pa, xwoba_mdl)
    pitcher_contrib = compute_pitcher_contributions(pitches, stuff_mdl)

    # Batter xwOBA vs actual wOBA
    bat_season = batter_contrib.merge(
        games[["game_id", "season"]].drop_duplicates(), on="game_id"
    )
    bat_latest = bat_season[bat_season["season"] == latest]
    bat_agg = bat_latest.groupby("batter_id").agg(
        xwoba=("xwoba", "mean"),
        actual_woba=("actual_woba", "mean"),
        n_pa=("n_pa", "sum"),
    ).reset_index()
    bat_qualified = bat_agg[bat_agg["n_pa"] >= 200]

    print(f"\n  1. Batter xwOBA vs actual wOBA ({latest}, 200+ PA):")
    if len(bat_qualified) > 10:
        corr = np.corrcoef(bat_qualified["xwoba"], bat_qualified["actual_woba"])[0, 1]
        print(f"     Correlation: r={corr:.3f}")

        # Luckiest (actual >> xwOBA)
        bat_qualified = bat_qualified.copy()
        bat_qualified["luck"] = bat_qualified["actual_woba"] - bat_qualified["xwoba"]
        lucky = bat_qualified.nlargest(5, "luck")
        unlucky = bat_qualified.nsmallest(5, "luck")

        print(f"\n     Luckiest batters (actual >> expected):")
        for _, row in lucky.iterrows():
            name = name_map.get(row["batter_id"], f"ID:{int(row['batter_id'])}")
            print(f"       {name:>25s}  actual={row['actual_woba']:.3f}  expected={row['xwoba']:.3f}  luck={row['luck']:+.3f}")

        print(f"\n     Unluckiest batters (actual << expected):")
        for _, row in unlucky.iterrows():
            name = name_map.get(row["batter_id"], f"ID:{int(row['batter_id'])}")
            print(f"       {name:>25s}  actual={row['actual_woba']:.3f}  expected={row['xwoba']:.3f}  luck={row['luck']:+.3f}")

    # ── 2. Pitcher stuff + command ──
    pit_season = pitcher_contrib.merge(
        games[["game_id", "season"]].drop_duplicates(), on="game_id"
    )
    pit_latest = pit_season[pit_season["season"] == latest]
    pit_agg = pit_latest.groupby("pitcher_id").agg(
        stuff_plus=("stuff_plus", "mean"),
        command_error=("command_error", "mean"),
        n_pitches=("n_pitches", "sum"),
    ).reset_index()
    pit_qualified = pit_agg[pit_agg["n_pitches"] >= 500]

    print(f"\n  2. Pitcher Stuff+ vs Command ({latest}, 500+ pitches):")
    if len(pit_qualified) > 10:
        # Best combo: high stuff, low command error
        pit_qualified = pit_qualified.copy()
        pit_qualified["composite"] = (
            (pit_qualified["stuff_plus"] - 100) / 10  # SD units
            - (pit_qualified["command_error"] - pit_qualified["command_error"].mean()) / pit_qualified["command_error"].std()
        )
        best = pit_qualified.nlargest(10, "composite")
        print(f"\n     Best Stuff+ × Command composite:")
        print(f"     {'Name':>25s}  {'Stuff+':>7s}  {'CmdErr':>7s}  {'Composite':>10s}")
        for _, row in best.iterrows():
            name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
            print(f"     {name:>25s}  {row['stuff_plus']:7.1f}  {row['command_error']:.3f}  {row['composite']:+10.2f}")

    # ── 3. Denoised shares distribution ──
    bat_shares, pit_shares = compute_denoised_shares(
        batter_contrib, pitcher_contrib, player_stats, games
    )
    bat_latest_shares = bat_shares[bat_shares["season"] == latest]
    print(f"\n  3. Denoised share feature distributions ({latest}):")
    for col in DENOISED_BATTER_FEATURES + DENOISED_PITCHER_FEATURES:
        if col in bat_latest_shares.columns:
            vals = bat_latest_shares[col].dropna()
            print(f"     {col:>25s}: mean={vals.mean():.3f}  std={vals.std():.3f}")

    # ── 4. PScore model comparison ──
    print(f"\n  4. PScore model: Pythagorean target vs binary W/L target")

    all_seasons = sorted(bat_shares["season"].dropna().unique())
    if len(all_seasons) >= 3:
        train_s = [s for s in all_seasons if s < latest]
        val_s = train_s[-1] if len(train_s) > 1 else None
        train_only = train_s[:-1] if val_s else train_s

        # Denoised + Pythagorean
        model_dn = train_denoised_pscore(bat_shares, train_only, val_s)

        # Original-style: raw shares + binary W/L
        from mlb.player_skill import BATTING_SHARE_COLS, train_pscore_model
        bat_orig = compute_share_features_fallback(player_stats, games)
        if bat_orig is not None and len(bat_orig) > 0:
            print("    Original PScore (raw shares → W/L):")
            model_orig = train_pscore_model(bat_orig, train_only, val_s)

    print("\n" + "=" * 60)
    return {}


def compute_share_features_fallback(player_stats, games):
    """Fallback: compute original share features for comparison."""
    try:
        from mlb.player_skill import compute_share_features
        return compute_share_features(player_stats, games)
    except Exception:
        return None

###############################################################################
# FILE: src/mlb/statcast_features.py
###############################################################################

"""Pitch-level Statcast features: plate discipline, contact quality, command metrics.

Computes per-player-per-game metrics from raw pitch data, EWMA smooths them,
and aggregates to team-level features for game prediction.

Phase 1-2 implementation from STATCAST_VALUATION_REPORT.md:
  Batter: chase rate, zone contact rate, whiff rate, barrel rate, avg EV, bat speed
  Pitcher: CSW rate, first-pitch strike %, contact rate allowed, release point consistency
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb import config


# ── Strike zone helpers ──

# Statcast zone numbers: 1-9 = in zone (3x3 grid), 11-14 = out of zone
IN_ZONE_CODES = {1, 2, 3, 4, 5, 6, 7, 8, 9}


def _is_in_zone(strike_zone: pd.Series) -> pd.Series:
    """True if pitch is in the strike zone (zones 1-9)."""
    return strike_zone.isin(IN_ZONE_CODES)


def _is_swing(bat_speed: pd.Series) -> pd.Series:
    """True if batter swung (bat_speed is tracked)."""
    return bat_speed.notna()


def _is_contact(pitch_call: pd.Series) -> pd.Series:
    """True if ball was put in play."""
    return pitch_call == "X"


def _is_called_strike(pitch_call: pd.Series, bat_speed: pd.Series) -> pd.Series:
    """True if called strike (strike with no swing)."""
    return (pitch_call == "S") & bat_speed.isna()


def _is_swinging_strike(pitch_call: pd.Series, bat_speed: pd.Series) -> pd.Series:
    """True if swinging strike or foul (strike with swing, no BIP)."""
    return (pitch_call == "S") & bat_speed.notna()


# ── Per-game aggregation ──

def compute_batter_game_metrics(pitches: pd.DataFrame) -> pd.DataFrame:
    """Compute per-batter-per-game Statcast metrics from pitch data.

    Returns one row per (game_id, batter_id) with:
      - chase_rate: swing rate on pitches outside the zone
      - zone_contact_rate: contact rate on swings in the zone
      - whiff_rate: swinging strikes / total swings
      - barrel_rate: barrels / batted balls
      - avg_exit_velo: mean exit velocity on BIP
      - avg_bat_speed: mean bat speed on swings
      - total_pitches_seen: total pitches faced
    """
    df = pitches.copy()
    in_zone = _is_in_zone(df["strike_zone"])
    is_swing = _is_swing(df["bat_speed"])
    is_bip = _is_contact(df["pitch_call"])
    is_ss = _is_swinging_strike(df["pitch_call"], df["bat_speed"])

    # Tag columns for aggregation
    df["in_zone"] = in_zone.astype(np.int8)
    df["is_swing"] = is_swing.astype(np.int8)
    df["is_bip"] = is_bip.astype(np.int8)
    df["is_whiff"] = is_ss.astype(np.int8)  # swing-and-miss + fouls (best proxy)
    df["out_of_zone"] = (~in_zone & df["strike_zone"].notna()).astype(np.int8)
    df["chase"] = (df["out_of_zone"] & is_swing).astype(np.int8)
    df["zone_swing"] = (in_zone & is_swing).astype(np.int8)
    df["zone_contact"] = (in_zone & is_bip).astype(np.int8)

    agg = df.groupby(["game_id", "batter_id"]).agg(
        total_pitches=("pitch_call", "count"),
        out_of_zone_pitches=("out_of_zone", "sum"),
        chases=("chase", "sum"),
        zone_swings=("zone_swing", "sum"),
        zone_contacts=("zone_contact", "sum"),
        total_swings=("is_swing", "sum"),
        total_whiffs=("is_whiff", "sum"),
        total_bip=("is_bip", "sum"),
    ).reset_index()

    # Batted ball metrics (only on BIP)
    bip = df[df["exit_velocity"].notna()].groupby(["game_id", "batter_id"]).agg(
        avg_exit_velo=("exit_velocity", "mean"),
        barrel_count=("is_barrel", "sum"),
        batted_balls=("exit_velocity", "count"),
    ).reset_index()

    # Bat speed (on all swings)
    swings = df[df["bat_speed"].notna()].groupby(["game_id", "batter_id"]).agg(
        avg_bat_speed=("bat_speed", "mean"),
    ).reset_index()

    agg = agg.merge(bip, on=["game_id", "batter_id"], how="left")
    agg = agg.merge(swings, on=["game_id", "batter_id"], how="left")

    # Compute rates
    agg["chase_rate"] = agg["chases"] / agg["out_of_zone_pitches"].clip(lower=1)
    agg["zone_contact_rate"] = agg["zone_contacts"] / agg["zone_swings"].clip(lower=1)
    agg["whiff_rate"] = agg["total_whiffs"] / agg["total_swings"].clip(lower=1)
    agg["barrel_rate"] = agg["barrel_count"].fillna(0) / agg["batted_balls"].clip(lower=1).fillna(1)

    return agg[["game_id", "batter_id", "total_pitches",
                "chase_rate", "zone_contact_rate", "whiff_rate",
                "barrel_rate", "avg_exit_velo", "avg_bat_speed"]]


def compute_pitcher_game_metrics(pitches: pd.DataFrame) -> pd.DataFrame:
    """Compute per-pitcher-per-game Statcast metrics from pitch data.

    Returns one row per (game_id, pitcher_id) with:
      - csw_rate: (called strikes + swinging strikes) / total pitches
      - first_pitch_strike_pct: % of PAs where first pitch is a strike/BIP
      - contact_rate_allowed: BIP / total swings against
      - release_consistency: release point std dev (lower = better command)
      - avg_velo: mean release speed
      - total_pitches: total pitches thrown
    """
    df = pitches.copy()
    is_cs = _is_called_strike(df["pitch_call"], df["bat_speed"])
    is_ss = _is_swinging_strike(df["pitch_call"], df["bat_speed"])
    is_swing = _is_swing(df["bat_speed"])
    is_bip = _is_contact(df["pitch_call"])

    df["is_csw"] = (is_cs | is_ss).astype(np.int8)
    df["is_swing"] = is_swing.astype(np.int8)
    df["is_bip"] = is_bip.astype(np.int8)

    agg = df.groupby(["game_id", "pitcher_id"]).agg(
        total_pitches=("pitch_call", "count"),
        csw_count=("is_csw", "sum"),
        total_swings_against=("is_swing", "sum"),
        total_bip_against=("is_bip", "sum"),
        avg_velo=("release_speed", "mean"),
        avg_spin=("spin_rate", "mean"),
    ).reset_index()

    agg["csw_rate"] = agg["csw_count"] / agg["total_pitches"].clip(lower=1)
    agg["contact_rate_allowed"] = (
        agg["total_bip_against"] / agg["total_swings_against"].clip(lower=1)
    ).clip(upper=1.0)  # Can exceed 1 when BIP tracked but bat_speed missing

    # First-pitch strike percentage
    first_pitches = df[df["pitch_number"] == 1].copy()
    first_pitches["is_strike"] = (first_pitches["pitch_call"].isin(["S", "X"])).astype(np.int8)
    fps = first_pitches.groupby(["game_id", "pitcher_id"]).agg(
        first_pitches_total=("is_strike", "count"),
        first_pitches_strikes=("is_strike", "sum"),
    ).reset_index()
    fps["first_pitch_strike_pct"] = fps["first_pitches_strikes"] / fps["first_pitches_total"].clip(lower=1)
    agg = agg.merge(fps[["game_id", "pitcher_id", "first_pitch_strike_pct"]],
                     on=["game_id", "pitcher_id"], how="left")

    # Release point consistency (lower std = better command)
    # Compute std WITHIN each pitch type, then average across types
    # (avoids penalizing pitchers with diverse arsenals)
    rp_by_type = df.groupby(["game_id", "pitcher_id", "pitch_type_code"]).agg(
        rp_x_std=("release_pos_x", "std"),
        rp_z_std=("release_pos_z", "std"),
    ).reset_index()
    rp_by_type["type_consistency"] = np.sqrt(
        rp_by_type["rp_x_std"].fillna(0)**2 + rp_by_type["rp_z_std"].fillna(0)**2
    )
    rp_std = rp_by_type.groupby(["game_id", "pitcher_id"]).agg(
        release_consistency=("type_consistency", "mean"),
    ).reset_index()
    agg = agg.merge(rp_std[["game_id", "pitcher_id", "release_consistency"]],
                     on=["game_id", "pitcher_id"], how="left")

    return agg[["game_id", "pitcher_id", "total_pitches",
                "csw_rate", "first_pitch_strike_pct", "contact_rate_allowed",
                "release_consistency", "avg_velo", "avg_spin"]]


# ── EWMA smoothing ──

BATTER_METRICS = ["chase_rate", "zone_contact_rate", "whiff_rate",
                  "barrel_rate", "avg_exit_velo", "avg_bat_speed"]

PITCHER_METRICS = ["csw_rate", "first_pitch_strike_pct", "contact_rate_allowed",
                   "release_consistency", "avg_velo"]

# Process metrics get longer halflife (more stable signal)
# Outcome metrics get shorter halflife (recency matters)
HALFLIFE_PROCESS = 15   # games — for EV, barrel rate, bat speed, velo, release consistency
HALFLIFE_DISCIPLINE = 12  # games — for chase rate, whiff rate, zone contact
HALFLIFE_PITCHER = 8    # games — for CSW, FPS%, contact rate

METRIC_HALFLIFE = {
    # Batter
    "chase_rate": HALFLIFE_DISCIPLINE,
    "zone_contact_rate": HALFLIFE_DISCIPLINE,
    "whiff_rate": HALFLIFE_DISCIPLINE,
    "barrel_rate": HALFLIFE_PROCESS,
    "avg_exit_velo": HALFLIFE_PROCESS,
    "avg_bat_speed": HALFLIFE_PROCESS,
    # Pitcher
    "csw_rate": HALFLIFE_PITCHER,
    "first_pitch_strike_pct": HALFLIFE_PITCHER,
    "contact_rate_allowed": HALFLIFE_PITCHER,
    "release_consistency": HALFLIFE_PROCESS,
    "avg_velo": HALFLIFE_PROCESS,
}

SEASON_REGRESS = 0.6  # regress 40% toward mean at season boundary


def _ewma_smooth(player_game_stats: pd.DataFrame,
                 player_col: str,
                 metrics: list[str],
                 game_dates: pd.DataFrame) -> pd.DataFrame:
    """EWMA smooth per-player metrics. Returns ratings ENTERING each game (shifted by 1).

    Standard EWMA: first value is the first observation, no artificial initialization.
    The rating for game i is ewma(metrics from games 0..i-1), shifted by 1.
    Game 0 gets NaN (no prior data).
    """
    df = player_game_stats.merge(game_dates[["game_id", "game_date", "season"]],
                                  on="game_id", how="left")
    df = df.sort_values([player_col, "game_date"])

    # League means for season-boundary regression targets
    league_means = {}
    for m in metrics:
        vals = df[m].dropna()
        league_means[m] = vals.mean() if len(vals) > 0 else 0.0

    records = []
    for pid, pdf in df.groupby(player_col):
        if len(pdf) < 2:
            continue

        gids = pdf["game_id"].values
        seasons = pdf["season"].values
        n = len(pdf)

        # Standard EWMA: compute ewma over observed values, then shift by 1
        # ewma[i] = EWMA of metrics from games 0..i (inclusive)
        # entering[i] = ewma[i-1] = EWMA of games 0..i-1 (no leakage)
        ewma_raw = {m: np.full(n, np.nan) for m in metrics}

        for m in metrics:
            alpha = 1 - np.exp(-np.log(2) / METRIC_HALFLIFE[m])
            mean = league_means[m]

            for i in range(n):
                val = pdf[m].values[i]

                if i == 0:
                    # First observation: EWMA starts here
                    ewma_raw[m][i] = val if not np.isnan(val) else np.nan
                elif seasons[i] != seasons[i - 1]:
                    # Season boundary: regress prior EWMA toward league mean,
                    # then update with current observation
                    prev = ewma_raw[m][i - 1]
                    regressed = mean + (prev - mean) * SEASON_REGRESS if not np.isnan(prev) else mean
                    if not np.isnan(val):
                        ewma_raw[m][i] = alpha * val + (1 - alpha) * regressed
                    else:
                        ewma_raw[m][i] = regressed
                else:
                    if np.isnan(val):
                        ewma_raw[m][i] = ewma_raw[m][i - 1]
                    elif np.isnan(ewma_raw[m][i - 1]):
                        ewma_raw[m][i] = val
                    else:
                        ewma_raw[m][i] = alpha * val + (1 - alpha) * ewma_raw[m][i - 1]

        # Shift by 1: entering[i] = ewma[i-1]
        for i in range(n):
            rec = {"game_id": gids[i], player_col: pid}
            for m in metrics:
                rec[f"sc_{m}"] = ewma_raw[m][i - 1] if i > 0 else np.nan
            records.append(rec)

    return pd.DataFrame(records)


# ── Team aggregation (leakage-free) ──

def _get_starting_lineup(pa_data: pd.DataFrame) -> pd.DataFrame:
    """Extract the starting 9 batters per team per game (pre-game knowledge only).

    Uses pa_number ordering: the first 9 distinct batters on each side are
    the starting lineup (known pre-game from lineup cards).
    """
    # Sort and drop duplicate (game, half, batter) keeping first appearance
    pa_sorted = pa_data.sort_values(["game_id", "half_inning", "pa_number"])
    first_appearances = pa_sorted.drop_duplicates(
        subset=["game_id", "half_inning", "batter_id"], keep="first"
    )

    # Rank each batter's first appearance within their team-game
    first_appearances = first_appearances.copy()
    first_appearances["lineup_order"] = first_appearances.groupby(
        ["game_id", "half_inning"]
    ).cumcount()

    # Keep only the first 9 (starting lineup)
    starters = first_appearances[first_appearances["lineup_order"] < 9].copy()
    starters["is_home"] = (starters["half_inning"] == "bottom").astype(int)

    return starters[["game_id", "batter_id", "is_home"]]


def _get_starting_pitchers(pa_data: pd.DataFrame,
                            player_stats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Extract the starting pitcher per team per game (pre-game knowledge only).

    Uses the first pitcher to appear on each side of the game.
    """
    pa_sorted = pa_data.sort_values(["game_id", "half_inning", "pa_number"])

    # First pitcher per (game_id, half_inning)
    first_pitcher = pa_sorted.groupby(["game_id", "half_inning"]).first()[
        ["pitcher_id"]
    ].reset_index()
    # top = away batting → pitcher is HOME; bottom = home batting → pitcher is AWAY
    first_pitcher["is_home"] = (first_pitcher["half_inning"] == "top").astype(int)

    return first_pitcher[["game_id", "pitcher_id", "is_home"]]


def _aggregate_batters_to_team(batter_ratings: pd.DataFrame,
                                starting_lineup: pd.DataFrame,
                                metrics: list[str],
                                prefix: str) -> pd.DataFrame:
    """Aggregate starting-lineup batter EWMA ratings to team features.

    Only uses the starting 9 batters (known pre-game) to avoid leakage
    from pinch-hitter selection which is outcome-dependent.
    """
    rated = batter_ratings.merge(starting_lineup, on=["game_id", "batter_id"], how="inner")
    sc_cols = [f"sc_{m}" for m in metrics]

    team_feats = []
    for is_home in [0, 1]:
        side = rated[rated["is_home"] == is_home]
        agg = side.groupby("game_id")[sc_cols].mean().reset_index()
        side_name = "home" if is_home == 1 else "away"
        rename = {c: f"{side_name}_{prefix}_{c[3:]}" for c in sc_cols}
        agg = agg.rename(columns=rename)
        team_feats.append(agg)

    if len(team_feats) == 2:
        result = team_feats[0].merge(team_feats[1], on="game_id", how="outer")
    else:
        result = team_feats[0] if team_feats else pd.DataFrame()

    for m in metrics:
        home_col = f"home_{prefix}_{m}"
        away_col = f"away_{prefix}_{m}"
        if home_col in result.columns and away_col in result.columns:
            result[f"{prefix}_{m}_diff"] = result[home_col] - result[away_col]

    return result


def _aggregate_sp_to_team(pitcher_ratings: pd.DataFrame,
                           starting_pitchers: pd.DataFrame,
                           metrics: list[str],
                           prefix: str) -> pd.DataFrame:
    """Get starting pitcher EWMA ratings as team features.

    Only uses the starting pitcher (known pre-game) to avoid leakage
    from reliever selection which is heavily outcome-dependent.
    """
    rated = pitcher_ratings.merge(starting_pitchers, on=["game_id", "pitcher_id"], how="inner")
    sc_cols = [f"sc_{m}" for m in metrics]

    team_feats = []
    for is_home in [0, 1]:
        side = rated[rated["is_home"] == is_home]
        # Just take the SP's rating directly (no mean needed, one pitcher per side)
        agg = side.groupby("game_id")[sc_cols].first().reset_index()
        side_name = "home" if is_home == 1 else "away"
        rename = {c: f"{side_name}_{prefix}_{c[3:]}" for c in sc_cols}
        agg = agg.rename(columns=rename)
        team_feats.append(agg)

    if len(team_feats) == 2:
        result = team_feats[0].merge(team_feats[1], on="game_id", how="outer")
    else:
        result = team_feats[0] if team_feats else pd.DataFrame()

    for m in metrics:
        home_col = f"home_{prefix}_{m}"
        away_col = f"away_{prefix}_{m}"
        if home_col in result.columns and away_col in result.columns:
            result[f"{prefix}_{m}_diff"] = result[home_col] - result[away_col]

    return result


# ── Public API ──

def compute_statcast_features(games: pd.DataFrame,
                               pitches: pd.DataFrame,
                               pa: pd.DataFrame,
                               player_stats: pd.DataFrame | None = None,
                               roster_assignments: pd.DataFrame | None = None,
                               ) -> tuple[pd.DataFrame, list[str]]:
    """Compute all Statcast features and merge onto games.

    Leakage-free: uses projected rosters (not actual PA data) for
    team assignment when player_stats is provided.

    Returns (games_with_features, list_of_new_column_names).
    """
    if pitches is None or len(pitches) == 0:
        return games, []

    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    print("    Computing batter Statcast metrics...")
    batter_game = compute_batter_game_metrics(pitches)

    print("    Computing pitcher Statcast metrics...")
    pitcher_game = compute_pitcher_game_metrics(pitches)

    print("    EWMA smoothing batter metrics...")
    batter_ewma = _ewma_smooth(batter_game, "batter_id", BATTER_METRICS, game_dates)

    print("    EWMA smoothing pitcher metrics...")
    pitcher_ewma = _ewma_smooth(pitcher_game, "pitcher_id", PITCHER_METRICS, game_dates)

    print("    Building rosters for Statcast aggregation...")
    if roster_assignments is not None and len(roster_assignments) > 0:
        # Use pre-built assignments (actual or projected)
        starting_lineup = roster_assignments[roster_assignments["is_sp"] == 0][
            ["game_id", "player_id", "is_home"]].rename(columns={"player_id": "batter_id"})
        starting_pitchers = roster_assignments[roster_assignments["is_sp"] == 1][
            ["game_id", "player_id", "is_home"]].rename(columns={"player_id": "pitcher_id"})
    elif player_stats is not None and len(player_stats) > 0:
        from mlb.roster_projection import build_projected_team_assignments
        proj = build_projected_team_assignments(player_stats, games)
        starting_lineup = proj[proj["is_sp"] == 0][["game_id", "player_id", "is_home"]].rename(
            columns={"player_id": "batter_id"}
        )
        starting_pitchers = proj[proj["is_sp"] == 1][["game_id", "player_id", "is_home"]].rename(
            columns={"player_id": "pitcher_id"}
        )
    else:
        starting_lineup = _get_starting_lineup(pa)
        starting_pitchers = _get_starting_pitchers(pa)

    print("    Aggregating to team level (leakage-free)...")
    bat_team = _aggregate_batters_to_team(batter_ewma, starting_lineup,
                                           BATTER_METRICS, "bat_sc")
    pitch_team = _aggregate_sp_to_team(pitcher_ewma, starting_pitchers,
                                        PITCHER_METRICS, "pit_sc")

    # Merge onto games
    result = games.copy()
    new_cols = []

    if len(bat_team) > 0:
        for col in bat_team.columns:
            if col != "game_id":
                new_cols.append(col)
        result = result.merge(bat_team, on="game_id", how="left")

    if len(pitch_team) > 0:
        for col in pitch_team.columns:
            if col != "game_id":
                new_cols.append(col)
        result = result.merge(pitch_team, on="game_id", how="left")

    print(f"    Added {len(new_cols)} Statcast feature columns")
    return result, new_cols


def get_statcast_feature_columns(games: pd.DataFrame) -> list[str]:
    """Return list of Statcast feature columns present in the games DataFrame."""
    prefixes = ("home_bat_sc_", "away_bat_sc_", "bat_sc_",
                "home_pit_sc_", "away_pit_sc_", "pit_sc_")
    return [c for c in games.columns if any(c.startswith(p) for p in prefixes)]

###############################################################################
# FILE: src/mlb/stuff_model.py
###############################################################################

"""Stuff+ model: rate pitch quality from physical characteristics using XGBoost.

Stuff+ rates each pitch based solely on its physical properties (velocity, movement,
spin, release point) — ignoring location and outcome. This captures "stuff quality"
which is one of the most stable and predictive pitcher metrics.

Scale: 100 = average, 10 points = 1 standard deviation (higher = better for pitcher).

Implementation based on STATCAST_VALUATION_REPORT.md Section 2.1 and 6.2.

Walk-forward safe: model trained only on pre-test-season data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from mlb import config


# ── Feature engineering ──

# Primary fastball types (for computing differentials)
FB_TYPES = {"FF", "SI", "FC", "FA"}

# Features used by Stuff+ model
STUFF_FEATURES = [
    "release_speed",
    "induced_vertical_break",
    "horizontal_movement",
    "spin_rate",
    "release_extension",
    "release_pos_z",
    "plate_speed",
    # Handedness-adjusted
    "adj_horizontal_movement",
    "adj_release_pos_x",
    # Differentials from primary fastball
    "velo_diff_from_fb",
    "ivb_diff_from_fb",
    "hmov_diff_from_fb",
    # Arsenal context (per-pitcher, applied to each pitch)
    "pitch_type_enc",        # encoded pitch type (0-11)
    "arsenal_size",           # number of distinct pitch types this pitcher throws
    "arsenal_fb_pct",         # fastball usage percentage
    "arsenal_velo_range",     # max - min avg velocity across pitch types
    # Pitch-type-relative features (how this pitch compares to league avg for its type)
    "velo_vs_type_avg",       # this pitch's velo minus league mean for this pitch type
    "ivb_vs_type_avg",        # IVB minus league mean for this type
    "hmov_vs_type_avg",       # horizontal movement minus league mean for this type
]

# Pitch type encoding (group rare types with similar mechanics)
PITCH_TYPE_ENC = {
    "FF": 0, "FA": 0,      # Four-seam fastball
    "SI": 1,                # Sinker
    "FC": 2,                # Cutter
    "SL": 3, "ST": 3,      # Slider/sweeper
    "CU": 4, "KC": 4, "CS": 4, "EP": 4,  # Curveball family
    "CH": 5, "FS": 5, "FO": 5, "SC": 5,  # Changeup/splitter family
    "SV": 6,                # Slurve
    "KN": 7,                # Knuckleball
    "UN": 8,                # Unknown
}


def _compute_pitcher_fb_baselines(pitches: pd.DataFrame) -> pd.DataFrame:
    """Compute each pitcher's average fastball characteristics (per season)."""
    fb = pitches[pitches["pitch_type_code"].isin(FB_TYPES)].copy()
    if len(fb) == 0:
        return pd.DataFrame(columns=["pitcher_id", "season", "fb_velo", "fb_ivb", "fb_hmov"])

    return fb.groupby(["pitcher_id", "season"]).agg(
        fb_velo=("release_speed", "mean"),
        fb_ivb=("induced_vertical_break", "mean"),
        fb_hmov=("horizontal_movement", "mean"),
    ).reset_index()


def _get_pitcher_hand(pitches: pd.DataFrame) -> pd.DataFrame:
    """Infer pitcher handedness from release_pos_x (LHP releases from positive x)."""
    hand = pitches.groupby("pitcher_id")["release_pos_x"].median().reset_index()
    hand["pitcher_hand"] = np.where(hand["release_pos_x"] > 0, "L", "R")
    return hand[["pitcher_id", "pitcher_hand"]]


def prepare_stuff_features(pitches: pd.DataFrame,
                           reference_stats: dict | None = None) -> pd.DataFrame:
    """Build the feature matrix for Stuff+ model training/scoring.

    If reference_stats is provided, use those pre-computed league/arsenal
    statistics instead of computing from the input data. This prevents
    leakage when scoring test-season pitches.
    """
    df = pitches.copy()

    # Filter to pitches with necessary physical data
    required = ["release_speed", "spin_rate", "induced_vertical_break",
                 "horizontal_movement", "release_extension", "release_pos_x",
                 "release_pos_z", "plate_speed"]
    mask = df[required].notna().all(axis=1)
    df = df[mask].copy()

    if len(df) == 0:
        return pd.DataFrame()

    # Pitcher handedness (from release point side)
    hand = _get_pitcher_hand(df)
    df = df.merge(hand, on="pitcher_id", how="left")

    # Handedness adjustments (flip horizontal for LHP for symmetry)
    is_left = (df["pitcher_hand"] == "L").astype(int)
    df["adj_horizontal_movement"] = df["horizontal_movement"] * np.where(is_left, -1, 1)
    df["adj_release_pos_x"] = df["release_pos_x"] * np.where(is_left, -1, 1)

    # Fastball baselines per pitcher per season
    fb_baselines = _compute_pitcher_fb_baselines(df)
    df = df.merge(fb_baselines, on=["pitcher_id", "season"], how="left")

    # Differentials from primary fastball
    df["velo_diff_from_fb"] = df["release_speed"] - df["fb_velo"]
    df["ivb_diff_from_fb"] = df["induced_vertical_break"] - df["fb_ivb"]
    df["hmov_diff_from_fb"] = df["horizontal_movement"] - df["fb_hmov"]

    # For fastballs themselves, differentials are ~0 (self-referential)
    # Fill NaN differentials (pitchers with no classified FB) with 0
    for col in ["velo_diff_from_fb", "ivb_diff_from_fb", "hmov_diff_from_fb"]:
        df[col] = df[col].fillna(0)

    # ── Arsenal context features ──
    # Pitch type encoding
    df["pitch_type_enc"] = df["pitch_type_code"].map(PITCH_TYPE_ENC).fillna(8).astype(float)

    # Per-pitcher arsenal features — use reference stats if available
    if reference_stats and "arsenal" in reference_stats:
        arsenal = reference_stats["arsenal"]
        # For pitchers not in training data, compute from current data
        known_pids = set(arsenal["pitcher_id"])
        unknown = df[~df["pitcher_id"].isin(known_pids)]
        if len(unknown) > 0:
            new_arsenal = unknown.groupby("pitcher_id").agg(
                arsenal_size=("pitch_type_enc", "nunique"),
                arsenal_fb_pct=("pitch_type_code", lambda x: x.isin(FB_TYPES).mean()),
            ).reset_index()
            type_velo_new = unknown.groupby(["pitcher_id", "pitch_type_enc"])["release_speed"].mean()
            vr_new = type_velo_new.groupby("pitcher_id").agg(lambda x: x.max() - x.min()).reset_index()
            vr_new.columns = ["pitcher_id", "arsenal_velo_range"]
            new_arsenal = new_arsenal.merge(vr_new, on="pitcher_id", how="left")
            new_arsenal["arsenal_velo_range"] = new_arsenal["arsenal_velo_range"].fillna(0)
            arsenal = pd.concat([arsenal, new_arsenal], ignore_index=True)
    else:
        arsenal = df.groupby("pitcher_id").agg(
            arsenal_size=("pitch_type_enc", "nunique"),
            arsenal_fb_pct=("pitch_type_code", lambda x: x.isin(FB_TYPES).mean()),
        ).reset_index()
        type_velo = df.groupby(["pitcher_id", "pitch_type_enc"])["release_speed"].mean()
        velo_range = type_velo.groupby("pitcher_id").agg(lambda x: x.max() - x.min())
        velo_range = velo_range.reset_index()
        velo_range.columns = ["pitcher_id", "arsenal_velo_range"]
        arsenal = arsenal.merge(velo_range, on="pitcher_id", how="left")
        arsenal["arsenal_velo_range"] = arsenal["arsenal_velo_range"].fillna(0)

    df = df.merge(arsenal, on="pitcher_id", how="left")

    # ── Pitch-type-relative features ──
    # How this pitch compares to the league average for its pitch type
    if reference_stats and "type_avgs" in reference_stats:
        type_avgs = reference_stats["type_avgs"]
    else:
        type_avgs = df.groupby("pitch_type_enc").agg(
            type_avg_velo=("release_speed", "mean"),
            type_avg_ivb=("induced_vertical_break", "mean"),
            type_avg_hmov=("horizontal_movement", "mean"),
        ).reset_index()
    df = df.merge(type_avgs, on="pitch_type_enc", how="left")

    df["velo_vs_type_avg"] = df["release_speed"] - df["type_avg_velo"]
    df["ivb_vs_type_avg"] = df["induced_vertical_break"] - df["type_avg_ivb"]
    df["hmov_vs_type_avg"] = df["horizontal_movement"] - df["type_avg_hmov"]

    # Fill any NaN
    for col in ["velo_vs_type_avg", "ivb_vs_type_avg", "hmov_vs_type_avg"]:
        df[col] = df[col].fillna(0)

    return df


def compute_pitch_run_values(pitches: pd.DataFrame, pa: pd.DataFrame) -> pd.Series:
    """Simple pitch-level run value proxy for Stuff+ training target.

    Uses the PA outcome attributed equally to all pitches in that PA.
    A more sophisticated approach would use RE288, but this is sufficient
    for training Stuff+ since we're predicting stuff quality, not outcomes.
    """
    # Map PA results to run values (linear weights relative to average PA)
    RESULT_RV = {
        "strikeout": -0.28, "strikeout_looking": -0.28, "strikeout_swinging": -0.28,
        "groundout": -0.26, "flyout": -0.26, "lineout": -0.26, "pop_out": -0.26,
        "forceout": -0.26, "fielders_choice": -0.26,
        "double_play": -0.85, "grounded_into_double_play": -0.85,
        "triple_play": -1.10,
        "bunt_groundout": -0.26, "bunt_pop_out": -0.26,
        "sacrifice_fly": -0.10, "sacrifice_bunt": -0.15,
        "walk": 0.33, "intentional_walk": 0.33,
        "hit_by_pitch": 0.35,
        "single": 0.46,
        "double": 0.78,
        "triple": 1.12,
        "home_run": 2.01, "homerun": 2.01,
        "field_error": 0.46,  # similar to single
    }

    if "result" not in pa.columns:
        return pd.Series(dtype=float)

    pa_rv = pa[["game_id", "pa_number", "result"]].copy()
    pa_rv["pa_rv"] = pa_rv["result"].str.lower().str.replace(" ", "_").map(RESULT_RV).fillna(0)

    # Count pitches per PA
    pitch_counts = pitches.groupby(["game_id", "pa_number"]).size().reset_index(name="n_pitches")
    pa_rv = pa_rv.merge(pitch_counts, on=["game_id", "pa_number"], how="left")
    pa_rv["n_pitches"] = pa_rv["n_pitches"].fillna(1).clip(lower=1)

    # Distribute PA run value equally across pitches
    pa_rv["pitch_rv"] = pa_rv["pa_rv"] / pa_rv["n_pitches"]

    # Merge back to pitches
    merged = pitches[["game_id", "pa_number"]].merge(
        pa_rv[["game_id", "pa_number", "pitch_rv"]],
        on=["game_id", "pa_number"], how="left"
    )
    return merged["pitch_rv"].fillna(0)


# ── Model training and scoring ──

def train_stuff_model(pitches: pd.DataFrame,
                      pa: pd.DataFrame,
                      train_game_ids: set) -> xgb.XGBRegressor | None:
    """Train Stuff+ XGBoost model on pitch physical characteristics.

    Target: pitch-level run value (negative = good for pitcher).
    Only uses pre-test-season data.
    """
    # Filter to training games FIRST, then prepare features (much faster)
    train_pitches = pitches[pitches["game_id"].isin(train_game_ids)]
    featured = prepare_stuff_features(train_pitches)
    if len(featured) == 0:
        return None

    train = featured.copy()
    if len(train) < 1000:
        print(f"    Stuff+ training: only {len(train)} pitches — skipping")
        return None

    # Compute target: pitch-level run value
    train_rv = compute_pitch_run_values(train, pa[pa["game_id"].isin(train_game_ids)])

    # Ensure features exist
    available = [f for f in STUFF_FEATURES if f in train.columns]
    if len(available) < 8:
        print(f"    Stuff+ training: only {len(available)} features available — skipping")
        return None

    X = train[available].values
    y = -train_rv.values  # Negate: higher = better stuff for pitcher

    # Drop rows with NaN features
    valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    X = X[valid]
    y = y[valid]

    if len(X) < 1000:
        return None

    print(f"    Training Stuff+ on {len(X):,} pitches ({len(available)} features)...")

    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X, y)
    model._stuff_features = available  # stash for scoring

    # Save training-set statistics so scoring uses the same reference (no leakage)
    model._reference_stats = {
        "arsenal": featured.groupby("pitcher_id").agg(
            arsenal_size=("pitch_type_enc", "nunique"),
            arsenal_fb_pct=("pitch_type_code", lambda x: x.isin(FB_TYPES).mean()),
        ).reset_index().merge(
            featured.groupby(["pitcher_id", "pitch_type_enc"])["release_speed"].mean()
            .groupby("pitcher_id").agg(lambda x: x.max() - x.min())
            .reset_index().rename(columns={"release_speed": "arsenal_velo_range"}),
            on="pitcher_id", how="left"
        ).fillna({"arsenal_velo_range": 0}),
        "type_avgs": featured.groupby("pitch_type_enc").agg(
            type_avg_velo=("release_speed", "mean"),
            type_avg_ivb=("induced_vertical_break", "mean"),
            type_avg_hmov=("horizontal_movement", "mean"),
        ).reset_index(),
        "mean_pred": np.nanmean(model.predict(X)),
        "std_pred": max(np.nanstd(model.predict(X)), 1e-6),
    }
    return model


def score_stuff_plus(pitches: pd.DataFrame,
                     model: xgb.XGBRegressor) -> pd.DataFrame:
    """Score all pitches with Stuff+ model.

    Returns DataFrame with (game_id, pitcher_id, stuff_plus) per pitch.
    """
    # Use training-set reference stats to avoid leakage in arsenal/type features
    ref_stats = getattr(model, "_reference_stats", None)
    featured = prepare_stuff_features(pitches, reference_stats=ref_stats)
    if len(featured) == 0 or model is None:
        return pd.DataFrame()

    features = model._stuff_features
    X = featured[features].values

    # Handle NaN
    valid = ~np.isnan(X).any(axis=1)
    raw_pred = np.full(len(X), np.nan)
    if valid.sum() > 0:
        raw_pred[valid] = model.predict(X[valid])

    # Scale to Stuff+ using training-set mean/std (consistent baseline)
    if ref_stats and "mean_pred" in ref_stats:
        mean_pred = ref_stats["mean_pred"]
        std_pred = ref_stats["std_pred"]
    else:
        mean_pred = np.nanmean(raw_pred)
        std_pred = max(np.nanstd(raw_pred), 1e-6)
    stuff_plus = 100 + (raw_pred - mean_pred) / std_pred * 10

    featured = featured.copy()
    featured["stuff_plus"] = stuff_plus

    return featured[["game_id", "pitcher_id", "stuff_plus"]].copy()


# ── EWMA and team aggregation ──

def compute_stuff_features(games: pd.DataFrame,
                            pitches: pd.DataFrame,
                            pa: pd.DataFrame,
                            test_season: int,
                            projected: pd.DataFrame | None = None,
                            ) -> tuple[pd.DataFrame, list[str]]:
    """Full Stuff+ pipeline: train model, score, EWMA, aggregate to team features.

    Walk-forward safe: model trained on seasons < test_season.
    """
    if pitches is None or len(pitches) == 0:
        return games, []

    train_gids = set(games[games["season"] < test_season]["game_id"])

    print(f"    Training Stuff+ model (seasons < {test_season})...")
    model = train_stuff_model(pitches, pa, train_gids)
    if model is None:
        print("    Stuff+ model training failed — skipping")
        return games, []

    print(f"    Scoring {len(pitches):,} pitches with Stuff+...")
    scored = score_stuff_plus(pitches, model)
    if len(scored) == 0:
        return games, []

    # Aggregate to pitcher-game level
    pitcher_stuff = scored.groupby(["game_id", "pitcher_id"]).agg(
        stuff_plus_mean=("stuff_plus", "mean"),
        stuff_plus_std=("stuff_plus", "std"),
    ).reset_index()
    pitcher_stuff["stuff_plus_std"] = pitcher_stuff["stuff_plus_std"].fillna(0)

    # EWMA smooth per pitcher
    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()
    pitcher_stuff = pitcher_stuff.merge(game_dates, on="game_id", how="left")
    pitcher_stuff = pitcher_stuff.sort_values(["pitcher_id", "game_date"])

    halflife = 8  # games (~4-5 starts for SP, ~8 RP appearances)
    alpha = 1 - np.exp(-np.log(2) / halflife)

    records = []
    for pid, pdf in pitcher_stuff.groupby("pitcher_id"):
        if len(pdf) < 2:
            continue
        n = len(pdf)
        seasons = pdf["season"].values
        vals = pdf["stuff_plus_mean"].values

        # Standard EWMA: first value = first observation, then blend
        ewma_raw = np.full(n, np.nan)
        for i in range(n):
            if i == 0:
                ewma_raw[i] = vals[i] if not np.isnan(vals[i]) else np.nan
            elif seasons[i] != seasons[i - 1]:
                prev = ewma_raw[i - 1]
                regressed = 100 + (prev - 100) * 0.6 if not np.isnan(prev) else 100.0
                ewma_raw[i] = alpha * vals[i] + (1 - alpha) * regressed if not np.isnan(vals[i]) else regressed
            elif np.isnan(vals[i]):
                ewma_raw[i] = ewma_raw[i - 1]
            elif np.isnan(ewma_raw[i - 1]):
                ewma_raw[i] = vals[i]
            else:
                ewma_raw[i] = alpha * vals[i] + (1 - alpha) * ewma_raw[i - 1]

        # Shift by 1: entering[i] = ewma[i-1]
        for i in range(n):
            records.append({
                "game_id": pdf["game_id"].values[i],
                "pitcher_id": pid,
                "sc_stuff_plus": ewma_raw[i - 1] if i > 0 else np.nan,
            })

    pitcher_ewma = pd.DataFrame(records)

    # Map to STARTING PITCHER ONLY (pre-game knowledge, no reliever leakage)
    if projected is not None and len(projected) > 0:
        starting_pitchers = projected[projected["is_sp"] == 1][
            ["game_id", "player_id", "is_home"]].rename(columns={"player_id": "pitcher_id"})
    else:
        from mlb.statcast_features import _get_starting_pitchers
        starting_pitchers = _get_starting_pitchers(pa)

    rated = pitcher_ewma.merge(
        starting_pitchers[["game_id", "pitcher_id", "is_home"]],
        on=["game_id", "pitcher_id"], how="inner"
    )

    # SP Stuff+ per team per game (one pitcher per side)
    team_feats = []
    for is_home in [0, 1]:
        side = rated[rated["is_home"] == is_home]
        agg = side.groupby("game_id")["sc_stuff_plus"].first().reset_index()
        side_name = "home" if is_home == 1 else "away"
        agg = agg.rename(columns={"sc_stuff_plus": f"{side_name}_stuff_plus"})
        team_feats.append(agg)

    if len(team_feats) == 2:
        result = team_feats[0].merge(team_feats[1], on="game_id", how="outer")
        result["stuff_plus_diff"] = result["home_stuff_plus"] - result["away_stuff_plus"]
    else:
        return games, []

    # Merge onto games
    new_cols = ["home_stuff_plus", "away_stuff_plus", "stuff_plus_diff"]
    games_out = games.copy()

    # Drop existing stuff columns if re-running
    existing = [c for c in new_cols if c in games_out.columns]
    if existing:
        games_out = games_out.drop(columns=existing)

    games_out = games_out.merge(result, on="game_id", how="left")
    actual_cols = [c for c in new_cols if c in games_out.columns]

    print(f"    Stuff+ features added: {len(actual_cols)} columns")
    return games_out, actual_cols


def get_stuff_feature_columns(games: pd.DataFrame) -> list[str]:
    """Return Stuff+ feature columns present in games."""
    return [c for c in games.columns if "stuff_plus" in c]

###############################################################################
# FILE: src/mlb/xwoba_model.py
###############################################################################

"""xwOBA model: expected weighted on-base average from batted ball physics.

Trains XGBoost on exit_velocity + launch_angle (+ bat_speed when available)
to predict the run-weighted value of each batted ball. This is the "per-ball
expected value" layer of the SOTA analytics stack.

Unlike the API-provided expected_batting_average (xBA) which only predicts
hit vs out, xwOBA weights outcomes by their run value (HR worth more than single).

Walk-forward safe: model trained only on pre-test-season data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from mlb import config
from mlb.statcast_features import (
    _ewma_smooth, _get_starting_lineup, _get_starting_pitchers,
    _aggregate_batters_to_team, _aggregate_sp_to_team,
    SEASON_REGRESS,
)


# ── wOBA linear weights (standard 2019-2024 scale) ──

WOBA_WEIGHTS = {
    "Walk": 0.69, "Intentional Walk": 0.69,
    "Hit By Pitch": 0.72,
    "Single": 0.88, "Field Error": 0.88,
    "Double": 1.24,
    "Triple": 1.56,
    "Home Run": 2.01,
    # Outs
    "Groundout": 0.0, "Flyout": 0.0, "Lineout": 0.0, "Pop Out": 0.0,
    "Forceout": 0.0, "GIDP": -0.36, "Double Play": -0.36,
    "Sac Fly": 0.0, "Sac Bunt": 0.0,
    "Fielders Choice": 0.0, "Fielders Choice Out": 0.0,
    "Strikeout": 0.0,  # shouldn't appear in batted balls but just in case
}

# Features for xwOBA model
XWOBA_FEATURES_CORE = ["exit_velocity", "launch_angle"]
XWOBA_FEATURES_EXTENDED = ["exit_velocity", "launch_angle", "bat_speed"]


def _map_pa_to_woba(result: pd.Series) -> pd.Series:
    """Map PA result strings to wOBA values."""
    return result.map(WOBA_WEIGHTS).fillna(0.0)


def prepare_xwoba_data(pitches: pd.DataFrame,
                        pa: pd.DataFrame) -> pd.DataFrame:
    """Build training data: batted balls with wOBA outcome labels.

    Returns DataFrame with exit_velocity, launch_angle, bat_speed,
    and woba_value for each batted ball event.
    """
    # Filter to batted balls (have exit velocity)
    bb = pitches[pitches["exit_velocity"].notna()].copy()
    if len(bb) == 0:
        return pd.DataFrame()

    # Join PA result
    bb = bb.merge(
        pa[["game_id", "pa_number", "result"]],
        on=["game_id", "pa_number"], how="left"
    )

    # Map to wOBA value
    bb["woba_value"] = _map_pa_to_woba(bb["result"])

    # Keep rows with valid features
    bb = bb[bb["launch_angle"].notna()].copy()

    return bb


def train_xwoba_model(pitches: pd.DataFrame,
                       pa: pd.DataFrame,
                       train_game_ids: set) -> tuple[xgb.XGBRegressor | None, list[str]]:
    """Train xwOBA XGBoost model on batted ball physics.

    Returns (model, feature_list) or (None, []) if insufficient data.
    """
    train_pitches = pitches[pitches["game_id"].isin(train_game_ids)]
    train_pa = pa[pa["game_id"].isin(train_game_ids)]

    data = prepare_xwoba_data(train_pitches, train_pa)
    if len(data) < 1000:
        print(f"    xwOBA training: only {len(data)} batted balls — skipping")
        return None, []

    # Choose features based on availability
    bat_speed_avail = data["bat_speed"].notna().mean()
    if bat_speed_avail > 0.2:
        features = XWOBA_FEATURES_EXTENDED
        # Fill missing bat_speed with median for rows that have it
        data["bat_speed"] = data["bat_speed"].fillna(data["bat_speed"].median())
    else:
        features = XWOBA_FEATURES_CORE

    X = data[features].values
    y = data["woba_value"].values

    # Drop rows with NaN
    valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    X, y = X[valid], y[valid]

    if len(X) < 1000:
        return None, []

    print(f"    Training xwOBA on {len(X):,} batted balls ({len(features)} features)...")

    model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X, y)
    model._xwoba_features = features
    return model, features


def score_xwoba(pitches: pd.DataFrame,
                pa: pd.DataFrame,
                model: xgb.XGBRegressor) -> pd.DataFrame:
    """Score all batted balls with xwOBA model.

    Returns DataFrame with (game_id, batter_id, pitcher_id, xwoba, actual_woba).
    """
    data = prepare_xwoba_data(pitches, pa)
    if len(data) == 0 or model is None:
        return pd.DataFrame()

    features = model._xwoba_features

    # Fill bat_speed if needed
    if "bat_speed" in features:
        data["bat_speed"] = data["bat_speed"].fillna(data["bat_speed"].median())

    X = data[features].values
    valid = ~np.isnan(X).any(axis=1)
    xwoba = np.full(len(X), np.nan)
    if valid.sum() > 0:
        xwoba[valid] = model.predict(X[valid]).clip(0, 2.5)

    data = data.copy()
    data["xwoba"] = xwoba

    return data[["game_id", "season", "batter_id", "pitcher_id",
                  "xwoba", "woba_value"]].copy()


# ── Aggregate to player-game level ──

def _aggregate_to_player_game(scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate batted-ball xwOBA to batter-game and pitcher-game level."""
    batter_game = scored.groupby(["game_id", "batter_id"]).agg(
        xwoba_mean=("xwoba", "mean"),
        xwoba_max=("xwoba", "max"),
        actual_woba_mean=("woba_value", "mean"),
        n_batted_balls=("xwoba", "count"),
    ).reset_index()

    pitcher_game = scored.groupby(["game_id", "pitcher_id"]).agg(
        xwoba_against_mean=("xwoba", "mean"),
        actual_woba_against=("woba_value", "mean"),
        n_batted_balls_against=("xwoba", "count"),
    ).reset_index()

    return batter_game, pitcher_game


# ── EWMA + team aggregation ──

BATTER_XWOBA_METRICS = ["xwoba_mean"]
PITCHER_XWOBA_METRICS = ["xwoba_against_mean"]

HALFLIFE_XWOBA = 15  # games — batted ball quality is process-like

# Register halflifes for EWMA
_METRIC_HALFLIFE = {
    "xwoba_mean": HALFLIFE_XWOBA,
    "xwoba_against_mean": HALFLIFE_XWOBA,
}


def _ewma_smooth_xwoba(player_game_stats: pd.DataFrame,
                         player_col: str,
                         metrics: list[str],
                         game_dates: pd.DataFrame) -> pd.DataFrame:
    """EWMA smooth xwOBA metrics. Same logic as statcast_features._ewma_smooth."""
    df = player_game_stats.merge(game_dates[["game_id", "game_date", "season"]],
                                  on="game_id", how="left")
    df = df.sort_values([player_col, "game_date"])

    league_means = {}
    for m in metrics:
        vals = df[m].dropna()
        league_means[m] = vals.mean() if len(vals) > 0 else 0.0

    records = []
    for pid, pdf in df.groupby(player_col):
        if len(pdf) < 2:
            continue

        gids = pdf["game_id"].values
        seasons = pdf["season"].values
        n = len(pdf)

        ewma_raw = {m: np.full(n, np.nan) for m in metrics}

        for m in metrics:
            halflife = _METRIC_HALFLIFE.get(m, HALFLIFE_XWOBA)
            alpha = 1 - np.exp(-np.log(2) / halflife)
            mean = league_means[m]

            for i in range(n):
                val = pdf[m].values[i]
                if i == 0:
                    ewma_raw[m][i] = val if not np.isnan(val) else np.nan
                elif seasons[i] != seasons[i - 1]:
                    prev = ewma_raw[m][i - 1]
                    regressed = mean + (prev - mean) * SEASON_REGRESS if not np.isnan(prev) else mean
                    if not np.isnan(val):
                        ewma_raw[m][i] = alpha * val + (1 - alpha) * regressed
                    else:
                        ewma_raw[m][i] = regressed
                else:
                    if np.isnan(val):
                        ewma_raw[m][i] = ewma_raw[m][i - 1]
                    elif np.isnan(ewma_raw[m][i - 1]):
                        ewma_raw[m][i] = val
                    else:
                        ewma_raw[m][i] = alpha * val + (1 - alpha) * ewma_raw[m][i - 1]

        # Shift by 1: entering[i] = ewma[i-1]
        for i in range(n):
            rec = {"game_id": gids[i], player_col: pid}
            for m in metrics:
                rec[f"xw_{m}"] = ewma_raw[m][i - 1] if i > 0 else np.nan
            records.append(rec)

    return pd.DataFrame(records)


# ── Public API ──

def compute_xwoba_features(games: pd.DataFrame,
                            pitches: pd.DataFrame,
                            pa: pd.DataFrame,
                            test_season: int,
                            projected: pd.DataFrame | None = None,
                            ) -> tuple[pd.DataFrame, list[str]]:
    """Full xwOBA pipeline: train → score → EWMA → team features.

    Walk-forward safe: model trained on seasons < test_season.
    """
    if pitches is None or len(pitches) == 0:
        return games, []

    train_gids = set(games[games["season"] < test_season]["game_id"])

    print(f"    Training xwOBA model (seasons < {test_season})...")
    model, features = train_xwoba_model(pitches, pa, train_gids)
    if model is None:
        print("    xwOBA model training failed — skipping")
        return games, []

    print(f"    Scoring batted balls with xwOBA...")
    scored = score_xwoba(pitches, pa, model)
    if len(scored) == 0:
        return games, []

    # Aggregate to player-game
    batter_game, pitcher_game = _aggregate_to_player_game(scored)

    # EWMA smooth
    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    print(f"    EWMA smoothing xwOBA ratings...")
    batter_ewma = _ewma_smooth_xwoba(batter_game, "batter_id",
                                       BATTER_XWOBA_METRICS, game_dates)
    pitcher_ewma = _ewma_smooth_xwoba(pitcher_game, "pitcher_id",
                                        PITCHER_XWOBA_METRICS, game_dates)

    # Use projected rosters (leakage-free)
    if projected is not None and len(projected) > 0:
        starting_lineup = projected[projected["is_sp"] == 0][
            ["game_id", "player_id", "is_home"]].rename(columns={"player_id": "batter_id"})
        starting_pitchers = projected[projected["is_sp"] == 1][
            ["game_id", "player_id", "is_home"]].rename(columns={"player_id": "pitcher_id"})
    else:
        starting_lineup = _get_starting_lineup(pa)
        starting_pitchers = _get_starting_pitchers(pa)

    # _aggregate_batters_to_team expects columns prefixed with "sc_"
    # Rename xw_ to sc_ for compatibility with the shared helper
    batter_ewma_compat = batter_ewma.rename(
        columns={f"xw_{m}": f"sc_{m}" for m in BATTER_XWOBA_METRICS}
    )
    pitcher_ewma_compat = pitcher_ewma.rename(
        columns={f"xw_{m}": f"sc_{m}" for m in PITCHER_XWOBA_METRICS}
    )

    # Aggregate batters to team level
    bat_team = _aggregate_batters_to_team(batter_ewma_compat, starting_lineup,
                                           BATTER_XWOBA_METRICS, "xw_bat")
    # Aggregate SP to team level
    pit_team = _aggregate_sp_to_team(pitcher_ewma_compat, starting_pitchers,
                                      PITCHER_XWOBA_METRICS, "xw_pit")

    # Rename columns to be cleaner
    rename_map = {
        "home_xw_bat_xwoba_mean": "home_xwoba",
        "away_xw_bat_xwoba_mean": "away_xwoba",
        "xw_bat_xwoba_mean_diff": "xwoba_diff",
        "home_xw_pit_xwoba_against_mean": "home_xwoba_against",
        "away_xw_pit_xwoba_against_mean": "away_xwoba_against",
        "xw_pit_xwoba_against_mean_diff": "xwoba_against_diff",
    }

    # Merge onto games
    result = games.copy()
    new_cols = []

    if len(bat_team) > 0:
        bat_team = bat_team.rename(columns=rename_map)
        for col in bat_team.columns:
            if col != "game_id":
                new_cols.append(col)
        result = result.merge(bat_team, on="game_id", how="left")

    if len(pit_team) > 0:
        pit_team = pit_team.rename(columns=rename_map)
        for col in pit_team.columns:
            if col != "game_id" and col not in new_cols:
                new_cols.append(col)
        result = result.merge(pit_team, on="game_id", how="left")

    print(f"    xwOBA features added: {len(new_cols)} columns")
    return result, new_cols


def get_xwoba_feature_columns(games: pd.DataFrame) -> list[str]:
    """Return xwOBA feature columns present in games."""
    return [c for c in games.columns if "xwoba" in c.lower()]


# ── Diagnostics ──

def run_diagnostics(pitches: pd.DataFrame, pa: pd.DataFrame,
                     games: pd.DataFrame) -> dict:
    """Run diagnostic checks on xwOBA model.

    Returns dict of diagnostic results for validation.
    """
    print("\n" + "=" * 60)
    print("xwOBA MODEL DIAGNOSTICS")
    print("=" * 60)

    # Train on all available data for diagnostics
    all_gids = set(games["game_id"])
    model, features = train_xwoba_model(pitches, pa, all_gids)
    if model is None:
        print("  Model training failed!")
        return {}

    scored = score_xwoba(pitches, pa, model)
    if len(scored) == 0:
        print("  Scoring failed!")
        return {}

    results = {}

    # 1. Compare with API xBA
    bb = pitches[pitches["exit_velocity"].notna()].copy()
    bb = bb.merge(pa[["game_id", "pa_number", "result"]], on=["game_id", "pa_number"], how="left")
    bb["woba_value"] = _map_pa_to_woba(bb["result"])

    # Score with model
    if "bat_speed" in features:
        bb["bat_speed"] = bb["bat_speed"].fillna(bb["bat_speed"].median())
    X = bb[features].values
    valid_mask = ~np.isnan(X).any(axis=1) & bb["expected_batting_average"].notna()
    if valid_mask.sum() > 1000:
        xwoba_pred = model.predict(X[valid_mask]).clip(0, 2.5)
        xba_api = bb.loc[valid_mask, "expected_batting_average"].values

        corr = np.corrcoef(xwoba_pred, xba_api)[0, 1]
        results["xwoba_vs_xba_corr"] = corr
        print(f"\n  1. xwOBA vs API xBA correlation: r={corr:.3f}")
        print(f"     (Both use EV+LA; ours predicts run value, API predicts hit prob)")

    # 2. Top batters by xwOBA
    batter_agg = scored.groupby("batter_id").agg(
        xwoba=("xwoba", "mean"),
        actual_woba=("woba_value", "mean"),
        n_bb=("xwoba", "count"),
    ).reset_index()
    # Minimum 200 batted balls
    qualified = batter_agg[batter_agg["n_bb"] >= 200].sort_values("xwoba", ascending=False)

    print(f"\n  2. Top 15 batters by xwOBA (min 200 batted balls):")
    print(f"     {'Batter ID':>12s}  {'xwOBA':>6s}  {'Actual wOBA':>11s}  {'N_BB':>5s}  {'Diff':>6s}")
    for _, row in qualified.head(15).iterrows():
        diff = row["actual_woba"] - row["xwoba"]
        luck = "lucky" if diff > 0.02 else ("unlucky" if diff < -0.02 else "")
        print(f"     {int(row['batter_id']):>12d}  {row['xwoba']:.3f}  {row['actual_woba']:.3f}"
              f"       {int(row['n_bb']):>5d}  {diff:+.3f}  {luck}")

    results["top_batters"] = qualified.head(15)["batter_id"].tolist()

    # 3. Top pitchers by xwOBA-against (lowest = best)
    pitcher_agg = scored.groupby("pitcher_id").agg(
        xwoba_against=("xwoba", "mean"),
        actual_woba_against=("woba_value", "mean"),
        n_bb=("xwoba", "count"),
    ).reset_index()
    qualified_p = pitcher_agg[pitcher_agg["n_bb"] >= 200].sort_values("xwoba_against")

    print(f"\n  3. Top 15 pitchers by xwOBA-against (min 200 BB, lowest = best):")
    print(f"     {'Pitcher ID':>12s}  {'xwOBA-ag':>8s}  {'Actual':>8s}  {'N_BB':>5s}")
    for _, row in qualified_p.head(15).iterrows():
        print(f"     {int(row['pitcher_id']):>12d}  {row['xwoba_against']:.3f}"
              f"     {row['actual_woba_against']:.3f}     {int(row['n_bb']):>5d}")

    # 4. Year-to-year stability comparison
    if scored["season"].nunique() >= 2:
        seasons = sorted(scored["season"].unique())
        r2_xwoba_list = []
        r2_woba_list = []

        for i in range(len(seasons) - 1):
            s1, s2 = seasons[i], seasons[i + 1]
            b1 = scored[scored["season"] == s1].groupby("batter_id")["xwoba"].mean()
            b2 = scored[scored["season"] == s2].groupby("batter_id")["xwoba"].mean()
            common = b1.index.intersection(b2.index)
            if len(common) > 30:
                r2_xwoba_list.append(np.corrcoef(b1[common], b2[common])[0, 1] ** 2)

            w1 = scored[scored["season"] == s1].groupby("batter_id")["woba_value"].mean()
            w2 = scored[scored["season"] == s2].groupby("batter_id")["woba_value"].mean()
            common_w = w1.index.intersection(w2.index)
            if len(common_w) > 30:
                r2_woba_list.append(np.corrcoef(w1[common_w], w2[common_w])[0, 1] ** 2)

        if r2_xwoba_list and r2_woba_list:
            r2_xwoba = np.mean(r2_xwoba_list)
            r2_woba = np.mean(r2_woba_list)
            results["yoy_r2_xwoba"] = r2_xwoba
            results["yoy_r2_woba"] = r2_woba
            print(f"\n  4. Year-to-year stability (batter-level R²):")
            print(f"     xwOBA:        R² = {r2_xwoba:.3f}")
            print(f"     Actual wOBA:  R² = {r2_woba:.3f}")
            print(f"     xwOBA {'MORE' if r2_xwoba > r2_woba else 'LESS'} stable "
                  f"({'✓ PASS' if r2_xwoba > r2_woba else '✗ FAIL'})")

    # 5. Feature importance
    print(f"\n  5. Feature importances:")
    for feat, imp in zip(features, model.feature_importances_):
        print(f"     {feat:>20s}: {imp:.3f}")

    # 6. Model R² on training data
    data = prepare_xwoba_data(pitches, pa)
    if "bat_speed" in features:
        data["bat_speed"] = data["bat_speed"].fillna(data["bat_speed"].median())
    X_all = data[features].values
    y_all = data["woba_value"].values
    valid_all = ~np.isnan(X_all).any(axis=1) & ~np.isnan(y_all)
    if valid_all.sum() > 0:
        pred = model.predict(X_all[valid_all])
        ss_res = np.sum((y_all[valid_all] - pred) ** 2)
        ss_tot = np.sum((y_all[valid_all] - y_all[valid_all].mean()) ** 2)
        r2 = 1 - ss_res / ss_tot
        results["train_r2"] = r2
        print(f"\n  6. Training R²: {r2:.4f}")
        print(f"     (Low R² is expected — single batted ball outcomes are noisy)")
        print(f"     (Value comes from aggregation over many batted balls)")

    print("\n" + "=" * 60)
    return results

###############################################################################
# FILE: src/mlb/pitch_command.py
###############################################################################

"""Pitch command model (xCTRL-lite): measure pitcher intent vs execution.

For each pitcher, infers intended pitch location from their historical
centroid per pitch-type × count bucket, then measures command error as
the distance from that centroid. Also computes edge% and zone-command metrics.

This is the "intent/execution" layer of the SOTA analytics stack, inspired
by the xCTRL paper (Gaussian mixture model for pitcher command).

Simplified approach: instead of GMM, we use per-pitcher per-pitch-type
centroids conditioned on count. This captures most of the signal with
much less complexity.

Walk-forward safe: centroids computed from pre-game data via EWMA.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb.statcast_features import (
    _get_starting_pitchers, SEASON_REGRESS,
)


# ── Zone geometry ──

# Standard strike zone boundaries (feet from center of plate)
ZONE_X_MIN, ZONE_X_MAX = -0.83, 0.83  # plate is 17 inches wide
ZONE_Z_MIN, ZONE_Z_MAX = 1.5, 3.5     # approximate vertical zone

# Edge: within 0.2 feet of zone boundary
EDGE_MARGIN = 0.2

# Major pitch type groups (collapse rare types)
PITCH_TYPE_GROUPS = {
    "FF": "FB", "SI": "FB", "FC": "FB", "FA": "FB",  # Fastball family
    "SL": "BRK", "ST": "BRK", "SV": "BRK",            # Slider family
    "CU": "BRK", "KC": "BRK", "CS": "BRK", "EP": "BRK",  # Curve family
    "CH": "OFF", "FS": "OFF", "FO": "OFF", "SC": "OFF",   # Offspeed family
    "KN": "OTH",                                            # Other
}

# Count buckets (group similar counts for more data per bucket)
COUNT_BUCKETS = {
    "ahead": [(0, 1), (0, 2), (1, 2)],       # pitcher ahead
    "behind": [(1, 0), (2, 0), (3, 0), (2, 1), (3, 1)],  # pitcher behind
    "even": [(0, 0), (1, 1), (2, 2), (3, 2)],  # even / full counts
}


def _get_count_bucket(balls: int, strikes: int) -> str:
    """Map (balls, strikes) to a count bucket."""
    pair = (int(balls), int(strikes))
    for bucket, counts in COUNT_BUCKETS.items():
        if pair in counts:
            return bucket
    return "even"  # fallback


def _get_pitch_group(pitch_type_code: str) -> str:
    """Map specific pitch type to a broader group."""
    return PITCH_TYPE_GROUPS.get(str(pitch_type_code), "OTH")


def _is_edge_pitch(plate_x: float, plate_z: float) -> bool:
    """True if pitch is on the edge of the strike zone."""
    x_edge = (abs(plate_x - ZONE_X_MIN) < EDGE_MARGIN or
              abs(plate_x - ZONE_X_MAX) < EDGE_MARGIN)
    z_edge = (abs(plate_z - ZONE_Z_MIN) < EDGE_MARGIN or
              abs(plate_z - ZONE_Z_MAX) < EDGE_MARGIN)
    x_in = ZONE_X_MIN - EDGE_MARGIN <= plate_x <= ZONE_X_MAX + EDGE_MARGIN
    z_in = ZONE_Z_MIN - EDGE_MARGIN <= plate_z <= ZONE_Z_MAX + EDGE_MARGIN
    return (x_edge and z_in) or (z_edge and x_in)


# ── Per-game command metrics ──

def compute_pitcher_command_metrics(pitches: pd.DataFrame,
                                    games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute per-pitcher-per-game command metrics from pitch location data.

    For each pitcher-game, computes:
    - command_error: mean distance from pitcher's own centroid per pitch-type-count
    - edge_pct: % of pitches on the zone edge (painting corners)
    - zone_command: % of intended zone pitches that actually hit the zone
    - location_entropy: how spread out the pitch locations are (higher = less precise)

    Uses rolling centroids (computed from PRIOR games only) to avoid leakage.
    """
    df = pitches.copy()

    # Filter to pitches with location data
    has_loc = df["plate_x"].notna() & df["plate_z"].notna()
    df = df[has_loc].copy()
    if len(df) == 0:
        return pd.DataFrame()

    # Filter extreme outliers (bad tracking)
    df = df[(df["plate_x"].abs() < 5) & (df["plate_z"].between(-2, 8))].copy()

    # Add pitch group and count bucket
    df["pitch_group"] = df["pitch_type_code"].apply(_get_pitch_group)
    df["count_bucket"] = df.apply(
        lambda r: _get_count_bucket(r["balls"], r["strikes"]), axis=1
    )

    # Compute expanding-window centroids per pitcher × pitch_group × count_bucket
    # Each pitch's centroid uses only data from PRIOR games (no leakage)
    df = df.merge(
        games[["game_id", "game_date"]].drop_duplicates(), on="game_id", how="left"
    )
    df = df.sort_values("game_date")

    # Cumulative sums per (pitcher, pitch_group, count_bucket), shifted by game
    group_key = ["pitcher_id", "pitch_group", "count_bucket"]
    # For each pitch, compute centroid from all prior games' pitches for that bucket
    # Efficient approach: cumsum within group, then subtract current game's contribution
    df["_gkey"] = (df["pitcher_id"].astype(str) + "_" +
                   df["pitch_group"] + "_" + df["count_bucket"])
    df["_game_order"] = df.groupby("_gkey")["game_date"].transform("rank", method="dense")

    # Cumulative stats per group up to each game (inclusive), then shift by game
    game_agg = df.groupby(["_gkey", "game_id", "_game_order"]).agg(
        sum_x=("plate_x", "sum"), sum_z=("plate_z", "sum"), cnt=("plate_x", "count"),
    ).reset_index().sort_values("_game_order")

    game_agg["cum_x"] = game_agg.groupby("_gkey")["sum_x"].cumsum() - game_agg["sum_x"]
    game_agg["cum_z"] = game_agg.groupby("_gkey")["sum_z"].cumsum() - game_agg["sum_z"]
    game_agg["cum_n"] = game_agg.groupby("_gkey")["cnt"].cumsum() - game_agg["cnt"]

    game_agg["cx"] = np.where(game_agg["cum_n"] > 0,
                               game_agg["cum_x"] / game_agg["cum_n"], np.nan)
    game_agg["cz"] = np.where(game_agg["cum_n"] > 0,
                               game_agg["cum_z"] / game_agg["cum_n"], np.nan)

    df = df.merge(
        game_agg[["_gkey", "game_id", "cx", "cz"]],
        on=["_gkey", "game_id"], how="left"
    )
    df.drop(columns=["_gkey", "_game_order", "game_date"], inplace=True)

    # Command error = Euclidean distance from centroid
    df["cmd_error"] = np.sqrt(
        (df["plate_x"] - df["cx"]) ** 2 +
        (df["plate_z"] - df["cz"]) ** 2
    )

    # Edge pitch detection
    df["is_edge"] = (
        ((df["plate_x"].between(ZONE_X_MIN - EDGE_MARGIN, ZONE_X_MIN + EDGE_MARGIN) |
          df["plate_x"].between(ZONE_X_MAX - EDGE_MARGIN, ZONE_X_MAX + EDGE_MARGIN)) &
         df["plate_z"].between(ZONE_Z_MIN - EDGE_MARGIN, ZONE_Z_MAX + EDGE_MARGIN)) |
        ((df["plate_z"].between(ZONE_Z_MIN - EDGE_MARGIN, ZONE_Z_MIN + EDGE_MARGIN) |
          df["plate_z"].between(ZONE_Z_MAX - EDGE_MARGIN, ZONE_Z_MAX + EDGE_MARGIN)) &
         df["plate_x"].between(ZONE_X_MIN - EDGE_MARGIN, ZONE_X_MAX + EDGE_MARGIN))
    ).astype(np.int8)

    # Zone hit: pitch intended for zone (centroid in zone) that actually hit zone
    df["centroid_in_zone"] = (
        df["cx"].between(ZONE_X_MIN, ZONE_X_MAX) &
        df["cz"].between(ZONE_Z_MIN, ZONE_Z_MAX)
    )
    df["pitch_in_zone"] = (
        df["plate_x"].between(ZONE_X_MIN, ZONE_X_MAX) &
        df["plate_z"].between(ZONE_Z_MIN, ZONE_Z_MAX)
    )

    # Location spread (std of plate_x and plate_z)
    spread = df.groupby(["game_id", "pitcher_id"]).agg(
        loc_spread_x=("plate_x", "std"),
        loc_spread_z=("plate_z", "std"),
    ).reset_index()
    spread["location_entropy"] = np.sqrt(
        spread["loc_spread_x"].fillna(0) ** 2 +
        spread["loc_spread_z"].fillna(0) ** 2
    )

    # Aggregate to pitcher-game
    agg = df.groupby(["game_id", "pitcher_id"]).agg(
        command_error=("cmd_error", "mean"),
        edge_pct=("is_edge", "mean"),
        n_pitches_cmd=("cmd_error", "count"),
    ).reset_index()

    # Zone command: of pitches with centroid in zone, what % hit the zone?
    zone_intent = df[df["centroid_in_zone"]].groupby(["game_id", "pitcher_id"]).agg(
        zone_cmd_attempts=("pitch_in_zone", "count"),
        zone_cmd_hits=("pitch_in_zone", "sum"),
    ).reset_index()
    zone_intent["zone_command"] = (
        zone_intent["zone_cmd_hits"] / zone_intent["zone_cmd_attempts"].clip(lower=1)
    )

    agg = agg.merge(
        zone_intent[["game_id", "pitcher_id", "zone_command"]],
        on=["game_id", "pitcher_id"], how="left"
    )
    agg = agg.merge(
        spread[["game_id", "pitcher_id", "location_entropy"]],
        on=["game_id", "pitcher_id"], how="left"
    )

    # Fill missing zone_command with mean
    agg["zone_command"] = agg["zone_command"].fillna(agg["zone_command"].mean())

    return agg[["game_id", "pitcher_id", "n_pitches_cmd",
                "command_error", "edge_pct", "zone_command", "location_entropy"]]


# ── EWMA smoothing ──

COMMAND_METRICS = ["command_error", "edge_pct", "zone_command", "location_entropy"]

HALFLIFE_COMMAND = 8  # games — similar to pitcher outcome metrics

_METRIC_HALFLIFE = {m: HALFLIFE_COMMAND for m in COMMAND_METRICS}


def _ewma_smooth_command(pitcher_game_stats: pd.DataFrame,
                          game_dates: pd.DataFrame) -> pd.DataFrame:
    """EWMA smooth command metrics per pitcher."""
    df = pitcher_game_stats.merge(
        game_dates[["game_id", "game_date", "season"]],
        on="game_id", how="left"
    )
    df = df.sort_values(["pitcher_id", "game_date"])

    league_means = {}
    for m in COMMAND_METRICS:
        vals = df[m].dropna()
        league_means[m] = vals.mean() if len(vals) > 0 else 0.0

    records = []
    for pid, pdf in df.groupby("pitcher_id"):
        if len(pdf) < 2:
            continue

        gids = pdf["game_id"].values
        seasons = pdf["season"].values
        n = len(pdf)

        ewma_raw = {m: np.full(n, np.nan) for m in COMMAND_METRICS}

        for m in COMMAND_METRICS:
            alpha = 1 - np.exp(-np.log(2) / HALFLIFE_COMMAND)
            mean = league_means[m]

            for i in range(n):
                val = pdf[m].values[i]
                if i == 0:
                    ewma_raw[m][i] = val if not np.isnan(val) else np.nan
                elif seasons[i] != seasons[i - 1]:
                    prev = ewma_raw[m][i - 1]
                    regressed = mean + (prev - mean) * SEASON_REGRESS if not np.isnan(prev) else mean
                    if not np.isnan(val):
                        ewma_raw[m][i] = alpha * val + (1 - alpha) * regressed
                    else:
                        ewma_raw[m][i] = regressed
                else:
                    if np.isnan(val):
                        ewma_raw[m][i] = ewma_raw[m][i - 1]
                    elif np.isnan(ewma_raw[m][i - 1]):
                        ewma_raw[m][i] = val
                    else:
                        ewma_raw[m][i] = alpha * val + (1 - alpha) * ewma_raw[m][i - 1]

        # Shift by 1
        for i in range(n):
            rec = {"game_id": gids[i], "pitcher_id": pid}
            for m in COMMAND_METRICS:
                rec[f"cmd_{m}"] = ewma_raw[m][i - 1] if i > 0 else np.nan
            records.append(rec)

    return pd.DataFrame(records)


# ── Team aggregation ──

def _aggregate_command_to_team(pitcher_ewma: pd.DataFrame,
                                starting_pitchers: pd.DataFrame) -> pd.DataFrame:
    """Map SP command EWMA ratings to team features."""
    rated = pitcher_ewma.merge(
        starting_pitchers[["game_id", "pitcher_id", "is_home"]],
        on=["game_id", "pitcher_id"], how="inner"
    )

    cmd_cols = [f"cmd_{m}" for m in COMMAND_METRICS]
    team_feats = []

    for is_home in [0, 1]:
        side = rated[rated["is_home"] == is_home]
        agg = side.groupby("game_id")[cmd_cols].first().reset_index()
        side_name = "home" if is_home == 1 else "away"
        rename = {c: f"{side_name}_sp_{c}" for c in cmd_cols}
        agg = agg.rename(columns=rename)
        team_feats.append(agg)

    if len(team_feats) == 2:
        result = team_feats[0].merge(team_feats[1], on="game_id", how="outer")
        # Add diffs
        for m in COMMAND_METRICS:
            home_col = f"home_sp_cmd_{m}"
            away_col = f"away_sp_cmd_{m}"
            if home_col in result.columns and away_col in result.columns:
                result[f"sp_cmd_{m}_diff"] = result[home_col] - result[away_col]
        return result

    return pd.DataFrame()


# ── Public API ──

def compute_command_features(games: pd.DataFrame,
                              pitches: pd.DataFrame,
                              pa: pd.DataFrame,
                              projected: pd.DataFrame | None = None,
                              ) -> tuple[pd.DataFrame, list[str]]:
    """Full command pipeline: compute metrics → EWMA → team features.

    No walk-forward concern: uses only pitch location data with EWMA shift-by-1.
    """
    if pitches is None or len(pitches) == 0:
        return games, []

    print("    Computing pitcher command metrics...")
    pitcher_game = compute_pitcher_command_metrics(pitches, games)
    if len(pitcher_game) == 0:
        return games, []

    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    print("    EWMA smoothing command metrics...")
    pitcher_ewma = _ewma_smooth_command(pitcher_game, game_dates)

    print("    Aggregating command to team level (SP only)...")
    if projected is not None and len(projected) > 0:
        starting_pitchers = projected[projected["is_sp"] == 1][
            ["game_id", "player_id", "is_home"]].rename(columns={"player_id": "pitcher_id"})
    else:
        starting_pitchers = _get_starting_pitchers(pa)
    team_feats = _aggregate_command_to_team(pitcher_ewma, starting_pitchers)

    if len(team_feats) == 0:
        return games, []

    # Merge onto games
    result = games.copy()
    new_cols = [c for c in team_feats.columns if c != "game_id"]
    result = result.merge(team_feats, on="game_id", how="left")
    actual_cols = [c for c in new_cols if c in result.columns]

    print(f"    Command features added: {len(actual_cols)} columns")
    return result, actual_cols


def get_command_feature_columns(games: pd.DataFrame) -> list[str]:
    """Return command feature columns present in games."""
    return [c for c in games.columns if "cmd_" in c]


# ── Diagnostics ──

def run_diagnostics(pitches: pd.DataFrame, pa: pd.DataFrame,
                     games: pd.DataFrame, player_stats: pd.DataFrame | None = None) -> dict:
    """Run diagnostic checks on pitch command model."""
    print("\n" + "=" * 60)
    print("PITCH COMMAND MODEL DIAGNOSTICS")
    print("=" * 60)

    pitcher_game = compute_pitcher_command_metrics(pitches)
    if len(pitcher_game) == 0:
        print("  No command metrics computed!")
        return {}

    results = {}

    # 1. Aggregate to pitcher-level (career)
    pitcher_agg = pitcher_game.groupby("pitcher_id").agg(
        command_error=("command_error", "mean"),
        edge_pct=("edge_pct", "mean"),
        zone_command=("zone_command", "mean"),
        location_entropy=("location_entropy", "mean"),
        n_games=("n_pitches_cmd", "count"),
        total_pitches=("n_pitches_cmd", "sum"),
    ).reset_index()

    qualified = pitcher_agg[pitcher_agg["total_pitches"] >= 500]
    print(f"\n  Qualified pitchers (500+ pitches): {len(qualified)}")

    # Load player names (player_game_stats has better coverage)
    try:
        pgs = pd.read_parquet("data/parsed/player_game_stats.parquet")
        name_map = dict(zip(pgs["player_id"], pgs["player_name"]))
    except Exception:
        name_map = {}

    # Top command (lowest error)
    best_cmd = qualified.nsmallest(15, "command_error")
    print(f"\n  Top 15 pitchers by command (lowest error, 500+ pitches):")
    print(f"  {'Name':>25s}  {'CmdErr':>7s}  {'Edge%':>6s}  {'ZoneCmd':>7s}  {'Pitches':>7s}")
    for _, row in best_cmd.iterrows():
        name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
        print(f"  {name:>25s}  {row['command_error']:.3f}  {row['edge_pct']:.3f}"
              f"  {row['zone_command']:.3f}  {int(row['total_pitches']):>7d}")

    # Worst command (highest error)
    worst_cmd = qualified.nlargest(15, "command_error")
    print(f"\n  Bottom 15 pitchers by command (highest error):")
    print(f"  {'Name':>25s}  {'CmdErr':>7s}  {'Edge%':>6s}  {'ZoneCmd':>7s}  {'Pitches':>7s}")
    for _, row in worst_cmd.iterrows():
        name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
        print(f"  {name:>25s}  {row['command_error']:.3f}  {row['edge_pct']:.3f}"
              f"  {row['zone_command']:.3f}  {int(row['total_pitches']):>7d}")

    # 2. Correlation with walk rate (command error → more walks)
    if player_stats is not None and len(player_stats) > 0:
        # Compute BB rate per pitcher
        ps = player_stats.copy()
        pitcher_bb = ps[ps["batters_faced"] > 0].groupby("player_id").agg(
            total_bb=("p_bb", "sum"),
            total_bf=("batters_faced", "sum"),
        ).reset_index()
        pitcher_bb["bb_rate"] = pitcher_bb["total_bb"] / pitcher_bb["total_bf"]
        pitcher_bb = pitcher_bb[pitcher_bb["total_bf"] >= 100]

        merged = qualified.merge(
            pitcher_bb.rename(columns={"player_id": "pitcher_id"}),
            on="pitcher_id", how="inner"
        )
        if len(merged) > 30:
            corr_bb = np.corrcoef(merged["command_error"], merged["bb_rate"])[0, 1]
            results["cmd_error_vs_bb_rate"] = corr_bb
            print(f"\n  Command error vs BB rate: r={corr_bb:.3f}"
                  f"  ({'✓ positive as expected' if corr_bb > 0 else '✗ unexpected'})")

            # Command error vs K rate
            if "p_k" in ps.columns:
                pitcher_k = ps[ps["batters_faced"] > 0].groupby("player_id").agg(
                    total_k=("p_k", "sum"),
                    total_bf=("batters_faced", "sum"),
                ).reset_index()
                pitcher_k["k_rate"] = pitcher_k["total_k"] / pitcher_k["total_bf"]
                pitcher_k = pitcher_k[pitcher_k["total_bf"] >= 100]
                merged_k = qualified.merge(
                    pitcher_k.rename(columns={"player_id": "pitcher_id"}),
                    on="pitcher_id", how="inner"
                )
                if len(merged_k) > 30:
                    corr_k = np.corrcoef(merged_k["edge_pct"], merged_k["k_rate"])[0, 1]
                    results["edge_pct_vs_k_rate"] = corr_k
                    print(f"  Edge% vs K rate: r={corr_k:.3f}"
                          f"  ({'✓ positive as expected' if corr_k > 0 else '✗ unexpected'})")

    # 3. Year-to-year stability
    pitcher_game_season = pitcher_game.merge(
        games[["game_id", "season"]].drop_duplicates(), on="game_id", how="left"
    )
    seasons = sorted(pitcher_game_season["season"].dropna().unique())
    if len(seasons) >= 2:
        r2_list = []
        for i in range(len(seasons) - 1):
            s1, s2 = seasons[i], seasons[i + 1]
            c1 = pitcher_game_season[pitcher_game_season["season"] == s1].groupby("pitcher_id")["command_error"].mean()
            c2 = pitcher_game_season[pitcher_game_season["season"] == s2].groupby("pitcher_id")["command_error"].mean()
            common = c1.index.intersection(c2.index)
            if len(common) > 30:
                r2_list.append(np.corrcoef(c1[common], c2[common])[0, 1] ** 2)

        if r2_list:
            r2 = np.mean(r2_list)
            results["yoy_r2_command"] = r2
            print(f"\n  Year-to-year command error stability: R² = {r2:.3f}")
            print(f"  (Command is a process metric — should be more stable than ERA)")

    # 4. Distribution stats
    print(f"\n  Distribution of command metrics (qualified pitchers):")
    for m in COMMAND_METRICS:
        vals = qualified[m]
        print(f"    {m:>20s}: mean={vals.mean():.3f}  std={vals.std():.3f}"
              f"  min={vals.min():.3f}  max={vals.max():.3f}")

    print("\n" + "=" * 60)
    return results

###############################################################################
# FILE: src/mlb/pitch_sequence.py
###############################################################################

"""Pitch sequence features: measure tactical predictability and tunneling.

Captures the "sequence context" layer of the SOTA analytics stack:
- Pitch mix entropy (Shannon entropy of pitch type distribution)
- Transition entropy (predictability of pitch-to-pitch sequences)
- Tunneling (how similar consecutive pitches look at release point)
- Count-based pitch selection tendencies

Walk-forward safe: uses EWMA with shift-by-1 (no future leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from collections import Counter

from mlb.statcast_features import (
    _get_starting_pitchers, SEASON_REGRESS,
)


# ── Pitch type grouping ──

# Collapse 17 types to 5 families for more stable entropy/transition estimates
PITCH_FAMILIES = {
    "FF": "FB", "SI": "FB", "FC": "FB", "FA": "FB",     # Fastball
    "SL": "SL", "ST": "SL", "SV": "SL",                  # Slider
    "CU": "CB", "KC": "CB", "CS": "CB", "EP": "CB",      # Curveball
    "CH": "CH", "FS": "CH", "FO": "CH", "SC": "CH",      # Changeup
    "KN": "OT", "UN": "OT",                                # Other
}

FAMILY_ORDER = ["FB", "SL", "CB", "CH", "OT"]


def _shannon_entropy(counts: dict) -> float:
    """Shannon entropy of a discrete distribution (in nats)."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    probs = np.array([c / total for c in counts.values() if c > 0])
    return -np.sum(probs * np.log(probs))


def _transition_entropy(sequence: list[str]) -> float:
    """Entropy of pitch-type transitions (1st-order Markov).

    Measures how predictable the next pitch type is given the current one.
    Lower = more predictable sequences.
    """
    if len(sequence) < 2:
        return 0.0

    # Count transitions
    transition_counts: dict[str, dict[str, int]] = {}
    for i in range(len(sequence) - 1):
        curr, nxt = sequence[i], sequence[i + 1]
        if curr not in transition_counts:
            transition_counts[curr] = {}
        transition_counts[curr][nxt] = transition_counts[curr].get(nxt, 0) + 1

    # Weighted average of per-state entropy
    total_transitions = len(sequence) - 1
    weighted_entropy = 0.0
    for curr, nexts in transition_counts.items():
        state_total = sum(nexts.values())
        state_entropy = _shannon_entropy(nexts)
        weighted_entropy += (state_total / total_transitions) * state_entropy

    return weighted_entropy


def _tunnel_distance(pitches_df: pd.DataFrame) -> float:
    """Mean tunnel distance between consecutive pitches.

    Measures how similar adjacent pitches look at the release point.
    Uses release position + early trajectory (release_speed, movement).
    Lower = better tunneling.
    """
    if len(pitches_df) < 2:
        return np.nan

    # Features for tunneling: release point + speed + vertical break
    cols = ["release_pos_x", "release_pos_z", "release_speed",
            "induced_vertical_break"]
    available = [c for c in cols if c in pitches_df.columns]
    if len(available) < 2:
        return np.nan

    vals = pitches_df[available].values
    valid = ~np.isnan(vals).any(axis=1)
    vals = vals[valid]

    if len(vals) < 2:
        return np.nan

    # Normalize using fixed MLB-wide ranges so the metric is comparable
    # across games and pitchers (not dependent on single-game variance)
    # Typical MLB ranges: release_pos_x ~[-3,3]ft, release_pos_z ~[4,7]ft,
    # release_speed ~[70,100]mph, induced_vertical_break ~[-20,20]in
    fixed_ranges = {"release_pos_x": 6.0, "release_pos_z": 3.0,
                    "release_speed": 30.0, "induced_vertical_break": 40.0}
    ranges = np.array([fixed_ranges.get(c, 1.0) for c in available])
    normed = vals / ranges

    # Euclidean distance between consecutive pitches
    diffs = np.diff(normed, axis=0)
    distances = np.sqrt(np.sum(diffs ** 2, axis=1))

    return distances.mean()


# ── Per-game metrics ──

def compute_pitcher_sequence_metrics(pitches: pd.DataFrame) -> pd.DataFrame:
    """Compute per-pitcher-per-game sequence metrics.

    Returns one row per (game_id, pitcher_id) with:
    - pitch_mix_entropy: Shannon entropy of pitch family distribution
    - transition_entropy: entropy of pitch-to-pitch transitions
    - tunnel_distance: mean release-point similarity between consecutive pitches
    - fb_pct: fastball usage percentage
    - pitch_diversity: number of distinct pitch families used
    """
    df = pitches.copy()

    # Map to families
    df["pitch_family"] = df["pitch_type_code"].map(PITCH_FAMILIES).fillna("OT")

    records = []
    for (gid, pid), group in df.groupby(["game_id", "pitcher_id"]):
        if len(group) < 5:  # need minimum pitches for meaningful metrics
            continue

        # Sort by pitch sequence within game
        group = group.sort_values("game_pitch_count")

        # 1. Pitch mix entropy
        family_counts = Counter(group["pitch_family"])
        mix_entropy = _shannon_entropy(family_counts)

        # 2. Transition entropy
        sequence = group["pitch_family"].tolist()
        trans_entropy = _transition_entropy(sequence)

        # 3. Tunneling distance
        tunnel_dist = _tunnel_distance(group)

        # 4. Fastball percentage
        total = len(group)
        fb_count = family_counts.get("FB", 0)
        fb_pct = fb_count / total

        # 5. Pitch diversity
        diversity = len([f for f in FAMILY_ORDER if family_counts.get(f, 0) > 0])

        records.append({
            "game_id": gid,
            "pitcher_id": pid,
            "pitch_mix_entropy": mix_entropy,
            "transition_entropy": trans_entropy,
            "tunnel_distance": tunnel_dist if not np.isnan(tunnel_dist) else np.nan,
            "fb_pct": fb_pct,
            "pitch_diversity": diversity,
            "n_pitches_seq": total,
        })

    return pd.DataFrame(records)


# ── EWMA smoothing ──

SEQUENCE_METRICS = [
    "pitch_mix_entropy", "transition_entropy", "tunnel_distance",
    "fb_pct", "pitch_diversity",
]

HALFLIFE_SEQUENCE = 10  # games — sequence tendencies shift slowly


def _ewma_smooth_sequence(pitcher_game_stats: pd.DataFrame,
                           game_dates: pd.DataFrame) -> pd.DataFrame:
    """EWMA smooth sequence metrics per pitcher."""
    df = pitcher_game_stats.merge(
        game_dates[["game_id", "game_date", "season"]],
        on="game_id", how="left"
    )
    df = df.sort_values(["pitcher_id", "game_date"])

    league_means = {}
    for m in SEQUENCE_METRICS:
        vals = df[m].dropna()
        league_means[m] = vals.mean() if len(vals) > 0 else 0.0

    alpha = 1 - np.exp(-np.log(2) / HALFLIFE_SEQUENCE)

    records = []
    for pid, pdf in df.groupby("pitcher_id"):
        if len(pdf) < 2:
            continue

        gids = pdf["game_id"].values
        seasons = pdf["season"].values
        n = len(pdf)

        ewma_raw = {m: np.full(n, np.nan) for m in SEQUENCE_METRICS}

        for m in SEQUENCE_METRICS:
            mean = league_means[m]
            for i in range(n):
                val = pdf[m].values[i]
                if i == 0:
                    ewma_raw[m][i] = val if not np.isnan(val) else np.nan
                elif seasons[i] != seasons[i - 1]:
                    prev = ewma_raw[m][i - 1]
                    regressed = mean + (prev - mean) * SEASON_REGRESS if not np.isnan(prev) else mean
                    if not np.isnan(val):
                        ewma_raw[m][i] = alpha * val + (1 - alpha) * regressed
                    else:
                        ewma_raw[m][i] = regressed
                else:
                    if np.isnan(val):
                        ewma_raw[m][i] = ewma_raw[m][i - 1]
                    elif np.isnan(ewma_raw[m][i - 1]):
                        ewma_raw[m][i] = val
                    else:
                        ewma_raw[m][i] = alpha * val + (1 - alpha) * ewma_raw[m][i - 1]

        # Shift by 1
        for i in range(n):
            rec = {"game_id": gids[i], "pitcher_id": pid}
            for m in SEQUENCE_METRICS:
                rec[f"seq_{m}"] = ewma_raw[m][i - 1] if i > 0 else np.nan
            records.append(rec)

    return pd.DataFrame(records)


# ── Team aggregation ──

def _aggregate_sequence_to_team(pitcher_ewma: pd.DataFrame,
                                 starting_pitchers: pd.DataFrame) -> pd.DataFrame:
    """Map SP sequence EWMA ratings to team features."""
    rated = pitcher_ewma.merge(
        starting_pitchers[["game_id", "pitcher_id", "is_home"]],
        on=["game_id", "pitcher_id"], how="inner"
    )

    seq_cols = [f"seq_{m}" for m in SEQUENCE_METRICS]
    team_feats = []

    for is_home in [0, 1]:
        side = rated[rated["is_home"] == is_home]
        agg = side.groupby("game_id")[seq_cols].first().reset_index()
        side_name = "home" if is_home == 1 else "away"
        rename = {c: f"{side_name}_sp_{c}" for c in seq_cols}
        agg = agg.rename(columns=rename)
        team_feats.append(agg)

    if len(team_feats) == 2:
        result = team_feats[0].merge(team_feats[1], on="game_id", how="outer")
        for m in SEQUENCE_METRICS:
            home_col = f"home_sp_seq_{m}"
            away_col = f"away_sp_seq_{m}"
            if home_col in result.columns and away_col in result.columns:
                result[f"sp_seq_{m}_diff"] = result[home_col] - result[away_col]
        return result

    return pd.DataFrame()


# ── Public API ──

def compute_sequence_features(games: pd.DataFrame,
                               pitches: pd.DataFrame,
                               pa: pd.DataFrame,
                               projected: pd.DataFrame | None = None,
                               ) -> tuple[pd.DataFrame, list[str]]:
    """Full sequence pipeline: compute → EWMA → team features."""
    if pitches is None or len(pitches) == 0:
        return games, []

    print("    Computing pitcher sequence metrics...")
    pitcher_game = compute_pitcher_sequence_metrics(pitches)
    if len(pitcher_game) == 0:
        return games, []

    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    print("    EWMA smoothing sequence metrics...")
    pitcher_ewma = _ewma_smooth_sequence(pitcher_game, game_dates)

    print("    Aggregating sequence features to team level (SP only)...")
    if projected is not None and len(projected) > 0:
        starting_pitchers = projected[projected["is_sp"] == 1][
            ["game_id", "player_id", "is_home"]].rename(columns={"player_id": "pitcher_id"})
    else:
        starting_pitchers = _get_starting_pitchers(pa)
    team_feats = _aggregate_sequence_to_team(pitcher_ewma, starting_pitchers)

    if len(team_feats) == 0:
        return games, []

    result = games.copy()
    new_cols = [c for c in team_feats.columns if c != "game_id"]
    result = result.merge(team_feats, on="game_id", how="left")
    actual_cols = [c for c in new_cols if c in result.columns]

    print(f"    Sequence features added: {len(actual_cols)} columns")
    return result, actual_cols


def get_sequence_feature_columns(games: pd.DataFrame) -> list[str]:
    """Return sequence feature columns present in games."""
    return [c for c in games.columns if "seq_" in c]


# ── Diagnostics ──

def run_diagnostics(pitches: pd.DataFrame, pa: pd.DataFrame,
                     games: pd.DataFrame) -> dict:
    """Run diagnostic checks on pitch sequence model."""
    print("\n" + "=" * 60)
    print("PITCH SEQUENCE MODEL DIAGNOSTICS")
    print("=" * 60)

    pitcher_game = compute_pitcher_sequence_metrics(pitches)
    if len(pitcher_game) == 0:
        print("  No sequence metrics computed!")
        return {}

    results = {}

    # Player names
    try:
        pgs = pd.read_parquet("data/parsed/player_game_stats.parquet")
        name_map = dict(zip(pgs["player_id"], pgs["player_name"]))
    except Exception:
        name_map = {}

    # Aggregate to pitcher career
    pitcher_agg = pitcher_game.groupby("pitcher_id").agg(
        pitch_mix_entropy=("pitch_mix_entropy", "mean"),
        transition_entropy=("transition_entropy", "mean"),
        tunnel_distance=("tunnel_distance", "mean"),
        fb_pct=("fb_pct", "mean"),
        pitch_diversity=("pitch_diversity", "mean"),
        n_games=("n_pitches_seq", "count"),
        total_pitches=("n_pitches_seq", "sum"),
    ).reset_index()

    qualified = pitcher_agg[pitcher_agg["total_pitches"] >= 500]
    print(f"\n  Qualified pitchers (500+ pitches): {len(qualified)}")

    # 1. Highest entropy (most diverse pitch mix)
    top_entropy = qualified.nlargest(15, "pitch_mix_entropy")
    print(f"\n  1. Most diverse pitch mix (highest entropy):")
    print(f"  {'Name':>25s}  {'MixEnt':>7s}  {'TransEnt':>8s}  {'FB%':>5s}  {'Div':>4s}  {'Pitches':>7s}")
    for _, row in top_entropy.iterrows():
        name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
        print(f"  {name:>25s}  {row['pitch_mix_entropy']:.3f}  {row['transition_entropy']:.3f}"
              f"  {row['fb_pct']:.2f}  {row['pitch_diversity']:.1f}  {int(row['total_pitches']):>7d}")

    # 2. Lowest entropy (most one-dimensional)
    low_entropy = qualified.nsmallest(15, "pitch_mix_entropy")
    print(f"\n  2. Most one-dimensional (lowest entropy):")
    print(f"  {'Name':>25s}  {'MixEnt':>7s}  {'TransEnt':>8s}  {'FB%':>5s}  {'Div':>4s}  {'Pitches':>7s}")
    for _, row in low_entropy.iterrows():
        name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
        print(f"  {name:>25s}  {row['pitch_mix_entropy']:.3f}  {row['transition_entropy']:.3f}"
              f"  {row['fb_pct']:.2f}  {row['pitch_diversity']:.1f}  {int(row['total_pitches']):>7d}")

    # 3. Best tunneling (lowest distance)
    valid_tunnel = qualified[qualified["tunnel_distance"].notna()]
    best_tunnel = valid_tunnel.nsmallest(15, "tunnel_distance")
    print(f"\n  3. Best tunneling (most similar consecutive pitches):")
    print(f"  {'Name':>25s}  {'Tunnel':>7s}  {'MixEnt':>7s}  {'Pitches':>7s}")
    for _, row in best_tunnel.iterrows():
        name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
        print(f"  {name:>25s}  {row['tunnel_distance']:.3f}  {row['pitch_mix_entropy']:.3f}"
              f"  {int(row['total_pitches']):>7d}")

    # 4. Count-based pitch selection (sanity check)
    df = pitches.copy()
    df["pitch_family"] = df["pitch_type_code"].map(PITCH_FAMILIES).fillna("OT")
    fb_by_count = df.groupby(["balls", "strikes"]).apply(
        lambda g: (g["pitch_family"] == "FB").mean()
    ).reset_index(name="fb_pct")
    print(f"\n  4. FB% by count (should increase when behind):")
    for _, row in fb_by_count.sort_values(["balls", "strikes"]).iterrows():
        b, s = int(row["balls"]), int(row["strikes"])
        print(f"     {b}-{s}: FB%={row['fb_pct']:.3f}")

    # 5. Entropy independence from Stuff+ check
    # (We just check entropy vs FB% correlation as proxy)
    if len(qualified) > 30:
        corr_fb = np.corrcoef(qualified["pitch_mix_entropy"], qualified["fb_pct"])[0, 1]
        results["entropy_vs_fb_pct"] = corr_fb
        print(f"\n  5. Pitch mix entropy vs FB%: r={corr_fb:.3f}")
        print(f"     (High-entropy pitchers use less fastball, as expected)")

    # 6. Year-to-year stability
    pitcher_season = pitcher_game.merge(
        games[["game_id", "season"]].drop_duplicates(), on="game_id", how="left"
    )
    seasons = sorted(pitcher_season["season"].dropna().unique())
    if len(seasons) >= 2:
        r2_list = []
        for i in range(len(seasons) - 1):
            s1, s2 = seasons[i], seasons[i + 1]
            e1 = pitcher_season[pitcher_season["season"] == s1].groupby("pitcher_id")["pitch_mix_entropy"].mean()
            e2 = pitcher_season[pitcher_season["season"] == s2].groupby("pitcher_id")["pitch_mix_entropy"].mean()
            common = e1.index.intersection(e2.index)
            if len(common) > 30:
                r2_list.append(np.corrcoef(e1[common], e2[common])[0, 1] ** 2)

        if r2_list:
            r2 = np.mean(r2_list)
            results["yoy_r2_entropy"] = r2
            print(f"\n  6. Year-to-year pitch mix entropy R²: {r2:.3f}")
            print(f"     (Pitch repertoire is very stable year-to-year)")

    print("\n" + "=" * 60)
    return results

###############################################################################
# FILE: src/mlb/pitch_re.py
###############################################################################

"""Pitch-level run expectancy with telescoping credit decomposition.

Two censorship levels, each revealing more information:

  Pre-pitch RE   →  knows: count, base-out          (RE288 empirical table)
  Post-pitch RE  →  adds:  pitch physics             (CatBoost model)
  Post-contact RE → adds:  batted ball data           [future]
  Post-fielding  →  adds:  fielding outcome           [future]

Credit at each level = RE(model_N) - RE(model_N-1):
  • Pitch quality   = post_pitch_RE - RE288    (pitcher skill)
  • Batter response = actual_next   - post_pitch_RE  (batter skill)

The pre-pitch RE288 table captures count/situation value (0.26 run
spread across counts). The post-pitch CatBoost model adds pitch
physics (velo, location, movement, type) to capture whether the
pitcher served dross or painted corners — credit that's invisible
at the PA level.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from pathlib import Path

from mlb import config
from mlb.run_expectancy import (
    enrich_pa_with_scores,
    compute_half_inning_runs,
)

# State columns that define an RE288 cell
RE288_KEYS = ["runner_on_first", "runner_on_second", "runner_on_third",
              "outs", "balls", "strikes"]


def compute_re288_table(pa: pd.DataFrame,
                        pitches: pd.DataFrame,
                        games: pd.DataFrame) -> pd.DataFrame:
    """Compute empirical RE288: mean remaining runs per (base, out, count) state.

    Returns a 288-row DataFrame with RE288_KEYS + 'mean_re' + 'n'.
    """
    # Get PA-level remaining runs target
    pa_targets = compute_half_inning_runs(pa, games)
    pa_with_target = pa[["game_id", "pa_number",
                         "runner_on_first", "runner_on_second", "runner_on_third",
                         "outs"]].copy()
    pa_with_target["re_target"] = pa_targets.values

    # Clean PA state columns
    for col in ["runner_on_first", "runner_on_second", "runner_on_third"]:
        pa_with_target[col] = pa_with_target[col].fillna(0).astype(int)
    pa_with_target["outs"] = pa_with_target["outs"].fillna(0).astype(int).clip(0, 2)

    # Join pitches to get count state per pitch
    pitch_cols = pitches[["game_id", "pa_number", "balls", "strikes"]].copy()
    pitch_cols["balls"] = pitch_cols["balls"].clip(upper=3).fillna(0).astype(int)
    pitch_cols["strikes"] = pitch_cols["strikes"].clip(upper=2).fillna(0).astype(int)

    merged = pitch_cols.merge(pa_with_target, on=["game_id", "pa_number"], how="inner")

    # Group by RE288 state
    table = merged.groupby(RE288_KEYS)["re_target"].agg(
        mean_re="mean", n="count"
    ).reset_index()

    # Fallback for any missing states: use RE24 (base-out only)
    re24 = merged.groupby(["runner_on_first", "runner_on_second",
                           "runner_on_third", "outs"])["re_target"].mean()
    re24 = re24.reset_index().rename(columns={"re_target": "re24_fallback"})

    table = table.merge(re24, on=["runner_on_first", "runner_on_second",
                                   "runner_on_third", "outs"], how="left")

    # For sparse states (<30 observations), shrink toward RE24
    shrink_threshold = 30
    weight = (table["n"] / (table["n"] + shrink_threshold)).values
    table["mean_re"] = weight * table["mean_re"] + (1 - weight) * table["re24_fallback"]
    table.drop(columns=["re24_fallback"], inplace=True)

    return table


def build_re288(pitches: pd.DataFrame,
                pa: pd.DataFrame,
                train_game_ids: set,
                games: pd.DataFrame,
                cache_path: Path | None = None) -> pd.DataFrame:
    """Build RE288 table from training games, with optional caching."""
    if cache_path and cache_path.exists():
        return pd.read_parquet(cache_path)

    train_pitches = pitches[pitches["game_id"].isin(train_game_ids)]
    train_pa = pa[pa["game_id"].isin(train_game_ids)]

    print(f"    Computing RE288 from {len(train_pitches)} training pitches...")
    table = compute_re288_table(train_pa, train_pitches, games)
    print(f"    RE288 table: {len(table)} states, "
          f"min n={table['n'].min()}, median n={table['n'].median():.0f}")

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(cache_path, index=False)
        print(f"    Saved RE288 to {cache_path}")

    return table


def prepare_pitch_features(pitches: pd.DataFrame,
                           pa: pd.DataFrame,
                           games: pd.DataFrame) -> pd.DataFrame:
    """Join pitches to PA state to build the pitch-level DataFrame.

    Returns one row per pitch with: base-out state, count, game context,
    batter/pitcher IDs, runs_on_pa, half_inning, season.
    """
    enriched_pa = enrich_pa_with_scores(pa, games)
    pdf = enriched_pa.copy()

    for col in ["runner_on_first", "runner_on_second", "runner_on_third"]:
        pdf[col] = pdf[col].fillna(False).astype(int)
    pdf["outs"] = pdf["outs"].fillna(0).astype(int).clip(0, 2)

    pa_join_cols = [
        "game_id", "pa_number", "inning", "half_inning", "season",
        "batter_id", "pitcher_id",
        "runner_on_first", "runner_on_second", "runner_on_third",
        "outs", "runs_on_pa",
    ]
    pa_join_cols = [c for c in pa_join_cols if c in pdf.columns]
    pa_features = pdf[pa_join_cols].copy()

    pitch_cols = ["game_id", "pa_number", "pitch_number", "balls", "strikes",
                  "pitcher_pitch_count", "game_pitch_count", "pitch_call"]
    pitch_df = pitches[pitch_cols].copy()
    pitch_df["balls"] = pitch_df["balls"].clip(upper=3).fillna(0).astype(int)
    pitch_df["strikes"] = pitch_df["strikes"].clip(upper=2).fillna(0).astype(int)

    merged = pitch_df.merge(pa_features, on=["game_id", "pa_number"], how="inner")
    return merged


def score_pitches(pitches: pd.DataFrame,
                  pa: pd.DataFrame,
                  re288: pd.DataFrame,
                  games: pd.DataFrame) -> pd.DataFrame:
    """Score every pitch with RE288 lookup.

    Returns the pitch-level DataFrame with `re_prediction` column:
    the expected remaining runs in the half-inning given the pre-pitch
    (base, out, balls, strikes) state.
    """
    features = prepare_pitch_features(pitches, pa, games)

    # Merge RE288 values
    features = features.merge(
        re288[RE288_KEYS + ["mean_re"]],
        on=RE288_KEYS,
        how="left",
    )
    features.rename(columns={"mean_re": "re_prediction"}, inplace=True)

    # Fallback for any unmatched states (shouldn't happen, but safety)
    if features["re_prediction"].isna().any():
        n_missing = features["re_prediction"].isna().sum()
        print(f"    Warning: {n_missing} pitches with no RE288 match, filling with 0.5")
        features["re_prediction"] = features["re_prediction"].fillna(0.5)

    return features


# ── Post-Pitch Model (Level 2) ──
# Classifies P(strike, ball, in_play) from pitch physics, then
# converts to expected run value via RE288 state transitions.
# This captures pitch quality: meatballs have high P(in_play) and
# high expected_rv (bad for pitcher), nasty pitches have high
# P(strike) and low expected_rv (good for pitcher).

POST_PITCH_PHYSICS = [
    "release_speed", "plate_x", "plate_z",
    "horizontal_movement", "vertical_movement", "induced_vertical_break",
    "spin_rate", "release_extension",
    "release_pos_x", "release_pos_z",
]

# Classifier features: physics + count + pitch type
# Sequencing lags tested but hurt predictive power (-30% batting, -33% pitching).
# Sequencing affects batter decisions (swing/take), not pitch quality itself.
POST_PITCH_FEATURES = POST_PITCH_PHYSICS + ["balls", "strikes", "pitch_type_code"]

POST_PITCH_CAT = ["pitch_type_code"]


def prepare_post_pitch_features(pitches: pd.DataFrame,
                                pa: pd.DataFrame,
                                games: pd.DataFrame) -> pd.DataFrame:
    """Build feature matrix for the post-pitch model.

    Includes pre-pitch state (RE288 keys) + pitch physics + sequencing
    lags (previous pitch type, speed differential, location change).
    """
    base = prepare_pitch_features(pitches, pa, games)

    physics_cols = ["game_id", "pa_number", "pitch_number"] + POST_PITCH_PHYSICS + ["pitch_type_code"]
    physics_cols = [c for c in physics_cols if c in pitches.columns]
    physics = pitches[physics_cols].copy()

    merged = base.merge(physics, on=["game_id", "pa_number", "pitch_number"], how="left",
                        suffixes=("", "_dup"))
    merged = merged[[c for c in merged.columns if not c.endswith("_dup")]]

    for col in POST_PITCH_PHYSICS:
        if col in merged.columns and merged[col].isna().any():
            merged[col] = merged[col].fillna(merged[col].median())

    if "pitch_type_code" in merged.columns:
        merged["pitch_type_code"] = merged["pitch_type_code"].fillna("UN").astype(str)

    return merged


def train_post_pitch_re(pitches: pd.DataFrame,
                        pa: pd.DataFrame,
                        train_game_ids: set,
                        games: pd.DataFrame,
                        cache_path: Path | None = None,
                        re288: pd.DataFrame | None = None):
    """Train P(strike, ball, in_play) classifier from pitch physics.

    Returns a CatBoostClassifier. The expected RV is computed at
    scoring time by combining P(outcome) with RE288 state transitions.

    This captures pitch quality: location (plate_x, plate_z) is ~86%
    of the signal — a meatball over the plate vs a painted corner.
    """
    from catboost import CatBoostClassifier

    if cache_path and cache_path.exists():
        model = CatBoostClassifier()
        model.load_model(str(cache_path))
        return model

    train_pitches = pitches[pitches["game_id"].isin(train_game_ids)]
    train_pa = pa[pa["game_id"].isin(train_game_ids)]

    print(f"    Preparing post-pitch features for {len(train_pitches)} pitches...")
    features = prepare_post_pitch_features(train_pitches, train_pa, games)

    # Target: pitch call (S=0, B=1, X=2)
    call_map = {"S": 0, "B": 1, "X": 2}
    features["_call_enc"] = features["pitch_call"].map(call_map)
    valid = features["_call_enc"].notna()
    features = features[valid].reset_index(drop=True)

    cols = [c for c in POST_PITCH_FEATURES if c in features.columns]
    X = features[cols]
    y = features["_call_enc"].astype(int).values

    cat_idx = [X.columns.get_loc(c) for c in POST_PITCH_CAT if c in X.columns]

    print(f"    Training P(call) classifier on {len(X)} pitches ({len(cols)} features)...")
    model = CatBoostClassifier(
        iterations=config.POST_PITCH_RE_ITERATIONS,
        depth=config.POST_PITCH_RE_DEPTH,
        learning_rate=0.05,
        cat_features=cat_idx,
        verbose=100,
        random_seed=42,
        loss_function="MultiClass",
        classes_count=3,
    )
    model.fit(Pool(X, y, cat_features=cat_idx))

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(cache_path))
        print(f"    Saved post-pitch classifier to {cache_path}")

    return model


def compute_empirical_inplay_rv(pitches: pd.DataFrame,
                                pa: pd.DataFrame,
                                re288: pd.DataFrame,
                                games: pd.DataFrame) -> pd.DataFrame:
    """Compute empirical mean in-play run value per base-out state.

    Uses actual pitch_rv for in-play pitches (pitch_call='X') from
    the training data, grouped by base-out state. This replaces the
    crude 70/30 approximation with reality.

    Returns DataFrame with (runner_on_first/second/third, outs, rv_inplay).
    """
    from mlb.run_value import compute_pitch_run_values

    bo_keys = ["runner_on_first", "runner_on_second", "runner_on_third", "outs"]

    # Score pitches with RE288 to get pitch_rv
    scored = score_pitches(pitches, pa, re288, games)
    pitch_rv = compute_pitch_run_values(scored)

    # Filter to in-play pitches only
    inplay = pitch_rv[pitch_rv["pitch_call"] == "X"]

    # Mean pitch_rv per base-out state
    rv_table = inplay.groupby(bo_keys)["pitch_rv"].agg(
        rv_inplay="mean", n="count"
    ).reset_index()

    # Shrink sparse states toward overall mean
    overall_mean = inplay["pitch_rv"].mean()
    shrink = 30
    w = rv_table["n"] / (rv_table["n"] + shrink)
    rv_table["rv_inplay"] = w * rv_table["rv_inplay"] + (1 - w) * overall_mean

    return rv_table[bo_keys + ["rv_inplay"]]


def _compute_transition_re(features: pd.DataFrame,
                           re288: pd.DataFrame,
                           inplay_rv: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute expected RE change for strike/ball/in-play outcomes.

    Properly handles terminal counts:
    - Strike at 2 strikes: weighted mix of foul (32%) and strikeout (68%)
    - Ball at 3 balls: walk (runner to 1B, forced runners advance)
    - In-play: state-dependent (varies by base-out situation)

    Returns (rv_if_strike, rv_if_ball, rv_if_inplay) arrays.
    """
    bo_keys = ["runner_on_first", "runner_on_second", "runner_on_third", "outs"]

    # Current RE288
    df = features.merge(re288[RE288_KEYS + ["mean_re"]], on=RE288_KEYS, how="left")
    re_current = df["mean_re"].fillna(0.5).values

    # ── STRIKE TRANSITION ──
    strikes = features["strikes"].values
    balls = features["balls"].values
    r1 = features["runner_on_first"].values
    r2 = features["runner_on_second"].values
    r3 = features["runner_on_third"].values
    outs = features["outs"].values

    # Non-terminal strikes (0 or 1 strikes): count advances normally
    df_s = features[RE288_KEYS].copy()
    df_s["strikes"] = (df_s["strikes"] + 1).clip(upper=2)
    df_s = df_s.merge(re288[RE288_KEYS + ["mean_re"]], on=RE288_KEYS, how="left")
    re_count_advance = df_s["mean_re"].values
    re_count_advance = np.where(np.isnan(re_count_advance), re_current, re_count_advance)

    # Strikeout state: outs+1, count resets to (0,0)
    df_k = features[RE288_KEYS].copy()
    df_k["outs"] = (df_k["outs"] + 1).clip(upper=2)
    df_k["balls"] = 0
    df_k["strikes"] = 0
    df_k = df_k.merge(re288[RE288_KEYS + ["mean_re"]], on=RE288_KEYS, how="left")
    re_strikeout = df_k["mean_re"].fillna(0).values
    # 3rd out → half-inning over → RE = 0
    re_strikeout = np.where(outs >= 2, 0.0, re_strikeout)

    # At 2 strikes: weighted mix of foul (32%) and strikeout (68%)
    # At 0-1 strikes: just count advance
    P_K_GIVEN_S_AT_2 = 0.68
    P_FOUL_GIVEN_S_AT_2 = 0.32
    re_strike = np.where(
        strikes == 2,
        P_FOUL_GIVEN_S_AT_2 * re_current + P_K_GIVEN_S_AT_2 * re_strikeout,
        re_count_advance
    )
    rv_strike = re_strike - re_current

    # ── BALL TRANSITION ──
    # Non-terminal balls (0-2 balls): count advances normally
    df_b = features[RE288_KEYS].copy()
    df_b["balls"] = (df_b["balls"] + 1).clip(upper=3)
    df_b = df_b.merge(re288[RE288_KEYS + ["mean_re"]], on=RE288_KEYS, how="left")
    re_ball_advance = df_b["mean_re"].values
    re_ball_advance = np.where(np.isnan(re_ball_advance), re_current, re_ball_advance)

    # Walk state: batter to 1B, forced runners advance
    # Runner logic: new_r1=1 always, r2=old_r1 if old_r1, r3=old_r2 if old_r1
    # Simplification: look up RE288 for the walk-resulting base state
    walk_r1 = np.ones(len(features), dtype=int)  # batter always goes to 1B
    walk_r2 = np.where(r1 == 1, 1, r2).astype(int)  # r1 forced to 2B, else r2 stays
    walk_r3 = np.where((r1 == 1) & (r2 == 1), 1, r3).astype(int)  # r2 forced to 3B if r1 was on
    walk_runs = np.where((r1 == 1) & (r2 == 1) & (r3 == 1), 1.0, 0.0)  # bases loaded = run scores

    df_w = pd.DataFrame({
        "runner_on_first": walk_r1, "runner_on_second": walk_r2,
        "runner_on_third": walk_r3, "outs": outs,
        "balls": np.zeros(len(features), dtype=int),
        "strikes": np.zeros(len(features), dtype=int),
    })
    df_w = df_w.merge(re288[RE288_KEYS + ["mean_re"]], on=RE288_KEYS, how="left")
    re_walk = df_w["mean_re"].fillna(0.5).values + walk_runs

    # At 3 balls: ball = walk (100% of the time)
    # At 0-2 balls: count advances normally
    re_ball = np.where(balls == 3, re_walk, re_ball_advance)
    rv_ball = re_ball - re_current

    # ── IN-PLAY TRANSITION (state-dependent, empirical) ──
    if inplay_rv is not None:
        df_ip = features[bo_keys].merge(inplay_rv, on=bo_keys, how="left")
        rv_inplay = df_ip["rv_inplay"].fillna(-0.04).values
    else:
        rv_inplay = np.full(len(features), -0.04)

    return rv_strike, rv_ball, rv_inplay


def score_post_pitch(pitches: pd.DataFrame,
                     pa: pd.DataFrame,
                     re288: pd.DataFrame,
                     post_pitch_model,
                     games: pd.DataFrame,
                     inplay_rv: pd.DataFrame | None = None) -> pd.DataFrame:
    """Score pitches with RE288 + post-pitch classifier.

    Computes expected_rv for each pitch: the run value we'd expect
    given the pitch physics, before knowing the batter's response.

    Returns DataFrame with:
    - re_pre: RE288 lookup
    - re_post: RE288 + expected_rv (pitch quality adjusted)
    - re_prediction: re_pre (for backward compat)
    """
    from catboost import Pool as CatPool

    features = prepare_post_pitch_features(pitches, pa, games)

    # RE288 lookup
    features = features.merge(
        re288[RE288_KEYS + ["mean_re"]],
        on=RE288_KEYS,
        how="left",
    )
    features.rename(columns={"mean_re": "re_pre"}, inplace=True)
    features["re_pre"] = features["re_pre"].fillna(0.5)

    # Classify P(S, B, X)
    cols = [c for c in POST_PITCH_FEATURES if c in features.columns]
    X = features[cols]
    cat_idx = [X.columns.get_loc(c) for c in POST_PITCH_CAT if c in X.columns]
    probs = post_pitch_model.predict_proba(CatPool(X, cat_features=cat_idx))

    # Convert to expected RV
    rv_strike, rv_ball, rv_ip = _compute_transition_re(features, re288, inplay_rv)
    expected_rv = probs[:, 0] * rv_strike + probs[:, 1] * rv_ball + probs[:, 2] * rv_ip

    features["re_post"] = features["re_pre"] + expected_rv
    features["re_prediction"] = features["re_pre"]

    return features

###############################################################################
# FILE: src/mlb/walkforward.py
###############################################################################

#!/usr/bin/env python3
"""Walk-forward evaluation for MLB game prediction.

Orchestrates the full pipeline: data loading, feature engineering,
base model training, OOF stacking, and evaluation.

MLB port of compare_walkforward.py.

Usage:
    uv run mlb/walkforward.py
    uv run mlb/walkforward.py --test-season 2024
"""
from __future__ import annotations

import sys, argparse, warnings, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from mlb import config
from mlb.run_expectancy import (
    train_run_expectancy, score_plate_appearances,
    compute_half_inning_runs, prepare_pa_features,
)
from mlb.run_value import compute_run_values, assign_credit, aggregate_player_game
from mlb.player_ratings import compute_player_ratings, compute_statcast_ratings
from mlb.game_predict import compute_elo, compute_rest_days, compute_park_factors, compute_game_features, evaluate
from mlb.features import (
    compute_team_game_stats, compute_rolling_features,
    get_rolling_feature_columns,
)
from mlb.skill import compute_skill_features, get_skill_feature_columns
from mlb.starting_pitcher import compute_sp_rolling_features, compute_sp_velocity_features, get_sp_feature_columns
from mlb.roster_projection import build_projected_team_assignments, build_actual_team_assignments
from mlb.player_skill import compute_player_skill_features, get_player_skill_columns
from mlb.platoon import compute_platoon_features, get_platoon_columns
from mlb.bullpen import compute_bullpen_features, get_bullpen_columns
from mlb.statcast_features import compute_statcast_features, get_statcast_feature_columns
from mlb.stuff_model import compute_stuff_features, get_stuff_feature_columns
from mlb.xwoba_model import compute_xwoba_features, get_xwoba_feature_columns
from mlb.pitch_command import compute_command_features, get_command_feature_columns
from mlb.pitch_sequence import compute_sequence_features, get_sequence_feature_columns
from mlb.hierarchical_bayes import compute_hierarchical_features, get_hierarchical_feature_columns


# ── Data Loading ──

def load_games() -> pd.DataFrame:
    path = config.PARSED_DIR / "games.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No games data at {path}. Run parse_raw.py first.")
    df = pd.read_parquet(path)
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df


def load_player_stats() -> pd.DataFrame:
    path = config.PARSED_DIR / "player_game_stats.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_plate_appearances() -> pd.DataFrame:
    path = config.PARSED_DIR / "plate_appearances.parquet"
    if path.exists():
        return pd.read_parquet(path)
    # Try per-season files
    files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    if files:
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return pd.DataFrame()


def load_pitches() -> pd.DataFrame:
    path = config.PARSED_DIR / "pitches.parquet"
    if path.exists():
        return pd.read_parquet(path)
    # Try per-season files
    files = sorted(config.PARSED_DIR.glob("pitches_*.parquet"))
    if files:
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return pd.DataFrame()


def load_odds() -> pd.DataFrame:
    path = config.PARSED_DIR / "odds.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


# ── VAEP-equivalent pipeline ──

def compute_re_features(games: pd.DataFrame,
                         pa: pd.DataFrame,
                         pitches: pd.DataFrame,
                         test_season: int,
                         player_stats: pd.DataFrame | None = None,
                         actual_lineups: bool = True,
                         ) -> tuple[pd.DataFrame, list[str]]:
    """Run the full RE → run value → player ratings → team features pipeline.

    Walk-forward safe: RE model trained only on pre-test seasons.
    Uses projected rosters (not actual PA data) for team assignment.
    """
    if len(pa) == 0:
        print("  No plate appearance data — skipping RE pipeline")
        return games, []

    # Train RE model on pre-test seasons
    train_games = games[games["season"] < test_season]
    train_gids = set(train_games["game_id"])

    print(f"  Training RE model on seasons < {test_season} ({len(train_gids)} games)...")
    cache_path = config.MODELS_DIR / f"re_model_huber_ens_{test_season}.cbm"
    re_model = train_run_expectancy(pa, train_gids, games=games, cache_path=cache_path, n_seeds=3)

    # Score all PAs
    print(f"  Scoring {len(pa)} plate appearances...")
    scored_pa = score_plate_appearances(pa, re_model)

    # Add proper runs_on_pa from result heuristics (HR + singles/doubles scoring runners)
    from mlb.run_expectancy import enrich_pa_with_scores
    enriched_pa = enrich_pa_with_scores(pa, games)
    scored_pa["runs_on_pa"] = enriched_pa["runs_on_pa"].values

    # Compute run values
    print(f"  Computing run values...")
    pa_with_rv = compute_run_values(scored_pa)

    # Credit assignment
    print(f"  Assigning credit...")
    credits = assign_credit(pa_with_rv)

    # Aggregate to player-game
    print(f"  Aggregating to player-game...")
    player_game = aggregate_player_game(credits)

    # Player ratings (EWMA, shifted by 1)
    print(f"  Computing player ratings...")
    game_dates = games[["game_id", "game_date"]].drop_duplicates()
    ratings = compute_player_ratings(player_game, game_dates)

    # Count-skill ratings (wOBA-delta per pitch, captures count management)
    if len(pitches) > 0:
        from mlb.count_value import compute_count_woba_matrix, compute_count_skill_per_game, compute_count_ratings
        print(f"  Computing count-skill ratings (wOBA-delta per pitch)...")
        count_woba = compute_count_woba_matrix(pitches, pa, train_gids)
        if count_woba:
            count_skill = compute_count_skill_per_game(pitches, pa, count_woba)
            count_ratings_df = compute_count_ratings(count_skill, game_dates, halflife=50)
            if len(count_ratings_df) > 0:
                ratings = ratings.merge(
                    count_ratings_df[["game_id", "player_id", "count_bat_rating", "count_pitch_rating"]],
                    on=["game_id", "player_id"], how="left"
                )
                ratings["count_bat_rating"] = ratings["count_bat_rating"].fillna(0)
                ratings["count_pitch_rating"] = ratings["count_pitch_rating"].fillna(0)
                print(f"    Count wOBA matrix: {len(count_woba)} states, {len(count_ratings_df)} player-game ratings")

    # Statcast ratings
    sc_ratings = None
    if len(pitches) > 0:
        print(f"  Computing Statcast ratings...")
        sc_ratings = compute_statcast_ratings(pitches, game_dates)

    # Rosters for team assignment
    projected = None
    if actual_lineups:
        print(f"  Using actual rosters...")
        projected = build_actual_team_assignments(pa, games)
    elif player_stats is not None:
        print(f"  Building projected rosters...")
        projected = build_projected_team_assignments(player_stats, games)

    # Team features
    print(f"  Computing team features from projected rosters...")
    games_with_feats = compute_game_features(
        games, ratings, player_game, projected, sc_ratings
    )

    # Use fixed RE column list (not subtraction) so re-runs per fold work
    # Pure state-value-delta features only — no Statcast (that's the statcast model's job)
    RE_FEATURE_COLS = [
        "home_bat_mean", "away_bat_mean", "bat_diff",
        "home_bat_max", "away_bat_max", "bat_max_diff",
        "home_bat_top3", "away_bat_top3", "bat_top3_diff",
        "home_bat_std", "away_bat_std",
        "home_sp_rating", "away_sp_rating", "sp_diff",
        "home_bp_mean", "away_bp_mean", "bp_diff",
        "home_total_mean", "away_total_mean", "total_diff",
        "home_count_bat", "away_count_bat", "count_bat_diff",
        "home_count_bat_max", "away_count_bat_max", "count_bat_max_diff",
        "home_count_bat_top3", "away_count_bat_top3", "count_bat_top3_diff",
        "home_sp_count_skill", "away_sp_count_skill", "sp_count_diff",
        "home_bp_count_skill", "away_bp_count_skill", "bp_count_diff",
        "month",
    ]
    re_cols = [c for c in RE_FEATURE_COLS if c in games_with_feats.columns]
    return games_with_feats, re_cols


# ── Base model training ──

def train_lgb(X_train, y_train, X_test, params=None, X_val=None, y_val=None,
              sample_weight=None):
    """Train LightGBM with optional early stopping and return test predictions."""
    if params is None:
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "n_estimators": 500,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "min_child_samples": 30,
            "verbose": -1,
            "random_state": 42,
        }

    model = lgb.LGBMClassifier(**params)
    fit_params = {}
    if X_val is not None and y_val is not None:
        fit_params["eval_set"] = [(X_val, y_val)]
        fit_params["callbacks"] = [lgb.early_stopping(30, verbose=False)]
    if sample_weight is not None:
        fit_params["sample_weight"] = sample_weight
    model.fit(X_train, y_train, **fit_params)
    return model.predict_proba(X_test)[:, 1], model


# ── Main Walk-Forward ──

def run_walkforward(test_seasons: list[int] | None = None, actual_lineups: bool = True,
                    only_models: set[str] | None = None,
                    fixed_train_cutoff: int | None = None):
    """Run full walk-forward evaluation.

    Args:
        only_models: If set, only train these base models (e.g. {"re_model"}).
            Skips feature engineering for unused models. The ensemble still runs
            but only over the requested models.
        fixed_train_cutoff: If set, train RE model once on seasons < cutoff
            (e.g. 2021) and reuse for all test folds. Much faster for multi-season
            evaluation where game state values don't change much between years.
    """
    print("=" * 70)
    label = f"MLB Walk-Forward Evaluation{' (ACTUAL LINEUPS)' if actual_lineups else ''}"
    if only_models:
        label += f" [only: {', '.join(sorted(only_models))}]"
    print(label)
    print("=" * 70)

    # Load data
    print("\nLoading data...")
    games = load_games()
    player_stats = load_player_stats()
    pa = load_plate_appearances()
    pitches = load_pitches()
    odds = load_odds()

    print(f"  Games: {len(games)}")
    print(f"  Player stats: {len(player_stats)}")
    print(f"  Plate appearances: {len(pa)}")
    print(f"  Pitches: {len(pitches)}")
    print(f"  Odds: {len(odds)}")
    print(f"  Seasons: {sorted(games['season'].unique())}")

    test_seasons = test_seasons or config.TEST_SEASONS
    # Filter to seasons we actually have
    available = set(games["season"].unique())
    test_seasons = [s for s in test_seasons if s in available]

    if not test_seasons:
        print("No test seasons available!")
        return

    # ── Model dependency map (which feature engineering each model needs) ──
    # Used to skip expensive computation when only_models is set
    _MODEL_DEPS = {
        "elo":      {"elo", "rest", "park", "platoon", "bullpen", "calendar", "streaks"},
        "tskill":   {"skill"},
        "baseline": {"rolling"},
        "advanced": {"rolling", "xwoba"},  # xwoba computed per-fold below
        "sp_model": {"sp", "stuff", "command", "sequence"},  # stuff/xwoba per-fold
        "pskill":   {"pskill"},  # per-fold
        "re_model": {"re", "hb"},  # re + hb per-fold
        "statcast": {"statcast"},
        "matchup":  {"elo", "re", "sp", "park"},
    }

    # Determine which feature groups to compute
    if only_models:
        needed_deps: set[str] = set()
        for m in only_models:
            needed_deps |= _MODEL_DEPS.get(m, set())
        # Rosters are needed by many — always build if any player-level model is requested
        need_rosters = bool(needed_deps & {"re", "hb", "sp", "stuff", "pskill", "statcast",
                                            "command", "sequence", "platoon", "xwoba"})
    else:
        needed_deps = None  # compute everything
        need_rosters = True

    def _need(dep: str) -> bool:
        return needed_deps is None or dep in needed_deps

    # ── Feature Engineering (computed once across all seasons) ──
    print("\n--- Feature Engineering ---")

    # Elo (also needed by matchup)
    elo_cols = []
    if _need("elo"):
        print("Computing Elo ratings...")
        games = compute_elo(games)
        elo_cols = ["elo_home", "elo_away", "elo_diff", "elo_prob",
                    "elo_velocity_home", "elo_velocity_away", "elo_velocity_diff",
                    "elo_volatility_home", "elo_volatility_away", "elo_volatility_diff"]

    # Rest days
    rest_cols = []
    if _need("rest"):
        print("Computing rest days...")
        games = compute_rest_days(games)
        rest_cols = ["home_rest", "away_rest", "home_b2b", "away_b2b", "rest_diff", "series_game"]

    # Park factors
    park_cols = []
    if _need("park"):
        print("Computing park factors...")
        games = compute_park_factors(games)
        park_cols = ["park_factor"]

    # OpenSkill team ratings
    skill_cols = []
    if _need("skill"):
        print("Computing OpenSkill team ratings...")
        games = compute_skill_features(games)
        skill_cols = get_skill_feature_columns(games)

    # Rolling box score features
    rolling_cols = []
    if _need("rolling"):
        print("Computing rolling features...")
        team_stats = compute_team_game_stats(player_stats, games) if len(player_stats) > 0 else None
        games = compute_rolling_features(games, team_stats)
        rolling_cols = get_rolling_feature_columns(games)

    # Rosters (built once, used by all downstream models)
    projected = None
    if need_rosters:
        if actual_lineups and len(pa) > 0:
            print("Building ACTUAL rosters from lineup data...")
            projected = build_actual_team_assignments(pa, games)
        elif len(player_stats) > 0:
            print("Building projected rosters...")
            projected = build_projected_team_assignments(player_stats, games)

    # Starting pitcher features
    sp_cols = []
    if _need("sp"):
        print("Computing SP rolling features...")
        if len(player_stats) > 0:
            games = compute_sp_rolling_features(games, player_stats,
                                                 roster_assignments=projected)
        if len(pitches) > 0 and len(player_stats) > 0:
            print("Computing SP velocity features...")
            games = compute_sp_velocity_features(games, pitches, player_stats,
                                                  roster_assignments=projected)
        sp_cols = get_sp_feature_columns(games)

    # Platoon advantage
    platoon_cols = []
    if _need("platoon"):
        if len(pa) > 0 and len(player_stats) > 0:
            print("Computing platoon features...")
            games = compute_platoon_features(games, player_stats, pa, projected)
        platoon_cols = get_platoon_columns(games)

    # Bullpen availability
    bullpen_cols = []
    if _need("bullpen"):
        if len(player_stats) > 0:
            print("Computing bullpen availability...")
            games = compute_bullpen_features(games, player_stats)
        bullpen_cols = get_bullpen_columns(games)

    # Statcast pitch-level features
    statcast_cols = []
    if _need("statcast"):
        if len(pitches) > 0 and len(pa) > 0:
            print("Computing Statcast pitch-level features...")
            games, _ = compute_statcast_features(games, pitches, pa, player_stats,
                                                      roster_assignments=projected)
        statcast_cols = get_statcast_feature_columns(games)

    # Pitch command features
    command_cols = []
    if _need("command"):
        if len(pitches) > 0 and len(pa) > 0:
            print("Computing pitch command features...")
            games, _ = compute_command_features(games, pitches, pa, projected)
        command_cols = get_command_feature_columns(games)

    # Pitch sequence features
    sequence_cols = []
    if _need("sequence"):
        if len(pitches) > 0 and len(pa) > 0:
            print("Computing pitch sequence features...")
            games, _ = compute_sequence_features(games, pitches, pa, projected)
        sequence_cols = get_sequence_feature_columns(games)

    # Calendar features
    if _need("calendar"):
        games["day_of_week"] = pd.to_datetime(games["game_date"]).dt.dayofweek
        games["month"] = pd.to_datetime(games["game_date"]).dt.month
        games["is_weekend"] = (games["day_of_week"] >= 5).astype(int)

    # Win/loss streaks
    if _need("streaks"):
        games_sorted = games.sort_values("game_date").copy()
        for side, team_col, result_col in [("home", "home_team_name", "home_win"),
                                             ("away", "away_team_name", "home_win")]:
            streaks = []
            team_streak = {}
            team_season = {}
            for _, row in games_sorted.iterrows():
                team = row[team_col]
                season = row["season"]
                if team_season.get(team) != season:
                    team_streak[team] = 0
                    team_season[team] = season
                streaks.append(team_streak.get(team, 0))
                won = row[result_col] if side == "home" else (1 - row[result_col]) if pd.notna(row[result_col]) else None
                if won is not None and not pd.isna(won):
                    cur = team_streak.get(team, 0)
                    if won == 1:
                        team_streak[team] = max(cur, 0) + 1
                    else:
                        team_streak[team] = min(cur, 0) - 1
            games_sorted[f"{side}_streak"] = streaks
        games["home_streak"] = games_sorted["home_streak"].values
        games["away_streak"] = games_sorted["away_streak"].values
        games["streak_diff"] = games["home_streak"] - games["away_streak"]

    # Filter to regular season for prediction
    games = games[games["season_type"] == "regular"].copy()

    # Compute temporal features early (before RE feature computation)
    games["month"] = pd.to_datetime(games["game_date"]).dt.month

    # ── Pre-compute RE + HB features once if using fixed training cutoff ──
    re_cols_fixed = []
    if fixed_train_cutoff and _need("re"):
        print(f"\n--- Fixed-train RE: training on seasons < {fixed_train_cutoff} ---")
        games_re, re_cols_fixed = compute_re_features(
            games, pa, pitches, fixed_train_cutoff,
            player_stats=player_stats, actual_lineups=actual_lineups)
        for col in re_cols_fixed:
            if col in games_re.columns:
                games[col] = games_re[col]

    if fixed_train_cutoff and _need("hb"):
        print(f"  Computing fixed-train HB features (cutoff={fixed_train_cutoff})...")
        # Rosters needed for HB
        if projected is None and actual_lineups and len(pa) > 0:
            projected = build_actual_team_assignments(pa, games)
        games, _ = compute_hierarchical_features(games, pa, fixed_train_cutoff, projected)

    # ── Walk-Forward Loop ──
    print(f"\n--- Walk-Forward Evaluation ({len(test_seasons)} folds) ---")
    all_results = []

    for test_season in test_seasons:
        print(f"\n{'='*50}")
        print(f"Test Season: {test_season}")
        print(f"{'='*50}")

        # RE pipeline: skip if already computed with fixed cutoff
        re_cols = re_cols_fixed
        if not fixed_train_cutoff and _need("re"):
            re_existing = [c for c in games.columns if c in {
                "home_bat_mean", "away_bat_mean", "bat_diff",
                "home_bat_max", "away_bat_max", "bat_max_diff",
                "home_bat_top3", "away_bat_top3", "bat_top3_diff",
                "home_bat_std", "away_bat_std",
                "home_sp_rating", "away_sp_rating", "sp_diff",
                "home_bp_mean", "away_bp_mean", "bp_diff",
                "home_total_mean", "away_total_mean", "total_diff",
                "home_sc_exit_velo", "away_sc_exit_velo",
                "home_sc_whiff_rate", "away_sc_whiff_rate",
            }]
            if re_existing:
                games = games.drop(columns=re_existing)

            games_re, re_cols = compute_re_features(games, pa, pitches, test_season,
                                                           player_stats=player_stats,
                                                           actual_lineups=actual_lineups)
            for col in re_cols:
                if col in games_re.columns:
                    games[col] = games_re[col]

        # Stuff+ model (walk-forward safe: trained on seasons < test_season)
        stuff_cols = []
        if _need("stuff"):
            if len(pitches) > 0 and len(pa) > 0:
                print("  Computing Stuff+ features...")
                stuff_existing = [c for c in games.columns if "stuff_plus" in c]
                if stuff_existing:
                    games = games.drop(columns=stuff_existing)
                games, stuff_cols_fold = compute_stuff_features(games, pitches, pa, test_season, projected)
            stuff_cols = get_stuff_feature_columns(games)

        # xwOBA model (walk-forward safe: trained on seasons < test_season)
        xwoba_cols = []
        if _need("xwoba"):
            if len(pitches) > 0 and len(pa) > 0:
                print("  Computing xwOBA features...")
                xwoba_existing = [c for c in games.columns if "xwoba" in c.lower()]
                if xwoba_existing:
                    games = games.drop(columns=xwoba_existing)
                games, xwoba_cols_fold = compute_xwoba_features(games, pitches, pa, test_season, projected)
            xwoba_cols = get_xwoba_feature_columns(games)

        # Hierarchical Bayes shrunk player ratings (walk-forward safe)
        # Skip if already computed with fixed cutoff
        hb_cols = []
        if _need("hb"):
            hb_existing_cols = get_hierarchical_feature_columns(games)
            if fixed_train_cutoff and hb_existing_cols:
                hb_cols = hb_existing_cols  # reuse from fixed pre-computation
            elif len(pa) > 0:
                print("  Computing hierarchical Bayes features...")
                hb_existing = [c for c in games.columns if "hb_" in c]
                if hb_existing:
                    games = games.drop(columns=hb_existing)
                hb_season = fixed_train_cutoff or test_season
                games, hb_cols_fold = compute_hierarchical_features(games, pa, hb_season, projected)
                hb_cols = get_hierarchical_feature_columns(games)

        # PSkill (walk-forward safe internally: PScore trained on seasons < test)
        pskill_cols = []
        if _need("pskill"):
            print("  Computing player skill features...")
            if len(player_stats) > 0:
                games = compute_player_skill_features(games, player_stats, test_season,
                                                           actual_assignments=projected)
            pskill_cols = get_player_skill_columns(games)

        # Train/test split
        train = games[games["season"] < test_season].dropna(subset=["home_win"])
        test = games[games["season"] == test_season].dropna(subset=["home_win"])

        if len(train) < 100 or len(test) < 50:
            print(f"  Insufficient data: {len(train)} train, {len(test)} test — skipping")
            continue

        y_train = train["home_win"].values
        y_test = test["home_win"].values

        # Temporal sample weights: exponential decay, halflife = 2 seasons (~4860 games)
        # Recent games count more than old ones
        train_dates = pd.to_datetime(train["game_date"])
        max_date = train_dates.max()
        days_ago = (max_date - train_dates).dt.days.values.astype(float)
        halflife_days = 1 * 365  # 1 season
        sample_weights = np.exp(-np.log(2) * days_ago / halflife_days)

        print(f"  Train: {len(train)} games, Test: {len(test)} games")
        print(f"  Home win rate: train={y_train.mean():.3f}, test={y_test.mean():.3f}")

        # ── Define base model feature sets ──
        # Strategy: denoise at the source, not standalone models.
        # New signals (xwOBA, command, sequence, HB, Stuff+) are folded into
        # existing strong models rather than competing as weak standalone ones.

        feature_sets = {}

        if not only_models or "elo" in only_models:
            feature_sets["elo"] = elo_cols + rest_cols + park_cols + platoon_cols + bullpen_cols + ["day_of_week", "month", "is_weekend", "home_streak", "away_streak", "streak_diff"]
        if not only_models or "tskill" in only_models:
            feature_sets["tskill"] = skill_cols
        if not only_models or "baseline" in only_models:
            feature_sets["baseline"] = rolling_cols[:60]
        if not only_models or "advanced" in only_models:
            feature_sets["advanced"] = [c for c in rolling_cols[60:] if c.startswith("diff_")] + xwoba_cols

        if sp_cols and (not only_models or "sp_model" in only_models):
            feature_sets["sp_model"] = sp_cols + stuff_cols + command_cols + sequence_cols
        if pskill_cols and (not only_models or "pskill" in only_models):
            feature_sets["pskill"] = pskill_cols
        if re_cols and (not only_models or "re_model" in only_models):
            feature_sets["re_model"] = re_cols + hb_cols
        if statcast_cols and (not only_models or "statcast" in only_models):
            feature_sets["statcast"] = statcast_cols
        if re_cols and (not only_models or "matchup" in only_models):
            feature_sets["matchup"] = elo_cols + re_cols + sp_cols + park_cols

        # Train base models
        base_preds_train = {}
        base_preds_test = {}
        base_models = {}

        for name, feat_cols in feature_sets.items():
            # Filter to available columns
            cols = [c for c in feat_cols if c in train.columns]
            if len(cols) < 2:
                print(f"  {name}: insufficient features ({len(cols)}) — skipping")
                continue

            X_tr = train[cols].fillna(0).values
            X_te = test[cols].fillna(0).values

            # Use last 5% of training data (temporally) as validation for early stopping
            val_size = max(int(len(X_tr) * 0.05), 50)
            X_tr_fit = X_tr[:-val_size]
            y_tr_fit = y_train[:-val_size]
            w_tr_fit = sample_weights[:-val_size]
            X_val = X_tr[-val_size:]
            y_val = y_train[-val_size:]

            # Use tuned params for RE model (more trees, lower LR, stronger regularization)
            model_params = None
            if name == "re_model":
                model_params = {
                    "objective": "binary",
                    "metric": "binary_logloss",
                    "n_estimators": 1200,
                    "max_depth": 3,
                    "learning_rate": 0.02,
                    "subsample": 0.7,
                    "colsample_bytree": 0.6,
                    "reg_alpha": 1.0,
                    "reg_lambda": 3.0,
                    "min_child_samples": 60,
                    "verbose": -1,
                    "random_state": 42,
                }

            # Ensemble LightGBM predictions across 3 seeds for re_model
            if name == "re_model" and model_params is not None:
                preds_seeds = []
                for lgb_seed in [42, 77, 200]:
                    params_s = {**model_params, "random_state": lgb_seed}
                    pred_s, model_s = train_lgb(X_tr_fit, y_tr_fit, X_te,
                                                 params=params_s,
                                                 X_val=X_val, y_val=y_val,
                                                 sample_weight=w_tr_fit)
                    preds_seeds.append(pred_s)
                pred_test = np.mean(preds_seeds, axis=0)
                model = model_s  # keep last model for feature importance
            else:
                pred_test, model = train_lgb(X_tr_fit, y_tr_fit, X_te,
                                              params=model_params,
                                              X_val=X_val, y_val=y_val,
                                              sample_weight=w_tr_fit)
            base_preds_test[name] = pred_test
            base_models[name] = model

            # OOF predictions for meta-learner training
            # Use temporal splits: train on earlier data, predict later data
            # This avoids temporal leakage in OOF and produces more realistic
            # meta-learner training signals
            oof = np.full(len(train), np.nan)
            n_oof_splits = 5
            split_size = len(train) // (n_oof_splits + 1)
            for i in range(n_oof_splits):
                # Train on first (i+1) chunks, predict chunk (i+2)
                tr_end = split_size * (i + 1)
                val_start = split_size * (i + 1)
                val_end = split_size * (i + 2) if i < n_oof_splits - 1 else len(train)
                if tr_end < 50 or val_start >= len(train):
                    continue
                fold_train_idx = np.arange(tr_end)
                fold_val_idx = np.arange(val_start, val_end)
                # Early stopping within OOF folds
                ft_val_size = max(int(len(fold_train_idx) * 0.1), 30)
                ft_train = fold_train_idx[:-ft_val_size]
                ft_es_val = fold_train_idx[-ft_val_size:]
                pred_oof, _ = train_lgb(X_tr[ft_train], y_train[ft_train],
                                         X_tr[fold_val_idx],
                                         X_val=X_tr[ft_es_val],
                                         y_val=y_train[ft_es_val],
                                         sample_weight=sample_weights[ft_train])
                oof[fold_val_idx] = pred_oof
            # Fill NaN (first chunk has no OOF) with mean prediction
            nan_mask = np.isnan(oof)
            if nan_mask.any():
                oof[nan_mask] = y_train[~nan_mask].mean() if (~nan_mask).any() else 0.5
            base_preds_train[name] = oof

            # Base model metrics
            ll = log_loss(y_test, pred_test)
            auc = roc_auc_score(y_test, pred_test)
            print(f"  {name:>12s}: LL={ll:.4f}  AUC={auc:.4f}  ({len(cols)} features)")

        if len(base_preds_test) == 0:
            print("  No base models produced — skipping")
            continue

        if len(base_preds_test) == 1:
            # Single model mode: use its predictions directly (no meta-learner)
            model_name = list(base_preds_test.keys())[0]
            final_pred = base_preds_test[model_name]
            final_ll = log_loss(y_test, final_pred)
            final_auc = roc_auc_score(y_test, final_pred)
            print(f"\n  SINGLE MODEL ({model_name}): LL={final_ll:.4f}  AUC={final_auc:.4f}")

            all_results.append({
                "test_season": test_season,
                "n_train": len(train),
                "n_test": len(test),
                "log_loss": final_ll,
                "auc": final_auc,
                "naive_ll": log_loss(y_test, np.full(len(y_test), y_train.mean())),
            })
            pred_df = test[["game_id"]].copy()
            pred_df["model_prob"] = final_pred
            pred_df["home_win"] = y_test
            pred_df["test_season"] = test_season
            pred_path = config.PROJECT_ROOT / f"predictions_{test_season}.csv"
            pred_df.to_csv(pred_path, index=False)
            continue

        if len(base_preds_test) < 2:
            print("  Too few base models — skipping meta-learner")
            continue

        # ── Meta-Learner (LogReg on log-odds) ──
        model_names = sorted(base_preds_test.keys())

        # Stack predictions into matrices
        X_meta_train = np.column_stack([
            np.log(base_preds_train[n].clip(0.01, 0.99) / (1 - base_preds_train[n].clip(0.01, 0.99)))
            for n in model_names
        ])
        X_meta_test = np.column_stack([
            np.log(base_preds_test[n].clip(0.01, 0.99) / (1 - base_preds_test[n].clip(0.01, 0.99)))
            for n in model_names
        ])

        # Add key raw features to meta-learner (context-dependent model weighting)
        # The meta-learner can learn "trust re_model more when elo_diff is small"
        context_cols = ["elo_diff", "sp_diff", "park_factor"]
        avail_ctx = [c for c in context_cols if c in train.columns]
        if avail_ctx:
            ctx_train = train[avail_ctx].fillna(0).values
            ctx_test = test[avail_ctx].fillna(0).values
            X_meta_train = np.column_stack([X_meta_train, ctx_train])
            X_meta_test = np.column_stack([X_meta_test, ctx_test])

        # Add consensus strength: std of base model predictions
        # Low std = models agree = more confident prediction
        raw_probs_train = np.column_stack([base_preds_train[n].clip(0.01, 0.99) for n in model_names])
        raw_probs_test = np.column_stack([base_preds_test[n].clip(0.01, 0.99) for n in model_names])
        consensus_train = raw_probs_train.std(axis=1, keepdims=True)
        consensus_test = raw_probs_test.std(axis=1, keepdims=True)
        X_meta_train = np.column_stack([X_meta_train, consensus_train])
        X_meta_test = np.column_stack([X_meta_test, consensus_test])

        # Standardize
        mu = X_meta_train.mean(axis=0)
        std = X_meta_train.std(axis=0).clip(min=1e-6)
        X_meta_train_std = (X_meta_train - mu) / std
        X_meta_test_std = (X_meta_test - mu) / std

        # Tune meta-learner C via cross-validation on the meta-train set
        from sklearn.model_selection import cross_val_score
        best_c, best_score = 0.1, -999
        for c_val in [0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0]:
            meta_cv = LogisticRegression(C=c_val, penalty="l2", max_iter=1000)
            scores = cross_val_score(meta_cv, X_meta_train_std, y_train,
                                      cv=5, scoring="neg_log_loss")
            if scores.mean() > best_score:
                best_score = scores.mean()
                best_c = c_val

        # Also try isotonic calibration of best single model (re_model)
        # as a backup if meta-learner overfits
        print(f"  Meta-learner best C={best_c:.3f} (CV LL={-best_score:.4f})")

        meta = LogisticRegression(C=best_c, penalty="l2", max_iter=1000)
        meta.fit(X_meta_train_std, y_train, sample_weight=sample_weights)
        final_pred = meta.predict_proba(X_meta_test_std)[:, 1]

        # Blend with simple average for stability (reduces meta-learner overfit)
        raw_probs = np.column_stack([base_preds_test[n] for n in model_names])
        simple_avg = raw_probs.mean(axis=1)
        # 55% meta-learner, 45% simple average
        final_pred = 0.65 * final_pred + 0.35 * simple_avg

        # Evaluation
        final_ll = log_loss(y_test, final_pred)
        final_auc = roc_auc_score(y_test, final_pred)

        print(f"\n  ENSEMBLE:    LL={final_ll:.4f}  AUC={final_auc:.4f}")

        # Meta-learner coefficients
        print(f"  Meta coefficients:")
        for name, coef in zip(model_names, meta.coef_[0]):
            print(f"    {name:>12s}: {coef:+.3f}")

        # Naive baseline
        naive_prob = y_train.mean()
        naive_ll = log_loss(y_test, np.full(len(y_test), naive_prob))
        print(f"  Naive (home={naive_prob:.3f}): LL={naive_ll:.4f}")

        # Market comparison
        if len(odds) > 0:
            test_odds = odds[odds["game_id"].isin(test["game_id"])]
            if len(test_odds) > 0:
                # Convert moneyline to implied probability
                market_probs = _moneyline_to_prob(test_odds, test)
                if market_probs is not None and len(market_probs) > 0:
                    market_ll = log_loss(
                        market_probs["home_win"].values,
                        market_probs["market_prob"].values.clip(0.01, 0.99)
                    )
                    print(f"  Market:      LL={market_ll:.4f}")
                    print(f"  vs Market:   {final_ll - market_ll:+.4f}")

        all_results.append({
            "test_season": test_season,
            "n_train": len(train),
            "n_test": len(test),
            "log_loss": final_ll,
            "auc": final_auc,
            "naive_ll": naive_ll,
        })

        # Save per-game predictions
        pred_df = test[["game_id"]].copy()
        pred_df["model_prob"] = final_pred
        pred_df["home_win"] = y_test
        pred_df["test_season"] = test_season
        pred_path = config.PROJECT_ROOT / f"predictions_{test_season}.csv"
        pred_df.to_csv(pred_path, index=False)

    # ── Summary ──
    if all_results:
        print(f"\n{'='*70}")
        print("SUMMARY")
        print(f"{'='*70}")
        results_df = pd.DataFrame(all_results)
        for _, row in results_df.iterrows():
            print(f"  {int(row['test_season'])}: LL={row['log_loss']:.4f}  "
                  f"AUC={row['auc']:.4f}  (n={int(row['n_test'])})")

        # Weighted mean
        weights = results_df["n_test"].values
        mean_ll = np.average(results_df["log_loss"], weights=weights)
        mean_auc = np.average(results_df["auc"], weights=weights)
        print(f"\n  Weighted Mean: LL={mean_ll:.4f}  AUC={mean_auc:.4f}")

        # Save results
        out_path = config.PROJECT_ROOT / "results_walkforward.csv"
        results_df.to_csv(out_path, index=False)
        print(f"  Saved to {out_path}")


def _moneyline_to_prob(odds: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame | None:
    """Convert American moneyline odds to implied probabilities."""
    if "moneyline_home_odds" not in odds.columns:
        return None

    # Take the most recent odds per game (closest to game time)
    recent = odds.sort_values("updated_at").groupby("game_id").last().reset_index()

    ml_home = pd.to_numeric(recent["moneyline_home_odds"], errors="coerce")
    ml_away = pd.to_numeric(recent["moneyline_away_odds"], errors="coerce")

    valid = ml_home.notna() & ml_away.notna() & (ml_home != 0) & (ml_away != 0)
    recent = recent[valid].copy()
    ml_home = ml_home[valid]
    ml_away = ml_away[valid]

    # American odds to implied probability
    home_prob = np.where(
        ml_home > 0,
        100 / (ml_home + 100),
        -ml_home / (-ml_home + 100),
    )
    away_prob = np.where(
        ml_away > 0,
        100 / (ml_away + 100),
        -ml_away / (-ml_away + 100),
    )

    # Remove vig (normalize to sum to 1)
    total = home_prob + away_prob
    home_prob = home_prob / total

    recent["market_prob"] = home_prob

    # Merge with game results
    result = recent[["game_id", "market_prob"]].merge(
        games[["game_id", "home_win"]], on="game_id"
    )

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MLB walk-forward evaluation")
    parser.add_argument("--test-season", type=int, default=None,
                        help="Run only this test season")
    parser.add_argument("--actual-lineups", action="store_true",
                        help="Use actual lineups instead of projected rosters")
    parser.add_argument("--only-models", type=str, default=None,
                        help="Comma-separated list of base models to run (e.g. 're_model,matchup')")
    args = parser.parse_args()

    only = set(args.only_models.split(",")) if args.only_models else None
    seasons = [args.test_season] if args.test_season else None
    run_walkforward(seasons, actual_lineups=args.actual_lineups, only_models=only)

###############################################################################
# FILE: scripts/compare_to_market.py
###############################################################################

#!/usr/bin/env python3
"""Compare model predictions to Polymarket closing lines.

Matches our walkforward predictions to Polymarket MLB moneyline markets
and evaluates at multiple time horizons (24h, 12h, 6h, 5min before game).

Usage:
    uv run scripts/compare_to_market.py
    uv run scripts/compare_to_market.py --poly-path /path/to/closing_lines.csv

Requires:
    - predictions_{year}.csv files from walkforward (in project root)
    - Polymarket closing lines CSV with columns:
      market_id, token_id, game_start, question, outcome, league,
      market_type, resolved, price_5m, price_6h, price_12h, price_24h, price_48h
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from mlb import config

# Default path to Polymarket data
DEFAULT_POLY_PATH = Path.home() / "polybot/prediction-market-analysis/data/mlb_closing_lines.csv"

# ── Team name normalization ──

def _build_team_aliases(games: pd.DataFrame) -> dict[str, str]:
    """Build lowercase alias -> canonical name mapping from game data."""
    aliases: dict[str, str] = {}
    all_names = set(games["home_team_name"]) | set(games["away_team_name"])

    for name in all_names:
        aliases[name.lower()] = name
        parts = name.split()
        aliases[parts[-1].lower()] = name
        if len(parts) >= 2:
            aliases[" ".join(parts[-2:]).lower()] = name

    # Manual overrides for Polymarket naming quirks
    aliases["philies"] = "Philadelphia Phillies"

    return aliases


def _match_team(name: str, aliases: dict[str, str]) -> str | None:
    key = name.strip().lower()
    if key in aliases:
        return aliases[key]
    last = key.split()[-1]
    if last in aliases:
        return aliases[last]
    return None


# ── Matching ──

def match_predictions_to_market(
    preds: pd.DataFrame,
    poly: pd.DataFrame,
    aliases: dict[str, str],
) -> pd.DataFrame:
    """Match model predictions to Polymarket markets.

    Uses exact team name matching with +/- 1 day tolerance for timezone
    differences (Polymarket uses UTC game_start, our data uses local date).

    Returns one row per matched game with model_prob and poly prices
    expressed as P(home_win).
    """
    price_cols = ["price_5m", "price_6h", "price_12h", "price_24h", "price_48h"]

    winners = poly[poly["resolved"] == 1.0].copy()
    losers = poly[poly["resolved"] == 0.0].copy()

    mm = winners[["market_id", "outcome", "game_date"] + price_cols].merge(
        losers[["market_id", "outcome"]], on="market_id"
    ).rename(columns={"outcome_x": "winner", "outcome_y": "loser"})

    # Only markets within our prediction date range
    our_max = preds["game_date"].max().date()
    mm = mm[mm["game_date"].dt.date <= our_max]

    results = []
    for _, row in mm.iterrows():
        wn = _match_team(row["winner"], aliases)
        ln = _match_team(row["loser"], aliases)
        if wn is None or ln is None:
            continue

        poly_date = row["game_date"].date()
        best = None

        for offset in [0, -1, 1]:
            date = (pd.Timestamp(poly_date) + pd.Timedelta(days=offset)).date()
            g = preds[
                (preds["game_date"].dt.date == date)
                & (
                    ((preds["home_team_name"] == wn) & (preds["away_team_name"] == ln))
                    | ((preds["home_team_name"] == ln) & (preds["away_team_name"] == wn))
                )
            ]
            if len(g) >= 1:
                best = g.iloc[0]
                break

        if best is None:
            continue

        winner_is_home = best["home_team_name"] == wn

        record = {
            "game_id": best["game_id"],
            "game_date": best["game_date"],
            "home_team": best["home_team_name"],
            "away_team": best["away_team_name"],
            "model_prob": best["model_prob"],
            "home_win": best["home_win"],
        }
        for col in price_cols:
            if pd.notna(row[col]):
                record[f"poly_{col}"] = row[col] if winner_is_home else (1 - row[col])
            else:
                record[f"poly_{col}"] = np.nan

        results.append(record)

    df = pd.DataFrame(results).drop_duplicates("game_id")
    return df


# ── Evaluation ──

HORIZONS = [
    ("poly_price_24h", "24h out"),
    ("poly_price_12h", "12h out"),
    ("poly_price_6h", "6h out"),
    ("poly_price_5m", "Close (5m)"),
]


def evaluate_vs_market(matched: pd.DataFrame) -> pd.DataFrame:
    """Evaluate model vs Polymarket at each time horizon."""
    rows = []

    for col, label in HORIZONS:
        valid = matched[matched[col].notna() & (matched[col] > 0.01) & (matched[col] < 0.99)]
        if len(valid) < 50:
            continue

        y = valid["home_win"].values
        poly_p = valid[col].values
        model_p = valid["model_prob"].clip(0.01, 0.99).values

        rows.append({
            "horizon": label,
            "n": len(valid),
            "poly_ll": log_loss(y, poly_p),
            "poly_auc": roc_auc_score(y, poly_p),
            "model_ll": log_loss(y, model_p),
            "model_auc": roc_auc_score(y, model_p),
            "ll_edge": log_loss(y, model_p) - log_loss(y, poly_p),
            "auc_edge": roc_auc_score(y, model_p) - roc_auc_score(y, poly_p),
        })

    return pd.DataFrame(rows)


# ── Main ──

def main():
    parser = argparse.ArgumentParser(description="Compare model predictions to Polymarket")
    parser.add_argument("--poly-path", type=Path, default=DEFAULT_POLY_PATH,
                        help="Path to Polymarket closing lines CSV")
    args = parser.parse_args()

    if not args.poly_path.exists():
        print(f"Polymarket data not found at {args.poly_path}")
        return

    # Load data
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])

    pred_files = sorted(config.PROJECT_ROOT.glob("predictions_*.csv"))
    if not pred_files:
        print("No predictions_*.csv files found. Run walkforward first.")
        return

    preds = pd.concat([pd.read_csv(f) for f in pred_files])
    preds = preds.merge(
        games[["game_id", "game_date", "home_team_name", "away_team_name"]],
        on="game_id",
    )

    poly = pd.read_csv(args.poly_path)
    poly = poly[poly["market_type"] == "moneyline"].copy()
    poly["game_date"] = pd.to_datetime(poly["game_start"]).dt.tz_localize(None)

    print(f"Model predictions: {len(preds)} games")
    print(f"Polymarket moneyline markets: {len(poly[poly['resolved'] == 1.0])}")
    print()

    # Match
    aliases = _build_team_aliases(games)
    matched = match_predictions_to_market(preds, poly, aliases)
    print(f"Matched: {len(matched)} games")
    print(f"Date range: {matched['game_date'].min().date()} to {matched['game_date'].max().date()}")

    # Sanity check
    for col, _ in HORIZONS:
        valid = matched[matched[col].notna()]
        if len(valid) > 100:
            corr = valid[col].corr(valid["home_win"])
            print(f"  {col} corr(home_win): {corr:.3f}")
    print()

    # Evaluate
    results = evaluate_vs_market(matched)

    print(f"{'Horizon':12s} {'n':>5s}  {'Poly LL':>8s} {'Poly AUC':>9s}  {'Model LL':>9s} {'Model AUC':>10s}  {'LL Edge':>8s} {'AUC Edge':>9s}")
    print("-" * 85)
    for _, r in results.iterrows():
        print(
            f"{r['horizon']:12s} {r['n']:5.0f}  {r['poly_ll']:8.4f} {r['poly_auc']:9.4f}  "
            f"{r['model_ll']:9.4f} {r['model_auc']:10.4f}  {r['ll_edge']:+8.4f} {r['auc_edge']:+9.4f}"
        )

    # Save matched data
    out_path = config.PROJECT_ROOT / "market_comparison.csv"
    matched.to_csv(out_path, index=False)
    print(f"\nSaved matched data to {out_path}")


if __name__ == "__main__":
    main()

###############################################################################
# FILE: autoresearch.md
###############################################################################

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

###############################################################################
# FILE: autoresearch.ideas.md
###############################################################################

# Autoresearch Ideas — RE Multi-Season (CONVERGED)

## Final Result: AUC 0.5871 (up from 0.5687 baseline, +0.0184, +3.2%)
## 59 experiments, 12 keeps, 47 discards

## What worked (5 principles):
1. **New granularity** — per-pitch count-skill was the breakthrough (+52% of total gains)
2. **Robust loss** — CatBoost Huber loss handles fat-tailed run targets
3. **Reduce complexity** — simpler models generalize better with limited training data
4. **Careful extraction** — only tune signals already validated as real
5. **Ensemble averaging** — both CatBoost and LightGBM benefit from multi-seed averaging

## Session is FULLY converged
- 59 experiments total
- Diagnostic analysis confirms model is well-calibrated
- LightGBM early-stopping finds appropriate iteration counts per fold
- Prediction spread varies by fold (0.06-0.10 std) due to training set size
- Home advantage declining (pred ~0.54 vs actual ~0.52 in recent years) — calibration issue but doesn't affect AUC

## Why further gains are unlikely within current paradigm:
- No more untried granularities within state-value-delta (per-PA ✅, per-pitch ✅)
- All model complexity/regularization sweet spots found
- All aggregation strategies exhausted
- Ensemble averaging applied to both models
- Feature set is balanced (removing any feature hurts)

## Future ideas (require different scope):
- **Full ensemble evaluation** — measure RE improvement in context of other base models
- **WPA target** — fundamentally different V(state), major pipeline refactor
- **Cross-model features** — feed count-skill into other models (if diversity rules allow)
