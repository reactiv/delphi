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
