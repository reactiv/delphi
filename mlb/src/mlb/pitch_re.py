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
