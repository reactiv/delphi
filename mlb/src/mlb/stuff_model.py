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
