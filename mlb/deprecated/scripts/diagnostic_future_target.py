#!/usr/bin/env python3
"""Prototype: train a model to predict batter's FUTURE wOBA from current PA features.

The model learns which pitch-level signals predict sustained performance:
- bat speed on fouls → predicts future power
- chase rate → predicts future discipline
- barrel → predicts future contact quality

The model's prediction for each PA becomes the target for the paired rating system,
replacing raw wOBA. This should automatically discover the optimal reliability weighting.

Usage:
    cd /Users/james/mlb
    uv run scripts/diagnostic_future_target.py
"""
from __future__ import annotations

import sys, warnings, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from mlb import config
from mlb.pitch_duel.data_prep import WOBA_WEIGHTS
from mlb.game_predict import compute_elo
from diagnostic_feature_quality import (
    get_starting_lineup, get_starting_pitchers,
    aggregate_to_team_diff, correlate_with_outcome,
)


def build_pa_features(pitches: pd.DataFrame) -> pd.DataFrame:
    """Aggregate pitch-level data to per-PA features."""
    df = pitches.copy()

    # Tag pitch types
    in_zone = df["strike_zone"].isin([1, 2, 3, 4, 5, 6, 7, 8, 9])
    out_zone = df["strike_zone"].isin([11, 12, 13, 14])
    swung = df["bat_speed"].notna()
    is_bip = df["pitch_call"] == "X"

    df["in_zone"] = in_zone.astype(np.int8)
    df["out_zone"] = out_zone.astype(np.int8)
    df["swung"] = swung.astype(np.int8)
    df["chased"] = (out_zone & swung).astype(np.int8)
    df["zone_take"] = (in_zone & ~swung).astype(np.int8)
    df["zone_swing"] = (in_zone & swung).astype(np.int8)
    df["zone_contact"] = (in_zone & is_bip).astype(np.int8)
    df["whiff"] = ((df["pitch_call"] == "S") & swung).astype(np.int8)

    agg = df.groupby(["game_id", "batter_id", "pitcher_id", "pa_number"]).agg(
        n_pitches=("pitch_call", "count"),
        n_swings=("swung", "sum"),
        n_whiffs=("whiff", "sum"),
        n_bip=("exit_velocity", lambda x: x.notna().sum()),
        n_balls=("pitch_call", lambda x: (x == "B").sum()),
        n_called_strikes=("pitch_call", lambda x: (x == "S").sum()),
        mean_bat_speed=("bat_speed", "mean"),
        max_bat_speed=("bat_speed", "max"),
        exit_velo=("exit_velocity", "max"),
        launch_angle=("launch_angle", "max"),
        is_barrel=("is_barrel", "max"),
        n_in_zone=("in_zone", "sum"),
        n_out_zone=("out_zone", "sum"),
        n_chases=("chased", "sum"),
        n_zone_takes=("zone_take", "sum"),
        n_zone_swings=("zone_swing", "sum"),
        n_zone_contacts=("zone_contact", "sum"),
    ).reset_index()

    # Derived rates
    agg["chase_rate"] = agg["n_chases"] / agg["n_out_zone"].clip(lower=1)
    agg["whiff_rate"] = agg["n_whiffs"] / agg["n_swings"].clip(lower=1)
    agg["zone_contact_rate"] = agg["n_zone_contacts"] / agg["n_zone_swings"].clip(lower=1)
    agg["swing_rate"] = agg["n_swings"] / agg["n_pitches"].clip(lower=1)

    return agg


def build_future_target(pa_with_feats: pd.DataFrame, window: int = 50) -> pd.DataFrame:
    """For each PA, compute the batter's mean wOBA over their NEXT `window` PA.

    Walk-forward safe: only uses future PA for the TARGET, not features.
    The target is what we're trying to predict, not an input.
    """
    df = pa_with_feats.sort_values(["batter_id", "game_date", "pa_number"]).copy()

    # Per batter, compute rolling forward mean wOBA
    records = []
    for bid, bdf in df.groupby("batter_id"):
        woba_vals = bdf["pa_woba"].values
        n = len(bdf)
        if n < window + 10:  # need enough future data
            continue

        # Forward rolling mean: for PA i, average of PA i+1 to i+window
        # Use cumsum trick for speed
        cum = np.cumsum(woba_vals)
        for i in range(n - window):
            future_mean = (cum[i + window] - cum[i]) / window
            records.append({
                "game_id": bdf.iloc[i]["game_id"],
                "batter_id": bid,
                "pa_number": bdf.iloc[i]["pa_number"],
                "future_woba": future_mean,
            })

    return pd.DataFrame(records)


def run_diagnostic():
    print("=" * 78)
    print("Future-Target Model: predict next-50-PA wOBA from pitch features")
    print("=" * 78)

    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = games[games["season_type"] == "regular"].copy()
    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()
    games = compute_elo(games)

    pa_frames, pitch_frames = [], []
    for yr in config.SEASONS:
        p = config.PARSED_DIR / f"plate_appearances_{yr}.parquet"
        if p.exists():
            pa_frames.append(pd.read_parquet(p))
        p = config.PARSED_DIR / f"pitches_{yr}.parquet"
        if p.exists():
            pitch_frames.append(pd.read_parquet(p))
    pa = pd.concat(pa_frames, ignore_index=True)
    pitches = pd.concat(pitch_frames, ignore_index=True)
    pa["pa_woba"] = pa["result"].map(WOBA_WEIGHTS).fillna(0.0)

    starting_lineup = get_starting_lineup(pa)
    starting_pitchers = get_starting_pitchers(pa)

    # Elo baselines
    elo_aucs = {}
    for ts in [2021, 2022, 2023, 2024]:
        train = games[(games["season"] < ts)].dropna(subset=["elo_diff", "home_win"])
        test = games[(games["season"] == ts)].dropna(subset=["elo_diff", "home_win"])
        lr = LogisticRegression(C=1.0, max_iter=1000)
        lr.fit(train[["elo_diff"]].values, train["home_win"].astype(int).values)
        elo_aucs[ts] = roc_auc_score(test["home_win"].astype(int),
                                       lr.predict_proba(test[["elo_diff"]].values)[:, 1])

    # ── Step 1: Build PA features from pitches ──
    print("\nBuilding PA-level features from pitches...")
    t0 = time.time()
    pa_feats = build_pa_features(pitches)
    print(f"  {len(pa_feats):,} PA features built ({time.time()-t0:.0f}s)")

    # Merge with PA outcomes and game dates
    pa_feats = pa_feats.merge(
        pa[["game_id", "batter_id", "pa_number", "season", "pa_woba"]],
        on=["game_id", "batter_id", "pa_number"], how="left"
    )
    pa_feats = pa_feats.merge(game_dates[["game_id", "game_date"]], on="game_id", how="left")

    # ── Step 2: Build future target ──
    print("Building future-wOBA target (next 50 PA)...")
    t0 = time.time()
    future_target = build_future_target(pa_feats, window=50)
    pa_feats = pa_feats.merge(future_target, on=["game_id", "batter_id", "pa_number"], how="left")
    n_with_target = pa_feats["future_woba"].notna().sum()
    print(f"  {n_with_target:,} PAs with future target ({time.time()-t0:.0f}s)")

    # ── Step 3: Train model per fold ──
    FEATURE_COLS = [
        "n_pitches", "n_swings", "n_whiffs", "n_bip", "n_balls", "n_called_strikes",
        "mean_bat_speed", "max_bat_speed", "exit_velo", "launch_angle", "is_barrel",
        "n_in_zone", "n_out_zone", "n_chases", "n_zone_takes",
        "chase_rate", "whiff_rate", "zone_contact_rate", "swing_rate",
    ]

    # Also add the raw wOBA as a feature (the model can learn how much to trust it)
    FEATURE_COLS.append("pa_woba")

    print(f"\nFeatures: {FEATURE_COLS}")
    print(f"Target: future_woba (next 50 PA)")

    # Walk-forward: for each test season, train on all prior seasons
    all_predictions = []

    for test_season in [2021, 2022, 2023, 2024]:
        train_mask = (pa_feats["season"] < test_season) & pa_feats["future_woba"].notna()
        # For test: predict ALL PAs in the test season (not just those with future target)
        test_mask = pa_feats["season"] == test_season

        train_df = pa_feats[train_mask].copy()
        test_df = pa_feats[test_mask].copy()

        print(f"\n  Fold {test_season}: train={len(train_df):,}, test={len(test_df):,}")

        X_train = train_df[FEATURE_COLS].values
        y_train = train_df["future_woba"].values

        # Handle NaN in features (LightGBM handles natively)
        model = lgb.LGBMRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            min_child_samples=100, subsample=0.8, colsample_bytree=0.8,
            verbose=-1,
        )
        model.fit(X_train, y_train)

        # Score ALL test PAs (including those without future_woba target)
        X_test = test_df[FEATURE_COLS].values
        test_df["model_pred"] = model.predict(X_test)

        # Feature importance
        imp = sorted(zip(FEATURE_COLS, model.feature_importances_), key=lambda x: -x[1])
        print(f"  Top features: {', '.join(f'{n}={v}' for n, v in imp[:5])}")

        all_predictions.append(test_df[["game_id", "batter_id", "pitcher_id", "pa_number",
                                         "season", "pa_woba", "model_pred"]])

    preds = pd.concat(all_predictions, ignore_index=True)
    print(f"\nTotal predictions: {len(preds):,}")

    # ── Step 4: Check prediction quality ──
    # On PAs that have future_woba, how well does the model predict?
    preds_with_target = preds.merge(future_target, on=["game_id", "batter_id", "pa_number"], how="left")
    valid = preds_with_target.dropna(subset=["future_woba", "model_pred"])
    from scipy import stats
    r_model, _ = stats.pearsonr(valid["model_pred"], valid["future_woba"])
    r_raw, _ = stats.pearsonr(valid["pa_woba"], valid["future_woba"])
    print(f"\n  r(model_pred, future_woba) = {r_model:.4f}")
    print(f"  r(raw_pa_woba, future_woba) = {r_raw:.4f}")
    print(f"  Improvement: {r_model - r_raw:+.4f}")

    # ── Step 5: Run paired ratings with model predictions as target ──
    print("\n--- Running paired ratings with different targets ---")

    def run_paired(df, target_col, alpha_bat=0.01, alpha_pit=0.003, season_regress=0.9):
        sub = df[["game_id", "batter_id", "pitcher_id", "season", target_col]].dropna(subset=[target_col])
        sub = sub.merge(game_dates[["game_id", "game_date"]], on="game_id", how="left")
        sub = sub.sort_values(["game_date", "game_id"]).reset_index(drop=True)
        league_mean = sub[target_col].mean()

        bat_rating, pit_effect = {}, {}
        bat_records, pit_records = [], []
        current_game, current_season = None, None
        game_batters, game_pitchers = set(), set()

        for _, row in sub.iterrows():
            gid, bid, pid, szn = row["game_id"], row["batter_id"], row["pitcher_id"], row["season"]
            val = row[target_col]
            if gid != current_game:
                if current_season is not None and szn != current_season:
                    for k in bat_rating:
                        bat_rating[k] = league_mean + (bat_rating[k] - league_mean) * season_regress
                    for k in pit_effect:
                        pit_effect[k] *= season_regress
                current_game, current_season = gid, szn
                game_batters, game_pitchers = set(), set()

            if bid not in game_batters:
                game_batters.add(bid)
                bat_records.append({"game_id": gid, "batter_id": bid,
                                    "paired_bat_rating": bat_rating.get(bid, league_mean)})
            if pid not in game_pitchers:
                game_pitchers.add(pid)
                pit_records.append({"game_id": gid, "pitcher_id": pid,
                                    "paired_pit_effect": pit_effect.get(pid, 0.0)})

            expected = bat_rating.get(bid, league_mean) + pit_effect.get(pid, 0.0)
            residual = val - expected
            bat_rating[bid] = bat_rating.get(bid, league_mean) + alpha_bat * residual
            pit_effect[pid] = pit_effect.get(pid, 0.0) + alpha_pit * residual

        return pd.DataFrame(bat_records), pd.DataFrame(pit_records)

    def eval_incr_auc(bat_df, pit_df):
        bat_t = aggregate_to_team_diff(bat_df, "batter_id", ["paired_bat_rating"], starting_lineup, "mean")
        pit_t = aggregate_to_team_diff(pit_df, "pitcher_id", ["paired_pit_effect"], starting_pitchers, "first")
        df = games[["game_id", "season", "home_win", "elo_diff"]].copy()
        df = df.merge(bat_t[["game_id", "paired_bat_rating_diff"]], on="game_id", how="left")
        df = df.merge(pit_t[["game_id", "paired_pit_effect_diff"]], on="game_id", how="left")
        feats = ["elo_diff", "paired_bat_rating_diff", "paired_pit_effect_diff"]
        incr = []
        for ts in [2021, 2022, 2023, 2024]:
            train = df[(df["season"] < ts)].dropna(subset=feats + ["home_win"])
            test = df[(df["season"] == ts)].dropna(subset=feats + ["home_win"])
            if len(train) < 100 or len(test) < 100:
                continue
            lr = LogisticRegression(C=1.0, max_iter=1000)
            lr.fit(train[feats].values, train["home_win"].astype(int).values)
            auc = roc_auc_score(test["home_win"].astype(int),
                                lr.predict_proba(test[feats].values)[:, 1])
            incr.append(auc - elo_aucs[ts])
        return incr

    # ── Build full PA dataset: fill pre-test-season PAs with raw wOBA as fallback ──
    all_pa = pa_feats[["game_id", "batter_id", "pitcher_id", "pa_number", "season",
                        "pa_woba", "exit_velo", "is_barrel"]].copy()
    all_pa = all_pa.merge(
        preds[["game_id", "batter_id", "pa_number", "model_pred"]],
        on=["game_id", "batter_id", "pa_number"], how="left"
    )
    all_pa["model_pred"] = all_pa["model_pred"].fillna(all_pa["pa_woba"])

    # Barrel-weighted
    has_bip = all_pa["exit_velo"].notna()
    ev = all_pa["exit_velo"]
    barrel = all_pa["is_barrel"].fillna(0)
    all_pa["t_barrel"] = all_pa["pa_woba"].copy()
    all_pa.loc[has_bip, "t_barrel"] = np.where(
        barrel[has_bip] == 1, 1.80,
        np.where(ev[has_bip] >= 95, 0.65,
        np.where(ev[has_bip] >= 85, 0.25, 0.05)))

    # Model composite: model_pred for BIP, wOBA for K/BB
    all_pa["t_model_comp"] = all_pa["pa_woba"].copy()
    has_pred_bip = has_bip & (all_pa["season"] >= 2021)  # model only available 2021+
    all_pa.loc[has_pred_bip, "t_model_comp"] = all_pa.loc[has_pred_bip, "model_pred"]

    targets = [
        ("wOBA standard", "pa_woba"),
        ("Model (all PA)", "model_pred"),
        ("Model (BIP)+K/BB", "t_model_comp"),
        ("Barrel-weighted", "t_barrel"),
    ]

    print(f"\n{'Target':>22s}  {'2021':>7s}  {'2022':>7s}  {'2023':>7s}  {'2024':>7s}  {'avg ΔAUC':>9s}")
    print("-" * 62)

    for label, col in targets:
        t0 = time.time()
        bat, pit = run_paired(all_pa, col)
        incr = eval_incr_auc(bat, pit)
        print(f"{label:>22s}  {incr[0]:+.4f}  {incr[1]:+.4f}  {incr[2]:+.4f}  {incr[3]:+.4f}  "
              f"{np.mean(incr):+.5f}  ({time.time()-t0:.0f}s)")

    # ── Test different future windows ──
    print(f"\n--- Future window sensitivity ---")
    for window in [20, 50, 100, 200]:
        ft = build_future_target(pa_feats, window=window)
        pa_w = pa_feats.merge(ft, on=["game_id", "batter_id", "pa_number"], how="left", suffixes=("", f"_{window}"))
        target_col = f"future_woba_{window}" if f"future_woba_{window}" in pa_w.columns else "future_woba"

        # Quick retrain and predict
        for test_season in [2024]:  # just one fold for speed
            train_mask = (pa_w["season"] < test_season) & pa_w[target_col].notna()
            test_mask = pa_w["season"] == test_season
            train_df = pa_w[train_mask]
            test_df = pa_w[test_mask].copy()

            model = lgb.LGBMRegressor(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                min_child_samples=100, verbose=-1,
            )
            model.fit(train_df[FEATURE_COLS].values, train_df[target_col].values)
            test_df["pred"] = model.predict(test_df[FEATURE_COLS].values)

            # Check r with actual future
            valid = test_df.dropna(subset=[target_col])
            r, _ = stats.pearsonr(valid["pred"], valid[target_col])
            print(f"  window={window:3d}: r(pred, future)={r:.4f}  (n={len(valid):,})")


if __name__ == "__main__":
    run_diagnostic()
