#!/usr/bin/env python3
"""Ensemble experiment: first-principles blending of market + Elo538 + pipeline models.

Hypothesis-driven, sequential experiments:
  Exp1: Market + Elo538 logistic blend (floor)
  Exp2+: Add pipeline model predictions incrementally

Core principle: each signal enters the blend exactly once.
  - Market prob → raw logit into meta-learner
  - 538 Elo prob → raw logit into meta-learner
  - Pipeline models → LGB trained WITHOUT market/elo, logit into meta-learner

Usage:
    uv run scripts/ensemble_experiment.py
    uv run scripts/ensemble_experiment.py --exp 1   # just experiment 1
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")

from mlb import config

TEST_SEASONS = [2021, 2022, 2023, 2024, 2025]


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0.001, 0.999)
    return np.log(p / (1 - p))


def load_elo_predictions() -> pd.DataFrame:
    """Load 538 Elo predictions with game-level identifiers."""
    path = config.PROJECT_ROOT / "elo_538_predictions.csv"
    df = pd.read_csv(path)
    df["game_date"] = pd.to_datetime(df["game_date"])
    # Normalize team names for matching
    df["home_norm"] = df["home_team_name"].replace(
        "Cleveland Indians", "Cleveland Guardians"
    )
    df["away_norm"] = df["away_team_name"].replace(
        "Cleveland Indians", "Cleveland Guardians"
    )
    return df


def load_market_odds() -> pd.DataFrame:
    """Load sportsbook closing odds (median implied prob, vig-removed)."""
    path = config.PROJECT_ROOT / "sportsbook_odds_all.csv"
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["market_prob"])
    # Deduplicate doubleheaders (keep first)
    df = df.drop_duplicates(subset=["date", "home_team_full", "away_team_full"], keep="first")
    df = df.rename(columns={
        "date": "game_date",
        "home_team_full": "home_norm",
        "away_team_full": "away_norm",
    })
    return df[["game_date", "home_norm", "away_norm", "market_prob"]]


def merge_elo_market() -> pd.DataFrame:
    """Merge Elo predictions with market odds on (date, home, away)."""
    elo = load_elo_predictions()
    market = load_market_odds()

    merged = elo.merge(market, on=["game_date", "home_norm", "away_norm"], how="inner")
    print(f"Merged: {len(merged)} games with both Elo and market odds")
    print(f"  (Elo total: {len(elo)}, Market total: {len(market)})")

    # Check per-season coverage
    for yr in TEST_SEASONS:
        n_elo = (elo["season"] == yr).sum()
        n_merged = (merged["season"] == yr).sum()
        print(f"  {yr}: {n_merged}/{n_elo} games matched ({n_merged/n_elo*100:.0f}%)")

    return merged


def print_results_table(results: list[dict], label: str):
    """Print a formatted results table."""
    print(f"\n{'='*65}")
    print(f"  {label}")
    print(f"{'='*65}")
    print(f"  {'Season':>6} {'N':>5} {'AUC':>7} {'LL':>7} {'ΔAUC vs Mkt':>12}")
    print(f"  {'-'*45}")
    for r in results:
        delta = r["auc"] - r["market_auc"]
        print(f"  {r['season']:>6} {r['n']:>5} {r['auc']:>7.4f} {r['ll']:>7.4f} {delta:>+12.4f}")

    # Weighted mean
    ns = np.array([r["n"] for r in results])
    mean_auc = np.average([r["auc"] for r in results], weights=ns)
    mean_ll = np.average([r["ll"] for r in results], weights=ns)
    mean_mkt = np.average([r["market_auc"] for r in results], weights=ns)
    delta = mean_auc - mean_mkt
    print(f"  {'-'*45}")
    print(f"  {'MEAN':>6} {ns.sum():>5} {mean_auc:>7.4f} {mean_ll:>7.4f} {delta:>+12.4f}")
    return mean_auc


# ── Experiment 1: Market + Elo538 blend ──

def exp1_market_elo_blend(df: pd.DataFrame) -> float:
    """Walk-forward logistic blend of market + Elo538."""
    results = []

    for test_yr in TEST_SEASONS:
        train = df[df["season"] < test_yr].dropna(subset=["home_win"])
        test = df[df["season"] == test_yr].dropna(subset=["home_win"])
        if len(train) < 100 or len(test) < 50:
            continue

        y_train = train["home_win"].values
        y_test = test["home_win"].values

        # Features: logit of market and elo probabilities
        X_train = np.column_stack([
            logit(train["market_prob"].values),
            logit(train["elo_prob"].values),
        ])
        X_test = np.column_stack([
            logit(test["market_prob"].values),
            logit(test["elo_prob"].values),
        ])

        # Standardize
        mu = X_train.mean(axis=0)
        std = X_train.std(axis=0).clip(min=1e-6)
        X_train_s = (X_train - mu) / std
        X_test_s = (X_test - mu) / std

        # CV to pick C
        best_c, best_score = 0.1, -999
        for c in [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]:
            scores = cross_val_score(
                LogisticRegression(C=c, max_iter=1000),
                X_train_s, y_train, cv=5, scoring="neg_log_loss"
            )
            if scores.mean() > best_score:
                best_score = scores.mean()
                best_c = c

        # Fit and predict
        model = LogisticRegression(C=best_c, max_iter=1000)
        model.fit(X_train_s, y_train)
        pred = model.predict_proba(X_test_s)[:, 1]

        auc = roc_auc_score(y_test, pred)
        ll = log_loss(y_test, pred)
        mkt_auc = roc_auc_score(y_test, test["market_prob"].values)
        elo_auc = roc_auc_score(y_test, test["elo_prob"].values)

        # Coefficients (on standardized scale → divide by std for original scale)
        coef_market = model.coef_[0][0] / std[0]
        coef_elo = model.coef_[0][1] / std[1]
        total = abs(coef_market) + abs(coef_elo)

        print(f"  {test_yr}: C={best_c:.3f}  "
              f"wt_market={coef_market/total:.2f}  wt_elo={coef_elo/total:.2f}  "
              f"Elo={elo_auc:.4f}  Mkt={mkt_auc:.4f}  Blend={auc:.4f}")

        results.append({
            "season": test_yr, "n": len(test),
            "auc": auc, "ll": ll, "market_auc": mkt_auc,
        })

    mean_auc = print_results_table(results, "Exp 1: Market + Elo538 Logistic Blend")

    # Also test: market alone, elo alone, simple average
    print(f"\n  --- Baselines ---")
    for name, col in [("Market alone", "market_prob"), ("Elo538 alone", "elo_prob")]:
        aucs = []
        for test_yr in TEST_SEASONS:
            test = df[df["season"] == test_yr].dropna(subset=["home_win"])
            if len(test) < 50:
                continue
            aucs.append(roc_auc_score(test["home_win"].values, test[col].values))
        print(f"  {name:>20s}: mean AUC = {np.mean(aucs):.4f}")

    # Simple average (no learning)
    aucs_avg = []
    for test_yr in TEST_SEASONS:
        test = df[df["season"] == test_yr].dropna(subset=["home_win"])
        if len(test) < 50:
            continue
        avg_prob = 0.5 * test["market_prob"].values + 0.5 * test["elo_prob"].values
        aucs_avg.append(roc_auc_score(test["home_win"].values, avg_prob))
    print(f"  {'Simple avg (50/50)':>20s}: mean AUC = {np.mean(aucs_avg):.4f}")

    # Sweep simple average weights
    print(f"\n  --- Weight sweep (market_wt * market + (1-market_wt) * elo) ---")
    best_w, best_mean = 0.5, 0.0
    for w in np.arange(0.3, 0.95, 0.05):
        aucs_w = []
        for test_yr in TEST_SEASONS:
            test = df[df["season"] == test_yr].dropna(subset=["home_win"])
            if len(test) < 50:
                continue
            blend = w * test["market_prob"].values + (1 - w) * test["elo_prob"].values
            aucs_w.append(roc_auc_score(test["home_win"].values, blend))
        m = np.mean(aucs_w)
        if m > best_mean:
            best_mean = m
            best_w = w
        print(f"    w={w:.2f}: mean AUC = {m:.4f}")
    print(f"  Best simple blend: w={best_w:.2f}, AUC={best_mean:.4f}")

    return mean_auc


# ── Experiment 2: Add pipeline base models ──

def load_pipeline_data():
    """Load all data needed for pipeline models."""
    from mlb.walkforward import (
        load_games, load_player_stats, load_plate_appearances,
        load_pitches, compute_re_features,
    )
    from mlb.game_predict import add_starter_ids, compute_elo
    from mlb.roster_projection import build_actual_team_assignments
    from mlb.statcast_features import compute_statcast_features, get_statcast_feature_columns
    from mlb.stuff_model import compute_stuff_features, get_stuff_feature_columns
    from mlb.xwoba_model import compute_xwoba_features, get_xwoba_feature_columns
    from mlb.pitch_command import compute_command_features, get_command_feature_columns
    from mlb.pitch_sequence import compute_sequence_features, get_sequence_feature_columns
    from mlb.hierarchical_bayes import compute_hierarchical_features, get_hierarchical_feature_columns
    from mlb.features import compute_team_game_stats, compute_rolling_features, get_rolling_feature_columns
    from mlb.skill import compute_skill_features, get_skill_feature_columns
    from mlb.starting_pitcher import compute_sp_rolling_features, compute_sp_velocity_features, get_sp_feature_columns
    from mlb.player_skill import compute_player_skill_features, get_player_skill_columns

    print("  Loading games, PA, pitches, player stats...")
    games = load_games()
    player_stats = load_player_stats()
    pa = load_plate_appearances()
    pitches = load_pitches()

    print(f"    Games: {len(games)}, PA: {len(pa)}, Pitches: {len(pitches)}")

    # Add starter IDs + Elo (needed for rosters and some features)
    print("  Computing Elo + starters...")
    games = add_starter_ids(games, pa)
    games = compute_elo(games)

    # Actual rosters
    print("  Building actual rosters...")
    projected = build_actual_team_assignments(pa, games)

    # Filter to regular season
    games = games[games["season_type"] == "regular"].copy()
    games["month"] = pd.to_datetime(games["game_date"]).dt.month

    return {
        "games": games, "pa": pa, "pitches": pitches,
        "player_stats": player_stats, "projected": projected,
        "compute_re_features": compute_re_features,
        "compute_statcast_features": compute_statcast_features,
        "get_statcast_feature_columns": get_statcast_feature_columns,
        "compute_stuff_features": compute_stuff_features,
        "get_stuff_feature_columns": get_stuff_feature_columns,
        "compute_xwoba_features": compute_xwoba_features,
        "get_xwoba_feature_columns": get_xwoba_feature_columns,
        "compute_command_features": compute_command_features,
        "get_command_feature_columns": get_command_feature_columns,
        "compute_sequence_features": compute_sequence_features,
        "get_sequence_feature_columns": get_sequence_feature_columns,
        "compute_hierarchical_features": compute_hierarchical_features,
        "get_hierarchical_feature_columns": get_hierarchical_feature_columns,
        "compute_rolling_features": compute_rolling_features,
        "get_rolling_feature_columns": get_rolling_feature_columns,
        "compute_team_game_stats": compute_team_game_stats,
        "compute_skill_features": compute_skill_features,
        "get_skill_feature_columns": get_skill_feature_columns,
        "compute_sp_rolling_features": compute_sp_rolling_features,
        "compute_sp_velocity_features": compute_sp_velocity_features,
        "get_sp_feature_columns": get_sp_feature_columns,
        "compute_player_skill_features": compute_player_skill_features,
        "get_player_skill_columns": get_player_skill_columns,
    }


def train_lgb_model(X_train, y_train, X_test, sample_weight=None, name="model"):
    """Train LightGBM and return test predictions. No market_prob anywhere."""
    import lightgbm as lgb

    # Conservative params to avoid overfit
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "n_estimators": 800,
        "max_depth": 3,
        "learning_rate": 0.03,
        "subsample": 0.7,
        "colsample_bytree": 0.6,
        "reg_alpha": 1.0,
        "reg_lambda": 3.0,
        "min_child_samples": 50,
        "verbose": -1,
        "random_state": 42,
    }

    # Use last 10% as validation for early stopping
    val_size = max(int(len(X_train) * 0.1), 50)
    X_tr = X_train[:-val_size]
    y_tr = y_train[:-val_size]
    X_val = X_train[-val_size:]
    y_val = y_train[-val_size:]
    w_tr = sample_weight[:-val_size] if sample_weight is not None else None

    model = lgb.LGBMClassifier(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(30, verbose=False)],
              sample_weight=w_tr)

    pred = model.predict_proba(X_test)[:, 1]

    # 3-seed ensemble for stability
    preds = [pred]
    for seed in [77, 200]:
        params_s = {**params, "random_state": seed}
        m = lgb.LGBMClassifier(**params_s)
        m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(30, verbose=False)],
              sample_weight=w_tr)
        preds.append(m.predict_proba(X_test)[:, 1])

    return np.mean(preds, axis=0), model


def exp2_add_pipeline_models(df: pd.DataFrame):
    """Add pipeline model predictions to the market+Elo blend."""
    import time
    data = load_pipeline_data()
    games = data["games"]
    pa = data["pa"]
    pitches = data["pitches"]
    player_stats = data["player_stats"]
    projected = data["projected"]

    # Pre-compute features that don't need walk-forward
    # Rolling box-score features
    print("  Computing rolling features...")
    team_stats = data["compute_team_game_stats"](player_stats, games) if len(player_stats) > 0 else None
    games = data["compute_rolling_features"](games, team_stats)
    rolling_cols = data["get_rolling_feature_columns"](games)

    # OpenSkill
    print("  Computing OpenSkill ratings...")
    games = data["compute_skill_features"](games)
    skill_cols = data["get_skill_feature_columns"](games)

    # SP rolling features
    print("  Computing SP rolling features...")
    if len(player_stats) > 0:
        games = data["compute_sp_rolling_features"](games, player_stats,
                                                     roster_assignments=projected)
    if len(pitches) > 0 and len(player_stats) > 0:
        games = data["compute_sp_velocity_features"](games, pitches, player_stats,
                                                      roster_assignments=projected)
    sp_cols = data["get_sp_feature_columns"](games)

    # Statcast features
    print("  Computing Statcast features...")
    if len(pitches) > 0 and len(pa) > 0:
        games, _ = data["compute_statcast_features"](games, pitches, pa, player_stats,
                                                      roster_assignments=projected)
    statcast_cols = data["get_statcast_feature_columns"](games)

    # Collect per-model test predictions across folds
    model_preds: dict[str, dict[int, np.ndarray]] = {}
    model_game_ids: dict[int, np.ndarray] = {}
    model_y_test: dict[int, np.ndarray] = {}

    for test_yr in TEST_SEASONS:
        t0 = time.time()
        print(f"\n  --- Fold: test={test_yr} ---")

        # RE features (walk-forward: trained on seasons < test_yr)
        print(f"    Computing RE features (train < {test_yr})...")
        # Drop old RE cols
        re_existing = [c for c in games.columns if c in {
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
        }]
        if re_existing:
            games = games.drop(columns=re_existing)

        games_re, re_cols = data["compute_re_features"](
            games, pa, pitches, test_yr,
            player_stats=player_stats, actual_lineups=True)
        for col in re_cols:
            if col in games_re.columns:
                games[col] = games_re[col].values

        # Walk-forward Stuff+, xwOBA, command, sequence
        stuff_cols = []
        stuff_existing = [c for c in games.columns if "stuff_plus" in c]
        if stuff_existing:
            games = games.drop(columns=stuff_existing)
        if len(pitches) > 0 and len(pa) > 0:
            print(f"    Computing Stuff+ features...")
            games, _ = data["compute_stuff_features"](games, pitches, pa, test_yr, projected)
        stuff_cols = data["get_stuff_feature_columns"](games)

        xwoba_cols = []
        xwoba_existing = [c for c in games.columns if "xwoba" in c.lower()]
        if xwoba_existing:
            games = games.drop(columns=xwoba_existing)
        if len(pitches) > 0 and len(pa) > 0:
            print(f"    Computing xwOBA features...")
            games, _ = data["compute_xwoba_features"](games, pitches, pa, test_yr, projected)
        xwoba_cols = data["get_xwoba_feature_columns"](games)

        command_cols = []
        cmd_existing = [c for c in games.columns if "command" in c.lower() or "cmd" in c.lower()]
        if cmd_existing:
            games = games.drop(columns=cmd_existing)
        if len(pitches) > 0 and len(pa) > 0:
            print(f"    Computing command features...")
            games, _ = data["compute_command_features"](games, pitches, pa, projected)
        command_cols = data["get_command_feature_columns"](games)

        sequence_cols = []
        seq_existing = [c for c in games.columns if "seq_" in c.lower()]
        if seq_existing:
            games = games.drop(columns=seq_existing)
        if len(pitches) > 0 and len(pa) > 0:
            print(f"    Computing sequence features...")
            games, _ = data["compute_sequence_features"](games, pitches, pa, projected)
        sequence_cols = data["get_sequence_feature_columns"](games)

        # HB features
        hb_cols = []
        hb_existing = [c for c in games.columns if "hb_" in c]
        if hb_existing:
            games = games.drop(columns=hb_existing)
        if len(pa) > 0:
            print(f"    Computing hierarchical Bayes features...")
            games, _ = data["compute_hierarchical_features"](games, pa, test_yr, projected)
        hb_cols = data["get_hierarchical_feature_columns"](games)

        # PSkill features
        pskill_cols = []
        if len(player_stats) > 0:
            print(f"    Computing player skill features...")
            games = data["compute_player_skill_features"](games, player_stats, test_yr,
                                                           actual_assignments=projected)
        pskill_cols = data["get_player_skill_columns"](games)

        # Train/test split
        train = games[games["season"] < test_yr].dropna(subset=["home_win"])
        test = games[games["season"] == test_yr].dropna(subset=["home_win"])
        if len(train) < 100 or len(test) < 50:
            continue

        y_train = train["home_win"].values
        y_test = test["home_win"].values
        model_game_ids[test_yr] = test["game_id"].values
        model_y_test[test_yr] = y_test

        # Temporal sample weights
        train_dates = pd.to_datetime(train["game_date"])
        max_date = train_dates.max()
        days_ago = (max_date - train_dates).dt.days.values.astype(float)
        sample_weights = np.exp(-np.log(2) * days_ago / 365)

        # Define model feature sets — NO market_prob, NO elo features
        feature_sets = {
            "re_model": re_cols + hb_cols,
            "statcast": statcast_cols,
            "sp_model": sp_cols + stuff_cols + command_cols + sequence_cols,
            "rolling": rolling_cols[:60] + [c for c in rolling_cols[60:] if c.startswith("diff_")] + xwoba_cols,
            "tskill": skill_cols,
            "pskill": pskill_cols,
        }

        for name, feat_cols in feature_sets.items():
            cols = [c for c in feat_cols if c in train.columns]
            if len(cols) < 2:
                print(f"    {name}: insufficient features ({len(cols)}) — skipping")
                continue

            X_tr = train[cols].fillna(0).values
            X_te = test[cols].fillna(0).values

            pred, model = train_lgb_model(X_tr, y_train, X_te,
                                           sample_weight=sample_weights, name=name)
            auc = roc_auc_score(y_test, pred)
            print(f"    {name:>12s}: AUC={auc:.4f} ({len(cols)} features)")

            if name not in model_preds:
                model_preds[name] = {}
            model_preds[name][test_yr] = pred

        elapsed = time.time() - t0
        print(f"    Fold time: {elapsed:.0f}s")

    # Now blend with market + Elo
    print(f"\n{'='*65}")
    print(f"  Blending pipeline models with Market + Elo538")
    print(f"{'='*65}")

    # For each test season, merge pipeline predictions with market+Elo df
    all_model_names = sorted(model_preds.keys())
    print(f"  Available models: {all_model_names}")

    # Test each model incrementally: market + elo + model_i
    for model_name in all_model_names:
        results = []
        for test_yr in TEST_SEASONS:
            if test_yr not in model_preds.get(model_name, {}):
                continue
            # Get market+elo data for this season
            test_df = df[df["season"] == test_yr].dropna(subset=["home_win"])
            train_df = df[df["season"] < test_yr].dropna(subset=["home_win"])
            if len(train_df) < 100 or len(test_df) < 50:
                continue

            # Match pipeline predictions to market+elo games
            pipe_gids = set(model_game_ids[test_yr])
            test_mask = test_df["game_id"].isin(pipe_gids)
            train_mask = np.ones(len(train_df), dtype=bool)  # train has no pipeline preds

            # We can only evaluate on games that have both market AND pipeline predictions
            # But train set for logistic blend doesn't have pipeline preds from prior years
            # → We need to use a simple weighted average approach instead of learned blend

            # Simple approach: score each game with 3-way blend
            # Use fixed weights: optimize on the fly
            pipe_pred = model_preds[model_name][test_yr]
            pipe_gid_to_pred = dict(zip(model_game_ids[test_yr], pipe_pred))

            # Align: for each test_df row, look up pipeline prediction
            test_pipe = test_df["game_id"].map(pipe_gid_to_pred)
            valid = test_mask & test_pipe.notna()
            if valid.sum() < 50:
                continue

            y_test = test_df.loc[valid, "home_win"].values
            mkt = test_df.loc[valid, "market_prob"].values
            elo = test_df.loc[valid, "elo_prob"].values
            pipe = test_pipe[valid].values
            mkt_auc = roc_auc_score(y_test, mkt)

            # Grid search best 3-way weight
            best_auc, best_w = 0, (0.65, 0.35, 0.0)
            for w_mkt in np.arange(0.3, 0.8, 0.05):
                for w_elo in np.arange(0.05, 0.5, 0.05):
                    w_pipe = 1 - w_mkt - w_elo
                    if w_pipe < 0 or w_pipe > 0.5:
                        continue
                    blend = w_mkt * mkt + w_elo * elo + w_pipe * pipe
                    auc = roc_auc_score(y_test, blend)
                    if auc > best_auc:
                        best_auc = auc
                        best_w = (w_mkt, w_elo, w_pipe)

            # Also test 2-way: market + pipeline (no elo)
            best_auc_2, best_w_2 = 0, (0.7, 0.3)
            for w_mkt in np.arange(0.3, 0.9, 0.05):
                w_pipe = 1 - w_mkt
                blend = w_mkt * mkt + w_pipe * pipe
                auc = roc_auc_score(y_test, blend)
                if auc > best_auc_2:
                    best_auc_2 = auc
                    best_w_2 = (w_mkt, w_pipe)

            results.append({
                "season": test_yr, "n": int(valid.sum()),
                "auc_3way": best_auc,
                "weights_3way": best_w,
                "auc_2way": best_auc_2,
                "weights_2way": best_w_2,
                "auc_mkt_elo": roc_auc_score(y_test, 0.65 * mkt + 0.35 * elo),
                "market_auc": mkt_auc,
                "pipe_alone": roc_auc_score(y_test, pipe),
            })

        if not results:
            continue

        ns = np.array([r["n"] for r in results])
        mean_3way = np.average([r["auc_3way"] for r in results], weights=ns)
        mean_2way = np.average([r["auc_2way"] for r in results], weights=ns)
        mean_base = np.average([r["auc_mkt_elo"] for r in results], weights=ns)
        mean_pipe = np.average([r["pipe_alone"] for r in results], weights=ns)
        mean_mkt = np.average([r["market_auc"] for r in results], weights=ns)

        print(f"\n  +{model_name}:")
        print(f"    {'Season':>6} {'Pipe':>7} {'Mkt+Elo':>8} {'3-way':>7} {'Δ3way':>7} "
              f"{'Best weights (m/e/p)':>20}")
        for r in results:
            delta = r["auc_3way"] - r["auc_mkt_elo"]
            w = r["weights_3way"]
            print(f"    {r['season']:>6} {r['pipe_alone']:>7.4f} {r['auc_mkt_elo']:>8.4f} "
                  f"{r['auc_3way']:>7.4f} {delta:>+7.4f} "
                  f"  {w[0]:.2f}/{w[1]:.2f}/{w[2]:.2f}")
        delta_mean = mean_3way - mean_base
        print(f"    {'MEAN':>6} {mean_pipe:>7.4f} {mean_base:>8.4f} "
              f"{mean_3way:>7.4f} {delta_mean:>+7.4f}")
        print(f"    Market alone: {mean_mkt:.4f}")

    # Final: all-models blend via logistic regression on logits
    print(f"\n{'='*65}")
    print(f"  Full logistic blend: Market + Elo + all pipeline models")
    print(f"{'='*65}")

    results_full = []
    for test_yr in TEST_SEASONS:
        test_df = df[df["season"] == test_yr].dropna(subset=["home_win"])
        train_df = df[df["season"] < test_yr].dropna(subset=["home_win"])
        if len(train_df) < 100 or len(test_df) < 50:
            continue
        if test_yr not in model_game_ids:
            continue

        # Build prediction matrix for test set (aligned on game_id)
        pipe_gids = model_game_ids[test_yr]
        gid_to_idx = {gid: i for i, gid in enumerate(pipe_gids)}

        # Filter test_df to games with pipeline predictions
        test_mask = test_df["game_id"].isin(set(pipe_gids))
        test_sub = test_df[test_mask].copy()
        if len(test_sub) < 50:
            continue

        y_test = test_sub["home_win"].values
        mkt_auc = roc_auc_score(y_test, test_sub["market_prob"].values)

        # Build feature columns: logit(market), logit(elo), logit(each model)
        X_cols = [
            logit(test_sub["market_prob"].values),
            logit(test_sub["elo_prob"].values),
        ]
        col_names = ["market", "elo538"]

        for mname in all_model_names:
            if test_yr not in model_preds.get(mname, {}):
                continue
            pred = model_preds[mname][test_yr]
            gid_pred = dict(zip(model_game_ids[test_yr], pred))
            aligned = test_sub["game_id"].map(gid_pred).values
            if np.isnan(aligned).sum() > len(aligned) * 0.1:
                continue
            aligned = np.nan_to_num(aligned, nan=0.5)
            X_cols.append(logit(aligned))
            col_names.append(mname)

        X_test = np.column_stack(X_cols)

        # For training: we only have market+elo (no pipeline preds for prior seasons)
        # So we use simple weighted average with grid-searched weights
        # (Logistic regression needs train data with all columns)

        # Grid search: optimize weights on this fold's data
        # This is in-sample optimization — use it to find ceiling, not final estimate
        from itertools import product

        n_signals = len(X_cols)
        if n_signals <= 4:
            # Exhaustive grid
            best_auc_grid, best_weights = 0, None
            weight_range = np.arange(0.0, 1.01, 0.05)
            for weights in product(weight_range, repeat=n_signals):
                if abs(sum(weights) - 1.0) > 0.01:
                    continue
                blend = sum(w * invlogit(x) for w, x in zip(weights, X_cols))
                try:
                    auc = roc_auc_score(y_test, blend)
                    if auc > best_auc_grid:
                        best_auc_grid = auc
                        best_weights = weights
                except:
                    pass
        else:
            # Too many dimensions for grid — use simple equal weight on pipeline models
            # with fixed market/elo weights from Exp1
            n_pipe = n_signals - 2
            best_auc_grid, best_weights = 0, None
            for w_pipe_total in np.arange(0.0, 0.4, 0.05):
                w_mkt = 0.65 * (1 - w_pipe_total)
                w_elo = 0.35 * (1 - w_pipe_total)
                w_pipe_each = w_pipe_total / n_pipe if n_pipe > 0 else 0
                weights = [w_mkt, w_elo] + [w_pipe_each] * n_pipe
                blend = sum(w * invlogit(x) for w, x in zip(weights, X_cols))
                try:
                    auc = roc_auc_score(y_test, blend)
                    if auc > best_auc_grid:
                        best_auc_grid = auc
                        best_weights = weights
                except:
                    pass

        base_auc = roc_auc_score(y_test,
                                  0.65 * test_sub["market_prob"].values + 0.35 * test_sub["elo_prob"].values)

        print(f"  {test_yr}: base(mkt+elo)={base_auc:.4f}  "
              f"full blend={best_auc_grid:.4f}  "
              f"Δ={best_auc_grid - base_auc:+.4f}  "
              f"(N={len(test_sub)}, {len(col_names)} signals)")
        if best_weights:
            for name, w in zip(col_names, best_weights):
                if w > 0.01:
                    print(f"    {name:>12s}: {w:.2f}")

        results_full.append({
            "season": test_yr, "n": len(test_sub),
            "auc": best_auc_grid, "market_auc": mkt_auc,
            "base_auc": base_auc,
        })

    if results_full:
        ns = np.array([r["n"] for r in results_full])
        mean_full = np.average([r["auc"] for r in results_full], weights=ns)
        mean_base = np.average([r["base_auc"] for r in results_full], weights=ns)
        mean_mkt = np.average([r["market_auc"] for r in results_full], weights=ns)
        print(f"\n  Mean: market={mean_mkt:.4f}  mkt+elo={mean_base:.4f}  "
              f"full={mean_full:.4f}  Δ(full-base)={mean_full - mean_base:+.4f}")


def invlogit(x):
    return 1 / (1 + np.exp(-x))


# ── Experiment 3: Honest OOS blend with sp_model ──

def exp3_honest_sp_blend(df: pd.DataFrame):
    """Honest OOS validation: leave-one-out weight selection for sp_model.

    For each test year T:
    1. Compute sp_model predictions (LGB on Stuff+/command/sequence features, no market/elo)
    2. Grid-search optimal 3-way weights on all years EXCEPT T
    3. Apply those fixed weights to year T
    4. Compare to market+elo baseline

    This eliminates in-sample weight optimization bias from Exp2.
    """
    import time
    data = load_pipeline_data()
    games = data["games"]
    pa = data["pa"]
    pitches = data["pitches"]
    player_stats = data["player_stats"]
    projected = data["projected"]

    # SP features (don't need walk-forward)
    print("  Computing SP rolling features...")
    if len(player_stats) > 0:
        games = data["compute_sp_rolling_features"](games, player_stats,
                                                     roster_assignments=projected)
    if len(pitches) > 0 and len(player_stats) > 0:
        games = data["compute_sp_velocity_features"](games, pitches, player_stats,
                                                      roster_assignments=projected)
    sp_cols = data["get_sp_feature_columns"](games)

    # Collect sp_model predictions and aligned market/elo per fold
    fold_data = {}  # test_yr -> {y, mkt, elo, pipe, game_ids}

    for test_yr in TEST_SEASONS:
        t0 = time.time()
        print(f"\n  --- Fold: test={test_yr} ---")

        # Walk-forward Stuff+
        stuff_existing = [c for c in games.columns if "stuff_plus" in c]
        if stuff_existing:
            games = games.drop(columns=stuff_existing)
        if len(pitches) > 0 and len(pa) > 0:
            print(f"    Computing Stuff+ features...")
            games, _ = data["compute_stuff_features"](games, pitches, pa, test_yr, projected)
        stuff_cols = data["get_stuff_feature_columns"](games)

        # Walk-forward command
        cmd_existing = [c for c in games.columns if "command" in c.lower() or "cmd" in c.lower()]
        if cmd_existing:
            games = games.drop(columns=cmd_existing)
        if len(pitches) > 0 and len(pa) > 0:
            print(f"    Computing command features...")
            games, _ = data["compute_command_features"](games, pitches, pa, projected)
        command_cols = data["get_command_feature_columns"](games)

        # Walk-forward sequence
        seq_existing = [c for c in games.columns if "seq_" in c.lower()]
        if seq_existing:
            games = games.drop(columns=seq_existing)
        if len(pitches) > 0 and len(pa) > 0:
            print(f"    Computing sequence features...")
            games, _ = data["compute_sequence_features"](games, pitches, pa, projected)
        sequence_cols = data["get_sequence_feature_columns"](games)

        # Train/test
        feat_cols = sp_cols + stuff_cols + command_cols + sequence_cols
        cols = [c for c in feat_cols if c in games.columns]
        train = games[games["season"] < test_yr].dropna(subset=["home_win"])
        test = games[games["season"] == test_yr].dropna(subset=["home_win"])
        if len(train) < 100 or len(test) < 50:
            continue

        y_train = train["home_win"].values
        y_test = test["home_win"].values

        # Temporal weights
        train_dates = pd.to_datetime(train["game_date"])
        max_date = train_dates.max()
        days_ago = (max_date - train_dates).dt.days.values.astype(float)
        sample_weights = np.exp(-np.log(2) * days_ago / 365)

        X_tr = train[cols].fillna(0).values
        X_te = test[cols].fillna(0).values

        pred, model = train_lgb_model(X_tr, y_train, X_te,
                                       sample_weight=sample_weights, name="sp_model")
        sp_auc = roc_auc_score(y_test, pred)
        print(f"    sp_model: AUC={sp_auc:.4f} ({len(cols)} features)")

        # Align with market+elo data
        test_gids = set(test["game_id"].values)
        test_df = df[df["season"] == test_yr].dropna(subset=["home_win"])
        pipe_gid_to_pred = dict(zip(test["game_id"].values, pred))
        test_pipe = test_df["game_id"].map(pipe_gid_to_pred)
        valid = test_df["game_id"].isin(test_gids) & test_pipe.notna()

        if valid.sum() < 50:
            continue

        fold_data[test_yr] = {
            "y": test_df.loc[valid, "home_win"].values,
            "mkt": test_df.loc[valid, "market_prob"].values,
            "elo": test_df.loc[valid, "elo_prob"].values,
            "pipe": test_pipe[valid].values,
            "n": int(valid.sum()),
        }

        elapsed = time.time() - t0
        print(f"    Fold time: {elapsed:.0f}s")

    # Now do leave-one-out weight selection
    print(f"\n{'='*65}")
    print(f"  Exp 3: Honest OOS blend (leave-one-out weights)")
    print(f"{'='*65}")

    # First, find optimal weights per fold (for LOO averaging)
    fold_weights = {}
    for yr, fd in fold_data.items():
        best_auc, best_w = 0, (0.65, 0.35, 0.0)
        for w_mkt in np.arange(0.3, 0.8, 0.05):
            for w_elo in np.arange(0.0, 0.5, 0.05):
                w_pipe = 1 - w_mkt - w_elo
                if w_pipe < 0 or w_pipe > 0.5:
                    continue
                blend = w_mkt * fd["mkt"] + w_elo * fd["elo"] + w_pipe * fd["pipe"]
                auc = roc_auc_score(fd["y"], blend)
                if auc > best_auc:
                    best_auc = auc
                    best_w = (w_mkt, w_elo, w_pipe)
        fold_weights[yr] = best_w
        print(f"  {yr} in-sample optimal: {best_w[0]:.2f}/{best_w[1]:.2f}/{best_w[2]:.2f}  AUC={best_auc:.4f}")

    # Leave-one-out: for test year T, average weights from all other years
    print(f"\n  Leave-one-out weight selection:")
    results = []
    for test_yr, fd in fold_data.items():
        other_weights = [fold_weights[yr] for yr in fold_data if yr != test_yr]
        if not other_weights:
            continue
        loo_w = tuple(np.mean([w[i] for w in other_weights]) for i in range(3))

        blend = loo_w[0] * fd["mkt"] + loo_w[1] * fd["elo"] + loo_w[2] * fd["pipe"]
        auc_loo = roc_auc_score(fd["y"], blend)

        # Baselines
        base_auc = roc_auc_score(fd["y"], 0.65 * fd["mkt"] + 0.35 * fd["elo"])
        mkt_auc = roc_auc_score(fd["y"], fd["mkt"])
        pipe_auc = roc_auc_score(fd["y"], fd["pipe"])

        print(f"  {test_yr}: weights={loo_w[0]:.2f}/{loo_w[1]:.2f}/{loo_w[2]:.2f}  "
              f"mkt={mkt_auc:.4f}  mkt+elo={base_auc:.4f}  "
              f"3way={auc_loo:.4f}  Δ={auc_loo - base_auc:+.4f}")

        results.append({
            "season": test_yr, "n": fd["n"],
            "auc": auc_loo, "market_auc": mkt_auc,
            "base_auc": base_auc, "pipe_auc": pipe_auc,
        })

    if results:
        ns = np.array([r["n"] for r in results])
        mean_loo = np.average([r["auc"] for r in results], weights=ns)
        mean_base = np.average([r["base_auc"] for r in results], weights=ns)
        mean_mkt = np.average([r["market_auc"] for r in results], weights=ns)
        print(f"\n  Mean: market={mean_mkt:.4f}  mkt+elo={mean_base:.4f}  "
              f"3way(LOO)={mean_loo:.4f}  Δ={mean_loo - mean_base:+.4f}")

    # Also test fixed weights (no per-fold optimization at all)
    print(f"\n  Fixed-weight sensitivity:")
    for w_mkt, w_elo, w_pipe in [
        (0.55, 0.25, 0.20), (0.50, 0.25, 0.25), (0.45, 0.25, 0.30),
        (0.50, 0.30, 0.20), (0.55, 0.30, 0.15), (0.60, 0.25, 0.15),
        (0.60, 0.30, 0.10), (0.65, 0.25, 0.10), (0.65, 0.30, 0.05),
    ]:
        aucs = []
        for yr, fd in fold_data.items():
            blend = w_mkt * fd["mkt"] + w_elo * fd["elo"] + w_pipe * fd["pipe"]
            aucs.append(roc_auc_score(fd["y"], blend))
        mean = np.mean(aucs)
        print(f"    {w_mkt:.2f}/{w_elo:.2f}/{w_pipe:.2f}: mean AUC={mean:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=int, default=None, help="Run only this experiment")
    args = parser.parse_args()

    print("Loading and merging data...")
    df = merge_elo_market()

    if args.exp is None or args.exp == 1:
        print(f"\n{'#'*65}")
        print(f"# EXPERIMENT 1: Market + Elo538 Blend")
        print(f"{'#'*65}")
        exp1_market_elo_blend(df)

    if args.exp is None or args.exp == 2:
        print(f"\n{'#'*65}")
        print(f"# EXPERIMENT 2: Add Pipeline Models")
        print(f"{'#'*65}")
        exp2_add_pipeline_models(df)

    if args.exp is None or args.exp == 3:
        print(f"\n{'#'*65}")
        print(f"# EXPERIMENT 3: Honest OOS sp_model Blend")
        print(f"{'#'*65}")
        exp3_honest_sp_blend(df)


if __name__ == "__main__":
    main()
