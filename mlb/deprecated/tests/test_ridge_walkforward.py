"""Assemble Ridge coefficient features and evaluate via walk-forward LightGBM.

Loads cached per-player coefficients, joins with actual lineups, aggregates
to game level (home/away mean for batters, SP, bullpen), trains LightGBM
per season, reports AUC and LL.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.roster_projection import build_actual_team_assignments
from src.mlb.generative.ridge_features import COEF_COLS, TEAM_COEF_COLS


def run():
    t_total = time.time()

    # Load core data
    print("Loading data...", flush=True)
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)
    games = compute_elo(games)

    pa = pd.concat([
        pd.read_parquet(config.PARSED_DIR / f"plate_appearances_{s}.parquet")
        for s in config.SEASONS
        if (config.PARSED_DIR / f"plate_appearances_{s}.parquet").exists()
    ])

    # Load cached Ridge coefficients
    print("Loading Ridge coefficients...", flush=True)
    bat_coefs = pd.read_parquet(config.FEATURES_DIR / "ridge_batter_coefs.parquet")
    pit_coefs = pd.read_parquet(config.FEATURES_DIR / "ridge_pitcher_coefs.parquet")
    team_coefs = pd.read_parquet(config.FEATURES_DIR / "ridge_team_coefs.parquet")
    game_period = pd.read_parquet(config.FEATURES_DIR / "ridge_game_period.parquet")

    # Build actual rosters: (game_id, player_id, is_home, is_sp)
    print("Building actual rosters...", flush=True)
    rosters = build_actual_team_assignments(pa, games)
    print(f"  {len(rosters)} roster entries")

    # Join game -> period
    rosters = rosters.merge(game_period, on="game_id", how="inner")

    # Join player coefficients
    # Batters: is_sp == 0
    bat_roster = rosters[rosters["is_sp"] == 0].copy()
    bat_roster = bat_roster.merge(
        bat_coefs, on=["player_id", "period"], how="left"
    )

    # Pitchers: is_sp == 1 -> SP coefs; is_sp == 0 pitchers -> bullpen
    # Actually rosters only has batters (is_sp=0) and SP (is_sp=1)
    # For bullpen we need all pitchers on the roster who aren't SP
    # The actual roster from build_actual_team_assignments only has starting 9 + SP
    # So we don't have bullpen roster here — we'll use SP only for pitchers
    sp_roster = rosters[rosters["is_sp"] == 1].copy()
    sp_roster = sp_roster.merge(
        pit_coefs, on=["player_id", "period"], how="left"
    )

    # ── Aggregate to game level ──
    print("Aggregating to game level...", flush=True)

    # Fill missing coefs with 0 (unknown players)
    for col in COEF_COLS:
        bat_roster[col] = bat_roster[col].fillna(0)
        sp_roster[col] = sp_roster[col].fillna(0)

    # Batter means: home and away
    home_bat = bat_roster[bat_roster["is_home"] == 1].groupby("game_id")[COEF_COLS].mean()
    away_bat = bat_roster[bat_roster["is_home"] == 0].groupby("game_id")[COEF_COLS].mean()
    home_bat.columns = [f"home_bat_{c}" for c in COEF_COLS]
    away_bat.columns = [f"away_bat_{c}" for c in COEF_COLS]

    # SP: one per side
    home_sp = sp_roster[sp_roster["is_home"] == 1].groupby("game_id")[COEF_COLS].mean()
    away_sp = sp_roster[sp_roster["is_home"] == 0].groupby("game_id")[COEF_COLS].mean()
    home_sp.columns = [f"home_sp_{c}" for c in COEF_COLS]
    away_sp.columns = [f"away_sp_{c}" for c in COEF_COLS]

    # Team coefs: join by (team_id, period) for home/away teams
    game_teams = games[["game_id", "home_team_id", "away_team_id"]].copy()
    game_teams = game_teams.merge(game_period, on="game_id", how="inner")
    home_team = game_teams.merge(
        team_coefs, left_on=["home_team_id", "period"], right_on=["team_id", "period"], how="left"
    ).set_index("game_id")[TEAM_COEF_COLS].fillna(0)
    home_team.columns = [f"home_{c}" for c in TEAM_COEF_COLS]
    away_team = game_teams.merge(
        team_coefs, left_on=["away_team_id", "period"], right_on=["team_id", "period"], how="left"
    ).set_index("game_id")[TEAM_COEF_COLS].fillna(0)
    away_team.columns = [f"away_{c}" for c in TEAM_COEF_COLS]

    # Assemble
    ridge_feats = (home_bat.join(away_bat, how="outer")
                   .join(home_sp, how="outer")
                   .join(away_sp, how="outer")
                   .join(home_team, how="outer")
                   .join(away_team, how="outer"))
    ridge_feats = ridge_feats.fillna(0)

    # Add diffs
    for col in COEF_COLS:
        ridge_feats[f"bat_{col}_diff"] = ridge_feats[f"home_bat_{col}"] - ridge_feats[f"away_bat_{col}"]
        ridge_feats[f"sp_{col}_diff"] = ridge_feats[f"away_sp_{col}"] - ridge_feats[f"home_sp_{col}"]
    for col in TEAM_COEF_COLS:
        ridge_feats[f"{col}_diff"] = ridge_feats[f"home_{col}"] - ridge_feats[f"away_{col}"]

    ridge_feats = ridge_feats.reset_index()

    # Merge with games
    eval_games = games[games["season"].isin(config.TEST_SEASONS)].dropna(subset=["home_win"]).copy()
    eval_games = eval_games.merge(ridge_feats, on="game_id", how="inner")
    print(f"  {len(eval_games)} games with Ridge features")

    # Feature columns
    bat_diff_cols = [f"bat_{c}_diff" for c in COEF_COLS]
    sp_diff_cols = [f"sp_{c}_diff" for c in COEF_COLS]
    team_diff_cols = [f"{c}_diff" for c in TEAM_COEF_COLS]

    # Different feature sets to test
    feature_configs = {
        "elo+diffs": ["elo_prob"] + bat_diff_cols + sp_diff_cols,
        "elo+diffs+team": ["elo_prob"] + bat_diff_cols + sp_diff_cols + team_diff_cols,
        "elo+team_only": ["elo_prob"] + team_diff_cols,
    }

    # ── Walk-Forward LightGBM ──
    print(f"\n{'='*90}")
    print("WALK-FORWARD LightGBM — Ridge Coefficient Features")
    print(f"{'='*90}")

    # Elo prob for baseline
    eval_games["elo_prob"] = 1.0 / (1.0 + 10 ** (
        -(eval_games["elo_home"] - eval_games["elo_away"] + config.ELO_HOME_ADV) / 400
    ))

    for config_name, feat_cols in feature_configs.items():
        print(f"\n  ── {config_name} ({len(feat_cols)} features) ──")
        print(f"  {'Season':>6} {'n_train':>8} {'n_test':>7} {'AUC':>8} {'LL':>8} {'Elo AUC':>8} {'ΔAUC':>8}")
        print(f"  {'-'*62}")

        all_preds = []
        all_y = []
        all_elo = []

        for test_season in config.TEST_SEASONS:
            train = eval_games[eval_games["season"] < test_season]
            test = eval_games[eval_games["season"] == test_season]

            if len(train) < 100 or len(test) < 50:
                continue

            cols = [c for c in feat_cols if c in train.columns]
            X_train = train[cols].fillna(0).values
            X_test = test[cols].fillna(0).values
            y_train = train["home_win"].values
            y_test = test["home_win"].values

            # Sample weights: exponential decay, 1-year halflife
            train_dates = pd.to_datetime(train["game_date"])
            days_ago = (train_dates.max() - train_dates).dt.days.values.astype(float)
            sample_weights = np.exp(-np.log(2) * days_ago / 365)

            # Early stopping split
            val_size = max(int(len(X_train) * 0.05), 50)
            X_tr = X_train[:-val_size]
            y_tr = y_train[:-val_size]
            w_tr = sample_weights[:-val_size]
            X_val = X_train[-val_size:]
            y_val = y_train[-val_size:]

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

            model = lgb.LGBMClassifier(**params)
            model.fit(X_tr, y_tr,
                      sample_weight=w_tr,
                      eval_set=[(X_val, y_val)],
                      callbacks=[lgb.early_stopping(30, verbose=False)])

            pred = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, pred)
            ll = log_loss(y_test, pred)
            elo_auc = roc_auc_score(y_test, test["elo_prob"].values)
            delta = auc - elo_auc

            print(f"  {test_season:>6} {len(train):>8} {len(test):>7} {auc:>8.4f} {ll:>8.4f} {elo_auc:>8.4f} {delta:>+8.4f}")

            all_preds.extend(pred)
            all_y.extend(y_test)
            all_elo.extend(test["elo_prob"].values)

        # Overall
        overall_auc = roc_auc_score(all_y, all_preds)
        overall_ll = log_loss(all_y, all_preds)
        overall_elo = roc_auc_score(all_y, all_elo)
        print(f"  {'TOTAL':>6} {'':>8} {len(all_y):>7} {overall_auc:>8.4f} {overall_ll:>8.4f} {overall_elo:>8.4f} {overall_auc-overall_elo:>+8.4f}")

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
