"""Test multi-year Ridge with exponential decay sample weights.

Compare:
1. 2023-only (current baseline)
2. 2022-2023 (2 years, equal weight)
3. 2022-2023 (2 years, decay weighted)
4. 2021-2023 (3 years, decay weighted)
5. 2020-2023 (4 years, decay weighted)

All evaluated with temporal CV (TimeSeriesSplit) on 2024 games.
Sweep halflife for decay-weighted variants.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, MaxAbsScaler, StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.generative.data import extract_lineup, extract_starting_pitcher
from ridge_pitch_multilabel import LABEL_NAMES, PA_OUTCOME_LABELS, load_and_label


def build_features(df, encoders=None, fit=True):
    cat_cols = {
        "batter_id": np.array(df["batter_id"].tolist()).reshape(-1, 1),
        "pitcher_id": np.array(df["pitcher_id"].tolist()).reshape(-1, 1),
        "pitcher_team_id": np.array(df["pitcher_team_id"].tolist()).reshape(-1, 1),
        "venue": np.array(df.get("venue", pd.Series("", index=df.index)).fillna("").tolist()).reshape(-1, 1),
        "batter_side": np.array(df["batter_side"].fillna("R").tolist()).reshape(-1, 1),
        "pitcher_hand": np.array(df["pitcher_hand"].fillna("R").tolist()).reshape(-1, 1),
    }
    if encoders is None:
        encoders = {}
    sparse_parts = []
    for name, vals in cat_cols.items():
        if fit:
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
            enc.fit(vals)
            encoders[name] = enc
        sparse_parts.append(encoders[name].transform(vals))

    numeric = np.column_stack([
        df["balls"].values, df["strikes"].values,
        df["pitch_number"].values, df["pitcher_pitch_count"].values,
        df["outs"].fillna(1).values, df["inning"].values,
        df["is_home"].values, df["park_factor"].values,
    ]).astype(np.float32)

    n_cat = sum(len(enc.categories_[0]) for enc in encoders.values())
    X = sparse.hstack(sparse_parts + [sparse.csr_matrix(numeric)], format="csr")
    Y = df[LABEL_NAMES].values.astype(np.float32)

    scaler = MaxAbsScaler()
    X_num = scaler.fit_transform(X[:, n_cat:].toarray())
    X = sparse.hstack([X[:, :n_cat], sparse.csr_matrix(X_num)], format="csr")
    return X, Y, encoders, scaler


def build_diag_row(bid, sp_id, bat_side, sp_hand, pit_team, venue, pf,
                   is_home, encoders, num_scaler):
    cat_vals = {
        "batter_id": np.array([[bid]]),
        "pitcher_id": np.array([[sp_id]]),
        "pitcher_team_id": np.array([[pit_team]]),
        "venue": np.array([[venue]]),
        "batter_side": np.array([[bat_side]]),
        "pitcher_hand": np.array([[sp_hand]]),
    }
    parts = [encoders[name].transform(vals) for name, vals in cat_vals.items()]
    nums = [1, 1, 3, 50, 1, 3, 1.0 if is_home else 0.0, pf]
    numeric = np.array([nums], dtype=np.float32)
    numeric = num_scaler.transform(numeric)
    return sparse.hstack(parts + [sparse.csr_matrix(numeric)], format="csr")


def compute_sample_weights(dates, halflife_days):
    """Exponential decay weights. Most recent date gets weight 1.0."""
    max_date = dates.max()
    days_ago = (max_date - dates).dt.days.values.astype(float)
    return np.exp(-np.log(2) * days_ago / halflife_days)


def evaluate_config(train_dfs, games, val_pa, test_games, park_map,
                    batter_sides, pitcher_hands, game_info,
                    halflife_days=None, C_value=None, label=""):
    """Train Ridge on given data, optionally with decay weights, evaluate temporally."""
    t0 = time.time()

    # Concatenate training data
    train_df = pd.concat(train_dfs, ignore_index=True)

    # Build features
    X_tr, Y_tr, encoders, scaler_num = build_features(train_df, fit=True)
    mask_last = train_df["is_last_pitch"].values.astype(bool)
    n_last = mask_last.sum()

    # Scale C inversely with effective data size to maintain regularization-data balance
    # Baseline: 720K pitches, ~184K last-pitch rows, C=20
    BASELINE_N_LAST = 184000  # approximate last-pitch count for 2023
    if C_value is not None:
        C = C_value
    else:
        C = 20.0 * BASELINE_N_LAST / n_last
        C = max(C, 1.0)  # floor

    # Sample weights — need game_date from games table
    if halflife_days is not None:
        game_dates = games.set_index("game_id")["game_date"]
        train_dates = train_df["game_id"].map(game_dates)
        train_dates = pd.to_datetime(train_dates)
        # Fill any missing dates with earliest available (max decay)
        min_date = train_dates.dropna().min()
        train_dates = train_dates.fillna(min_date)
        weights = compute_sample_weights(train_dates, halflife_days)
        # CRITICAL: normalize weights to sum to N so effective C stays the same
        # Without this, decay weights reduce the effective data term, increasing regularization
        w_last = weights[mask_last]
        w_last = w_last * (len(w_last) / w_last.sum())
        weights[mask_last] = w_last
    else:
        weights = None

    # Train 5 PA-outcome models
    pa_labels = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]
    models = {}
    for lbl in pa_labels:
        idx = LABEL_NAMES.index(lbl)
        X_fit = X_tr[mask_last]
        y_fit = Y_tr[mask_last, idx]
        w_fit = weights[mask_last] if weights is not None else None
        model = LogisticRegression(C=C, solver="lbfgs",
                                   max_iter=2000, random_state=42)
        model.fit(X_fit, y_fit, sample_weight=w_fit)
        models[lbl] = model

    # Build game-level features
    pa_cols = [f"{l}_diff" for l in pa_labels]
    rows = []
    for _, row in test_games.iterrows():
        gid = row["game_id"]
        game_pas = val_pa[val_pa["game_id"] == gid]
        if len(game_pas) < 10:
            continue

        home_lineup = extract_lineup(game_pas, "bottom")[:9]
        away_lineup = extract_lineup(game_pas, "top")[:9]
        while len(home_lineup) < 9: home_lineup.append(0)
        while len(away_lineup) < 9: away_lineup.append(0)
        home_sp = extract_starting_pitcher(game_pas, "bottom")
        away_sp = extract_starting_pitcher(game_pas, "top")

        gi = game_info.get(gid, {})
        pf = park_map.get(gid, 1.0)
        venue = gi.get("venue", "")

        elo_prob = 1.0 / (1.0 + 10 ** (
            -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
              + config.ELO_HOME_ADV) / 400)) if "elo_home" in row.index else 0.5

        home_rows = [build_diag_row(bid, away_sp, batter_sides.get(bid, "R"),
                     pitcher_hands.get(away_sp, "R"), gi.get("away_team_id", 0),
                     venue, pf, 1, encoders, scaler_num) for bid in home_lineup]
        away_rows = [build_diag_row(bid, home_sp, batter_sides.get(bid, "R"),
                     pitcher_hands.get(home_sp, "R"), gi.get("home_team_id", 0),
                     venue, pf, 0, encoders, scaler_num) for bid in away_lineup]
        X_home = sparse.vstack(home_rows, format="csr")
        X_away = sparse.vstack(away_rows, format="csr")

        r = {"game_id": gid, "home_win": int(row["home_win"]),
             "elo_prob": elo_prob, "game_date": row["game_date"]}
        for lbl in pa_labels:
            r[f"{lbl}_diff"] = (models[lbl].predict_proba(X_home)[:, 1].mean() -
                                models[lbl].predict_proba(X_away)[:, 1].mean())
        rows.append(r)

    df = pd.DataFrame(rows).sort_values("game_date").reset_index(drop=True)
    y = df["home_win"].values
    n = len(df)

    # Temporal CV (TimeSeriesSplit)
    cv = TimeSeriesSplit(n_splits=5)
    feature_cols = ["elo_prob"] + pa_cols
    scaler = StandardScaler()
    X_lr = scaler.fit_transform(df[feature_cols].values)

    temporal_probs = np.full(n, np.nan)
    for train_idx, test_idx in cv.split(X_lr):
        lr = LogisticRegression(random_state=42, max_iter=1000)
        lr.fit(X_lr[train_idx], y[train_idx])
        temporal_probs[test_idx] = lr.predict_proba(X_lr[test_idx])[:, 1]

    mask = ~np.isnan(temporal_probs)
    auc = roc_auc_score(y[mask], temporal_probs[mask])
    elo_auc = roc_auc_score(y[mask], df["elo_prob"].values[mask])
    delta = auc - elo_auc

    n_batters = len(encoders["batter_id"].categories_[0])
    n_pitchers = len(encoders["pitcher_id"].categories_[0])
    n_pitches = len(train_df)
    elapsed = time.time() - t0

    print(f"  {label:<45s} {n_pitches:>10,} {n_batters:>6} C={C:>5.1f} {auc:>8.4f} {elo_auc:>8.4f} {delta:>+8.4f}  ({elapsed:.0f}s)")
    return auc, delta


def run():
    t_total = time.time()

    print("Loading data...", flush=True)
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)
    games = compute_elo(games)

    bat_ratings = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_batter.parquet")
    pit_ratings = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_pitcher.parquet")
    park_map = dict(zip(games["game_id"], games.get("park_factor", 1.0)))

    # Load pitch data for multiple seasons
    print("Loading pitch data (2020-2023)...", flush=True)
    season_dfs = {}
    for season in [2020, 2021, 2022, 2023]:
        season_dfs[season] = load_and_label(season, games, bat_ratings, pit_ratings, park_map)
        print(f"  {season}: {len(season_dfs[season]):,} pitches")

    # Test setup
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    test_games = test_games.sort_values("game_date").reset_index(drop=True)
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

    # Batter/pitcher side lookups (use all available data)
    val_df = load_and_label(2024, games, bat_ratings, pit_ratings, park_map)
    all_df = pd.concat(list(season_dfs.values()) + [val_df])
    batter_sides = all_df.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_df.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

    print(f"\n{'='*120}")
    print("MULTI-YEAR RIDGE WITH DECAY WEIGHTS — Temporal CV on 2024")
    print(f"{'='*120}\n")
    print(f"  {'Config':<45s} {'Pitches':>10} {'Batters':>6} {'C':>7} {'AUC':>8} {'Elo':>8} {'ΔAUC':>8}")
    print("-" * 120)

    # ── Single season baselines ──
    print("\n  SINGLE SEASON:")
    evaluate_config([season_dfs[2023]], games, val_pa, test_games, park_map,
                    batter_sides, pitcher_hands, game_info,
                    halflife_days=None, label="2023 only (baseline)")

    evaluate_config([season_dfs[2022]], games, val_pa, test_games, park_map,
                    batter_sides, pitcher_hands, game_info,
                    halflife_days=None, label="2022 only")

    # ── Multi-year, equal weight, auto-scaled C ──
    print("\n  MULTI-YEAR (equal weight, C scaled to match regularization):")
    evaluate_config([season_dfs[2022], season_dfs[2023]], games, val_pa, test_games, park_map,
                    batter_sides, pitcher_hands, game_info,
                    halflife_days=None, label="2022-2023 (equal, auto-C)")

    evaluate_config([season_dfs[2021], season_dfs[2022], season_dfs[2023]], games, val_pa, test_games, park_map,
                    batter_sides, pitcher_hands, game_info,
                    halflife_days=None, label="2021-2023 (equal, auto-C)")

    evaluate_config([season_dfs[2020], season_dfs[2021], season_dfs[2022], season_dfs[2023]],
                    games, val_pa, test_games, park_map,
                    batter_sides, pitcher_hands, game_info,
                    halflife_days=None, label="2020-2023 (equal, auto-C)")

    # ── Multi-year, equal weight, FIXED C=20 (for comparison) ──
    print("\n  MULTI-YEAR (equal weight, C=20 fixed — previous methodology):")
    evaluate_config([season_dfs[2022], season_dfs[2023]], games, val_pa, test_games, park_map,
                    batter_sides, pitcher_hands, game_info,
                    halflife_days=None, C_value=20.0, label="2022-2023 (equal, C=20 fixed)")

    evaluate_config([season_dfs[2021], season_dfs[2022], season_dfs[2023]], games, val_pa, test_games, park_map,
                    batter_sides, pitcher_hands, game_info,
                    halflife_days=None, C_value=20.0, label="2021-2023 (equal, C=20 fixed)")

    evaluate_config([season_dfs[2020], season_dfs[2021], season_dfs[2022], season_dfs[2023]],
                    games, val_pa, test_games, park_map,
                    batter_sides, pitcher_hands, game_info,
                    halflife_days=None, C_value=20.0, label="2020-2023 (equal, C=20 fixed)")

    # ── Multi-year with decay sweep ──
    for seasons_back, season_list in [
        ("2022-2023", [season_dfs[2022], season_dfs[2023]]),
        ("2021-2023", [season_dfs[2021], season_dfs[2022], season_dfs[2023]]),
        ("2020-2023", [season_dfs[2020], season_dfs[2021], season_dfs[2022], season_dfs[2023]]),
    ]:
        print(f"\n  {seasons_back} (decay sweep):")
        for halflife in [180, 365, 500, 730, 1000]:
            evaluate_config(season_list, games, val_pa, test_games, park_map,
                            batter_sides, pitcher_hands, game_info,
                            halflife_days=halflife,
                            label=f"{seasons_back} (halflife={halflife}d)")

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
