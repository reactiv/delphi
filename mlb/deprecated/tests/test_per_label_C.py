"""Sweep C per label for 2020-2023 multi-year decay (halflife=1000d).

For each of the 5 PA-outcome labels, sweep C independently and evaluate
game-level temporal CV AUC. This tests whether HR/XBH need different
regularization than K/BB/hit.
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
        "pitcher_team_id": np.array(df.get("pitcher_team_id", pd.Series("", index=df.index)).fillna("").tolist()).reshape(-1, 1),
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
        "batter_id": np.array([[bid]], dtype=object),
        "pitcher_id": np.array([[sp_id]], dtype=object),
        "pitcher_team_id": np.array([[pit_team]], dtype=object),
        "venue": np.array([[venue]], dtype=object),
        "batter_side": np.array([[bat_side]], dtype=object),
        "pitcher_hand": np.array([[sp_hand]], dtype=object),
    }
    parts = [encoders[name].transform(vals) for name, vals in cat_vals.items()]
    nums = [1, 1, 3, 50, 1, 3, 1.0 if is_home else 0.0, pf]
    numeric = np.array([nums], dtype=np.float32)
    numeric = num_scaler.transform(numeric)
    return sparse.hstack(parts + [sparse.csr_matrix(numeric)], format="csr")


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

    # Load multi-year data
    print("Loading pitch data (2020-2023)...", flush=True)
    season_dfs = []
    for s in [2020, 2021, 2022, 2023]:
        df = load_and_label(s, games, bat_ratings, pit_ratings, park_map)
        season_dfs.append(df)
        print(f"  {s}: {len(df):,}")
    train_df = pd.concat(season_dfs, ignore_index=True)
    print(f"  Total: {len(train_df):,}")

    # Build features once
    print("Building features...", flush=True)
    X_tr, Y_tr, encoders, scaler_num = build_features(train_df, fit=True)
    mask_last = train_df["is_last_pitch"].values.astype(bool)
    n_last = mask_last.sum()
    print(f"  Last-pitch rows: {n_last:,}")

    # Compute decay weights (halflife=1000d, normalized)
    game_dates = games.set_index("game_id")["game_date"]
    train_dates = train_df["game_id"].map(game_dates)
    train_dates = pd.to_datetime(train_dates)
    min_date = train_dates.dropna().min()
    train_dates = train_dates.fillna(min_date)
    max_date = train_dates.max()
    days_ago = (max_date - train_dates).dt.days.values.astype(float)
    weights = np.exp(-np.log(2) * days_ago / 1000.0)
    w_last = weights[mask_last].copy()
    w_last = w_last * (len(w_last) / w_last.sum())

    # Prepare 2024 test games
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    test_games = test_games.sort_values("game_date").reset_index(drop=True)
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

    val_df = load_and_label(2024, games, bat_ratings, pit_ratings, park_map)
    all_df = pd.concat(season_dfs + [val_df])
    batter_sides = all_df.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_df.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

    # Precompute diagnostic rows for all test games
    print("Precomputing diagnostic rows...", flush=True)
    diag_games = []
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
        diag_games.append({
            "game_id": gid, "home_win": int(row["home_win"]),
            "elo_prob": elo_prob, "game_date": row["game_date"],
            "X_home": sparse.vstack(home_rows, format="csr"),
            "X_away": sparse.vstack(away_rows, format="csr"),
        })
    print(f"  {len(diag_games)} games")

    pa_labels = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]
    C_values = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0]

    # ── Per-label C sweep ──
    # For each label, train at each C value and store game-level predictions
    print(f"\n{'='*90}")
    print("PER-LABEL C SWEEP (2020-2023, halflife=1000d, normalized weights)")
    print(f"{'='*90}\n")

    # Store predictions per label per C
    # predictions[label][C] = array of diff values per game
    predictions = {lbl: {} for lbl in pa_labels}

    for lbl in pa_labels:
        idx = LABEL_NAMES.index(lbl)
        X_fit = X_tr[mask_last]
        y_fit = Y_tr[mask_last, idx]

        print(f"\n  {lbl} (base rate={y_fit.mean():.4f}):")
        print(f"  {'C':>6} {'coef_std':>10} {'coef_max':>10} {'coef_min':>10} {'raw_AUC':>10}")
        print(f"  {'-'*50}")

        for C in C_values:
            model = LogisticRegression(C=C, solver="lbfgs",
                                       max_iter=2000, random_state=42)
            model.fit(X_fit, y_fit, sample_weight=w_last)

            # Coefficient stats (batter + pitcher one-hots only)
            bat_end = len(encoders["batter_id"].categories_[0])
            pit_end = bat_end + len(encoders["pitcher_id"].categories_[0])
            all_player_coefs = np.concatenate([
                model.coef_[0][:bat_end],
                model.coef_[0][bat_end:pit_end]
            ])
            coef_std = all_player_coefs.std()
            coef_max = all_player_coefs.max()
            coef_min = all_player_coefs.min()

            # Game-level predictions
            diffs = []
            for g in diag_games:
                diff = (model.predict_proba(g["X_home"])[:, 1].mean() -
                        model.predict_proba(g["X_away"])[:, 1].mean())
                diffs.append(diff)
            diffs = np.array(diffs)
            predictions[lbl][C] = diffs

            y = np.array([g["home_win"] for g in diag_games])
            raw_auc = roc_auc_score(y, diffs)
            print(f"  {C:>6.1f} {coef_std:>10.4f} {coef_max:>+10.4f} {coef_min:>+10.4f} {raw_auc:>10.4f}")

    # ── Evaluate all C combinations via temporal CV ──
    print(f"\n{'='*90}")
    print("GAME-LEVEL TEMPORAL CV — PER-LABEL C COMBINATIONS")
    print(f"{'='*90}\n")

    y = np.array([g["home_win"] for g in diag_games])
    elo_probs = np.array([g["elo_prob"] for g in diag_games])
    game_dates = np.array([g["game_date"] for g in diag_games])

    # Sort by date
    sort_idx = np.argsort(game_dates)
    y = y[sort_idx]
    elo_probs = elo_probs[sort_idx]
    for lbl in pa_labels:
        for C in C_values:
            predictions[lbl][C] = predictions[lbl][C][sort_idx]

    n = len(y)
    cv = TimeSeriesSplit(n_splits=5)

    def eval_temporal(feature_matrix):
        probs = np.full(n, np.nan)
        for train_idx, test_idx in cv.split(feature_matrix):
            lr = LogisticRegression(random_state=42, max_iter=1000)
            lr.fit(feature_matrix[train_idx], y[train_idx])
            probs[test_idx] = lr.predict_proba(feature_matrix[test_idx])[:, 1]
        mask = ~np.isnan(probs)
        return roc_auc_score(y[mask], probs[mask])

    # 1. Uniform C across all labels (baseline comparison)
    print(f"  {'C (all labels)':<20} {'AUC':>8} {'ΔAUC':>8}")
    print(f"  {'-'*40}")
    elo_ref = roc_auc_score(y[~np.isnan(np.full(n, np.nan))], elo_probs[~np.isnan(np.full(n, np.nan))]) if False else None

    best_uniform_auc = 0
    best_uniform_C = 0
    for C in C_values:
        features = np.column_stack([elo_probs] + [predictions[lbl][C] for lbl in pa_labels])
        scaler = StandardScaler()
        features = scaler.fit_transform(features)
        auc = eval_temporal(features)
        # Compute elo ref from same temporal split
        if C == C_values[0]:
            elo_feat = scaler.fit_transform(elo_probs.reshape(-1, 1))
            elo_ref = eval_temporal(elo_feat)
            print(f"  {'Elo only':<20} {elo_ref:>8.4f}")
            print(f"  {'-'*40}")
        delta = auc - elo_ref
        marker = " ←" if auc > best_uniform_auc else ""
        best_uniform_auc = max(best_uniform_auc, auc)
        if auc >= best_uniform_auc:
            best_uniform_C = C
        print(f"  C={C:<17.1f} {auc:>8.4f} {delta:>+8.4f}{marker}")

    # 2. Per-label optimal C (greedy: optimize each label independently)
    print(f"\n  Per-label optimal C (greedy sweep):")
    print(f"  {'-'*40}")

    best_per_label = {}
    for lbl in pa_labels:
        best_auc = 0
        best_c = C_values[0]
        for C in C_values:
            # Use this C for target label, best uniform C for others
            features = np.column_stack(
                [elo_probs] +
                [predictions[l][C if l == lbl else best_uniform_C] for l in pa_labels]
            )
            scaler = StandardScaler()
            features = scaler.fit_transform(features)
            auc = eval_temporal(features)
            if auc > best_auc:
                best_auc = auc
                best_c = C
        best_per_label[lbl] = best_c
        at_edge = " ⚠ EDGE" if best_c in [C_values[0], C_values[-1]] else ""
        print(f"  {lbl:<18} best C={best_c:>6.1f}  AUC={best_auc:.4f}{at_edge}")

    # 3. Evaluate with all per-label optimal C values
    features = np.column_stack(
        [elo_probs] +
        [predictions[lbl][best_per_label[lbl]] for lbl in pa_labels]
    )
    scaler = StandardScaler()
    features = scaler.fit_transform(features)
    combo_auc = eval_temporal(features)
    print(f"\n  Combined per-label optimal:    AUC={combo_auc:.4f}  ΔAUC={combo_auc-elo_ref:+.4f}")
    print(f"  Best uniform C={best_uniform_C}:         AUC={best_uniform_auc:.4f}  ΔAUC={best_uniform_auc-elo_ref:+.4f}")

    # 4. Full grid over a coarser set for the most impactful labels
    print(f"\n  Per-label best C values: {best_per_label}")

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
