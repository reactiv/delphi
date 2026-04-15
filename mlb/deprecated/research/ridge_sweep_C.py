"""Sweep regularisation strength C for Ridge no-EWMA baseline.

C = 1/alpha. Small C = more shrinkage, large C = less shrinkage.
Uses the same game diagnostic + 5-fold CV blend as all other experiments.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, MaxAbsScaler, StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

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

    X = sparse.hstack(sparse_parts + [sparse.csr_matrix(numeric)], format="csr")
    Y = df[LABEL_NAMES].values.astype(np.float32)
    n_cat = sum(len(enc.categories_[0]) for enc in encoders.values())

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
    numeric = np.array([[1, 1, 3, 50, 1, 3, 1.0 if is_home else 0.0, pf]], dtype=np.float32)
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

    print("Loading pitch data...", flush=True)
    train_df = load_and_label(2023, games, bat_ratings, pit_ratings, park_map)
    val_df = load_and_label(2024, games, bat_ratings, pit_ratings, park_map)
    print(f"  Train: {len(train_df):,}, Val: {len(val_df):,}")

    X_tr, Y_tr, encoders, scaler_num = build_features(train_df, fit=True)
    mask_last_tr = train_df["is_last_pitch"].values.astype(bool)

    # Precompute diagnostic data
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")
    all_df = pd.concat([train_df, val_df])
    batter_sides = all_df.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_df.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

    # Precompute all diagnostic sparse rows (same across C values)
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
              + config.ELO_HOME_ADV) / 400
        )) if "elo_home" in row.index else 0.5

        # Build X for home batters vs away SP
        home_rows = []
        for bid in home_lineup:
            home_rows.append(build_diag_row(
                bid, away_sp, batter_sides.get(bid, "R"),
                pitcher_hands.get(away_sp, "R"),
                gi.get("away_team_id", 0), venue, pf, 1, encoders, scaler_num))
        X_home = sparse.vstack(home_rows, format="csr")

        # Build X for away batters vs home SP
        away_rows = []
        for bid in away_lineup:
            away_rows.append(build_diag_row(
                bid, home_sp, batter_sides.get(bid, "R"),
                pitcher_hands.get(home_sp, "R"),
                gi.get("home_team_id", 0), venue, pf, 0, encoders, scaler_num))
        X_away = sparse.vstack(away_rows, format="csr")

        diag_games.append({
            "game_id": gid, "home_win": int(row["home_win"]),
            "elo_prob": elo_prob, "X_home": X_home, "X_away": X_away,
        })

    print(f"  {len(diag_games)} games precomputed")

    # ── Sweep C ──
    C_values = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]

    print(f"\n{'='*70}")
    print(f"SWEEP: C (regularisation strength, C=1/alpha)")
    print(f"{'='*70}\n")

    print(f"{'C':>6} {'Train(s)':>8} {'Elo+PA':>8} {'ΔAUC':>8} {'Elo+All':>8} {'ΔAUC':>8} {'NoElo':>8}")
    print("-" * 62)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pa_cols = [f"{l}_diff" for l in ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]]
    qual_cols = [f"{lbl}_diff" for lbl in LABEL_NAMES]

    for C in C_values:
        t0 = time.time()

        # Train 17 models at this C
        models = {}
        for lbl in LABEL_NAMES:
            idx = LABEL_NAMES.index(lbl)
            is_pa = lbl in PA_OUTCOME_LABELS
            X_fit = X_tr[mask_last_tr] if is_pa else X_tr
            y_fit = Y_tr[mask_last_tr, idx] if is_pa else Y_tr[:, idx]

            model = LogisticRegression(penalty="l2", C=C, solver="lbfgs",
                                       max_iter=2000, random_state=42)
            model.fit(X_fit, y_fit)
            models[lbl] = model

        train_time = time.time() - t0

        # Run diagnostic
        rows = []
        for g in diag_games:
            r = {"game_id": g["game_id"], "home_win": g["home_win"],
                 "elo_prob": g["elo_prob"]}
            for i, lbl in enumerate(LABEL_NAMES):
                home_p = models[lbl].predict_proba(g["X_home"])[:, 1].mean()
                away_p = models[lbl].predict_proba(g["X_away"])[:, 1].mean()
                r[f"{lbl}_diff"] = home_p - away_p
            rows.append(r)

        df = pd.DataFrame(rows)
        y = df["home_win"].values
        elo_auc = roc_auc_score(y, df["elo_prob"].values)

        # CV blends
        results = {}
        for label, cols in [("elo_pa", ["elo_prob"] + pa_cols),
                            ("elo_all", ["elo_prob"] + qual_cols),
                            ("no_elo", qual_cols)]:
            scaler = StandardScaler()
            X_lr = scaler.fit_transform(df[cols].values)
            lr = LogisticRegression(random_state=42, max_iter=1000)
            cv_probs = cross_val_predict(lr, X_lr, y, cv=cv, method="predict_proba")[:, 1]
            results[label] = roc_auc_score(y, cv_probs)

        print(f"{C:>6.2f} {train_time:>7.1f}s {results['elo_pa']:>8.4f} "
              f"{results['elo_pa']-elo_auc:>+8.4f} {results['elo_all']:>8.4f} "
              f"{results['elo_all']-elo_auc:>+8.4f} {results['no_elo']:>8.4f}")

    print(f"\n  Elo reference: {elo_auc:.4f}")
    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
