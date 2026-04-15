"""Ablation: Ridge with and without EWMA features.

Tests whether Ridge's advantage over NPMR comes from the EWMA ratings
or from its full-rank coefficient structure.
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
from ridge_pitch_multilabel import (
    LABEL_NAMES, PA_OUTCOME_LABELS, load_and_label,
)


def build_sparse_features(df, encoders=None, fit=True, include_ewma=True):
    """Build sparse feature matrix, optionally excluding EWMA."""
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

    num_cols = []
    num_names = []
    if include_ewma:
        num_cols += [df["bat_ewma"].values, df["pit_ewma"].values]
        num_names += ["bat_ewma", "pit_ewma"]
    num_cols += [
        df["balls"].values,
        df["strikes"].values,
        df["pitch_number"].values,
        df["pitcher_pitch_count"].values,
        df["outs"].fillna(1).values,
        df["inning"].values,
        df["is_home"].values,
        df["park_factor"].values,
    ]
    num_names += ["balls", "strikes", "pitch_number", "pitcher_pitch_count",
                  "outs", "inning", "is_home", "park_factor"]

    numeric = np.column_stack(num_cols).astype(np.float32)

    X = sparse.hstack(sparse_parts + [sparse.csr_matrix(numeric)], format="csr")
    Y = df[LABEL_NAMES].values.astype(np.float32)
    return X, Y, encoders, num_names


def build_diag_row(bid, sp_id, bat_side, sp_hand, bat_ewma, sp_ewma,
                   pit_team, venue, pf, is_home, encoders, num_scaler,
                   include_ewma=True):
    cat_vals = {
        "batter_id": np.array([[bid]]),
        "pitcher_id": np.array([[sp_id]]),
        "pitcher_team_id": np.array([[pit_team]]),
        "venue": np.array([[venue]]),
        "batter_side": np.array([[bat_side]]),
        "pitcher_hand": np.array([[sp_hand]]),
    }
    parts = [encoders[name].transform(vals) for name, vals in cat_vals.items()]
    nums = []
    if include_ewma:
        nums += [bat_ewma, sp_ewma]
    nums += [1, 1, 3, 50, 1, 3, 1.0 if is_home else 0.0, pf]
    numeric = np.array([nums], dtype=np.float32)
    if num_scaler is not None:
        numeric = num_scaler.transform(numeric)
    return sparse.hstack(parts + [sparse.csr_matrix(numeric)], format="csr")


def run_variant(train_df, val_df, games, bat_ratings, pit_ratings, park_map,
                include_ewma=True, label=""):
    """Train Ridge + diagnostic for one variant."""
    t0 = time.time()

    X_tr, Y_tr, encoders, num_names = build_sparse_features(train_df, fit=True,
                                                              include_ewma=include_ewma)
    X_val, Y_val, _, _ = build_sparse_features(val_df, encoders=encoders, fit=False,
                                                include_ewma=include_ewma)

    # Scale numerics
    n_cat = sum(len(enc.categories_[0]) for enc in encoders.values())
    scaler_num = MaxAbsScaler()
    X_tr_num = scaler_num.fit_transform(X_tr[:, n_cat:].toarray())
    X_tr = sparse.hstack([X_tr[:, :n_cat], sparse.csr_matrix(X_tr_num)], format="csr")
    X_val_num = scaler_num.transform(X_val[:, n_cat:].toarray())
    X_val = sparse.hstack([X_val[:, :n_cat], sparse.csr_matrix(X_val_num)], format="csr")

    mask_last_tr = train_df["is_last_pitch"].values.astype(bool)

    # Train 17 models
    models = {}
    for lbl in LABEL_NAMES:
        idx = LABEL_NAMES.index(lbl)
        is_pa = lbl in PA_OUTCOME_LABELS
        X_fit = X_tr[mask_last_tr] if is_pa else X_tr
        y_fit = Y_tr[mask_last_tr, idx] if is_pa else Y_tr[:, idx]

        model = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs",
                                   max_iter=2000, random_state=42)
        model.fit(X_fit, y_fit)
        models[lbl] = model

    train_time = time.time() - t0

    # Game diagnostic
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

    all_df = pd.concat([train_df, val_df])
    batter_sides = all_df.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_df.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    bat_ewma_lookup = dict(zip(
        zip(bat_ratings["batter_id"], bat_ratings["game_id"]),
        bat_ratings["bat_rv_rate"].fillna(0.0)))
    pit_ewma_lookup = dict(zip(
        zip(pit_ratings["pitcher_id"], pit_ratings["game_id"]),
        pit_ratings["pit_rv_rate"].fillna(0.0)))
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

    t0 = time.time()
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
              + config.ELO_HOME_ADV) / 400
        )) if "elo_home" in row.index else 0.5

        r = {"game_id": gid, "home_win": int(row["home_win"]), "elo_prob": elo_prob}

        def get_team_quality(lineup, sp_id, is_home):
            pit_team = gi.get("away_team_id", 0) if is_home else gi.get("home_team_id", 0)
            sp_hand = pitcher_hands.get(sp_id, "R")
            sp_ewma = pit_ewma_lookup.get((sp_id, gid), 0.0)
            X_rows = []
            for bid in lineup:
                X_rows.append(build_diag_row(
                    bid, sp_id, batter_sides.get(bid, "R"), sp_hand,
                    bat_ewma_lookup.get((bid, gid), 0.0), sp_ewma,
                    pit_team, venue, pf, 1 if is_home else 0, encoders,
                    scaler_num, include_ewma=include_ewma))
            X_batch = sparse.vstack(X_rows, format="csr")
            quality = np.zeros(len(LABEL_NAMES))
            for i, lbl in enumerate(LABEL_NAMES):
                preds = models[lbl].predict_proba(X_batch)[:, 1]
                quality[i] = preds.mean()
            return quality

        home_q = get_team_quality(home_lineup, away_sp, True)
        away_q = get_team_quality(away_lineup, home_sp, False)

        for i, lbl in enumerate(LABEL_NAMES):
            r[f"{lbl}_diff"] = home_q[i] - away_q[i]
        rows.append(r)

    diag_time = time.time() - t0
    df = pd.DataFrame(rows)
    y = df["home_win"].values
    elo_auc = roc_auc_score(y, df["elo_prob"].values)

    # CV blends
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pa_cols = [f"{l}_diff" for l in ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]]
    qual_cols = [f"{lbl}_diff" for lbl in LABEL_NAMES]

    combos = [
        ("Elo only", ["elo_prob"]),
        ("All quality (no Elo)", qual_cols),
        ("Elo + PA outcomes", ["elo_prob"] + pa_cols),
        ("Elo + all quality", ["elo_prob"] + qual_cols),
    ]

    print(f"\n{'='*60}")
    print(f"RIDGE {label}")
    print(f"{'='*60}")
    print(f"  {len(df)} games, train: {train_time:.1f}s, diag: {diag_time:.1f}s\n")

    print(f"{'Combo':<30} {'CV AUC':>8} {'ΔAUC':>8}")
    print("-" * 49)
    for combo_label, cols in combos:
        scaler = StandardScaler()
        X_lr = scaler.fit_transform(df[cols].values)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        cv_probs = cross_val_predict(lr, X_lr, y, cv=cv, method="predict_proba")[:, 1]
        cv_auc = roc_auc_score(y, cv_probs)
        delta = cv_auc - elo_auc
        print(f"{combo_label:<30} {cv_auc:>8.4f} {delta:>+8.4f}")

    return df


def run():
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

    # Run both variants
    run_variant(train_df, val_df, games, bat_ratings, pit_ratings, park_map,
                include_ewma=True, label="WITH EWMA (baseline)")
    run_variant(train_df, val_df, games, bat_ratings, pit_ratings, park_map,
                include_ewma=False, label="WITHOUT EWMA (ablation)")


if __name__ == "__main__":
    run()
