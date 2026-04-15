"""Test order-statistics aggregation vs mean aggregation for game prediction.

Instead of averaging 9 batter predictions into one mean, sort them and use
rank positions as features. Hypothesis: preserving the distribution shape
(best/median/worst batter) carries more signal than the mean alone.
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


# 5 PA outcome labels we care about
PA_LABELS = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]


def build_variant(df, encoders=None, fit=True):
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

    print("Loading pitch data...", flush=True)
    train_df = load_and_label(2023, games, bat_ratings, pit_ratings, park_map)
    val_df = load_and_label(2024, games, bat_ratings, pit_ratings, park_map)

    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")
    all_df = pd.concat([train_df, val_df])
    batter_sides = all_df.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_df.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

    # ── Train 17 Ridge models at C=20 ──
    print("Building features...", flush=True)
    X_tr, Y_tr, encoders, scaler_num = build_variant(train_df, fit=True)
    mask_last = train_df["is_last_pitch"].values.astype(bool)

    print("Training 17 Ridge models (C=20)...", flush=True)
    t0 = time.time()
    models = {}
    for lbl in LABEL_NAMES:
        idx = LABEL_NAMES.index(lbl)
        is_pa = lbl in PA_OUTCOME_LABELS
        X_fit = X_tr[mask_last] if is_pa else X_tr
        y_fit = Y_tr[mask_last, idx] if is_pa else Y_tr[:, idx]
        model = LogisticRegression(penalty="l2", C=20, solver="lbfgs",
                                   max_iter=2000, random_state=42)
        model.fit(X_fit, y_fit)
        models[lbl] = model
    print(f"  Training done in {time.time()-t0:.1f}s")

    # ── Build per-batter predictions for each game ──
    print("Building per-batter predictions for 2024 games...", flush=True)
    t0 = time.time()
    game_rows = []
    skipped = 0

    for _, row in test_games.iterrows():
        gid = row["game_id"]
        game_pas = val_pa[val_pa["game_id"] == gid]
        if len(game_pas) < 10:
            skipped += 1
            continue

        home_lineup = extract_lineup(game_pas, "bottom")[:9]
        away_lineup = extract_lineup(game_pas, "top")[:9]
        while len(home_lineup) < 9:
            home_lineup.append(0)
        while len(away_lineup) < 9:
            away_lineup.append(0)
        home_sp = extract_starting_pitcher(game_pas, "bottom")
        away_sp = extract_starting_pitcher(game_pas, "top")

        gi = game_info.get(gid, {})
        pf = park_map.get(gid, 1.0)
        venue = gi.get("venue", "")

        elo_prob = 1.0 / (1.0 + 10 ** (
            -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
              + config.ELO_HOME_ADV) / 400)) if "elo_home" in row.index else 0.5

        # Build diag rows for all 9 home batters vs away SP
        home_rows = [build_diag_row(bid, away_sp, batter_sides.get(bid, "R"),
                     pitcher_hands.get(away_sp, "R"), gi.get("away_team_id", 0),
                     venue, pf, 1, encoders, scaler_num) for bid in home_lineup]
        away_rows = [build_diag_row(bid, home_sp, batter_sides.get(bid, "R"),
                     pitcher_hands.get(home_sp, "R"), gi.get("home_team_id", 0),
                     venue, pf, 0, encoders, scaler_num) for bid in away_lineup]

        X_home = sparse.vstack(home_rows, format="csr")
        X_away = sparse.vstack(away_rows, format="csr")

        # Get per-batter predictions for each label
        # home_preds[label] = array of 9 predictions
        home_preds = {}
        away_preds = {}
        for lbl in PA_LABELS:
            home_preds[lbl] = models[lbl].predict_proba(X_home)[:, 1]
            away_preds[lbl] = models[lbl].predict_proba(X_away)[:, 1]

        # ── Compute features ──
        r = {"game_id": gid, "home_win": int(row["home_win"]), "elo_prob": elo_prob}

        # 1. Simple mean diffs (baseline)
        for lbl in PA_LABELS:
            r[f"{lbl}_diff"] = home_preds[lbl].mean() - away_preds[lbl].mean()

        # 2. Full order statistics (9 ranks per label)
        for lbl in PA_LABELS:
            h_sorted = np.sort(home_preds[lbl])[::-1]  # descending
            a_sorted = np.sort(away_preds[lbl])[::-1]
            for k in range(9):
                r[f"{lbl}_rank{k+1}_diff"] = h_sorted[k] - a_sorted[k]

        # 3. Cluster composites
        # Discipline: -K + BB (low K is good, high BB is good)
        home_discipline = -home_preds["is_strikeout"] + home_preds["is_walk"]
        away_discipline = -away_preds["is_strikeout"] + away_preds["is_walk"]
        # Power: mean(xbh, hr)
        home_power = (home_preds["is_xbh"] + home_preds["is_hr"]) / 2
        away_power = (away_preds["is_xbh"] + away_preds["is_hr"]) / 2
        # Contact: is_hit
        home_contact = home_preds["is_hit"]
        away_contact = away_preds["is_hit"]

        composites = {
            "discipline": (home_discipline, away_discipline),
            "power": (home_power, away_power),
            "contact": (home_contact, away_contact),
        }

        # Mean diffs for composites
        for cname, (hc, ac) in composites.items():
            r[f"{cname}_mean_diff"] = hc.mean() - ac.mean()

        # Full order stats for composites
        for cname, (hc, ac) in composites.items():
            h_sorted = np.sort(hc)[::-1]
            a_sorted = np.sort(ac)[::-1]
            for k in range(9):
                r[f"{cname}_rank{k+1}_diff"] = h_sorted[k] - a_sorted[k]

        game_rows.append(r)

    diag_time = time.time() - t0
    df = pd.DataFrame(game_rows)
    y = df["home_win"].values
    print(f"  {len(df)} games, {skipped} skipped, {diag_time:.1f}s")

    # ── Evaluation ──
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    elo_auc = roc_auc_score(y, df["elo_prob"].values)

    # Define feature sets
    mean_diff_cols = [f"{lbl}_diff" for lbl in PA_LABELS]

    sparse_rank_cols = []  # ranks 1, 5, 9 for 5 labels
    for lbl in PA_LABELS:
        for k in [1, 5, 9]:
            sparse_rank_cols.append(f"{lbl}_rank{k}_diff")

    full_rank_cols = []  # all 9 ranks for 5 labels
    for lbl in PA_LABELS:
        for k in range(1, 10):
            full_rank_cols.append(f"{lbl}_rank{k}_diff")

    sparse_cluster_cols = []  # ranks 1, 5, 9 for 3 composites
    for cname in ["discipline", "power", "contact"]:
        for k in [1, 5, 9]:
            sparse_cluster_cols.append(f"{cname}_rank{k}_diff")

    combos = [
        ("Baseline: Elo + 5 mean diffs", ["elo_prob"] + mean_diff_cols),
        ("Test A: Elo + sparse order stats (15)", ["elo_prob"] + sparse_rank_cols),
        ("Test B: Elo + full order stats (45)", ["elo_prob"] + full_rank_cols),
        ("Test C: Elo + sparse cluster (9)", ["elo_prob"] + sparse_cluster_cols),
        ("Test D: Elo + mean + sparse (20)", ["elo_prob"] + mean_diff_cols + sparse_rank_cols),
    ]

    print(f"\n{'='*65}")
    print("ORDER STATISTICS AGGREGATION TEST")
    print(f"{'='*65}")
    print(f"\nElo-only AUC: {elo_auc:.4f}")
    print(f"\n{'Variant':<42} {'#feat':>5} {'AUC':>7} {'dElo':>7}")
    print("-" * 65)

    for label, cols in combos:
        scaler = StandardScaler()
        X_lr = scaler.fit_transform(df[cols].values)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        cv_probs = cross_val_predict(lr, X_lr, y, cv=cv, method="predict_proba")[:, 1]
        cv_auc = roc_auc_score(y, cv_probs)
        delta = cv_auc - elo_auc
        print(f"{label:<42} {len(cols):>5} {cv_auc:>7.4f} {delta:>+7.4f}")

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
