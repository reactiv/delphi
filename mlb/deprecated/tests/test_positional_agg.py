"""Test positional group aggregation vs uniform mean for game prediction.

Split 9-batter lineup into functional groups:
  Top (0-1): table setters (leadoff, #2)
  Core (2-4): #3/#4/#5 hitters (power/RBI)
  Bottom (5-8): bottom of order (#6-#9)

Compare: uniform mean diffs vs positional group diffs vs combined.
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


PA_LABELS = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]

# Positional groups (batting order slot indices)
GROUPS = {
    "top": [0, 1],       # leadoff, #2
    "core": [2, 3, 4],   # #3, #4, #5
    "bottom": [5, 6, 7, 8],  # #6-#9
}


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

    cols = [df["balls"].values, df["strikes"].values,
            df["pitch_number"].values, df["pitcher_pitch_count"].values,
            df["outs"].fillna(1).values, df["inning"].values,
            df["is_home"].values, df["park_factor"].values]

    numeric = np.column_stack(cols).astype(np.float32)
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

    # Build features and train
    print("Building features...", flush=True)
    X_tr, Y_tr, encoders, scaler_num = build_variant(train_df, fit=True)
    mask_last = train_df["is_last_pitch"].values.astype(bool)

    print(f"Training 17 Ridge models (C=20)...", flush=True)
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
    print(f"  Train time: {time.time()-t0:.1f}s")

    # Lookups
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")
    all_df = pd.concat([train_df, val_df])
    batter_sides = all_df.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_df.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

    # Build per-game predictions with positional detail
    print("Building game-level predictions...", flush=True)
    t0 = time.time()
    rows = []
    skipped = 0

    for _, row in test_games.iterrows():
        gid = row["game_id"]
        game_pas = val_pa[val_pa["game_id"] == gid]
        if len(game_pas) < 10:
            skipped += 1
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

        # Build diagnostic rows for each batter
        home_rows = [build_diag_row(bid, away_sp, batter_sides.get(bid, "R"),
                     pitcher_hands.get(away_sp, "R"), gi.get("away_team_id", 0),
                     venue, pf, 1, encoders, scaler_num) for bid in home_lineup]
        away_rows = [build_diag_row(bid, home_sp, batter_sides.get(bid, "R"),
                     pitcher_hands.get(home_sp, "R"), gi.get("home_team_id", 0),
                     venue, pf, 0, encoders, scaler_num) for bid in away_lineup]

        X_home = sparse.vstack(home_rows, format="csr")
        X_away = sparse.vstack(away_rows, format="csr")

        r = {"game_id": gid, "home_win": int(row["home_win"]), "elo_prob": elo_prob}

        # Get per-batter predictions for PA labels only
        for lbl in PA_LABELS:
            home_preds = models[lbl].predict_proba(X_home)[:, 1]  # shape (9,)
            away_preds = models[lbl].predict_proba(X_away)[:, 1]  # shape (9,)

            # Uniform mean diff (baseline)
            r[f"{lbl}_diff"] = home_preds.mean() - away_preds.mean()

            # Positional group diffs
            for gname, slots in GROUPS.items():
                h_group = home_preds[slots].mean()
                a_group = away_preds[slots].mean()
                r[f"{lbl}_{gname}_diff"] = h_group - a_group

        rows.append(r)

    diag_time = time.time() - t0
    df = pd.DataFrame(rows)
    y = df["home_win"].values
    print(f"  {len(df)} games, {skipped} skipped, {diag_time:.1f}s")

    # Evaluate
    elo_auc = roc_auc_score(y, df["elo_prob"].values)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Feature sets
    mean_diff_cols = [f"{lbl}_diff" for lbl in PA_LABELS]
    positional_cols = [f"{lbl}_{gname}_diff" for lbl in PA_LABELS for gname in GROUPS]
    core_only_cols = [f"{lbl}_core_diff" for lbl in PA_LABELS]

    combos = [
        ("Elo only", ["elo_prob"]),
        ("Elo + 5 mean diffs", ["elo_prob"] + mean_diff_cols),
        ("Elo + 15 positional diffs", ["elo_prob"] + positional_cols),
        ("Elo + 5 mean + 15 positional", ["elo_prob"] + mean_diff_cols + positional_cols),
        ("Elo + 5 mean + 5 core-only", ["elo_prob"] + mean_diff_cols + core_only_cols),
    ]

    print(f"\n{'='*65}")
    print("POSITIONAL GROUP AGGREGATION TEST")
    print(f"{'='*65}")
    print(f"  Elo AUC (reference): {elo_auc:.4f}")
    print(f"  Groups: top(0-1), core(2-4), bottom(5-8)")
    print(f"  Labels: {', '.join(PA_LABELS)}")
    print()
    print(f"{'Combo':<35} {'CV AUC':>8} {'dAUC vs Elo':>12} {'#feat':>6}")
    print("-" * 65)

    for label, cols in combos:
        scaler = StandardScaler()
        X_lr = scaler.fit_transform(df[cols].values)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        cv_probs = cross_val_predict(lr, X_lr, y, cv=cv, method="predict_proba")[:, 1]
        cv_auc = roc_auc_score(y, cv_probs)
        delta = cv_auc - elo_auc
        print(f"{label:<35} {cv_auc:>8.4f} {delta:>+12.4f} {len(cols):>6}")

    # Also show individual group signals
    print(f"\n── Individual group signals (standalone AUC, no blend) ──\n")
    print(f"{'Label':<18} {'mean':>8} {'top':>8} {'core':>8} {'bottom':>8}")
    print("-" * 52)
    for lbl in PA_LABELS:
        mean_auc = roc_auc_score(y, df[f"{lbl}_diff"].values)
        top_auc = roc_auc_score(y, df[f"{lbl}_top_diff"].values)
        core_auc = roc_auc_score(y, df[f"{lbl}_core_diff"].values)
        bot_auc = roc_auc_score(y, df[f"{lbl}_bottom_diff"].values)
        print(f"{lbl:<18} {mean_auc:>8.4f} {top_auc:>8.4f} {core_auc:>8.4f} {bot_auc:>8.4f}")

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
