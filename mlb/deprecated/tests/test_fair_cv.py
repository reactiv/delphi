"""Fair comparison: Ridge blend with temporal CV (not shuffled).

Tests Ridge features with:
1. Temporal CV (games sorted by date, no shuffle) — matches walkforward methodology
2. Shuffled CV (original) — for direct comparison of the inflation
3. Also reports walkforward meta-learner AUC before 65/35 dilution
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, MaxAbsScaler, StandardScaler
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict, TimeSeriesSplit

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.generative.data import extract_lineup, extract_starting_pitcher
from ridge_pitch_multilabel import LABEL_NAMES, PA_OUTCOME_LABELS, load_and_label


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

    # Build features and train Ridge C=20
    print("Building features...", flush=True)
    X_tr, Y_tr, encoders, scaler_num = build_variant(train_df, fit=True)
    mask_last = train_df["is_last_pitch"].values.astype(bool)

    print("Training 17 models (C=20)...", flush=True)
    models = {}
    for lbl in LABEL_NAMES:
        idx = LABEL_NAMES.index(lbl)
        is_pa = lbl in PA_OUTCOME_LABELS
        X_fit = X_tr[mask_last] if is_pa else X_tr
        y_fit = Y_tr[mask_last, idx] if is_pa else Y_tr[:, idx]
        model = LogisticRegression(penalty="l2", C=20.0, solver="lbfgs",
                                   max_iter=2000, random_state=42)
        model.fit(X_fit, y_fit)
        models[lbl] = model

    # Build game-level features
    print("Building game-level features...", flush=True)
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    test_games = test_games.sort_values("game_date").reset_index(drop=True)
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

    all_pitch_df = pd.concat([train_df, load_and_label(2024, games, bat_ratings, pit_ratings, park_map)])
    batter_sides = all_pitch_df.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_pitch_df.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

    pa_labels = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]
    pa_cols = [f"{l}_diff" for l in pa_labels]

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

        # Build diagnostic rows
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
        for lbl in LABEL_NAMES:
            r[f"{lbl}_diff"] = (models[lbl].predict_proba(X_home)[:, 1].mean() -
                                models[lbl].predict_proba(X_away)[:, 1].mean())
        rows.append(r)

    df = pd.DataFrame(rows)
    # Sort by date for temporal CV
    df = df.sort_values("game_date").reset_index(drop=True)
    y = df["home_win"].values
    elo_auc = roc_auc_score(y, df["elo_prob"].values)

    print(f"  {len(df)} games, {skipped} skipped")
    print(f"  Elo raw AUC: {elo_auc:.4f}")

    # ── Evaluate with multiple CV strategies ──
    print(f"\n{'='*70}")
    print("FAIR CV COMPARISON — Ridge blend")
    print(f"{'='*70}\n")

    feature_cols = ["elo_prob"] + pa_cols

    # 1. Shuffled CV (original — potentially inflated)
    cv_shuffled = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scaler = StandardScaler()
    X_lr = scaler.fit_transform(df[feature_cols].values)
    lr = LogisticRegression(random_state=42, max_iter=1000)
    cv_probs_shuffled = cross_val_predict(lr, X_lr, y, cv=cv_shuffled, method="predict_proba")[:, 1]
    auc_shuffled = roc_auc_score(y, cv_probs_shuffled)

    # 2. Unshuffled StratifiedKFold (preserves temporal order within folds)
    cv_unshuffled = StratifiedKFold(n_splits=5, shuffle=False)
    cv_probs_unshuffled = cross_val_predict(lr, X_lr, y, cv=cv_unshuffled, method="predict_proba")[:, 1]
    auc_unshuffled = roc_auc_score(y, cv_probs_unshuffled)

    # 3. TimeSeriesSplit (strict temporal — train on past, test on future)
    # cross_val_predict doesn't work with TimeSeriesSplit (non-partitioning), so do it manually
    n = len(df)
    cv_temporal = TimeSeriesSplit(n_splits=5)
    temporal_probs_ts = np.full(n, np.nan)
    for train_idx, test_idx in cv_temporal.split(X_lr):
        lr_fold = LogisticRegression(random_state=42, max_iter=1000)
        lr_fold.fit(X_lr[train_idx], y[train_idx])
        temporal_probs_ts[test_idx] = lr_fold.predict_proba(X_lr[test_idx])[:, 1]
    mask_ts = ~np.isnan(temporal_probs_ts)
    auc_temporal = roc_auc_score(y[mask_ts], temporal_probs_ts[mask_ts])
    elo_auc_ts = roc_auc_score(y[mask_ts], df["elo_prob"].values[mask_ts])

    # Elo-only through TimeSeriesSplit
    temporal_elo_probs = np.full(n, np.nan)
    X_elo_only = StandardScaler().fit_transform(df[["elo_prob"]].values)
    for train_idx, test_idx in cv_temporal.split(X_elo_only):
        lr_fold = LogisticRegression(random_state=42, max_iter=1000)
        lr_fold.fit(X_elo_only[train_idx], y[train_idx])
        temporal_elo_probs[test_idx] = lr_fold.predict_proba(X_elo_only[test_idx])[:, 1]
    auc_elo_cv_temporal = roc_auc_score(y[mask_ts], temporal_elo_probs[mask_ts])

    # 4. Manual temporal 5-fold (mimics walkforward OOF more closely)
    # Train on first k chunks, predict chunk k+1
    n = len(df)
    chunk_size = n // 6  # 6 chunks, use first as always-train
    temporal_probs = np.full(n, np.nan)
    for fold in range(5):
        tr_end = chunk_size * (fold + 1)
        te_start = chunk_size * (fold + 1)
        te_end = chunk_size * (fold + 2) if fold < 4 else n
        if tr_end < 50 or te_start >= n:
            continue
        X_tr_fold = X_lr[:tr_end]
        y_tr_fold = y[:tr_end]
        X_te_fold = X_lr[te_start:te_end]
        lr_fold = LogisticRegression(random_state=42, max_iter=1000)
        lr_fold.fit(X_tr_fold, y_tr_fold)
        temporal_probs[te_start:te_end] = lr_fold.predict_proba(X_te_fold)[:, 1]
    # Only evaluate on games that got predictions
    mask_valid = ~np.isnan(temporal_probs)
    auc_manual_temporal = roc_auc_score(y[mask_valid], temporal_probs[mask_valid])
    elo_auc_temporal = roc_auc_score(y[mask_valid], df["elo_prob"].values[mask_valid])

    # 5. Elo-only through shuffled CV for fair ΔAUC
    elo_only_cols = ["elo_prob"]
    X_elo = scaler.fit_transform(df[elo_only_cols].values)
    lr_elo = LogisticRegression(random_state=42, max_iter=1000)

    cv_elo_shuffled = cross_val_predict(lr_elo, X_elo, y, cv=cv_shuffled, method="predict_proba")[:, 1]
    auc_elo_cv_shuffled = roc_auc_score(y, cv_elo_shuffled)

    print(f"{'Method':<40} {'AUC':>8} {'Elo ref':>8} {'ΔAUC':>8}")
    print("-" * 68)
    print(f"{'Elo raw (no CV)':<40} {elo_auc:>8.4f} {'—':>8} {'—':>8}")
    print()
    print(f"{'Shuffled CV — Elo only':<40} {auc_elo_cv_shuffled:>8.4f} {elo_auc:>8.4f} {auc_elo_cv_shuffled-elo_auc:>+8.4f}")
    print(f"{'Shuffled CV — Elo + Ridge PA':<40} {auc_shuffled:>8.4f} {elo_auc:>8.4f} {auc_shuffled-elo_auc:>+8.4f}")
    print()
    print(f"{'Unshuffled CV — Elo + Ridge PA':<40} {auc_unshuffled:>8.4f} {elo_auc:>8.4f} {auc_unshuffled-elo_auc:>+8.4f}")
    print()
    print(f"{'TimeSeriesSplit — Elo only':<40} {auc_elo_cv_temporal:>8.4f} {elo_auc_ts:>8.4f} {auc_elo_cv_temporal-elo_auc_ts:>+8.4f}")
    print(f"{'TimeSeriesSplit — Elo + Ridge PA':<40} {auc_temporal:>8.4f} {elo_auc_ts:>8.4f} {auc_temporal-elo_auc_ts:>+8.4f}")
    print()
    print(f"{'Manual temporal — Elo + Ridge PA':<40} {auc_manual_temporal:>8.4f} {elo_auc_temporal:>8.4f} {auc_manual_temporal-elo_auc_temporal:>+8.4f}")
    print(f"  (evaluated on {mask_valid.sum()}/{n} games with temporal predictions)")

    # ── Compare to walkforward ──
    print(f"\n{'='*70}")
    print("COMPARISON TO WALKFORWARD (actual lineups, 2024)")
    print(f"{'='*70}\n")
    print(f"  Walkforward ensemble (65/35 blend):  AUC = 0.5960")
    print(f"  Walkforward matchup model alone:     AUC = 0.5941")
    print(f"  Walkforward re_model alone:           AUC = 0.5726")
    print(f"  Raw Elo:                              AUC = {elo_auc:.4f}")
    print()
    print(f"  Ridge shuffled CV:                    AUC = {auc_shuffled:.4f}  (ΔAUC = {auc_shuffled-elo_auc:+.4f})")
    print(f"  Ridge temporal CV:                    AUC = {auc_temporal:.4f}  (ΔAUC = {auc_temporal-elo_auc:+.4f})")
    print(f"  Ridge manual temporal:                AUC = {auc_manual_temporal:.4f}  (ΔAUC = {auc_manual_temporal-elo_auc_temporal:+.4f})")
    print(f"\n  Shuffled inflation:                   {auc_shuffled - auc_temporal:+.4f} AUC")

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
