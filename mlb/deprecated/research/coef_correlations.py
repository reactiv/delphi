"""Extract all 17 label coefficients per player, aggregate to team-game level,
compute diff, and correlate with run differential of 2024 games.

Also show cross-correlation matrix between all 17 features.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, MaxAbsScaler
from sklearn.metrics import roc_auc_score

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.generative.data import extract_lineup, extract_starting_pitcher
from ridge_pitch_multilabel import LABEL_NAMES, PA_OUTCOME_LABELS, load_and_label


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
    print(f"  Train: {len(train_df):,}")

    # Build features (no EWMA, C=20)
    cat_cols = {
        "batter_id": np.array(train_df["batter_id"].tolist()).reshape(-1, 1),
        "pitcher_id": np.array(train_df["pitcher_id"].tolist()).reshape(-1, 1),
        "pitcher_team_id": np.array(train_df["pitcher_team_id"].tolist()).reshape(-1, 1),
        "venue": np.array(train_df.get("venue", pd.Series("", index=train_df.index)).fillna("").tolist()).reshape(-1, 1),
        "batter_side": np.array(train_df["batter_side"].fillna("R").tolist()).reshape(-1, 1),
        "pitcher_hand": np.array(train_df["pitcher_hand"].fillna("R").tolist()).reshape(-1, 1),
    }
    encoders = {}
    sparse_parts = []
    for name, vals in cat_cols.items():
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        enc.fit(vals)
        encoders[name] = enc
        sparse_parts.append(enc.transform(vals))

    numeric = np.column_stack([
        train_df["balls"].values, train_df["strikes"].values,
        train_df["pitch_number"].values, train_df["pitcher_pitch_count"].values,
        train_df["outs"].fillna(1).values, train_df["inning"].values,
        train_df["is_home"].values, train_df["park_factor"].values,
    ]).astype(np.float32)

    n_cat = sum(len(enc.categories_[0]) for enc in encoders.values())
    X = sparse.hstack(sparse_parts + [sparse.csr_matrix(numeric)], format="csr")
    scaler = MaxAbsScaler()
    X_num = scaler.fit_transform(X[:, n_cat:].toarray())
    X = sparse.hstack([X[:, :n_cat], sparse.csr_matrix(X_num)], format="csr")
    Y = train_df[LABEL_NAMES].values.astype(np.float32)
    mask_last = train_df["is_last_pitch"].values.astype(bool)

    # Train 17 models at C=20
    print("Training 17 models (C=20)...", flush=True)
    bat_ids = encoders["batter_id"].categories_[0]
    pit_ids = encoders["pitcher_id"].categories_[0]
    bat_start = 0
    bat_end = len(bat_ids)
    pit_start = bat_end
    pit_end = pit_start + len(pit_ids)

    bat_coef_matrix = np.zeros((len(bat_ids), len(LABEL_NAMES)))
    pit_coef_matrix = np.zeros((len(pit_ids), len(LABEL_NAMES)))

    for i, lbl in enumerate(LABEL_NAMES):
        is_pa = lbl in PA_OUTCOME_LABELS
        X_fit = X[mask_last] if is_pa else X
        y_fit = Y[mask_last, i] if is_pa else Y[:, i]
        model = LogisticRegression(penalty="l2", C=20.0, solver="lbfgs",
                                   max_iter=2000, random_state=42)
        model.fit(X_fit, y_fit)
        coefs = model.coef_[0]
        bat_coef_matrix[:, i] = coefs[bat_start:bat_end]
        pit_coef_matrix[:, i] = coefs[pit_start:pit_end]

    bat_coef_df = pd.DataFrame(bat_coef_matrix, index=bat_ids, columns=LABEL_NAMES)
    pit_coef_df = pd.DataFrame(pit_coef_matrix, index=pit_ids, columns=LABEL_NAMES)
    print(f"  {len(bat_coef_df)} batters, {len(pit_coef_df)} pitchers")

    # Aggregate to game level
    print("Aggregating to game level...", flush=True)
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "home_runs", "away_runs"]].to_dict("index")

    rows = []
    for _, row in test_games.iterrows():
        gid = row["game_id"]
        game_pas = val_pa[val_pa["game_id"] == gid]
        if len(game_pas) < 10:
            continue

        home_lineup = extract_lineup(game_pas, "bottom")[:9]
        away_lineup = extract_lineup(game_pas, "top")[:9]
        home_sp = extract_starting_pitcher(game_pas, "bottom")
        away_sp = extract_starting_pitcher(game_pas, "top")

        gi = game_info.get(gid, {})
        run_diff = gi.get("home_runs", 0) - gi.get("away_runs", 0)

        # Average batter coefficients for each lineup
        home_bat_coefs = bat_coef_df.reindex(home_lineup).mean()
        away_bat_coefs = bat_coef_df.reindex(away_lineup).mean()

        # SP coefficients
        home_sp_coefs = pit_coef_df.loc[home_sp] if home_sp in pit_coef_df.index else pd.Series(0, index=LABEL_NAMES)
        away_sp_coefs = pit_coef_df.loc[away_sp] if away_sp in pit_coef_df.index else pd.Series(0, index=LABEL_NAMES)

        r = {"game_id": gid, "home_win": int(row["home_win"]), "run_diff": run_diff}

        # Batting diff (home batters - away batters)
        for lbl in LABEL_NAMES:
            r[f"bat_{lbl}"] = home_bat_coefs[lbl] - away_bat_coefs[lbl]

        # Pitching diff (away SP - home SP, so positive = home advantage)
        # Higher pitcher coef on is_hr means pitcher ALLOWS more HR = bad for pitcher
        for lbl in LABEL_NAMES:
            r[f"pit_{lbl}"] = away_sp_coefs[lbl] - home_sp_coefs[lbl]

        # Combined: bat diff + pit diff
        for lbl in LABEL_NAMES:
            r[f"combined_{lbl}"] = r[f"bat_{lbl}"] + r[f"pit_{lbl}"]

        rows.append(r)

    df = pd.DataFrame(rows)
    print(f"  {len(df)} games")

    # Correlations with run diff
    print(f"\n{'='*70}")
    print("CORRELATION WITH RUN DIFFERENTIAL (Spearman ρ)")
    print(f"{'='*70}\n")

    print(f"{'Label':<22} {'Bat diff':>10} {'Pit diff':>10} {'Combined':>10}")
    print("-" * 55)
    for lbl in LABEL_NAMES:
        rho_bat = stats.spearmanr(df[f"bat_{lbl}"], df["run_diff"])[0]
        rho_pit = stats.spearmanr(df[f"pit_{lbl}"], df["run_diff"])[0]
        rho_comb = stats.spearmanr(df[f"combined_{lbl}"], df["run_diff"])[0]
        print(f"{lbl:<22} {rho_bat:>+10.4f} {rho_pit:>+10.4f} {rho_comb:>+10.4f}")

    # AUC with home_win
    print(f"\n{'='*70}")
    print("AUC WITH HOME WIN")
    print(f"{'='*70}\n")

    print(f"{'Label':<22} {'Bat diff':>10} {'Pit diff':>10} {'Combined':>10}")
    print("-" * 55)
    for lbl in LABEL_NAMES:
        auc_bat = roc_auc_score(df["home_win"], df[f"bat_{lbl}"])
        auc_pit = roc_auc_score(df["home_win"], df[f"pit_{lbl}"])
        auc_comb = roc_auc_score(df["home_win"], df[f"combined_{lbl}"])
        print(f"{lbl:<22} {auc_bat:>10.4f} {auc_pit:>10.4f} {auc_comb:>10.4f}")

    # Cross-correlation matrix between combined features
    print(f"\n{'='*70}")
    print("CROSS-CORRELATION (combined features, Pearson r)")
    print(f"{'='*70}\n")

    combined_cols = [f"combined_{lbl}" for lbl in LABEL_NAMES]
    corr = df[combined_cols].corr()

    # Print short names
    short = [l.replace("is_", "") for l in LABEL_NAMES]
    print(f"{'':>12}", end="")
    for s in short:
        print(f"{s[:6]:>7}", end="")
    print()

    for i, lbl in enumerate(LABEL_NAMES):
        print(f"{short[i]:>12}", end="")
        for j in range(len(LABEL_NAMES)):
            r = corr.iloc[i, j]
            print(f"{r:>7.2f}", end="")
        print()

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
