"""Test bullpen coefficients as game features.

Extends the coefficient-based approach to include bullpen quality.
For each game, identifies relievers from PA data, looks up their
Ridge coefficients, and computes a PA-weighted bullpen quality score.

Uses projected bullpen (prior 30 days of team relief appearances)
to avoid using in-game information.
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

    # Build features and train (C=20, no EWMA)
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

    print("Training 17 models (C=20)...", flush=True)
    bat_ids = encoders["batter_id"].categories_[0]
    pit_ids = encoders["pitcher_id"].categories_[0]
    bat_start = 0
    bat_end = len(bat_ids)
    pit_start = bat_end
    pit_end = pit_start + len(pit_ids)

    bat_coef = pd.DataFrame(0.0, index=bat_ids, columns=LABEL_NAMES)
    pit_coef = pd.DataFrame(0.0, index=pit_ids, columns=LABEL_NAMES)

    for i, lbl in enumerate(LABEL_NAMES):
        is_pa = lbl in PA_OUTCOME_LABELS
        X_fit = X[mask_last] if is_pa else X
        y_fit = Y[mask_last, i] if is_pa else Y[:, i]
        model = LogisticRegression(penalty="l2", C=20.0, solver="lbfgs",
                                   max_iter=2000, random_state=42)
        model.fit(X_fit, y_fit)
        coefs = model.coef_[0]
        bat_coef[lbl] = coefs[bat_start:bat_end]
        pit_coef[lbl] = coefs[pit_start:pit_end]

    print(f"  {len(bat_coef)} batters, {len(pit_coef)} pitchers with coefficients")

    # ── Build bullpen projections from 2024 PA data ──
    print("Building bullpen projections...", flush=True)
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")
    val_pa = val_pa.merge(
        games[["game_id", "game_date", "home_team_id", "away_team_id"]],
        on="game_id", how="left"
    )
    val_pa["game_date"] = pd.to_datetime(val_pa["game_date"])

    # Identify pitching team for each PA
    val_pa["pitching_team"] = np.where(
        val_pa["half_inning"] == "top",
        val_pa["home_team_id"],
        val_pa["away_team_id"]
    )

    # For each PA, determine if pitcher is SP (first pitcher in inning 1)
    def get_game_sp(game_pas):
        """Get SP for each side from game PAs."""
        sps = {}
        for half in ["top", "bottom"]:
            half_pas = game_pas[game_pas["half_inning"] == half]
            inn1 = half_pas[half_pas["inning"] == 1]
            if len(inn1) > 0:
                sps[half] = inn1.iloc[0]["pitcher_id"]
        return sps

    # Build relief appearance history: for each (team, date), who relieved recently?
    # Tag each PA with whether pitcher is SP or reliever
    print("  Tagging SP vs relief appearances...", flush=True)
    sp_by_game = {}
    for gid, group in val_pa.groupby("game_id"):
        sps = get_game_sp(group)
        sp_by_game[gid] = sps

    val_pa["is_relief"] = False
    for idx, row in val_pa.iterrows():
        gid = row["game_id"]
        half = row["half_inning"]
        sps = sp_by_game.get(gid, {})
        sp_id = sps.get(half)
        if sp_id is not None and row["pitcher_id"] != sp_id:
            val_pa.at[idx, "is_relief"] = True

    # For each team-date, compute projected bullpen from prior 30 days
    print("  Computing projected bullpen quality per team-game...", flush=True)
    relief_pas = val_pa[val_pa["is_relief"]].copy()

    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    game_info = games.set_index("game_id")[
        ["home_team_id", "away_team_id", "home_runs", "away_runs", "game_date"]
    ].to_dict("index")

    # Pre-sort for lookback
    relief_pas = relief_pas.sort_values("game_date")

    def get_bullpen_quality(team_id, game_date, lookback_days=30):
        """PA-weighted mean of reliever coefficients from prior games."""
        cutoff = game_date - pd.Timedelta(days=lookback_days)
        team_relief = relief_pas[
            (relief_pas["pitching_team"] == team_id) &
            (relief_pas["game_date"] < game_date) &
            (relief_pas["game_date"] >= cutoff)
        ]
        if len(team_relief) == 0:
            return pd.Series(0.0, index=LABEL_NAMES)

        # PA-weighted: count PAs per reliever, weight their coefficients
        reliever_pa_counts = team_relief.groupby("pitcher_id").size()
        total_pa = reliever_pa_counts.sum()

        bp_quality = pd.Series(0.0, index=LABEL_NAMES)
        for pid, pa_count in reliever_pa_counts.items():
            if pid in pit_coef.index:
                bp_quality += pit_coef.loc[pid] * (pa_count / total_pa)
        return bp_quality

    # ── Aggregate to game level ──
    print("Aggregating to game level...", flush=True)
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
        home_sp = extract_starting_pitcher(game_pas, "bottom")
        away_sp = extract_starting_pitcher(game_pas, "top")

        gi = game_info.get(gid, {})
        run_diff = gi.get("home_runs", 0) - gi.get("away_runs", 0)
        game_date = gi.get("game_date")

        elo_prob = 1.0 / (1.0 + 10 ** (
            -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
              + config.ELO_HOME_ADV) / 400
        )) if "elo_home" in row.index else 0.5

        r = {"game_id": gid, "home_win": int(row["home_win"]),
             "run_diff": run_diff, "elo_prob": elo_prob}

        # Batter diffs (same as before)
        home_bat = bat_coef.reindex(home_lineup).mean()
        away_bat = bat_coef.reindex(away_lineup).mean()
        for lbl in LABEL_NAMES:
            r[f"bat_{lbl}"] = home_bat[lbl] - away_bat[lbl]

        # SP diffs
        home_sp_coefs = pit_coef.loc[home_sp] if home_sp in pit_coef.index else pd.Series(0.0, index=LABEL_NAMES)
        away_sp_coefs = pit_coef.loc[away_sp] if away_sp in pit_coef.index else pd.Series(0.0, index=LABEL_NAMES)
        for lbl in LABEL_NAMES:
            r[f"sp_{lbl}"] = away_sp_coefs[lbl] - home_sp_coefs[lbl]

        # Bullpen diffs
        home_bp = get_bullpen_quality(gi.get("home_team_id"), game_date)
        away_bp = get_bullpen_quality(gi.get("away_team_id"), game_date)
        for lbl in LABEL_NAMES:
            r[f"bp_{lbl}"] = away_bp[lbl] - home_bp[lbl]

        # Combined: bat + SP + bullpen (weighted)
        for lbl in LABEL_NAMES:
            r[f"combined_{lbl}"] = r[f"bat_{lbl}"] + r[f"sp_{lbl}"]
            r[f"full_{lbl}"] = r[f"bat_{lbl}"] + 0.6 * r[f"sp_{lbl}"] + 0.4 * r[f"bp_{lbl}"]

        rows.append(r)

    df = pd.DataFrame(rows)
    y = df["home_win"].values
    elo_auc = roc_auc_score(y, df["elo_prob"].values)
    print(f"  {len(df)} games, {skipped} skipped")

    # ── Evaluate ──
    print(f"\n{'='*70}")
    print("BULLPEN COEFFICIENT ANALYSIS")
    print(f"{'='*70}\n")

    # Per-label AUC comparison: SP-only vs SP+BP
    pa_labels = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]
    quality_labels = ["is_barrel", "is_hard_hit", "is_quality_contact"]

    print(f"{'Label':<22} {'Bat+SP':>8} {'Bat+SP+BP':>10} {'BP only':>8} {'SP only':>8}")
    print("-" * 60)
    for lbl in pa_labels + quality_labels:
        auc_combined = roc_auc_score(y, df[f"combined_{lbl}"])
        auc_full = roc_auc_score(y, df[f"full_{lbl}"])
        auc_bp = roc_auc_score(y, df[f"bp_{lbl}"])
        auc_sp = roc_auc_score(y, df[f"sp_{lbl}"])
        print(f"{lbl:<22} {auc_combined:>8.4f} {auc_full:>10.4f} {auc_bp:>8.4f} {auc_sp:>8.4f}")

    # CV blends
    print(f"\n── Logistic blends (5-fold CV) ──\n")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    pa_sp_cols = [f"combined_{l}" for l in pa_labels]
    pa_full_cols = [f"full_{l}" for l in pa_labels]
    bp_pa_cols = [f"bp_{l}" for l in pa_labels]
    sp_pa_cols = [f"sp_{l}" for l in pa_labels]
    bat_pa_cols = [f"bat_{l}" for l in pa_labels]

    # Also try separate bat/sp/bp features (let logistic learn weights)
    separate_cols = bat_pa_cols + sp_pa_cols + bp_pa_cols

    combos = [
        ("Elo only", ["elo_prob"]),
        ("Elo + bat+SP (baseline)", ["elo_prob"] + pa_sp_cols),
        ("Elo + bat+SP+BP (0.6/0.4)", ["elo_prob"] + pa_full_cols),
        ("Elo + bat+SP+BP (separate)", ["elo_prob"] + separate_cols),
        ("Elo + BP only", ["elo_prob"] + bp_pa_cols),
        ("Elo + SP only", ["elo_prob"] + sp_pa_cols),
        ("Elo + bat only", ["elo_prob"] + bat_pa_cols),
    ]

    print(f"{'Combo':<35} {'CV AUC':>8} {'ΔAUC':>8}")
    print("-" * 54)
    for label, cols in combos:
        scaler = StandardScaler()
        X_lr = scaler.fit_transform(df[cols].values)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        cv_probs = cross_val_predict(lr, X_lr, y, cv=cv, method="predict_proba")[:, 1]
        cv_auc = roc_auc_score(y, cv_probs)
        delta = cv_auc - elo_auc
        print(f"{label:<35} {cv_auc:>8.4f} {delta:>+8.4f}")

    print(f"\n  Reference: Ridge prediction-based blend = 0.5995 (+0.0119)")
    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
