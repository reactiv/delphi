"""Sweep C for both baseline and enriched Ridge, side by side."""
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


def _count_state(balls, strikes):
    return [f"{int(b)}-{int(s)}" for b, s in zip(balls, strikes)]

def _inning_bucket(innings):
    return np.where(innings <= 3, "early", np.where(innings <= 6, "mid", "late"))

def _fatigue_bucket(pc):
    return np.where(pc < 40, "fresh", np.where(pc < 80, "mid", "tired"))

def _platoon(bs, ph):
    return [f"{b}_vs_{p}" for b, p in zip(bs, ph)]


def build_variant(df, variant, encoders=None, fit=True):
    """Build features for either 'baseline' or 'enriched'."""
    cat_cols = {
        "batter_id": np.array(df["batter_id"].tolist()).reshape(-1, 1),
        "pitcher_id": np.array(df["pitcher_id"].tolist()).reshape(-1, 1),
        "pitcher_team_id": np.array(df["pitcher_team_id"].tolist()).reshape(-1, 1),
        "venue": np.array(df.get("venue", pd.Series("", index=df.index)).fillna("").tolist()).reshape(-1, 1),
        "batter_side": np.array(df["batter_side"].fillna("R").tolist()).reshape(-1, 1),
        "pitcher_hand": np.array(df["pitcher_hand"].fillna("R").tolist()).reshape(-1, 1),
    }

    if variant == "enriched":
        batter_side = np.array(df["batter_side"].fillna("R").tolist())
        pitcher_hand = np.array(df["pitcher_hand"].fillna("R").tolist())
        cat_cols["platoon"] = np.array(_platoon(batter_side, pitcher_hand)).reshape(-1, 1)
        cat_cols["count_state"] = np.array(_count_state(df["balls"].values, df["strikes"].values)).reshape(-1, 1)
        cat_cols["outs"] = np.array(df["outs"].fillna(1).astype(int).astype(str).tolist()).reshape(-1, 1)
        cat_cols["inning_bucket"] = _inning_bucket(np.array(df["inning"].tolist())).reshape(-1, 1)
        cat_cols["fatigue"] = _fatigue_bucket(np.array(df["pitcher_pitch_count"].tolist())).reshape(-1, 1)

    if encoders is None:
        encoders = {}
    sparse_parts = []
    for name, vals in cat_cols.items():
        if fit:
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
            enc.fit(vals)
            encoders[name] = enc
        sparse_parts.append(encoders[name].transform(vals))

    if variant == "baseline":
        numeric = np.column_stack([
            df["balls"].values, df["strikes"].values,
            df["pitch_number"].values, df["pitcher_pitch_count"].values,
            df["outs"].fillna(1).values, df["inning"].values,
            df["is_home"].values, df["park_factor"].values,
        ]).astype(np.float32)
    else:
        numeric = np.column_stack([
            df["pitch_number"].values / 10.0,
            df["is_home"].values,
            df["park_factor"].values,
        ]).astype(np.float32)

    X = sparse.hstack(sparse_parts + [sparse.csr_matrix(numeric)], format="csr")
    Y = df[LABEL_NAMES].values.astype(np.float32)
    n_cat = sum(len(enc.categories_[0]) for enc in encoders.values())

    scaler = MaxAbsScaler()
    X_num = scaler.fit_transform(X[:, n_cat:].toarray())
    X = sparse.hstack([X[:, :n_cat], sparse.csr_matrix(X_num)], format="csr")
    return X, Y, encoders, scaler


def build_diag_row(bid, sp_id, bat_side, sp_hand, pit_team, venue, pf,
                   is_home, encoders, num_scaler, variant):
    cat_vals = {
        "batter_id": np.array([[bid]]),
        "pitcher_id": np.array([[sp_id]]),
        "pitcher_team_id": np.array([[pit_team]]),
        "venue": np.array([[venue]]),
        "batter_side": np.array([[bat_side]]),
        "pitcher_hand": np.array([[sp_hand]]),
    }
    if variant == "enriched":
        cat_vals["platoon"] = np.array([[f"{bat_side}_vs_{sp_hand}"]])
        cat_vals["count_state"] = np.array([["1-1"]])
        cat_vals["outs"] = np.array([["1"]])
        cat_vals["inning_bucket"] = np.array([["early"]])
        cat_vals["fatigue"] = np.array([["fresh"]])

    parts = [encoders[name].transform(vals) for name, vals in cat_vals.items()]

    if variant == "baseline":
        numeric = np.array([[1, 1, 3, 50, 1, 3, 1.0 if is_home else 0.0, pf]], dtype=np.float32)
    else:
        numeric = np.array([[3 / 10.0, 1.0 if is_home else 0.0, pf]], dtype=np.float32)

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

    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")
    all_df = pd.concat([train_df, val_df])
    batter_sides = all_df.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_df.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

    C_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pa_cols = [f"{l}_diff" for l in ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]]

    for variant in ["baseline", "enriched"]:
        print(f"\n{'='*60}")
        print(f"VARIANT: {variant}")
        print(f"{'='*60}")

        X_tr, Y_tr, encoders, scaler_num = build_variant(train_df, variant, fit=True)
        mask_last = train_df["is_last_pitch"].values.astype(bool)
        print(f"  Features: {X_tr.shape[1]}")

        # Precompute diagnostic rows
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
                         venue, pf, 1, encoders, scaler_num, variant) for bid in home_lineup]
            away_rows = [build_diag_row(bid, home_sp, batter_sides.get(bid, "R"),
                         pitcher_hands.get(home_sp, "R"), gi.get("home_team_id", 0),
                         venue, pf, 0, encoders, scaler_num, variant) for bid in away_lineup]

            diag_games.append({
                "game_id": gid, "home_win": int(row["home_win"]),
                "elo_prob": elo_prob,
                "X_home": sparse.vstack(home_rows, format="csr"),
                "X_away": sparse.vstack(away_rows, format="csr"),
            })

        print(f"\n{'C':>6} {'Train':>7} {'Elo+PA':>8} {'ΔAUC':>8}")
        print("-" * 33)

        for C in C_values:
            t0 = time.time()
            models = {}
            for lbl in LABEL_NAMES:
                idx = LABEL_NAMES.index(lbl)
                is_pa = lbl in PA_OUTCOME_LABELS
                X_fit = X_tr[mask_last] if is_pa else X_tr
                y_fit = Y_tr[mask_last, idx] if is_pa else Y_tr[:, idx]
                model = LogisticRegression(penalty="l2", C=C, solver="lbfgs",
                                           max_iter=2000, random_state=42)
                model.fit(X_fit, y_fit)
                models[lbl] = model
            train_time = time.time() - t0

            rows = []
            for g in diag_games:
                r = {"game_id": g["game_id"], "home_win": g["home_win"],
                     "elo_prob": g["elo_prob"]}
                for i, lbl in enumerate(LABEL_NAMES):
                    r[f"{lbl}_diff"] = (models[lbl].predict_proba(g["X_home"])[:, 1].mean() -
                                        models[lbl].predict_proba(g["X_away"])[:, 1].mean())
                rows.append(r)

            df = pd.DataFrame(rows)
            y = df["home_win"].values
            elo_auc = roc_auc_score(y, df["elo_prob"].values)

            scaler = StandardScaler()
            X_lr = scaler.fit_transform(df[["elo_prob"] + pa_cols].values)
            lr = LogisticRegression(random_state=42, max_iter=1000)
            cv_probs = cross_val_predict(lr, X_lr, y, cv=cv, method="predict_proba")[:, 1]
            cv_auc = roc_auc_score(y, cv_probs)

            print(f"{C:>6.1f} {train_time:>6.1f}s {cv_auc:>8.4f} {cv_auc-elo_auc:>+8.4f}")

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
