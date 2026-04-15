"""Walk-forward Ridge coefficients 5x within 2024 season."""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, MaxAbsScaler, StandardScaler
from sklearn.metrics import roc_auc_score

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
    pre_dfs = []
    for s in [2020, 2021, 2022, 2023]:
        pre_dfs.append(load_and_label(s, games, bat_ratings, pit_ratings, park_map))
    pre_season = pd.concat(pre_dfs, ignore_index=True)

    pitch_2024 = load_and_label(2024, games, bat_ratings, pit_ratings, park_map)
    gid_to_date = games.set_index("game_id")["game_date"].to_dict()
    pitch_2024["game_date"] = pitch_2024["game_id"].map(gid_to_date)
    pitch_2024["game_date"] = pd.to_datetime(pitch_2024["game_date"])

    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    test_games = test_games.sort_values("game_date").reset_index(drop=True)
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

    all_pitch = pd.concat([pre_season, pitch_2024])
    batter_sides = all_pitch.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_pitch.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

    pa_labels = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]
    pa_cols = [f"{l}_diff" for l in pa_labels]
    C_VALUE = 8.0
    HALFLIFE = 1000
    n_games = len(test_games)
    chunk_size = n_games // 5

    all_results = []
    for chunk_idx in range(5):
        start = chunk_idx * chunk_size
        end = (chunk_idx + 1) * chunk_size if chunk_idx < 4 else n_games
        chunk_games = test_games.iloc[start:end]
        chunk_start = chunk_games["game_date"].min()

        pitch_2024_before = pitch_2024[pitch_2024["game_date"] < chunk_start]
        train_data = pd.concat([pre_season, pitch_2024_before], ignore_index=True)

        # Decay weights
        gd = games.set_index("game_id")["game_date"]
        td = train_data["game_id"].map(gd)
        td = pd.to_datetime(td).fillna(td.dropna().min())
        days_ago = (td.max() - td).dt.days.values.astype(float)
        weights = np.exp(-np.log(2) * days_ago / HALFLIFE)

        t0 = time.time()
        X_tr, Y_tr, encoders, scaler_num = build_features(train_data, fit=True)
        mask_last = train_data["is_last_pitch"].values.astype(bool)
        w_last = weights[mask_last].copy()
        w_last = w_last * (len(w_last) / w_last.sum())

        models = {}
        for lbl in pa_labels:
            idx = LABEL_NAMES.index(lbl)
            model = LogisticRegression(C=C_VALUE, solver="lbfgs", max_iter=2000, random_state=42)
            model.fit(X_tr[mask_last], Y_tr[mask_last, idx], sample_weight=w_last)
            models[lbl] = model

        nb = len(encoders["batter_id"].categories_[0])
        np_ = len(encoders["pitcher_id"].categories_[0])

        chunk_results = []
        for _, row in chunk_games.iterrows():
            gid = row["game_id"]
            gp = val_pa[val_pa["game_id"] == gid]
            if len(gp) < 10:
                continue
            hl = extract_lineup(gp, "bottom")[:9]
            al = extract_lineup(gp, "top")[:9]
            while len(hl) < 9: hl.append(0)
            while len(al) < 9: al.append(0)
            hsp = extract_starting_pitcher(gp, "bottom")
            asp = extract_starting_pitcher(gp, "top")
            gi = game_info.get(gid, {})
            pf = park_map.get(gid, 1.0)
            venue = gi.get("venue", "")
            elo_prob = 1.0 / (1.0 + 10 ** (-(row.get("elo_home", 1500) - row.get("elo_away", 1500) + config.ELO_HOME_ADV) / 400)) if "elo_home" in row.index else 0.5

            hr = [build_diag_row(b, asp, batter_sides.get(b, "R"), pitcher_hands.get(asp, "R"),
                  gi.get("away_team_id", 0), venue, pf, 1, encoders, scaler_num) for b in hl]
            ar = [build_diag_row(b, hsp, batter_sides.get(b, "R"), pitcher_hands.get(hsp, "R"),
                  gi.get("home_team_id", 0), venue, pf, 0, encoders, scaler_num) for b in al]
            Xh = sparse.vstack(hr, format="csr")
            Xa = sparse.vstack(ar, format="csr")

            r = {"game_id": gid, "home_win": int(row["home_win"]),
                 "elo_prob": elo_prob, "game_date": row["game_date"]}
            for lbl in pa_labels:
                r[f"{lbl}_diff"] = models[lbl].predict_proba(Xh)[:, 1].mean() - models[lbl].predict_proba(Xa)[:, 1].mean()
            chunk_results.append(r)

        elapsed = time.time() - t0
        n24 = len(pitch_2024_before)
        print(f"  Chunk {chunk_idx+1}: {chunk_start.strftime('%m/%d')}-{chunk_games['game_date'].max().strftime('%m/%d')}  "
              f"{len(chunk_results)} games  +{n24:,} 2024 pitches  {nb} bat {np_} pit  ({elapsed:.0f}s)")
        all_results.extend(chunk_results)

    df = pd.DataFrame(all_results).sort_values("game_date").reset_index(drop=True)
    y = df["home_win"].values
    elo_auc = roc_auc_score(y, df["elo_prob"])

    # Temporal blend eval
    features = df[["elo_prob"] + pa_cols].values
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    n = len(df)
    chunk = n // 6
    probs = np.full(n, np.nan)
    for fold in range(5):
        tr_end = chunk * (fold + 1)
        te_end = chunk * (fold + 2) if fold < 4 else n
        if tr_end < 50 or tr_end >= n:
            continue
        lr = LogisticRegression(random_state=42, max_iter=1000)
        lr.fit(X[:tr_end], y[:tr_end])
        probs[tr_end:te_end] = lr.predict_proba(X[tr_end:te_end])[:, 1]
    mask = ~np.isnan(probs)
    blend_auc = roc_auc_score(y[mask], probs[mask])
    elo_temporal = roc_auc_score(y[mask], df["elo_prob"].values[mask])

    print(f"\n  Elo+Ridge temporal blend: AUC={blend_auc:.4f}  Elo={elo_temporal:.4f}  ΔAUC={blend_auc-elo_temporal:+.4f}")
    print(f"  (compare fixed pre-2024 baseline: ΔAUC=+0.0033)")
    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
