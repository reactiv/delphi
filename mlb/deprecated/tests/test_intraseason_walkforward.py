"""Walk-forward Ridge coefficients within the 2024 season.

Instead of training once on pre-2024 data and predicting all 2024 games,
retrain periodically as the season progresses. Each chunk uses all data
available up to that point (2020-2023 + earlier 2024 games).

Compare:
A) Fixed: train on 2020-2023, predict all 2024 (current approach)
B) 5-chunk walk-forward: retrain 5x during 2024
C) Monthly walk-forward: retrain ~6x during 2024
"""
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


def compute_decay_weights(train_df, games, halflife_days):
    """Compute normalized exponential decay sample weights."""
    game_dates = games.set_index("game_id")["game_date"]
    train_dates = train_df["game_id"].map(game_dates)
    train_dates = pd.to_datetime(train_dates)
    min_date = train_dates.dropna().min()
    train_dates = train_dates.fillna(min_date)
    max_date = train_dates.max()
    days_ago = (max_date - train_dates).dt.days.values.astype(float)
    weights = np.exp(-np.log(2) * days_ago / halflife_days)
    return weights


def train_and_predict(train_df, games, test_game_rows, val_pa,
                      batter_sides, pitcher_hands, game_info, park_map,
                      C_value, halflife_days):
    """Train Ridge on train_df and predict test games. Return list of result dicts."""
    X_tr, Y_tr, encoders, scaler_num = build_features(train_df, fit=True)
    mask_last = train_df["is_last_pitch"].values.astype(bool)

    # Decay weights (normalized)
    weights = compute_decay_weights(train_df, games, halflife_days)
    w_last = weights[mask_last].copy()
    w_last = w_last * (len(w_last) / w_last.sum())

    # Train 5 PA-outcome models
    pa_labels = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]
    models = {}
    for lbl in pa_labels:
        idx = LABEL_NAMES.index(lbl)
        X_fit = X_tr[mask_last]
        y_fit = Y_tr[mask_last, idx]
        model = LogisticRegression(C=C_value, solver="lbfgs",
                                   max_iter=2000, random_state=42)
        model.fit(X_fit, y_fit, sample_weight=w_last)
        models[lbl] = model

    n_batters = len(encoders["batter_id"].categories_[0])
    n_pitchers = len(encoders["pitcher_id"].categories_[0])

    # Predict test games
    results = []
    for _, row in test_game_rows.iterrows():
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
        X_home = sparse.vstack(home_rows, format="csr")
        X_away = sparse.vstack(away_rows, format="csr")

        r = {"game_id": gid, "home_win": int(row["home_win"]),
             "elo_prob": elo_prob, "game_date": row["game_date"]}
        for lbl in pa_labels:
            r[f"{lbl}_diff"] = (models[lbl].predict_proba(X_home)[:, 1].mean() -
                                models[lbl].predict_proba(X_away)[:, 1].mean())
        results.append(r)

    return results, n_batters, n_pitchers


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

    # Load pitch data for all seasons
    print("Loading pitch data...", flush=True)
    pre_season_dfs = []
    for s in [2020, 2021, 2022, 2023]:
        df = load_and_label(s, games, bat_ratings, pit_ratings, park_map)
        pre_season_dfs.append(df)
        print(f"  {s}: {len(df):,}")
    pre_season = pd.concat(pre_season_dfs, ignore_index=True)

    pitch_2024 = load_and_label(2024, games, bat_ratings, pit_ratings, park_map)
    print(f"  2024: {len(pitch_2024):,}")

    # Map game_id -> game_date for 2024 pitches
    gid_to_date = games.set_index("game_id")["game_date"].to_dict()
    pitch_2024["game_date"] = pitch_2024["game_id"].map(gid_to_date)
    pitch_2024["game_date"] = pd.to_datetime(pitch_2024["game_date"])

    # Test games + PA data
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    test_games = test_games.sort_values("game_date").reset_index(drop=True)
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

    # Lookups (use all available data for batter_side/pitcher_hand)
    all_pitch = pd.concat([pre_season, pitch_2024])
    batter_sides = all_pitch.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_pitch.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

    C_VALUE = 8.0
    HALFLIFE = 1000

    pa_labels = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]
    pa_cols = [f"{l}_diff" for l in pa_labels]

    # ── A) Fixed: train on 2020-2023, predict all 2024 ──
    print(f"\n{'='*90}")
    print("A) FIXED COEFFICIENTS (train on 2020-2023, predict all 2024)")
    print(f"{'='*90}")

    t0 = time.time()
    fixed_results, nb, np_ = train_and_predict(
        pre_season, games, test_games, val_pa,
        batter_sides, pitcher_hands, game_info, park_map,
        C_value=C_VALUE, halflife_days=HALFLIFE)
    fixed_df = pd.DataFrame(fixed_results).sort_values("game_date").reset_index(drop=True)
    print(f"  {len(fixed_df)} games, {nb} batters, {np_} pitchers ({time.time()-t0:.0f}s)")

    # ── B) 5-chunk walk-forward within 2024 ──
    print(f"\n{'='*90}")
    print("B) 5-CHUNK WALK-FORWARD (retrain 5x during 2024)")
    print(f"{'='*90}")

    game_dates_2024 = test_games["game_date"].sort_values()
    n_games = len(game_dates_2024)
    chunk_size = n_games // 5

    wf5_results = []
    for chunk_idx in range(5):
        start = chunk_idx * chunk_size
        end = (chunk_idx + 1) * chunk_size if chunk_idx < 4 else n_games
        chunk_games = test_games.iloc[start:end]
        chunk_start_date = chunk_games["game_date"].min()
        chunk_end_date = chunk_games["game_date"].max()

        # Training data: pre-2024 + 2024 pitches BEFORE this chunk
        pitch_2024_before = pitch_2024[pitch_2024["game_date"] < chunk_start_date]
        train_data = pd.concat([pre_season, pitch_2024_before], ignore_index=True)

        t0 = time.time()
        chunk_results, nb, np_ = train_and_predict(
            train_data, games, chunk_games, val_pa,
            batter_sides, pitcher_hands, game_info, park_map,
            C_value=C_VALUE, halflife_days=HALFLIFE)
        elapsed = time.time() - t0

        n_2024_pitches = len(pitch_2024_before)
        print(f"  Chunk {chunk_idx+1}: {chunk_start_date.strftime('%m/%d')}-{chunk_end_date.strftime('%m/%d')} "
              f"({len(chunk_results)} games, +{n_2024_pitches:,} 2024 pitches, "
              f"{nb} bat, {np_} pit, {elapsed:.0f}s)")
        wf5_results.extend(chunk_results)

    wf5_df = pd.DataFrame(wf5_results).sort_values("game_date").reset_index(drop=True)

    # ── C) Monthly walk-forward ──
    print(f"\n{'='*90}")
    print("C) MONTHLY WALK-FORWARD (retrain each month)")
    print(f"{'='*90}")

    # Split by month
    test_games["month"] = test_games["game_date"].dt.month
    months = sorted(test_games["month"].unique())

    wfm_results = []
    for month in months:
        month_games = test_games[test_games["month"] == month]
        month_start = month_games["game_date"].min()
        month_end = month_games["game_date"].max()

        pitch_2024_before = pitch_2024[pitch_2024["game_date"] < month_start]
        train_data = pd.concat([pre_season, pitch_2024_before], ignore_index=True)

        t0 = time.time()
        month_results, nb, np_ = train_and_predict(
            train_data, games, month_games, val_pa,
            batter_sides, pitcher_hands, game_info, park_map,
            C_value=C_VALUE, halflife_days=HALFLIFE)
        elapsed = time.time() - t0

        n_2024_pitches = len(pitch_2024_before)
        print(f"  Month {month:>2}: {month_start.strftime('%m/%d')}-{month_end.strftime('%m/%d')} "
              f"({len(month_results)} games, +{n_2024_pitches:,} 2024 pitches, "
              f"{nb} bat, {np_} pit, {elapsed:.0f}s)")
        wfm_results.extend(month_results)

    wfm_df = pd.DataFrame(wfm_results).sort_values("game_date").reset_index(drop=True)

    # ── Evaluation ──
    print(f"\n{'='*90}")
    print("RESULTS — Raw signal AUC (no blend)")
    print(f"{'='*90}\n")

    print(f"{'Config':<35} {'Elo':>8} ", end="")
    for lbl in pa_labels:
        short = lbl.replace("is_", "")[:5]
        print(f" {short:>7}", end="")
    print()
    print("-" * 80)

    for tag, df in [("A) Fixed (pre-2024)", fixed_df),
                     ("B) 5-chunk WF", wf5_df),
                     ("C) Monthly WF", wfm_df)]:
        y = df["home_win"].values
        elo = roc_auc_score(y, df["elo_prob"])
        print(f"{tag:<35} {elo:>8.4f} ", end="")
        for lbl in pa_labels:
            auc = roc_auc_score(y, df[f"{lbl}_diff"])
            print(f" {auc:>7.4f}", end="")
        print()

    # Blend evaluation (logistic, full-season AUC since features are walk-forward safe)
    print(f"\n{'='*90}")
    print("RESULTS — Logistic blend AUC (Elo + 5 PA diffs)")
    print(f"{'='*90}\n")

    print(f"{'Config':<35} {'AUC':>8} {'Elo ref':>8} {'ΔAUC':>8}")
    print("-" * 65)

    for tag, df in [("A) Fixed (pre-2024)", fixed_df),
                     ("B) 5-chunk WF", wf5_df),
                     ("C) Monthly WF", wfm_df)]:
        y = df["home_win"].values
        elo_ref = roc_auc_score(y, df["elo_prob"])

        # The features are already walk-forward safe (Ridge trained on past data only).
        # But the logistic blend itself needs temporal CV.
        # Use expanding-window temporal evaluation.
        features = df[["elo_prob"] + pa_cols].values
        scaler = StandardScaler()
        X = scaler.fit_transform(features)

        n = len(df)
        chunk = n // 6
        probs = np.full(n, np.nan)
        for fold in range(5):
            tr_end = chunk * (fold + 1)
            te_start = tr_end
            te_end = chunk * (fold + 2) if fold < 4 else n
            if tr_end < 50 or te_start >= n:
                continue
            lr = LogisticRegression(random_state=42, max_iter=1000)
            lr.fit(X[:tr_end], y[:tr_end])
            probs[te_start:te_end] = lr.predict_proba(X[te_start:te_end])[:, 1]

        mask = ~np.isnan(probs)
        blend_auc = roc_auc_score(y[mask], probs[mask])
        elo_temporal = roc_auc_score(y[mask], df["elo_prob"].values[mask])
        delta = blend_auc - elo_temporal
        print(f"{tag:<35} {blend_auc:>8.4f} {elo_temporal:>8.4f} {delta:>+8.4f}")

    # Per-chunk breakdown for walk-forward
    print(f"\n{'='*90}")
    print("PER-CHUNK AUC BREAKDOWN (B vs A)")
    print(f"{'='*90}\n")

    # Align fixed and wf5 by game_id
    merged = fixed_df[["game_id", "home_win", "elo_prob"] + pa_cols].merge(
        wf5_df[["game_id"] + pa_cols], on="game_id", suffixes=("_fixed", "_wf"))

    # Assign chunks
    merged = merged.sort_values("game_id").reset_index(drop=True)
    merged["chunk"] = pd.qcut(range(len(merged)), 5, labels=[1, 2, 3, 4, 5])

    print(f"{'Chunk':>6} {'n':>6} {'Fixed(xbh)':>12} {'WF(xbh)':>12} {'Δ':>8}")
    print("-" * 50)
    for chunk_id in [1, 2, 3, 4, 5]:
        m = merged[merged["chunk"] == chunk_id]
        y = m["home_win"].values
        if len(y) < 50:
            continue
        auc_fixed = roc_auc_score(y, m["is_xbh_diff_fixed"])
        auc_wf = roc_auc_score(y, m["is_xbh_diff_wf"])
        print(f"{chunk_id:>6} {len(m):>6} {auc_fixed:>12.4f} {auc_wf:>12.4f} {auc_wf-auc_fixed:>+8.4f}")

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
