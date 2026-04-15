"""Empirical Bayes shrinkage for Ridge logistic regression player coefficients.

After fitting Ridge at C=20, adjust each player's coefficient based on sample size:
    adjusted_coef[i] = (n_i / (n_i + k)) * raw_coef[i]

Players with many observations keep most of their signal; rare players shrink toward zero.
Sweep k over a grid and report CV-blended game AUC.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MaxAbsScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import copy

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.generative.data import extract_lineup, extract_starting_pitcher
from ridge_pitch_multilabel import LABEL_NAMES, PA_OUTCOME_LABELS, load_and_label


def run():
    t_total = time.time()

    # ── Load data ──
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

    # ── Build sparse features (no EWMA — zero them out) ──
    print("Building sparse features...", flush=True)
    t0 = time.time()

    # Zero out EWMA so we test pure player ID signal
    train_df["bat_ewma"] = 0.0
    train_df["pit_ewma"] = 0.0

    cat_cols_order = ["batter_id", "pitcher_id", "pitcher_team_id", "venue", "batter_side", "pitcher_hand"]
    encoders = {}
    sparse_parts = []
    for name in cat_cols_order:
        if name == "venue":
            vals = np.array(train_df.get("venue", pd.Series("", index=train_df.index)).fillna("").tolist()).reshape(-1, 1)
        elif name in ("batter_side", "pitcher_hand"):
            vals = np.array(train_df[name].fillna("R").tolist()).reshape(-1, 1)
        else:
            vals = np.array(train_df[name].tolist()).reshape(-1, 1)
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        enc.fit(vals)
        encoders[name] = enc
        sparse_parts.append(enc.transform(vals))

    numeric = np.column_stack([
        train_df["bat_ewma"].values,
        train_df["pit_ewma"].values,
        train_df["balls"].values,
        train_df["strikes"].values,
        train_df["pitch_number"].values,
        train_df["pitcher_pitch_count"].values,
        train_df["outs"].fillna(1).values,
        train_df["inning"].values,
        train_df["is_home"].values,
        train_df["park_factor"].values,
    ]).astype(np.float32)

    X_tr_cat = sparse.hstack(sparse_parts, format="csr")
    n_cat = X_tr_cat.shape[1]

    scaler_num = MaxAbsScaler()
    numeric_scaled = scaler_num.fit_transform(numeric)
    X_tr = sparse.hstack([X_tr_cat, sparse.csr_matrix(numeric_scaled)], format="csr")

    Y_tr = train_df[LABEL_NAMES].values.astype(np.float32)
    mask_last_tr = train_df["is_last_pitch"].values.astype(bool)

    n_batters = len(encoders["batter_id"].categories_[0])
    n_pitchers = len(encoders["pitcher_id"].categories_[0])
    bat_start = 0
    bat_end = n_batters
    pit_start = bat_end
    pit_end = pit_start + n_pitchers

    print(f"  X_tr: {X_tr.shape}, n_batters={n_batters}, n_pitchers={n_pitchers}")
    print(f"  Build time: {time.time()-t0:.1f}s")

    # ── Count observations per player ──
    print("Counting observations per player...", flush=True)
    batter_ids_train = np.array(train_df["batter_id"].tolist())
    pitcher_ids_train = np.array(train_df["pitcher_id"].tolist())
    batter_cats = encoders["batter_id"].categories_[0]
    pitcher_cats = encoders["pitcher_id"].categories_[0]

    # For pitch-level labels: count all pitches per player
    bat_counts_all = pd.Series(batter_ids_train).value_counts()
    pit_counts_all = pd.Series(pitcher_ids_train).value_counts()
    bat_n_pitch = np.array([bat_counts_all.get(b, 0) for b in batter_cats], dtype=np.float64)
    pit_n_pitch = np.array([pit_counts_all.get(p, 0) for p in pitcher_cats], dtype=np.float64)

    # For PA-outcome labels: count last-pitch rows only
    bat_counts_pa = pd.Series(batter_ids_train[mask_last_tr]).value_counts()
    pit_counts_pa = pd.Series(pitcher_ids_train[mask_last_tr]).value_counts()
    bat_n_pa = np.array([bat_counts_pa.get(b, 0) for b in batter_cats], dtype=np.float64)
    pit_n_pa = np.array([pit_counts_pa.get(p, 0) for p in pitcher_cats], dtype=np.float64)

    print(f"  Batter pitch counts: median={np.median(bat_n_pitch):.0f}, min={bat_n_pitch.min():.0f}, max={bat_n_pitch.max():.0f}")
    print(f"  Pitcher pitch counts: median={np.median(pit_n_pitch):.0f}, min={pit_n_pitch.min():.0f}, max={pit_n_pitch.max():.0f}")
    print(f"  Batter PA counts: median={np.median(bat_n_pa):.0f}, min={bat_n_pa.min():.0f}, max={bat_n_pa.max():.0f}")
    print(f"  Pitcher PA counts: median={np.median(pit_n_pa):.0f}, min={pit_n_pa.min():.0f}, max={pit_n_pa.max():.0f}")

    # ── Train 17 Ridge logistic models at C=20 ──
    print(f"\nTraining 17 ridge logistic regressions (C=20)...", flush=True)
    models = {}
    t0 = time.time()

    for lbl in LABEL_NAMES:
        idx = LABEL_NAMES.index(lbl)
        is_pa_label = lbl in PA_OUTCOME_LABELS

        if is_pa_label:
            X_fit, y_fit = X_tr[mask_last_tr], Y_tr[mask_last_tr, idx]
            tag = " [PA-only]"
        else:
            X_fit, y_fit = X_tr, Y_tr[:, idx]
            tag = ""

        model = LogisticRegression(
            penalty="l2", C=20.0, solver="lbfgs", max_iter=2000,
            random_state=42, n_jobs=-1,
        )
        model.fit(X_fit, y_fit)
        models[lbl] = model
        print(f"  {lbl:<22s}: done (rate={y_fit.mean():.3f}){tag}")

    train_time = time.time() - t0
    print(f"  Total train time: {train_time:.1f}s")

    # ── Build diagnostic rows for 2024 games (once) ──
    print(f"\n── Building game diagnostic rows ──", flush=True)
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")
    val_df = load_and_label(2024, games, bat_ratings, pit_ratings, park_map)

    all_df = pd.concat([train_df, val_df])
    batter_sides = all_df.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_df.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    game_info_lookup = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

    def build_diagnostic_row(bid, sp_id, bat_side, sp_hand, pit_team, venue, pf, is_home):
        cat_vals = {
            "batter_id": np.array([[bid]]),
            "pitcher_id": np.array([[sp_id]]),
            "pitcher_team_id": np.array([[pit_team]]),
            "venue": np.array([[venue]]),
            "batter_side": np.array([[bat_side]]),
            "pitcher_hand": np.array([[sp_hand]]),
        }
        parts = [encoders[name].transform(vals) for name, vals in cat_vals.items()]
        # No EWMA, fixed context
        numeric = np.array([[0.0, 0.0, 1, 1, 3, 50, 1, 3, is_home, pf]], dtype=np.float32)
        numeric = scaler_num.transform(numeric)
        return sparse.hstack(parts + [sparse.csr_matrix(numeric)], format="csr")

    t0 = time.time()
    game_data = []  # (game_id, home_win, elo_prob, home_X, away_X)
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

        gi = game_info_lookup.get(gid, {})
        pf = park_map.get(gid, 1.0)
        venue = gi.get("venue", "")

        # Build home batter rows (vs away SP)
        home_rows = []
        for bid in home_lineup:
            home_rows.append(build_diagnostic_row(
                bid, away_sp, batter_sides.get(bid, "R"), pitcher_hands.get(away_sp, "R"),
                gi.get("away_team_id", 0), venue, pf, 1
            ))
        home_X = sparse.vstack(home_rows, format="csr")

        # Build away batter rows (vs home SP)
        away_rows = []
        for bid in away_lineup:
            away_rows.append(build_diagnostic_row(
                bid, home_sp, batter_sides.get(bid, "R"), pitcher_hands.get(home_sp, "R"),
                gi.get("home_team_id", 0), venue, pf, 0
            ))
        away_X = sparse.vstack(away_rows, format="csr")

        elo_prob = 1.0 / (1.0 + 10 ** (
            -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
              + config.ELO_HOME_ADV) / 400
        )) if "elo_home" in row.index else 0.5

        game_data.append((gid, int(row["home_win"]), elo_prob, home_X, away_X))

    diag_build_time = time.time() - t0
    print(f"  {len(game_data)} games, {skipped} skipped, build time: {diag_build_time:.1f}s")

    # ── Helper: evaluate game AUC at given k_bat, k_pit ──
    def evaluate_shrinkage(k_bat, k_pit):
        """Apply EB shrinkage and return game-level DataFrame with diffs."""
        # Deep copy models and apply shrinkage
        shrunk_models = {}
        for lbl in LABEL_NAMES:
            m = copy.deepcopy(models[lbl])
            coefs = m.coef_[0].copy()
            is_pa_label = lbl in PA_OUTCOME_LABELS

            # Batter shrinkage
            if is_pa_label:
                bat_shrink = bat_n_pa / (bat_n_pa + k_bat)
                pit_shrink = pit_n_pa / (pit_n_pa + k_pit)
            else:
                bat_shrink = bat_n_pitch / (bat_n_pitch + k_bat)
                pit_shrink = pit_n_pitch / (pit_n_pitch + k_pit)

            coefs[bat_start:bat_end] *= bat_shrink
            coefs[pit_start:pit_end] *= pit_shrink
            m.coef_[0] = coefs
            shrunk_models[lbl] = m

        rows = []
        for gid, home_win, elo_prob, home_X, away_X in game_data:
            r = {"game_id": gid, "home_win": home_win, "elo_prob": elo_prob}
            for i, lbl in enumerate(LABEL_NAMES):
                home_preds = shrunk_models[lbl].predict_proba(home_X)[:, 1].mean()
                away_preds = shrunk_models[lbl].predict_proba(away_X)[:, 1].mean()
                r[f"{lbl}_diff"] = home_preds - away_preds
            rows.append(r)
        return pd.DataFrame(rows)

    def get_cv_auc(df_diag, cols):
        """5-fold CV logistic blend AUC."""
        y = df_diag["home_win"].values
        scaler = StandardScaler()
        X_lr = scaler.fit_transform(df_diag[cols].values)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_probs = cross_val_predict(lr, X_lr, y, cv=cv, method="predict_proba")[:, 1]
        return roc_auc_score(y, cv_probs)

    # ── Baseline (no shrinkage, k=0 equivalent) ──
    print(f"\n── Evaluating baseline (no shrinkage) ──", flush=True)
    pa_outcome_cols = [f"{l}_diff" for l in LABEL_NAMES[8:13]]
    blend_cols = ["elo_prob"] + pa_outcome_cols

    df_base = evaluate_shrinkage(k_bat=0.001, k_pit=0.001)  # ~no shrinkage
    y = df_base["home_win"].values
    elo_auc = roc_auc_score(y, df_base["elo_prob"].values)
    base_auc = get_cv_auc(df_base, blend_cols)
    print(f"  Elo AUC: {elo_auc:.4f}")
    print(f"  Baseline (C=20, no EB): {base_auc:.4f} (ΔAUC={base_auc - elo_auc:+.4f})")

    # ── Sweep k (same k for batter and pitcher) ──
    k_values = [10, 50, 100, 200, 500, 1000, 2000]
    print(f"\n{'='*65}")
    print("EMPIRICAL BAYES SHRINKAGE SWEEP (same k for batter & pitcher)")
    print(f"{'='*65}\n")
    print(f"{'k':>6}  {'Elo+PA AUC':>12}  {'ΔAUC vs Elo':>12}  {'ΔAUC vs base':>13}")
    print("-" * 48)
    print(f"{'base':>6}  {base_auc:>12.4f}  {base_auc - elo_auc:>+12.4f}  {'—':>13}")

    best_k, best_auc = 0, base_auc
    results = []

    for k in k_values:
        t_k = time.time()
        df_k = evaluate_shrinkage(k_bat=k, k_pit=k)
        auc_k = get_cv_auc(df_k, blend_cols)
        dt = time.time() - t_k
        delta_elo = auc_k - elo_auc
        delta_base = auc_k - base_auc
        results.append((k, auc_k, delta_elo, delta_base))
        marker = " ***" if auc_k > best_auc else ""
        print(f"{k:>6}  {auc_k:>12.4f}  {delta_elo:>+12.4f}  {delta_base:>+13.4f}{marker}  ({dt:.1f}s)")
        if auc_k > best_auc:
            best_k, best_auc = k, auc_k

    print(f"\nBest k={best_k}: AUC={best_auc:.4f} (ΔAUC vs Elo={best_auc - elo_auc:+.4f})")

    # ── Also try asymmetric k (different for batter vs pitcher) ──
    print(f"\n{'='*65}")
    print("ASYMMETRIC SWEEP (k_bat vs k_pit)")
    print(f"{'='*65}\n")
    asym_ks = [50, 100, 200, 500, 1000]
    print(f"{'k_bat':>6} {'k_pit':>6}  {'Elo+PA AUC':>12}  {'ΔAUC vs Elo':>12}  {'ΔAUC vs base':>13}")
    print("-" * 55)

    best_asym = (0, 0, base_auc)
    for kb in asym_ks:
        for kp in asym_ks:
            df_a = evaluate_shrinkage(k_bat=kb, k_pit=kp)
            auc_a = get_cv_auc(df_a, blend_cols)
            delta_elo = auc_a - elo_auc
            delta_base = auc_a - base_auc
            marker = " ***" if auc_a > best_asym[2] else ""
            print(f"{kb:>6} {kp:>6}  {auc_a:>12.4f}  {delta_elo:>+12.4f}  {delta_base:>+13.4f}{marker}")
            if auc_a > best_asym[2]:
                best_asym = (kb, kp, auc_a)

    print(f"\nBest asymmetric: k_bat={best_asym[0]}, k_pit={best_asym[1]}: AUC={best_asym[2]:.4f} (ΔAUC vs Elo={best_asym[2] - elo_auc:+.4f})")

    # ── Summary ──
    print(f"\n{'='*65}")
    print("SUMMARY")
    print(f"{'='*65}")
    print(f"  Elo baseline:           {elo_auc:.4f}")
    print(f"  C=20 no shrinkage:      {base_auc:.4f} (ΔAUC={base_auc - elo_auc:+.4f})")
    print(f"  Best symmetric k={best_k}:  {best_auc:.4f} (ΔAUC={best_auc - elo_auc:+.4f})")
    print(f"  Best asymmetric:        {best_asym[2]:.4f} (ΔAUC={best_asym[2] - elo_auc:+.4f})")
    print(f"  (k_bat={best_asym[0]}, k_pit={best_asym[1]})")
    print(f"\nTotal time: {time.time() - t_total:.0f}s")


if __name__ == "__main__":
    run()
