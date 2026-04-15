"""Ridge with enriched context features: one-hot counts, platoon interactions.

Based on ablation_ewma.py findings: no EWMA, one-hot player IDs.
Improvements: one-hot count state, outs, inning bucket, pitcher fatigue bucket,
and batter_side x pitcher_hand platoon interaction.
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


def _count_state(balls, strikes):
    """Encode balls x strikes as a single categorical string."""
    return [f"{int(b)}-{int(s)}" for b, s in zip(balls, strikes)]


def _inning_bucket(innings):
    """early (1-3), mid (4-6), late (7+)."""
    return np.where(innings <= 3, "early", np.where(innings <= 6, "mid", "late"))


def _fatigue_bucket(pitch_counts):
    """fresh (<40), mid (40-80), tired (80+)."""
    return np.where(pitch_counts < 40, "fresh",
                    np.where(pitch_counts < 80, "mid", "tired"))


def _platoon(batter_side, pitcher_hand):
    """Interaction: batter_side x pitcher_hand (e.g. 'R_vs_L')."""
    return [f"{b}_vs_{p}" for b, p in zip(batter_side, pitcher_hand)]


def build_sparse_features(df, encoders=None, fit=True):
    """Build sparse features with enriched one-hot context."""
    batter_side = np.array(df["batter_side"].fillna("R").tolist())
    pitcher_hand = np.array(df["pitcher_hand"].fillna("R").tolist())

    cat_cols = {
        # Identity
        "batter_id": np.array(df["batter_id"].tolist()).reshape(-1, 1),
        "pitcher_id": np.array(df["pitcher_id"].tolist()).reshape(-1, 1),
        "pitcher_team_id": np.array(df["pitcher_team_id"].tolist()).reshape(-1, 1),
        "venue": np.array(df.get("venue", pd.Series("", index=df.index)).fillna("").tolist()).reshape(-1, 1),
        # Handedness (kept as individual + interaction)
        "batter_side": batter_side.reshape(-1, 1),
        "pitcher_hand": pitcher_hand.reshape(-1, 1),
        "platoon": np.array(_platoon(batter_side, pitcher_hand)).reshape(-1, 1),
        # Count state (12 levels: 0-0 through 3-2)
        "count_state": np.array(_count_state(df["balls"].values, df["strikes"].values)).reshape(-1, 1),
        # Outs (3 levels)
        "outs": np.array(df["outs"].fillna(1).astype(int).astype(str).tolist()).reshape(-1, 1),
        # Inning bucket (3 levels)
        "inning_bucket": _inning_bucket(np.array(df["inning"].tolist())).reshape(-1, 1),
        # Pitcher fatigue (3 levels)
        "fatigue": _fatigue_bucket(np.array(df["pitcher_pitch_count"].tolist())).reshape(-1, 1),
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

    # Remaining numerics (continuous): pitch_number, is_home, park_factor
    numeric = np.column_stack([
        df["pitch_number"].values / 10.0,
        df["is_home"].values,
        df["park_factor"].values,
    ]).astype(np.float32)

    X = sparse.hstack(sparse_parts + [sparse.csr_matrix(numeric)], format="csr")
    Y = df[LABEL_NAMES].values.astype(np.float32)

    n_cat = sum(len(enc.categories_[0]) for enc in encoders.values())
    return X, Y, encoders, n_cat


def build_diag_row(bid, sp_id, bat_side, sp_hand, pit_team, venue, pf,
                   is_home, encoders):
    """Build diagnostic row with enriched features at a representative context."""
    cat_vals = {
        "batter_id": np.array([[bid]]),
        "pitcher_id": np.array([[sp_id]]),
        "pitcher_team_id": np.array([[pit_team]]),
        "venue": np.array([[venue]]),
        "batter_side": np.array([[bat_side]]),
        "pitcher_hand": np.array([[sp_hand]]),
        "platoon": np.array([[f"{bat_side}_vs_{sp_hand}"]]),
        "count_state": np.array([["1-1"]]),  # representative count
        "outs": np.array([["1"]]),
        "inning_bucket": np.array([["early"]]),
        "fatigue": np.array([["fresh"]]),
    }
    parts = [encoders[name].transform(vals) for name, vals in cat_vals.items()]
    numeric = np.array([[3 / 10.0, 1.0 if is_home else 0.0, pf]], dtype=np.float32)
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

    # Build features
    print("Building enriched sparse features...", flush=True)
    t0 = time.time()
    X_tr, Y_tr, encoders, n_cat = build_sparse_features(train_df, fit=True)
    X_val, Y_val, _, _ = build_sparse_features(val_df, encoders=encoders, fit=False)

    # Scale numeric cols only
    scaler_num = MaxAbsScaler()
    X_tr_num = scaler_num.fit_transform(X_tr[:, n_cat:].toarray())
    X_tr = sparse.hstack([X_tr[:, :n_cat], sparse.csr_matrix(X_tr_num)], format="csr")
    X_val_num = scaler_num.transform(X_val[:, n_cat:].toarray())
    X_val = sparse.hstack([X_val[:, :n_cat], sparse.csr_matrix(X_val_num)], format="csr")

    print(f"  X_tr: {X_tr.shape}")
    print(f"  Feature dims: {', '.join(f'{k}={len(v.categories_[0])}' for k,v in encoders.items())}, numeric=3")
    print(f"  Build time: {time.time()-t0:.1f}s")

    # Train
    mask_last_tr = train_df["is_last_pitch"].values.astype(bool)
    mask_last_val = val_df["is_last_pitch"].values.astype(bool)
    print(f"  Last-pitch rows: train={mask_last_tr.sum():,}, val={mask_last_val.sum():,}")
    print(f"\nTraining 17 ridge logistic regressions...", flush=True)
    models = {}
    t0 = time.time()

    for lbl in LABEL_NAMES:
        idx = LABEL_NAMES.index(lbl)
        is_pa = lbl in PA_OUTCOME_LABELS

        X_fit = X_tr[mask_last_tr] if is_pa else X_tr
        y_fit = Y_tr[mask_last_tr, idx] if is_pa else Y_tr[:, idx]
        X_ev = X_val[mask_last_val] if is_pa else X_val
        y_ev = Y_val[mask_last_val, idx] if is_pa else Y_val[:, idx]

        model = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs",
                                   max_iter=2000, random_state=42)
        model.fit(X_fit, y_fit)
        models[lbl] = model

        tag = " [PA-only]" if is_pa else ""
        if y_ev.sum() > 10:
            pred = model.predict_proba(X_ev)[:, 1]
            auc = roc_auc_score(y_ev, pred)
            print(f"  {lbl:<22s}: AUC={auc:.4f}  (rate={y_fit.mean():.3f}→{y_ev.mean():.3f}){tag}")

    train_time = time.time() - t0
    print(f"  Train time: {train_time:.1f}s")

    # Game diagnostic
    print(f"\n── Game-level diagnostic ──", flush=True)
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

    all_df = pd.concat([train_df, val_df])
    batter_sides = all_df.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_df.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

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
              + config.ELO_HOME_ADV) / 400
        )) if "elo_home" in row.index else 0.5

        r = {"game_id": gid, "home_win": int(row["home_win"]), "elo_prob": elo_prob}

        def get_team_quality(lineup, sp_id, is_home):
            pit_team = gi.get("away_team_id", 0) if is_home else gi.get("home_team_id", 0)
            sp_hand = pitcher_hands.get(sp_id, "R")
            X_rows = []
            for bid in lineup:
                X_rows.append(build_diag_row(
                    bid, sp_id, batter_sides.get(bid, "R"), sp_hand,
                    pit_team, venue, pf, 1 if is_home else 0, encoders))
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
    print(f"  {len(df)} games, {skipped} skipped, {diag_time:.1f}s")

    # CV blends
    print(f"\n── Logistic blends (5-fold CV) ──\n")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pa_cols = [f"{l}_diff" for l in ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]]
    qual_cols = [f"{lbl}_diff" for lbl in LABEL_NAMES]
    contact_cols = [f"{l}_diff" for l in ["is_barrel", "is_hard_hit", "is_quality_contact", "is_contact"]]

    combos = [
        ("Elo only", ["elo_prob"]),
        ("All quality (no Elo)", qual_cols),
        ("Elo + PA outcomes", ["elo_prob"] + pa_cols),
        ("Elo + contact quality", ["elo_prob"] + contact_cols),
        ("Elo + PA + contact", ["elo_prob"] + pa_cols + contact_cols),
        ("Elo + all quality", ["elo_prob"] + qual_cols),
    ]

    print(f"{'Combo':<30} {'CV AUC':>8} {'ΔAUC':>8}")
    print("-" * 49)
    for label, cols in combos:
        scaler = StandardScaler()
        X_lr = scaler.fit_transform(df[cols].values)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        cv_probs = cross_val_predict(lr, X_lr, y, cv=cv, method="predict_proba")[:, 1]
        cv_auc = roc_auc_score(y, cv_probs)
        delta = cv_auc - elo_auc
        print(f"{label:<30} {cv_auc:>8.4f} {delta:>+8.4f}")

    print(f"\n  Reference: Ridge no-EWMA baseline = 0.5986 (+0.0109)")
    print(f"\nTotal: {time.time()-t_total:.0f}s (train: {train_time:.1f}s, diag: {diag_time:.1f}s)")


if __name__ == "__main__":
    run()
