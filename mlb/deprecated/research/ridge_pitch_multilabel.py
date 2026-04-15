"""Pitch-level multilabel prediction via ridge logistic regression.

One-hot encode player IDs → each player gets an explicit coefficient per
label. L2 regularization shrinks rare players toward population mean.
No tree-based importance competition — batter and pitcher signal coexist.

Train: 2023 pitches. Eval: 2024 games.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.generative.data import extract_lineup, extract_starting_pitcher

# ── Labels ───────────────────────────────────────────────────────────────────

LABEL_NAMES = [
    "is_strike", "is_ball", "is_in_zone", "is_chase",
    "is_contact", "is_barrel", "is_hard_hit", "is_quality_contact",
    "is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr",
    "is_fastball", "is_breaking", "is_offspeed", "is_high_velo",
]

# PA-outcome labels: only informative on the last pitch of each PA
PA_OUTCOME_LABELS = {"is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"}

_WALK_RESULTS = {"walk", "intent walk", "hit by pitch", "catcher interference"}
_HIT_RESULTS = {"single", "double", "triple", "home run"}
_XBH_RESULTS = {"double", "triple", "home run"}
_HR_RESULTS = {"home run"}
_K_RESULTS = {"strikeout"}
_FASTBALL_TYPES = {"FF", "SI", "FC"}
_BREAKING_TYPES = {"SL", "CU", "KC", "ST", "SV", "CS"}
_OFFSPEED_TYPES = {"CH", "FS"}


def load_and_label(season: int, games: pd.DataFrame,
                   bat_ratings: pd.DataFrame, pit_ratings: pd.DataFrame,
                   park_map: dict) -> pd.DataFrame:
    """Load pitches, merge context, compute labels."""
    pitches = pd.read_parquet(config.PARSED_DIR / f"pitches_{season}.parquet")
    pa = pd.read_parquet(config.PARSED_DIR / f"plate_appearances_{season}.parquet")

    pa_cols = ["game_id", "pa_number", "outs", "batter_side", "pitcher_hand", "result"]
    df = pitches.merge(pa[pa_cols], on=["game_id", "pa_number"], how="left",
                       suffixes=("", "_pa"))
    if "batter_side_pa" in df.columns:
        df["batter_side"] = df["batter_side_pa"]
    if "pitcher_hand_pa" in df.columns:
        df["pitcher_hand"] = df["pitcher_hand_pa"]

    # EWMA ratings
    df = df.merge(bat_ratings[["game_id", "batter_id", "bat_rv_rate"]],
                  on=["game_id", "batter_id"], how="left")
    df = df.merge(pit_ratings[["game_id", "pitcher_id", "pit_rv_rate"]],
                  on=["game_id", "pitcher_id"], how="left")
    df["bat_ewma"] = df["bat_rv_rate"].fillna(0.0)
    df["pit_ewma"] = df["pit_rv_rate"].fillna(0.0)
    df["park_factor"] = df["game_id"].map(park_map).fillna(1.0)

    # Team/venue
    game_cols = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]]
    df = df.merge(game_cols, on="game_id", how="left")
    is_top = df["half_inning"] == "top"
    df["pitcher_team_id"] = np.where(is_top, df["home_team_id"], df["away_team_id"])
    df["is_home"] = (~is_top).astype(int)

    df = df.sort_values(["game_id", "pa_number", "pitch_number"])
    df["is_last_pitch"] = ~df.duplicated(subset=["game_id", "pa_number"], keep="last")
    result_lower = df["result"].str.strip().str.lower()

    # Labels
    df["is_strike"] = (df["pitch_call"] == "S").astype(np.int8)
    df["is_ball"] = (df["pitch_call"] == "B").astype(np.int8)
    df["is_in_zone"] = (df["strike_zone"].fillna(14) <= 9).astype(np.int8)
    df["is_chase"] = ((df["strike_zone"].fillna(14) > 9) & (df["pitch_call"] == "S")).astype(np.int8)
    df["is_contact"] = (df["pitch_call"] == "X").astype(np.int8)
    df["is_barrel"] = (df["is_barrel"].astype(str).str.lower() == "true").astype(np.int8)
    df["is_hard_hit"] = ((df["exit_velocity"] > 95) & (df["pitch_call"] == "X")).astype(np.int8)
    df["is_quality_contact"] = ((df["expected_batting_average"] > 0.5) & (df["pitch_call"] == "X")).astype(np.int8)

    is_last = df["is_last_pitch"]
    df["is_strikeout"] = (is_last & result_lower.isin(_K_RESULTS)).astype(np.int8)
    df["is_walk"] = (is_last & result_lower.isin(_WALK_RESULTS)).astype(np.int8)
    df["is_hit"] = (is_last & result_lower.isin(_HIT_RESULTS)).astype(np.int8)
    df["is_xbh"] = (is_last & result_lower.isin(_XBH_RESULTS)).astype(np.int8)
    df["is_hr"] = (is_last & result_lower.isin(_HR_RESULTS)).astype(np.int8)

    ptc = df["pitch_type_code"].fillna("")
    df["is_fastball"] = ptc.isin(_FASTBALL_TYPES).astype(np.int8)
    df["is_breaking"] = ptc.isin(_BREAKING_TYPES).astype(np.int8)
    df["is_offspeed"] = ptc.isin(_OFFSPEED_TYPES).astype(np.int8)
    df["is_high_velo"] = (df["release_speed"].fillna(0) > 95).astype(np.int8)

    return df


# ── Feature building ─────────────────────────────────────────────────────────

def build_sparse_features(df: pd.DataFrame, encoders: dict | None = None, fit: bool = True):
    """Build sparse feature matrix with one-hot player/team/venue IDs + numeric context.

    Returns (X_sparse, Y, encoders).
    """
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

    # Numeric features
    numeric = np.column_stack([
        df["bat_ewma"].values,
        df["pit_ewma"].values,
        df["balls"].values,
        df["strikes"].values,
        df["pitch_number"].values,
        df["pitcher_pitch_count"].values,
        df["outs"].fillna(1).values,
        df["inning"].values,
        df["is_home"].values,
        df["park_factor"].values,
    ]).astype(np.float32)

    X = sparse.hstack(sparse_parts + [sparse.csr_matrix(numeric)], format="csr")
    Y = df[LABEL_NAMES].values.astype(np.float32)

    # Feature names for inspection
    feat_names = []
    for name in cat_cols:
        enc = encoders[name]
        for cat in enc.categories_[0]:
            feat_names.append(f"{name}={cat}")
    feat_names += ["bat_ewma", "pit_ewma", "balls", "strikes", "pitch_number",
                   "pitcher_pitch_count", "outs", "inning", "is_home", "park_factor"]

    return X, Y, encoders, feat_names


def build_diagnostic_row(bid, sp_id, bat_side, sp_hand, bat_ewma, sp_ewma,
                         pit_team, venue, pf, is_home, encoders, num_scaler=None):
    """Build a single sparse row for diagnostic prediction."""
    cat_vals = {
        "batter_id": np.array([[bid]]),
        "pitcher_id": np.array([[sp_id]]),
        "pitcher_team_id": np.array([[pit_team]]),
        "venue": np.array([[venue]]),
        "batter_side": np.array([[bat_side]]),
        "pitcher_hand": np.array([[sp_hand]]),
    }
    parts = [encoders[name].transform(vals) for name, vals in cat_vals.items()]
    numeric = np.array([[bat_ewma, sp_ewma, 1, 1, 3, 50, 1, 3, is_home, pf]], dtype=np.float32)
    if num_scaler is not None:
        numeric = num_scaler.transform(numeric)
    return sparse.hstack(parts + [sparse.csr_matrix(numeric)], format="csr")


# ── Main ─────────────────────────────────────────────────────────────────────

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

    # Build sparse feature matrices
    print("Building sparse features...", flush=True)
    t0 = time.time()
    X_tr, Y_tr, encoders, feat_names = build_sparse_features(train_df, fit=True)
    X_val, Y_val, _, _ = build_sparse_features(val_df, encoders=encoders, fit=False)

    # Scale numeric columns so LBFGS converges (one-hot cols are already 0/1)
    n_cat = sum(len(enc.categories_[0]) for enc in encoders.values())
    from sklearn.preprocessing import MaxAbsScaler
    scaler_num = MaxAbsScaler()
    X_tr_num = X_tr[:, n_cat:].toarray()
    X_tr_num = scaler_num.fit_transform(X_tr_num)
    X_tr = sparse.hstack([X_tr[:, :n_cat], sparse.csr_matrix(X_tr_num)], format="csr")
    X_val_num = X_val[:, n_cat:].toarray()
    X_val_num = scaler_num.transform(X_val_num)
    X_val = sparse.hstack([X_val[:, :n_cat], sparse.csr_matrix(X_val_num)], format="csr")

    print(f"  X_tr: {X_tr.shape}, nnz={X_tr.nnz:,} ({X_tr.nnz / (X_tr.shape[0]*X_tr.shape[1])*100:.2f}% dense)")
    print(f"  X_val: {X_val.shape}")
    print(f"  Feature dims: {', '.join(f'{k}={len(v.categories_[0])}' for k,v in encoders.items())}, numeric=10")
    print(f"  Numeric features scaled with MaxAbsScaler")
    print(f"  Build time: {time.time()-t0:.1f}s")

    # Train per-label ridge logistic regression
    # PA-outcome labels train on last-pitch rows only (no uninformative zeros)
    # Pitch-quality labels train on all pitches
    mask_last_tr = train_df["is_last_pitch"].values.astype(bool)
    mask_last_val = val_df["is_last_pitch"].values.astype(bool)
    print(f"  Last-pitch rows: train={mask_last_tr.sum():,}, val={mask_last_val.sum():,}")
    print(f"\nTraining 17 ridge logistic regressions...", flush=True)
    models = {}
    t0 = time.time()

    for lbl in LABEL_NAMES:
        idx = LABEL_NAMES.index(lbl)
        is_pa_label = lbl in PA_OUTCOME_LABELS

        if is_pa_label:
            X_fit, y_fit = X_tr[mask_last_tr], Y_tr[mask_last_tr, idx]
            X_ev, y_ev = X_val[mask_last_val], Y_val[mask_last_val, idx]
            tag = " [PA-only]"
        else:
            X_fit, y_fit = X_tr, Y_tr[:, idx]
            X_ev, y_ev = X_val, Y_val[:, idx]
            tag = ""

        model = LogisticRegression(
            penalty="l2", C=1.0, solver="lbfgs", max_iter=2000,
            random_state=42, n_jobs=-1,
        )
        model.fit(X_fit, y_fit)
        models[lbl] = model

        # Val AUC
        if y_ev.sum() > 10:
            pred = model.predict_proba(X_ev)[:, 1]
            auc = roc_auc_score(y_ev, pred)
            n_nonzero = (np.abs(model.coef_[0]) > 1e-6).sum()
            print(f"  {lbl:<22s}: AUC={auc:.4f}  (rate={y_fit.mean():.3f}→{y_ev.mean():.3f}, nnz={n_nonzero}){tag}")

    train_time = time.time() - t0
    print(f"  Total train time: {train_time:.1f}s")

    # ── Coefficient analysis ──
    print(f"\n── Top batter coefficients (is_hr model) ──")
    hr_model = models["is_hr"]
    coefs = hr_model.coef_[0]
    bat_enc = encoders["batter_id"]
    bat_start = 0
    bat_end = len(bat_enc.categories_[0])
    bat_coefs = list(zip(bat_enc.categories_[0], coefs[bat_start:bat_end]))
    bat_coefs.sort(key=lambda x: -x[1])
    for bid, c in bat_coefs[:10]:
        print(f"  batter {int(bid):>6}: coef={c:+.4f}")
    print("  ...")
    for bid, c in bat_coefs[-5:]:
        print(f"  batter {int(bid):>6}: coef={c:+.4f}")

    print(f"\n── Top pitcher coefficients (is_hr model) ──")
    pit_start = bat_end
    pit_end = pit_start + len(encoders["pitcher_id"].categories_[0])
    pit_coefs = list(zip(encoders["pitcher_id"].categories_[0], coefs[pit_start:pit_end]))
    pit_coefs.sort(key=lambda x: -x[1])
    for pid, c in pit_coefs[:10]:
        print(f"  pitcher {int(pid):>6}: coef={c:+.4f}")

    # ── Game-level diagnostic ──
    print(f"\n── Game-level diagnostic ──", flush=True)
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

    # Lookups
    all_df = pd.concat([train_df, val_df])
    batter_sides = all_df.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = all_df.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    bat_ewma_lookup = dict(zip(
        zip(bat_ratings["batter_id"], bat_ratings["game_id"]),
        bat_ratings["bat_rv_rate"].fillna(0.0),
    ))
    pit_ewma_lookup = dict(zip(
        zip(pit_ratings["pitcher_id"], pit_ratings["game_id"]),
        pit_ratings["pit_rv_rate"].fillna(0.0),
    ))
    game_info_lookup = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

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

        gi = game_info_lookup.get(gid, {})
        pf = park_map.get(gid, 1.0)
        venue = gi.get("venue", "")

        def get_team_quality(lineup, sp_id, is_home):
            pit_team = gi.get("away_team_id", 0) if is_home else gi.get("home_team_id", 0)
            sp_hand = pitcher_hands.get(sp_id, "R")
            sp_ewma = pit_ewma_lookup.get((sp_id, gid), 0.0)

            # Build sparse rows for all batters at once
            X_rows = []
            for bid in lineup:
                X_rows.append(build_diagnostic_row(
                    bid, sp_id, batter_sides.get(bid, "R"), sp_hand,
                    bat_ewma_lookup.get((bid, gid), 0.0), sp_ewma,
                    pit_team, venue, pf, 1 if is_home else 0, encoders,
                    num_scaler=scaler_num,
                ))
            X_batch = sparse.vstack(X_rows, format="csr")

            quality = np.zeros(len(LABEL_NAMES))
            for i, lbl in enumerate(LABEL_NAMES):
                preds = models[lbl].predict_proba(X_batch)[:, 1]
                quality[i] = preds.mean()
            return quality

        home_q = get_team_quality(home_lineup, away_sp, True)
        away_q = get_team_quality(away_lineup, home_sp, False)

        elo_prob = 1.0 / (1.0 + 10 ** (
            -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
              + config.ELO_HOME_ADV) / 400
        )) if "elo_home" in row.index else 0.5

        r = {"game_id": gid, "home_win": int(row["home_win"]), "elo_prob": elo_prob}
        for i, lbl in enumerate(LABEL_NAMES):
            r[f"{lbl}_diff"] = home_q[i] - away_q[i]
        rows.append(r)

    diag_time = time.time() - t0
    df = pd.DataFrame(rows)
    y = df["home_win"].values
    print(f"  {len(df)} games, {skipped} skipped, {diag_time:.1f}s")

    # ── Results ──
    elo_auc = roc_auc_score(y, df["elo_prob"].values)
    print(f"\n{'='*60}")
    print("RIDGE LOGISTIC — PITCH-LEVEL MULTILABEL")
    print(f"{'='*60}\n")
    print(f"{'Signal':<28} {'AUC':>8} {'ΔAUC vs Elo':>12}")
    print("-" * 51)
    print(f"{'Elo (reference)':<28} {elo_auc:>8.4f} {'—':>12}")

    for lbl in LABEL_NAMES:
        col = f"{lbl}_diff"
        auc = roc_auc_score(y, df[col].values)
        delta = auc - elo_auc
        print(f"{col:<28} {auc:>8.4f} {delta:>+12.4f}")

    # CV blends
    print(f"\n── Logistic blends (5-fold CV) ──\n")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    qual_cols = [f"{lbl}_diff" for lbl in LABEL_NAMES]
    pa_outcome_cols = [f"{l}_diff" for l in LABEL_NAMES[8:13]]
    contact_cols = [f"{l}_diff" for l in LABEL_NAMES[4:8]]

    combos = [
        ("Elo only", ["elo_prob"]),
        ("All quality (no Elo)", qual_cols),
        ("Elo + contact quality", ["elo_prob"] + contact_cols),
        ("Elo + PA outcomes", ["elo_prob"] + pa_outcome_cols),
        ("Elo + all quality", ["elo_prob"] + qual_cols),
    ]

    print(f"{'Combo':<30} {'CV AUC':>8} {'ΔAUC vs Elo':>12}")
    print("-" * 53)
    for label, cols in combos:
        scaler = StandardScaler()
        X_lr = scaler.fit_transform(df[cols].values)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        cv_probs = cross_val_predict(lr, X_lr, y, cv=cv, method="predict_proba")[:, 1]
        cv_auc = roc_auc_score(y, cv_probs)
        delta = cv_auc - elo_auc
        print(f"{label:<30} {cv_auc:>8.4f} {delta:>+12.4f}")

    total_time = time.time() - t_total
    print(f"\nTotal: {total_time:.0f}s (train: {train_time:.1f}s, diag: {diag_time:.1f}s)")


if __name__ == "__main__":
    run()
