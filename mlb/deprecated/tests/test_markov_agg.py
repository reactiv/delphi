"""Test Markov chain expected-runs aggregation vs simple mean aggregation.

Train Ridge models on 2023 pitches for 5 PA outcomes, then compare:
- Simple mean diffs (current approach)
- Markov chain expected runs (proper sequential dependency + lineup order)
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

# Only these 5 labels
PA_LABELS = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]


# ── Feature building (from sweep_no_pf.py pattern, no EWMA, no park_factor) ──

def build_features(df, encoders=None, fit=True):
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
        df["balls"].values,
        df["strikes"].values,
        df["pitch_number"].values,
        df["pitcher_pitch_count"].values,
        df["outs"].fillna(1).values,
        df["inning"].values,
        df["is_home"].values,
    ]).astype(np.float32)

    X = sparse.hstack(sparse_parts + [sparse.csr_matrix(numeric)], format="csr")
    Y = df[LABEL_NAMES].values.astype(np.float32)
    n_cat = sum(len(enc.categories_[0]) for enc in encoders.values())

    scaler = MaxAbsScaler()
    X_num = scaler.fit_transform(X[:, n_cat:].toarray())
    X = sparse.hstack([X[:, :n_cat], sparse.csr_matrix(X_num)], format="csr")
    return X, Y, encoders, scaler


def build_diag_row(bid, sp_id, bat_side, sp_hand, pit_team, venue,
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
    nums = [1, 1, 3, 50, 1, 3, 1.0 if is_home else 0.0]
    numeric = np.array([nums], dtype=np.float32)
    numeric = num_scaler.transform(numeric)
    return sparse.hstack(parts + [sparse.csr_matrix(numeric)], format="csr")


# ── Markov chain expected runs ──────────────────────────────────────────────

# Base encoding: bit 0 = 1B, bit 1 = 2B, bit 2 = 3B
# State = (bases: 0..7, outs: 0..2) -> 24 states + absorbing (3 outs)

OUTCOMES = ["k", "out", "bb", "1b", "2b", "3b", "hr"]
NUM_OUTCOMES = 7
NUM_STATES = 24  # 8 base states x 3 out states

def _has_runner(bases, pos):
    return bool(bases & (1 << pos))

def _set_base(bases, pos):
    return bases | (1 << pos)

def _transition(bases, outs, outcome_idx):
    """Return (new_bases, new_outs, runs_scored) for outcome index."""
    # 0=k, 1=out, 2=bb, 3=1b, 4=2b, 5=3b, 6=hr
    if outcome_idx <= 1:  # K or out
        return bases, outs + 1, 0.0

    if outcome_idx == 2:  # BB
        runs = 0.0
        nb = bases
        if _has_runner(nb, 0):
            if _has_runner(nb, 1):
                if _has_runner(nb, 2):
                    runs += 1.0
                nb = _set_base(nb, 2)
            nb = _set_base(nb, 1)
        nb = _set_base(nb, 0)
        return nb, outs, runs

    if outcome_idx == 3:  # 1B
        runs = 0.0
        nb = 0
        if _has_runner(bases, 2): runs += 1.0
        if _has_runner(bases, 1): runs += 0.6
        if _has_runner(bases, 0): nb = _set_base(nb, 1)
        nb = _set_base(nb, 0)
        return nb, outs, runs

    if outcome_idx == 4:  # 2B
        runs = 0.0
        if _has_runner(bases, 2): runs += 1.0
        if _has_runner(bases, 1): runs += 1.0
        if _has_runner(bases, 0): runs += 0.9
        return _set_base(0, 1), outs, runs

    if outcome_idx == 5:  # 3B
        runs = 0.0
        for p in range(3):
            if _has_runner(bases, p): runs += 1.0
        return _set_base(0, 2), outs, runs

    # HR
    runs = 1.0
    for p in range(3):
        if _has_runner(bases, p): runs += 1.0
    return 0, outs, runs


# Precompute transition tables at module load
_TRANS_NS = np.zeros((NUM_STATES, NUM_OUTCOMES), dtype=np.int32)   # new state (-1 = absorbing)
_TRANS_R  = np.zeros((NUM_STATES, NUM_OUTCOMES), dtype=np.float64) # runs scored

for _s in range(NUM_STATES):
    _bases, _outs = _s // 3, _s % 3
    for _oi in range(NUM_OUTCOMES):
        _nb, _no, _r = _transition(_bases, _outs, _oi)
        _TRANS_R[_s, _oi] = _r
        _TRANS_NS[_s, _oi] = -1 if _no >= 3 else _nb * 3 + _no


def preds_to_outcome_probs(pred_k, pred_bb, pred_hit, pred_xbh, pred_hr):
    """Convert Ridge predictions to array of 7 mutually exclusive outcome probs.

    Order: k, out, bb, 1b, 2b, 3b, hr
    """
    p_hr = pred_hr
    p_3b = 0.005
    p_2b = max(0.0, pred_xbh - p_hr - p_3b)
    p_1b = max(0.0, pred_hit - pred_xbh)
    p_bb = pred_bb
    p_k = pred_k
    p_out = max(0.1, 1.0 - p_hr - p_3b - p_2b - p_1b - p_bb - p_k)
    arr = np.array([p_k, p_out, p_bb, p_1b, p_2b, p_3b, p_hr])
    return arr / arr.sum()


def _expected_runs_inning(P):
    """Expected runs for one inning given lineup probs P (9x7).

    Returns array of shape (9,): expected runs starting from each batter position.
    Uses vectorized value iteration over 24 base-out states x 9 batter positions.
    """
    # Precompute masks for absorbing vs non-absorbing transitions
    # _TRANS_NS: (24, 7), _TRANS_R: (24, 7)
    absorb_mask = (_TRANS_NS < 0)       # (24, 7) bool
    non_absorb = ~absorb_mask
    # For non-absorbing, get the next state indices (replace -1 with 0 for indexing)
    ns_safe = np.where(non_absorb, _TRANS_NS, 0)  # (24, 7)

    V = np.zeros((NUM_STATES, 9))
    for _ in range(200):
        V_new = np.zeros((NUM_STATES, 9))
        for bp in range(9):
            nbp = (bp + 1) % 9
            p = P[bp]  # (7,)
            # For each state s, compute:
            # V[s,bp] = sum_oi p[oi] * (R[s,oi] + (V[ns,nbp] if not absorbing else 0))
            # Vectorize over s and oi:
            # future_V[s, oi] = V[ns_safe[s,oi], nbp] where non_absorb[s,oi]
            future_V = np.where(non_absorb, V[ns_safe, nbp], 0.0)  # (24, 7)
            # V_new[s, bp] = sum over oi: p[oi] * (R[s,oi] + future_V[s,oi])
            V_new[:, bp] = (p[np.newaxis, :] * (_TRANS_R + future_V)).sum(axis=1)
        if np.max(np.abs(V_new - V)) < 1e-8:
            break
        V = V_new
    return V[0]  # E[runs | start at (0,0), batter_pos=bp] for bp=0..8


def compute_expected_runs_game(P):
    """Expected runs for 9-inning game. P is (9, 7) outcome prob matrix.

    Approximation: average E[runs per inning] over all 9 starting batter
    positions, then multiply by 9. This skips exact batter-position cycling
    across innings (a second-order effect) for massive speedup.
    """
    er = _expected_runs_inning(P)  # (9,) E[runs] for each starting bp
    # Average over starting positions (uniform approximation for cycling)
    return er.mean() * 9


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

    # Build features (no park_factor, no EWMA — baseline features)
    print("Building features...", flush=True)
    X_tr, Y_tr, encoders, scaler_num = build_features(train_df, fit=True)
    mask_last = train_df["is_last_pitch"].values.astype(bool)
    print(f"  Features: {X_tr.shape[1]}, train rows: {X_tr.shape[0]:,}")

    # Train 5 PA-outcome models at C=20
    print("Training 5 Ridge models (C=20)...", flush=True)
    models = {}
    for lbl in PA_LABELS:
        idx = LABEL_NAMES.index(lbl)
        X_fit = X_tr[mask_last]
        y_fit = Y_tr[mask_last, idx]
        model = LogisticRegression(penalty="l2", C=20, solver="lbfgs",
                                   max_iter=2000, random_state=42)
        model.fit(X_fit, y_fit)
        models[lbl] = model
        print(f"  {lbl}: rate={y_fit.mean():.3f}")

    # Prepare test games — collect all diagnostic rows first, predict in batch
    print("\nPreparing 2024 test games...", flush=True)
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

    # Lookups
    batter_sides = train_df.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    pitcher_hands = train_df.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R").to_dict()
    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

    # Phase 1: collect all game metadata and sparse rows
    print("Building all diagnostic rows...", flush=True)
    t0 = time.time()
    game_meta = []  # (gid, home_win, elo_prob, home_row_start, away_row_start)
    all_sparse_rows = []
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
        venue = gi.get("venue", "")

        elo_prob = 1.0 / (1.0 + 10 ** (
            -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
              + config.ELO_HOME_ADV) / 400)) if "elo_home" in row.index else 0.5

        home_start = len(all_sparse_rows)
        # Home batters vs away SP
        pit_team = gi.get("away_team_id", 0)
        sp_hand = pitcher_hands.get(away_sp, "R")
        for bid in home_lineup:
            all_sparse_rows.append(build_diag_row(
                bid, away_sp, batter_sides.get(bid, "R"), sp_hand,
                pit_team, venue, True, encoders, scaler_num))

        away_start = len(all_sparse_rows)
        # Away batters vs home SP
        pit_team = gi.get("home_team_id", 0)
        sp_hand = pitcher_hands.get(home_sp, "R")
        for bid in away_lineup:
            all_sparse_rows.append(build_diag_row(
                bid, home_sp, batter_sides.get(bid, "R"), sp_hand,
                pit_team, venue, False, encoders, scaler_num))

        game_meta.append({
            "game_id": gid,
            "home_win": int(row["home_win"]),
            "elo_prob": elo_prob,
            "home_start": home_start,
            "away_start": away_start,
        })

    print(f"  {len(game_meta)} games, {skipped} skipped")
    print(f"  {len(all_sparse_rows)} total batter rows")
    print(f"  Row build time: {time.time()-t0:.1f}s")

    # Phase 2: batch predict
    print("Batch predicting...", flush=True)
    t0 = time.time()
    X_all = sparse.vstack(all_sparse_rows, format="csr")
    pred_all = {}
    for lbl in PA_LABELS:
        pred_all[lbl] = models[lbl].predict_proba(X_all)[:, 1]
    print(f"  Predict time: {time.time()-t0:.1f}s")

    # Phase 3: compute features per game
    print("Computing Markov expected runs per game...", flush=True)
    t0 = time.time()
    game_rows = []

    for gm in game_meta:
        hs, aws = gm["home_start"], gm["away_start"]

        # Simple mean diffs
        mean_diffs = {}
        for lbl in PA_LABELS:
            h_mean = pred_all[lbl][hs:hs+9].mean()
            a_mean = pred_all[lbl][aws:aws+9].mean()
            mean_diffs[f"{lbl}_diff"] = h_mean - a_mean

        # Build outcome probability matrices (9x7)
        home_P = np.zeros((9, 7))
        away_P = np.zeros((9, 7))
        for i in range(9):
            home_P[i] = preds_to_outcome_probs(
                pred_all["is_strikeout"][hs+i],
                pred_all["is_walk"][hs+i],
                pred_all["is_hit"][hs+i],
                pred_all["is_xbh"][hs+i],
                pred_all["is_hr"][hs+i],
            )
            away_P[i] = preds_to_outcome_probs(
                pred_all["is_strikeout"][aws+i],
                pred_all["is_walk"][aws+i],
                pred_all["is_hit"][aws+i],
                pred_all["is_xbh"][aws+i],
                pred_all["is_hr"][aws+i],
            )

        markov_home = compute_expected_runs_game(home_P)
        markov_away = compute_expected_runs_game(away_P)

        r = {
            "game_id": gm["game_id"],
            "home_win": gm["home_win"],
            "elo_prob": gm["elo_prob"],
            "markov_home_runs": markov_home,
            "markov_away_runs": markov_away,
            "markov_run_diff": markov_home - markov_away,
        }
        r.update(mean_diffs)
        game_rows.append(r)

        if len(game_rows) % 500 == 0:
            print(f"    {len(game_rows)} games done...", flush=True)

    markov_time = time.time() - t0
    print(f"  Markov time: {markov_time:.1f}s")

    df = pd.DataFrame(game_rows)
    y = df["home_win"].values

    # Sanity checks
    print(f"\n── Sanity checks ──")
    print(f"  Markov home runs: mean={df['markov_home_runs'].mean():.2f}, "
          f"std={df['markov_home_runs'].std():.2f}, "
          f"min={df['markov_home_runs'].min():.2f}, max={df['markov_home_runs'].max():.2f}")
    print(f"  Markov away runs: mean={df['markov_away_runs'].mean():.2f}, "
          f"std={df['markov_away_runs'].std():.2f}")
    print(f"  Markov run diff:  mean={df['markov_run_diff'].mean():.3f}, "
          f"std={df['markov_run_diff'].std():.3f}")

    # Raw AUC of individual signals
    elo_auc = roc_auc_score(y, df["elo_prob"].values)
    print(f"\n── Raw signal AUC ──")
    print(f"  Elo:              {elo_auc:.4f}")
    print(f"  markov_run_diff:  {roc_auc_score(y, df['markov_run_diff'].values):.4f}")
    for lbl in PA_LABELS:
        col = f"{lbl}_diff"
        print(f"  {col}: {roc_auc_score(y, df[col].values):.4f}")

    # CV blends
    print(f"\n{'='*60}")
    print("MARKOV AGGREGATION TEST — 5-fold CV logistic blends")
    print(f"{'='*60}\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    mean_diff_cols = [f"{lbl}_diff" for lbl in PA_LABELS]

    combos = [
        ("Elo only", ["elo_prob"]),
        ("Elo + 5 mean diffs (baseline)", ["elo_prob"] + mean_diff_cols),
        ("Elo + markov_run_diff", ["elo_prob", "markov_run_diff"]),
        ("Elo + markov_home + markov_away", ["elo_prob", "markov_home_runs", "markov_away_runs"]),
        ("Elo + markov + 5 mean diffs", ["elo_prob", "markov_run_diff"] + mean_diff_cols),
        ("Elo + markov_h/a + 5 mean diffs", ["elo_prob", "markov_home_runs", "markov_away_runs"] + mean_diff_cols),
    ]

    print(f"{'Combo':<38} {'CV AUC':>8} {'ΔAUC vs Elo':>12}")
    print("-" * 61)
    for label, cols in combos:
        scaler = StandardScaler()
        X_lr = scaler.fit_transform(df[cols].values)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        cv_probs = cross_val_predict(lr, X_lr, y, cv=cv, method="predict_proba")[:, 1]
        cv_auc = roc_auc_score(y, cv_probs)
        delta = cv_auc - elo_auc
        print(f"{label:<38} {cv_auc:>8.4f} {delta:>+12.4f}")

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
