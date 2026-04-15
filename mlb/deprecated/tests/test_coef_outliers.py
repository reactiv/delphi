"""Compare coefficient outliers: 2023-only vs 2020-2023 with halflife=1000d.

Check if multi-year decay training reduces extreme coefficients.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, MaxAbsScaler

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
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


def extract_coefs(train_df, games, C_value, halflife_days=None):
    """Train Ridge and extract per-player coefficients."""
    X, Y, encoders, scaler = build_features(train_df, fit=True)
    mask_last = train_df["is_last_pitch"].values.astype(bool)

    # Sample weights
    if halflife_days is not None:
        game_dates = games.set_index("game_id")["game_date"]
        train_dates = train_df["game_id"].map(game_dates)
        train_dates = pd.to_datetime(train_dates)
        min_date = train_dates.dropna().min()
        train_dates = train_dates.fillna(min_date)
        max_date = train_dates.max()
        days_ago = (max_date - train_dates).dt.days.values.astype(float)
        weights = np.exp(-np.log(2) * days_ago / halflife_days)
        # Normalize so sum = N (preserve effective regularization)
        w_last = weights[mask_last]
        w_last = w_last * (len(w_last) / w_last.sum())
        weights[mask_last] = w_last
    else:
        weights = None

    bat_ids = encoders["batter_id"].categories_[0]
    pit_ids = encoders["pitcher_id"].categories_[0]
    bat_end = len(bat_ids)
    pit_start = bat_end
    pit_end = pit_start + len(pit_ids)

    pa_labels = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]
    bat_coefs = pd.DataFrame(index=bat_ids)
    pit_coefs = pd.DataFrame(index=pit_ids)

    for lbl in pa_labels:
        idx = LABEL_NAMES.index(lbl)
        X_fit = X[mask_last]
        y_fit = Y[mask_last, idx]
        w_fit = weights[mask_last] if weights is not None else None
        model = LogisticRegression(C=C_value, solver="lbfgs",
                                   max_iter=2000, random_state=42)
        model.fit(X_fit, y_fit, sample_weight=w_fit)
        coefs = model.coef_[0]
        bat_coefs[lbl] = coefs[:bat_end]
        pit_coefs[lbl] = coefs[pit_start:pit_end]

    return bat_coefs, pit_coefs, encoders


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

    # Player names
    pgs = pd.read_parquet(config.PARSED_DIR / "player_game_stats.parquet")
    name_map = dict(zip(pgs["player_id"], pgs["player_name"]))
    pgs_2023 = pgs[pgs["season"] == 2023]
    team_map = dict(zip(pgs_2023["player_id"], pgs_2023["team_name"]))

    # PA counts
    pa_2023 = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2023.parquet")
    bat_pa = pa_2023.groupby("batter_id").size().to_dict()
    pit_bf = pa_2023.groupby("pitcher_id").size().to_dict()

    # Load pitch data
    print("Loading pitch data...", flush=True)
    season_dfs = {}
    for s in [2020, 2021, 2022, 2023]:
        season_dfs[s] = load_and_label(s, games, bat_ratings, pit_ratings, park_map)
        print(f"  {s}: {len(season_dfs[s]):,}")

    # Config A: 2023 only, C=20
    print("\nTraining: 2023 only, C=20...", flush=True)
    bat_A, pit_A, _ = extract_coefs(season_dfs[2023], games, C_value=20.0)

    # Config B: 2020-2023, halflife=1000d, C scaled
    print("Training: 2020-2023, halflife=1000d, C=6.0...", flush=True)
    multi_df = pd.concat([season_dfs[s] for s in [2020, 2021, 2022, 2023]], ignore_index=True)
    bat_B, pit_B, _ = extract_coefs(multi_df, games, C_value=6.0, halflife_days=1000)

    pa_labels = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]

    # ── Distribution comparison ──
    print(f"\n{'='*90}")
    print("COEFFICIENT DISTRIBUTION COMPARISON")
    print(f"{'='*90}\n")

    # Filter to players in both
    common_bat = bat_A.index.intersection(bat_B.index)
    common_pit = pit_A.index.intersection(pit_B.index)
    print(f"  Common batters: {len(common_bat)} (A-only: {len(bat_A)-len(common_bat)}, B-only: {len(bat_B)-len(common_bat)})")
    print(f"  Common pitchers: {len(common_pit)} (A-only: {len(pit_A)-len(common_pit)}, B-only: {len(pit_B)-len(common_pit)})")

    print(f"\n── Batter coefficients ──\n")
    print(f"{'Label':<15} {'':>5} {'mean':>8} {'std':>8} {'min':>8} {'max':>8} {'|>2σ|':>6} {'|>3σ|':>6}")
    print("-" * 70)
    for lbl in pa_labels:
        for tag, df in [("A(23)", bat_A), ("B(20-23)", bat_B)]:
            vals = df.loc[common_bat, lbl]
            mu, sd = vals.mean(), vals.std()
            n_2sig = (vals.abs() > mu + 2*sd).sum()
            n_3sig = (vals.abs() > mu + 3*sd).sum()
            print(f"{lbl if tag=='A(23)' else '':<15} {tag:>9} {mu:>+8.4f} {sd:>8.4f} {vals.min():>+8.4f} {vals.max():>+8.4f} {n_2sig:>6} {n_3sig:>6}")
        print()

    print(f"\n── Pitcher coefficients ──\n")
    print(f"{'Label':<15} {'':>5} {'mean':>8} {'std':>8} {'min':>8} {'max':>8} {'|>2σ|':>6} {'|>3σ|':>6}")
    print("-" * 70)
    for lbl in pa_labels:
        for tag, df in [("A(23)", pit_A), ("B(20-23)", pit_B)]:
            vals = df.loc[common_pit, lbl]
            mu, sd = vals.mean(), vals.std()
            n_2sig = (vals.abs() > mu + 2*sd).sum()
            n_3sig = (vals.abs() > mu + 3*sd).sum()
            print(f"{lbl if tag=='A(23)' else '':<15} {tag:>9} {mu:>+8.4f} {sd:>8.4f} {vals.min():>+8.4f} {vals.max():>+8.4f} {n_2sig:>6} {n_3sig:>6}")
        print()

    # ── Specific outlier players ──
    print(f"\n{'='*90}")
    print("OUTLIER CASE STUDIES")
    print(f"{'='*90}\n")

    outlier_batters = {
        "Tim Anderson": 2661,
        "Wilmer Flores": 1562,
        "Ryan Feltner (pit)": None,
        "Gary Sanchez": 2291,
        "Davis Schneider": 3776,
        "Richie Palacios": 3395,
        "Austin Hedges": 2040,
        "Maikel Garcia": 3590,
    }

    # Find IDs by name if needed
    name_to_id = {v: k for k, v in name_map.items()}
    for name in list(outlier_batters.keys()):
        if outlier_batters[name] is None:
            outlier_batters[name] = name_to_id.get(name)

    print(f"{'Name':<25} {'PA':>5} {'Label':<15} {'A(2023)':>10} {'B(20-23)':>10} {'Δ':>8}")
    print("-" * 80)
    for name, pid in outlier_batters.items():
        if pid is None:
            continue
        pa_count = bat_pa.get(pid, 0)
        for lbl in pa_labels:
            a_val = bat_A.loc[pid, lbl] if pid in bat_A.index else float('nan')
            b_val = bat_B.loc[pid, lbl] if pid in bat_B.index else float('nan')
            delta = b_val - a_val if not (np.isnan(a_val) or np.isnan(b_val)) else float('nan')
            marker = " ***" if abs(a_val) > 1.0 else ""
            print(f"{name if lbl==pa_labels[0] else '':<25} {pa_count if lbl==pa_labels[0] else '':>5} {lbl:<15} {a_val:>+10.4f} {b_val:>+10.4f} {delta:>+8.4f}{marker}")
        print()

    # Pitcher outliers
    outlier_pitchers = ["Ryan Feltner", "Brad Keller", "Paul Blackburn",
                        "Kyle Bradish", "Blake Snell", "Gerrit Cole",
                        "Tim Hill", "Taylor Clarke"]

    print(f"\n{'Name':<25} {'BF':>5} {'Label':<15} {'A(2023)':>10} {'B(20-23)':>10} {'Δ':>8}")
    print("-" * 80)
    for name in outlier_pitchers:
        pid = name_to_id.get(name)
        if pid is None:
            continue
        bf = pit_bf.get(pid, 0)
        for lbl in pa_labels:
            a_val = pit_A.loc[pid, lbl] if pid in pit_A.index else float('nan')
            b_val = pit_B.loc[pid, lbl] if pid in pit_B.index else float('nan')
            delta = b_val - a_val if not (np.isnan(a_val) or np.isnan(b_val)) else float('nan')
            marker = " ***" if abs(a_val) > 1.0 else ""
            print(f"{name if lbl==pa_labels[0] else '':<25} {bf if lbl==pa_labels[0] else '':>5} {lbl:<15} {a_val:>+10.4f} {b_val:>+10.4f} {delta:>+8.4f}{marker}")
        print()

    # ── Top/Bottom movers ──
    print(f"\n{'='*90}")
    print("BIGGEST COEFFICIENT CHANGES (2023-only → multi-year)")
    print(f"{'='*90}\n")

    for lbl in pa_labels:
        a = bat_A.loc[common_bat, lbl]
        b = bat_B.loc[common_bat, lbl]
        delta = b - a
        # Toward zero (outlier reduction)
        # Find players whose |coef| decreased most
        shrink = a.abs() - b.abs()  # positive = shrank toward zero
        top_shrink = shrink.nlargest(5)
        print(f"  {lbl} — Most reduced (|coef| decreased, toward zero):")
        for pid in top_shrink.index:
            nm = name_map.get(pid, "?")
            print(f"    {nm:<25} A={a[pid]:>+.4f} → B={b[pid]:>+.4f}  (|Δ|={shrink[pid]:>+.4f}, PA={bat_pa.get(pid,0)})")
        print()

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
