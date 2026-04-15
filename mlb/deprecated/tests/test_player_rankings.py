"""Extract and display top-ranked batters and pitchers from Ridge coefficients.

Train Ridge C=20 on 2023 pitches, extract per-player coefficients for
5 PA-outcome labels, compute composite scores, and show leaderboards.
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


def run():
    t_total = time.time()

    # Load data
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

    # Player name lookup — use player_game_stats (covers all historical players)
    pgs = pd.read_parquet(config.PARSED_DIR / "player_game_stats.parquet")
    name_map = dict(zip(pgs["player_id"], pgs["player_name"]))
    # Get most recent team per player from 2023 game stats
    pgs_2023 = pgs[pgs["season"] == 2023].copy()
    team_map = dict(zip(pgs_2023["player_id"], pgs_2023["team_name"]))
    # Also load players.parquet for position info
    players = pd.read_parquet(config.PARSED_DIR / "players.parquet")
    pos_map = dict(zip(players["player_id"], players["position"]))

    # Load and train
    print("Loading pitch data...", flush=True)
    train_df = load_and_label(2023, games, bat_ratings, pit_ratings, park_map)
    print(f"  {len(train_df):,} pitches")

    # Build features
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

    # Extract coefficient indices
    bat_ids = encoders["batter_id"].categories_[0]
    pit_ids = encoders["pitcher_id"].categories_[0]
    bat_start = 0
    bat_end = len(bat_ids)
    pit_start = bat_end
    pit_end = pit_start + len(pit_ids)

    # Train and extract coefficients for PA outcome labels
    pa_labels = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]
    print(f"Training {len(pa_labels)} models (C=20)...", flush=True)

    bat_coefs = pd.DataFrame(index=bat_ids)
    pit_coefs = pd.DataFrame(index=pit_ids)

    for lbl in pa_labels:
        idx = LABEL_NAMES.index(lbl)
        X_fit = X[mask_last]
        y_fit = Y[mask_last, idx]
        model = LogisticRegression(C=20.0, solver="lbfgs",
                                   max_iter=2000, random_state=42)
        model.fit(X_fit, y_fit)
        coefs = model.coef_[0]
        bat_coefs[lbl] = coefs[bat_start:bat_end]
        pit_coefs[lbl] = coefs[pit_start:pit_end]

    # Count PAs per player in 2023
    pa_2023 = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2023.parquet")
    bat_pa_counts = pa_2023.groupby("batter_id").size().to_dict()
    pit_pa_counts = pa_2023.groupby("pitcher_id").size().to_dict()

    # Add names and PA counts
    bat_coefs["name"] = bat_coefs.index.map(name_map)
    bat_coefs["team"] = bat_coefs.index.map(team_map)
    bat_coefs["pos"] = bat_coefs.index.map(pos_map)
    bat_coefs["PA"] = bat_coefs.index.map(bat_pa_counts).fillna(0).astype(int)

    pit_coefs["name"] = pit_coefs.index.map(name_map)
    pit_coefs["team"] = pit_coefs.index.map(team_map)
    pit_coefs["PA_faced"] = pit_coefs.index.map(pit_pa_counts).fillna(0).astype(int)

    # Composite scores for batters (positive = good for batter)
    # Good: low K, high BB, high hit, high XBH, high HR
    bat_coefs["composite"] = (
        -bat_coefs["is_strikeout"]
        + bat_coefs["is_walk"]
        + bat_coefs["is_hit"]
        + bat_coefs["is_xbh"]
        + bat_coefs["is_hr"]
    )

    # Composite for pitchers (positive = good for pitcher)
    # Good: high K, low BB, low hit, low XBH, low HR
    pit_coefs["composite"] = (
        pit_coefs["is_strikeout"]
        - pit_coefs["is_walk"]
        - pit_coefs["is_hit"]
        - pit_coefs["is_xbh"]
        - pit_coefs["is_hr"]
    )

    # Filter to players with meaningful sample (100+ PA)
    bat_qualified = bat_coefs[bat_coefs["PA"] >= 100].copy()
    pit_qualified = pit_coefs[pit_coefs["PA_faced"] >= 200].copy()

    # ── Leaderboards ──
    print(f"\n{'='*100}")
    print(f"BATTER RANKINGS (2023 Ridge coefficients, C=20, {len(bat_qualified)} qualified batters ≥100 PA)")
    print(f"{'='*100}\n")

    # Overall composite
    bat_sorted = bat_qualified.sort_values("composite", ascending=False)
    print(f"── Top 25 Batters (composite: -K +BB +H +XBH +HR) ──\n")
    print(f"{'Rank':>4} {'Name':<25} {'Team':<5} {'PA':>4}  {'K':>7} {'BB':>7} {'H':>7} {'XBH':>7} {'HR':>7}  {'Comp':>7}")
    print("-" * 95)
    for rank, (pid, row) in enumerate(bat_sorted.head(25).iterrows(), 1):
        print(f"{rank:>4} {row['name']:<25} {row['team']:<5} {row['PA']:>4}  "
              f"{row['is_strikeout']:>+7.4f} {row['is_walk']:>+7.4f} {row['is_hit']:>+7.4f} "
              f"{row['is_xbh']:>+7.4f} {row['is_hr']:>+7.4f}  {row['composite']:>+7.4f}")

    print(f"\n── Bottom 25 Batters ──\n")
    print(f"{'Rank':>4} {'Name':<25} {'Team':<5} {'PA':>4}  {'K':>7} {'BB':>7} {'H':>7} {'XBH':>7} {'HR':>7}  {'Comp':>7}")
    print("-" * 95)
    for rank, (pid, row) in enumerate(bat_sorted.tail(25).iterrows(), 1):
        print(f"{rank:>4} {row['name']:<25} {row['team']:<5} {row['PA']:>4}  "
              f"{row['is_strikeout']:>+7.4f} {row['is_walk']:>+7.4f} {row['is_hit']:>+7.4f} "
              f"{row['is_xbh']:>+7.4f} {row['is_hr']:>+7.4f}  {row['composite']:>+7.4f}")

    # Individual label leaders
    for lbl in pa_labels:
        ascending = lbl == "is_strikeout"  # Low K is good for batters
        top = bat_qualified.nlargest(10, lbl) if not ascending else bat_qualified.nsmallest(10, lbl)
        direction = "lowest" if ascending else "highest"
        print(f"\n── Top 10 Batters by {lbl} ({direction}) ──")
        for rank, (pid, row) in enumerate(top.iterrows(), 1):
            print(f"  {rank:>2}. {row['name']:<25} ({row['team']}) {row[lbl]:>+.4f}  ({row['PA']} PA)")

    # ── Pitcher Rankings ──
    print(f"\n\n{'='*100}")
    print(f"PITCHER RANKINGS (2023 Ridge coefficients, C=20, {len(pit_qualified)} qualified pitchers ≥200 BF)")
    print(f"{'='*100}\n")

    pit_sorted = pit_qualified.sort_values("composite", ascending=False)
    print(f"── Top 25 Pitchers (composite: +K -BB -H -XBH -HR) ──\n")
    print(f"{'Rank':>4} {'Name':<25} {'Team':<5} {'BF':>5}  {'K':>7} {'BB':>7} {'H':>7} {'XBH':>7} {'HR':>7}  {'Comp':>7}")
    print("-" * 100)
    for rank, (pid, row) in enumerate(pit_sorted.head(25).iterrows(), 1):
        print(f"{rank:>4} {row['name']:<25} {row['team']:<5} {row['PA_faced']:>5}  "
              f"{row['is_strikeout']:>+7.4f} {row['is_walk']:>+7.4f} {row['is_hit']:>+7.4f} "
              f"{row['is_xbh']:>+7.4f} {row['is_hr']:>+7.4f}  {row['composite']:>+7.4f}")

    print(f"\n── Bottom 25 Pitchers ──\n")
    print(f"{'Rank':>4} {'Name':<25} {'Team':<5} {'BF':>5}  {'K':>7} {'BB':>7} {'H':>7} {'XBH':>7} {'HR':>7}  {'Comp':>7}")
    print("-" * 100)
    for rank, (pid, row) in enumerate(pit_sorted.tail(25).iterrows(), 1):
        print(f"{rank:>4} {row['name']:<25} {row['team']:<5} {row['PA_faced']:>5}  "
              f"{row['is_strikeout']:>+7.4f} {row['is_walk']:>+7.4f} {row['is_hit']:>+7.4f} "
              f"{row['is_xbh']:>+7.4f} {row['is_hr']:>+7.4f}  {row['composite']:>+7.4f}")

    # Individual label leaders for pitchers
    for lbl in pa_labels:
        ascending = lbl != "is_strikeout"  # High K is good for pitchers
        top = pit_qualified.nlargest(10, lbl) if not ascending else pit_qualified.nsmallest(10, lbl)
        direction = "highest" if not ascending else "lowest"
        good = "(good)" if (lbl == "is_strikeout" and not ascending) or (lbl != "is_strikeout" and ascending) else "(bad)"
        print(f"\n── Top 10 Pitchers by {lbl} ({direction}) {good} ──")
        for rank, (pid, row) in enumerate(top.iterrows(), 1):
            print(f"  {rank:>2}. {row['name']:<25} ({row['team']}) {row[lbl]:>+.4f}  ({row['PA_faced']} BF)")

    # ── Coefficient distributions ──
    print(f"\n\n{'='*100}")
    print("COEFFICIENT DISTRIBUTIONS")
    print(f"{'='*100}\n")
    for lbl in pa_labels:
        bat_vals = bat_qualified[lbl]
        pit_vals = pit_qualified[lbl]
        print(f"  {lbl:<15s}  Batters: mean={bat_vals.mean():+.4f} std={bat_vals.std():.4f} range=[{bat_vals.min():+.4f}, {bat_vals.max():+.4f}]")
        print(f"  {'':<15s}  Pitchers: mean={pit_vals.mean():+.4f} std={pit_vals.std():.4f} range=[{pit_vals.min():+.4f}, {pit_vals.max():+.4f}]")

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
