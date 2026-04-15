"""Hierarchical Bayesian player ratings via empirical Bayes shrinkage.

Replaces raw EWMA ratings with James-Stein/empirical Bayes shrinkage:
- Players with few PAs get pulled toward the population mean
- Players with many PAs keep their observed performance
- Additive batter + pitcher + handedness interaction model

No MCMC needed — uses closed-form normal-normal conjugate updates
(equivalent to ridge regression on player indicator variables).

This implements Layer 3 of the SOTA analytics stack: "hierarchical Bayes
for stable player ratings under sparse data."
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

from mlb.statcast_features import (
    _get_starting_lineup, _get_starting_pitchers, SEASON_REGRESS,
)


# ── wOBA weights for PA outcomes ──

WOBA_WEIGHTS = {
    "strikeout": 0.0, "strikeout_looking": 0.0, "strikeout_swinging": 0.0,
    "groundout": 0.0, "flyout": 0.0, "lineout": 0.0, "pop_out": 0.0,
    "forceout": 0.0, "fielders_choice": 0.0, "fielders_choice_out": 0.0,
    "double_play": -0.36, "grounded_into_double_play": -0.36, "gidp": -0.36,
    "triple_play": -0.70,
    "sacrifice_fly": 0.0, "sacrifice_bunt": 0.0, "sac_fly": 0.0, "sac_bunt": 0.0,
    "walk": 0.69, "intentional_walk": 0.69,
    "hit_by_pitch": 0.72,
    "single": 0.88, "field_error": 0.88,
    "double": 1.24,
    "triple": 1.56,
    "home_run": 2.01, "homerun": 2.01,
    "catcher_interf": 0.69,
}


def _pa_to_woba(result: str) -> float:
    """Convert PA result string to wOBA value."""
    return WOBA_WEIGHTS.get(result.strip().lower().replace(" ", "_"), 0.0)


# ── Time-decay weight for multi-season pooling ──

SEASON_HALFLIFE = 1.5  # seasons — data from 1.5 years ago worth half as much


def _season_weight(season: int, target_season: int) -> float:
    """Exponential time decay weight for a season relative to target."""
    age = target_season - season
    if age < 0:
        return 0.0
    return np.exp(-np.log(2) * age / SEASON_HALFLIFE)


# ── Empirical Bayes shrinkage ──

def compute_shrunk_ratings(pa: pd.DataFrame,
                            season: int,
                            min_pa_batter: int = 50,
                            min_pa_pitcher: int = 50) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute empirical Bayes shrinkage ratings for batters and pitchers.

    Single-season version (kept for diagnostics compatibility).
    """
    return compute_shrunk_ratings_pooled(pa, target_season=season,
                                          max_seasons=1)


def compute_shrunk_ratings_pooled(
    pa: pd.DataFrame,
    target_season: int,
    max_seasons: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute empirical Bayes shrinkage ratings pooling across multiple seasons.

    Uses time-weighted PA data: recent seasons count more, older seasons
    provide prior information for players with limited recent data.

    For each player:
        effective_n = Σ(weight_s × n_pa_s)  across seasons
        weighted_woba = Σ(weight_s × n_pa_s × woba_s) / effective_n
        shrunk = league_mean + (effective_n / (effective_n + k)) × (weighted_woba - league_mean)

    This means:
    - A batter with 600 PA in the most recent season: shrinkage ≈ single-season
    - A batter with 50 recent PA but 500 PA two years ago: prior data helps
    - A rookie with 0 prior PA: shrinks heavily toward league mean
    """
    if "season" not in pa.columns:
        return pd.DataFrame(), pd.DataFrame()

    available_seasons = sorted([s for s in pa["season"].unique() if s <= target_season])
    if not available_seasons:
        return pd.DataFrame(), pd.DataFrame()

    # Keep at most max_seasons worth of data
    use_seasons = available_seasons[-max_seasons:]

    # Compute wOBA per PA
    pool_pa = pa[pa["season"].isin(use_seasons)].copy()
    pool_pa["woba"] = pool_pa["result"].apply(_pa_to_woba)

    # Time decay weights per season
    pool_pa["weight"] = pool_pa["season"].apply(
        lambda s: _season_weight(s, target_season)
    )

    # League mean (weighted by recency)
    league_mean = np.average(pool_pa["woba"], weights=pool_pa["weight"])

    # ── Batter shrinkage ──
    batter_agg = _shrink_players(
        pool_pa, "batter_id", "woba", league_mean, min_pa=10
    )
    batter_agg = batter_agg.rename(columns={
        "player_id": "batter_id",
        "raw_metric": "raw_woba",
        "shrunk_metric": "shrunk_woba",
        "effective_n": "n_pa",
    })

    # ── Pitcher shrinkage ──
    pitcher_agg = _shrink_players(
        pool_pa, "pitcher_id", "woba", league_mean, min_pa=10
    )
    pitcher_agg = pitcher_agg.rename(columns={
        "player_id": "pitcher_id",
        "raw_metric": "raw_woba_against",
        "shrunk_metric": "shrunk_woba_against",
        "effective_n": "n_bf",
    })

    return batter_agg, pitcher_agg


def _shrink_players(pool_pa: pd.DataFrame,
                     player_col: str,
                     metric_col: str,
                     league_mean: float,
                     min_pa: int = 10) -> pd.DataFrame:
    """Time-weighted empirical Bayes shrinkage for a set of players.

    Returns DataFrame with player_id, raw_metric, shrunk_metric,
    effective_n, shrinkage.
    """
    # Weighted aggregation per player
    df = pool_pa[[player_col, metric_col, "weight"]].copy()
    df["w_metric"] = df[metric_col] * df["weight"]

    agg = df.groupby(player_col).agg(
        sum_w_metric=("w_metric", "sum"),
        sum_weight=("weight", "sum"),
        raw_metric=(metric_col, "mean"),  # unweighted for reference
        count=(metric_col, "count"),
    ).reset_index()

    agg["effective_n"] = agg["sum_weight"]  # effective sample size
    agg["weighted_mean"] = agg["sum_w_metric"] / agg["sum_weight"].clip(lower=1e-6)

    # Filter to players with minimum effective PAs
    agg = agg[agg["effective_n"] >= min_pa].copy()

    if len(agg) < 10:
        agg["shrunk_metric"] = league_mean
        agg["shrinkage"] = 0.0
        agg = agg.rename(columns={player_col: "player_id"})
        return agg[["player_id", "raw_metric", "shrunk_metric",
                     "effective_n", "shrinkage"]]

    # Estimate shrinkage factor k from data
    # Variance of weighted means = between-player + within-player/n
    # We want k such that shrunk = mean + (n/(n+k)) * (obs - mean)
    within_var = pool_pa.groupby(player_col)[metric_col].var().mean()
    total_var = agg["weighted_mean"].var()
    between_var = max(total_var - within_var / agg["effective_n"].mean(), 1e-6)
    k = within_var / between_var

    agg["shrinkage"] = agg["effective_n"] / (agg["effective_n"] + k)
    agg["shrunk_metric"] = (
        league_mean + agg["shrinkage"] * (agg["weighted_mean"] - league_mean)
    )

    agg = agg.rename(columns={player_col: "player_id"})
    return agg[["player_id", "raw_metric", "shrunk_metric",
                 "effective_n", "shrinkage"]]


# ── Ridge regression matchup model ──

def fit_matchup_model(pa: pd.DataFrame,
                       season: int,
                       alpha: float = 100.0) -> dict:
    """Fit additive batter + pitcher + handedness model via Ridge regression.

    y_ij = μ + α_i (batter) + β_j (pitcher) + γ_h (handedness) + ε

    Ridge penalty acts as hierarchical prior — shrinks effects toward zero
    proportional to 1/sample_size, which is exactly empirical Bayes.

    Returns dict with model components.
    """
    season_pa = pa[pa["season"] == season].copy() if "season" in pa.columns else pa.copy()
    if len(season_pa) < 100:
        return {}

    season_pa["woba"] = season_pa["result"].apply(_pa_to_woba)
    league_mean = season_pa["woba"].mean()

    # Encode batter and pitcher IDs
    batter_ids = sorted(season_pa["batter_id"].unique())
    pitcher_ids = sorted(season_pa["pitcher_id"].unique())
    batter_map = {bid: i for i, bid in enumerate(batter_ids)}
    pitcher_map = {pid: i for i, pid in enumerate(pitcher_ids)}

    n_batters = len(batter_ids)
    n_pitchers = len(pitcher_ids)
    n_pa = len(season_pa)

    # Build sparse feature matrix: [batter indicators | pitcher indicators | handedness]
    rows = np.arange(n_pa)
    bat_cols = season_pa["batter_id"].map(batter_map).values
    pit_cols = season_pa["pitcher_id"].map(pitcher_map).values + n_batters

    # Handedness interaction: same-hand = 0, opposite-hand = 1
    batter_side = season_pa["batter_side"].values
    pitcher_hand = season_pa["pitcher_hand"].values
    platoon = np.array([
        1 if (bs == "L" and ph == "R") or (bs == "R" and ph == "L") else 0
        for bs, ph in zip(batter_side, pitcher_hand)
    ])

    # Sparse matrix: batter + pitcher indicators + platoon
    n_features = n_batters + n_pitchers + 1
    data = np.ones(n_pa * 2 + n_pa)
    row_idx = np.concatenate([rows, rows, rows])
    col_idx = np.concatenate([bat_cols, pit_cols, np.full(n_pa, n_features - 1)])
    data[2 * n_pa:] = platoon

    X = sparse.csr_matrix((data, (row_idx, col_idx)), shape=(n_pa, n_features))
    y = season_pa["woba"].values - league_mean  # center

    # Fit Ridge (= MAP estimate with Gaussian prior = empirical Bayes)
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(X, y)

    coefs = model.coef_
    batter_effects = dict(zip(batter_ids, coefs[:n_batters]))
    pitcher_effects = dict(zip(pitcher_ids, coefs[n_batters:n_batters + n_pitchers]))
    platoon_effect = coefs[-1]

    # Batter handedness map (for matchup predictions at game time)
    batter_hand = dict(zip(season_pa["batter_id"], season_pa["batter_side"]))

    return {
        "league_mean": league_mean,
        "batter_effects": batter_effects,
        "pitcher_effects": pitcher_effects,
        "platoon_effect": platoon_effect,
        "batter_hand": batter_hand,
        "n_batters": n_batters,
        "n_pitchers": n_pitchers,
        "alpha": alpha,
    }


def fit_matchup_model_pooled(pa: pd.DataFrame,
                               target_season: int,
                               max_seasons: int = 5,
                               alpha: float = 100.0) -> dict:
    """Fit Ridge matchup model pooled across multiple seasons with time decay.

    Same as fit_matchup_model but uses time-weighted PAs from multiple seasons
    for better batter/pitcher effect estimates.
    """
    if "season" not in pa.columns:
        return {}

    available = sorted([s for s in pa["season"].unique() if s <= target_season])
    if not available:
        return {}
    use_seasons = available[-max_seasons:]

    pool_pa = pa[pa["season"].isin(use_seasons)].copy()
    if len(pool_pa) < 100:
        return {}

    pool_pa["woba"] = pool_pa["result"].apply(_pa_to_woba)
    pool_pa["weight"] = pool_pa["season"].apply(
        lambda s: _season_weight(s, target_season)
    )

    league_mean = np.average(pool_pa["woba"], weights=pool_pa["weight"])

    # Encode IDs
    batter_ids = sorted(pool_pa["batter_id"].unique())
    pitcher_ids = sorted(pool_pa["pitcher_id"].unique())
    batter_map = {bid: i for i, bid in enumerate(batter_ids)}
    pitcher_map = {pid: i for i, pid in enumerate(pitcher_ids)}

    n_batters = len(batter_ids)
    n_pitchers = len(pitcher_ids)
    n_pa = len(pool_pa)

    rows = np.arange(n_pa)
    bat_cols = pool_pa["batter_id"].map(batter_map).values
    pit_cols = pool_pa["pitcher_id"].map(pitcher_map).values + n_batters

    batter_side = pool_pa["batter_side"].values
    pitcher_hand = pool_pa["pitcher_hand"].values
    platoon = np.array([
        1 if (bs == "L" and ph == "R") or (bs == "R" and ph == "L") else 0
        for bs, ph in zip(batter_side, pitcher_hand)
    ])

    n_features = n_batters + n_pitchers + 1
    data = np.ones(n_pa * 2 + n_pa)
    row_idx = np.concatenate([rows, rows, rows])
    col_idx = np.concatenate([
        bat_cols, pit_cols,
        np.full(n_pa, n_features - 1, dtype=np.intp)
    ])
    data[2 * n_pa:] = platoon

    X = sparse.csr_matrix((data, (row_idx, col_idx)), shape=(n_pa, n_features))
    y = pool_pa["woba"].values - league_mean

    # Weight each observation by time decay
    sample_weight = pool_pa["weight"].values

    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(X, y, sample_weight=sample_weight)

    coefs = model.coef_
    batter_effects = dict(zip(batter_ids, coefs[:n_batters]))
    pitcher_effects = dict(zip(pitcher_ids, coefs[n_batters:n_batters + n_pitchers]))
    platoon_effect = coefs[-1]
    batter_hand = dict(zip(pool_pa["batter_id"], pool_pa["batter_side"]))

    return {
        "league_mean": league_mean,
        "batter_effects": batter_effects,
        "pitcher_effects": pitcher_effects,
        "platoon_effect": platoon_effect,
        "batter_hand": batter_hand,
        "n_batters": n_batters,
        "n_pitchers": n_pitchers,
    }


def predict_matchup_woba(matchup_model: dict,
                          batter_id: int,
                          pitcher_id: int,
                          batter_side: str | None = None) -> float:
    """Predict expected wOBA for a specific batter vs pitcher matchup.

    Uses Ridge effects: league_mean + batter_effect + pitcher_effect + platoon.
    Falls back to league_mean + available effects for unknown players.
    """
    if not matchup_model:
        return np.nan

    lm = matchup_model["league_mean"]
    b_eff = matchup_model["batter_effects"].get(batter_id, 0.0)
    p_eff = matchup_model["pitcher_effects"].get(pitcher_id, 0.0)

    # Determine platoon
    if batter_side is None:
        batter_side = matchup_model.get("batter_hand", {}).get(batter_id, "R")
    # We don't know pitcher hand here — use 0 (no platoon bonus by default)
    # Platoon is handled at the game level where we know both sides
    platoon_bonus = 0.0

    return lm + b_eff + p_eff + platoon_bonus


# ── Diagnostics ──

def run_diagnostics(pa: pd.DataFrame, games: pd.DataFrame) -> dict:
    """Test hierarchical Bayes vs EWMA for year-to-year prediction.

    For each season pair (N, N+1):
    1. Compute raw ratings from season N
    2. Apply empirical Bayes shrinkage to season N
    3. Predict season N+1 performance (raw wOBA)
    4. Compare R² of raw vs shrunk ratings
    """
    print("\n" + "=" * 60)
    print("HIERARCHICAL BAYES DIAGNOSTICS")
    print("=" * 60)

    # Add season to PA if not present
    if "season" not in pa.columns:
        pa = pa.merge(games[["game_id", "season"]].drop_duplicates(), on="game_id", how="left")

    pa["woba"] = pa["result"].apply(_pa_to_woba)

    # Player names
    try:
        pgs = pd.read_parquet("data/parsed/player_game_stats.parquet")
        name_map = dict(zip(pgs["player_id"], pgs["player_name"]))
    except Exception:
        name_map = {}

    seasons = sorted(pa["season"].dropna().unique())
    results = {}

    print(f"\n  Seasons available: {seasons}")

    # ── 1. Year-to-year stability: raw vs shrunk ──
    print(f"\n  1. Year-to-year prediction (R²): raw wOBA vs shrunk wOBA")
    print(f"     {'Pair':>12s}  {'Raw R²':>8s}  {'Shrunk R²':>10s}  {'Ridge R²':>10s}  {'Improvement':>12s}")

    r2_raw_all, r2_shrunk_all, r2_ridge_all = [], [], []

    for i in range(len(seasons) - 1):
        s1, s2 = int(seasons[i]), int(seasons[i + 1])

        # Compute ratings from season s1
        batter_s1, pitcher_s1 = compute_shrunk_ratings(pa, s1)
        matchup_model = fit_matchup_model(pa, s1)

        if len(batter_s1) < 30:
            continue

        # Actual season s2 performance
        s2_pa = pa[pa["season"] == s2]
        batter_s2 = s2_pa.groupby("batter_id").agg(
            actual_woba=("woba", "mean"),
            n_pa=("woba", "count"),
        ).reset_index()
        batter_s2 = batter_s2[batter_s2["n_pa"] >= 50]  # qualified batters

        # Merge s1 ratings with s2 actuals
        merged = batter_s2.merge(
            batter_s1[["batter_id", "raw_woba", "shrunk_woba", "n_pa"]].rename(
                columns={"n_pa": "s1_pa"}
            ),
            on="batter_id", how="inner"
        )

        if len(merged) < 20:
            continue

        # Add Ridge batter effects
        if matchup_model:
            merged["ridge_effect"] = merged["batter_id"].map(
                matchup_model["batter_effects"]
            ).fillna(0) + matchup_model["league_mean"]

        # R² comparisons
        r2_raw = np.corrcoef(merged["raw_woba"], merged["actual_woba"])[0, 1] ** 2
        r2_shrunk = np.corrcoef(merged["shrunk_woba"], merged["actual_woba"])[0, 1] ** 2

        r2_ridge = np.nan
        if matchup_model and "ridge_effect" in merged.columns:
            valid = merged["ridge_effect"].notna()
            if valid.sum() > 20:
                r2_ridge = np.corrcoef(
                    merged.loc[valid, "ridge_effect"],
                    merged.loc[valid, "actual_woba"]
                )[0, 1] ** 2

        improvement = r2_shrunk - r2_raw
        print(f"     {s1}→{s2}  {r2_raw:8.4f}  {r2_shrunk:10.4f}  {r2_ridge:10.4f}  {improvement:+12.4f}")

        r2_raw_all.append(r2_raw)
        r2_shrunk_all.append(r2_shrunk)
        if not np.isnan(r2_ridge):
            r2_ridge_all.append(r2_ridge)

    if r2_raw_all:
        mean_raw = np.mean(r2_raw_all)
        mean_shrunk = np.mean(r2_shrunk_all)
        mean_ridge = np.mean(r2_ridge_all) if r2_ridge_all else np.nan
        results["mean_r2_raw"] = mean_raw
        results["mean_r2_shrunk"] = mean_shrunk
        results["mean_r2_ridge"] = mean_ridge
        print(f"\n     {'MEAN':>12s}  {mean_raw:8.4f}  {mean_shrunk:10.4f}  {mean_ridge:10.4f}  {mean_shrunk - mean_raw:+12.4f}")
        print(f"\n     Shrinkage {'IMPROVES' if mean_shrunk > mean_raw else 'DOES NOT IMPROVE'}"
              f" year-to-year prediction by {abs(mean_shrunk - mean_raw):.4f} R²")

    # ── 2. Shrinkage behavior by sample size ──
    print(f"\n  2. Shrinkage amount by PA count (should shrink more with fewer PAs):")
    latest_season = int(seasons[-1])
    bat_latest, _ = compute_shrunk_ratings(pa, latest_season)
    if len(bat_latest) > 0:
        bins = [(10, 50), (50, 100), (100, 200), (200, 400), (400, 700)]
        print(f"     {'PA Range':>12s}  {'N Players':>10s}  {'Avg Shrinkage':>14s}  {'Avg |Adjustment|':>16s}")
        for lo, hi in bins:
            subset = bat_latest[(bat_latest["n_pa"] >= lo) & (bat_latest["n_pa"] < hi)]
            if len(subset) > 0:
                adj = (subset["shrunk_woba"] - subset["raw_woba"]).abs().mean()
                print(f"     {f'{lo}-{hi}':>12s}  {len(subset):>10d}  {subset['shrinkage'].mean():14.3f}  {adj:16.4f}")

    # ── 3. Ridge matchup model: platoon effect ──
    print(f"\n  3. Platoon effect from Ridge matchup model:")
    for s in seasons[-3:]:
        model = fit_matchup_model(pa, int(s))
        if model:
            print(f"     {int(s)}: platoon advantage = {model['platoon_effect']:+.4f} wOBA"
                  f" ({model['n_batters']} batters, {model['n_pitchers']} pitchers)")

    # ── 4. Top/bottom players by shrunk rating ──
    if len(bat_latest) > 0:
        qualified = bat_latest[bat_latest["n_pa"] >= 200].copy()
        if len(qualified) > 0:
            top = qualified.nlargest(10, "shrunk_woba")
            bot = qualified.nsmallest(10, "shrunk_woba")

            print(f"\n  4. Top 10 batters by shrunk wOBA ({latest_season}, 200+ PA):")
            print(f"     {'Name':>25s}  {'Raw':>6s}  {'Shrunk':>7s}  {'Shrink%':>8s}  {'PA':>5s}")
            for _, row in top.iterrows():
                name = name_map.get(row["batter_id"], f"ID:{int(row['batter_id'])}")
                print(f"     {name:>25s}  {row['raw_woba']:.3f}  {row['shrunk_woba']:.3f}"
                      f"  {row['shrinkage']:.3f}     {int(row['n_pa']):>5d}")

            print(f"\n     Bottom 10:")
            print(f"     {'Name':>25s}  {'Raw':>6s}  {'Shrunk':>7s}  {'Shrink%':>8s}  {'PA':>5s}")
            for _, row in bot.iterrows():
                name = name_map.get(row["batter_id"], f"ID:{int(row['batter_id'])}")
                print(f"     {name:>25s}  {row['raw_woba']:.3f}  {row['shrunk_woba']:.3f}"
                      f"  {row['shrinkage']:.3f}     {int(row['n_pa']):>5d}")

    # ── 5. Low-PA players: biggest shrinkage examples ──
    if len(bat_latest) > 0:
        low_pa = bat_latest[(bat_latest["n_pa"] >= 10) & (bat_latest["n_pa"] < 50)].copy()
        low_pa["adjustment"] = (low_pa["shrunk_woba"] - low_pa["raw_woba"]).abs()
        biggest_adj = low_pa.nlargest(10, "adjustment")
        print(f"\n  5. Biggest shrinkage adjustments (10-50 PA players):")
        print(f"     {'Name':>25s}  {'Raw':>6s}  {'Shrunk':>7s}  {'Adj':>6s}  {'PA':>4s}")
        for _, row in biggest_adj.iterrows():
            name = name_map.get(row["batter_id"], f"ID:{int(row['batter_id'])}")
            adj = row["shrunk_woba"] - row["raw_woba"]
            direction = "→avg" if abs(row["shrunk_woba"] - pa["woba"].mean()) < abs(row["raw_woba"] - pa["woba"].mean()) else "→extreme"
            print(f"     {name:>25s}  {row['raw_woba']:.3f}  {row['shrunk_woba']:.3f}"
                  f"  {adj:+.3f}  {int(row['n_pa']):>4d}  {direction}")

    print("\n" + "=" * 60)
    return results


# ── Game-level features (for integration into walkforward) ──

def compute_hierarchical_features(games: pd.DataFrame,
                                   pa: pd.DataFrame,
                                   test_season: int,
                                   projected_assignments: pd.DataFrame | None = None,
                                   ) -> tuple[pd.DataFrame, list[str]]:
    """Compute hierarchical Bayes team features for game prediction.

    Walk-forward safe: ratings computed from seasons < test_season.
    Uses projected assignments (not actual lineups) for team aggregation.
    """
    if len(pa) == 0:
        return games, []

    # Add season
    if "season" not in pa.columns:
        pa = pa.merge(games[["game_id", "season"]].drop_duplicates(), on="game_id", how="left")

    # Pool across all training seasons with time decay
    train_seasons = sorted([s for s in pa["season"].unique() if s < test_season])
    if not train_seasons:
        return games, []

    latest_train = train_seasons[-1]
    n_seasons = min(len(train_seasons), 5)
    print(f"    Computing hierarchical Bayes ratings (pooling {n_seasons} seasons, target={latest_train})...")
    batter_ratings, pitcher_ratings = compute_shrunk_ratings_pooled(
        pa, target_season=latest_train, max_seasons=n_seasons
    )

    if len(batter_ratings) == 0:
        return games, []

    # Fit Ridge matchup model (pooled across seasons)
    matchup = fit_matchup_model_pooled(pa, latest_train, max_seasons=n_seasons)

    # Get starting lineups and SPs (prefer projected to avoid lineup leakage)
    if projected_assignments is not None and len(projected_assignments) > 0:
        starting_lineup = projected_assignments[
            projected_assignments["is_sp"] == 0
        ][["game_id", "player_id", "is_home"]].rename(columns={"player_id": "batter_id"})
        starting_pitchers = projected_assignments[
            projected_assignments["is_sp"] == 1
        ][["game_id", "player_id", "is_home"]].rename(columns={"player_id": "pitcher_id"})
    else:
        starting_lineup = _get_starting_lineup(pa)
        starting_pitchers = _get_starting_pitchers(pa)

    # ── Platoon-split shrunk ratings (vs LHP / vs RHP) ──
    # Batters have ~30 OPS point splits; use opposing SP hand to select correct one
    train_pa = pa[pa["season"].isin(train_seasons)]
    if "pitcher_hand" in train_pa.columns:
        pa_vs_L = train_pa[train_pa["pitcher_hand"] == "L"]
        pa_vs_R = train_pa[train_pa["pitcher_hand"] == "R"]
        bat_vs_L, _ = compute_shrunk_ratings_pooled(pa_vs_L, target_season=latest_train, max_seasons=n_seasons)
        bat_vs_R, _ = compute_shrunk_ratings_pooled(pa_vs_R, target_season=latest_train, max_seasons=n_seasons)
        bat_vs_L_map = dict(zip(bat_vs_L["batter_id"], bat_vs_L["shrunk_woba"])) if len(bat_vs_L) > 0 else {}
        bat_vs_R_map = dict(zip(bat_vs_R["batter_id"], bat_vs_R["shrunk_woba"])) if len(bat_vs_R) > 0 else {}
    else:
        bat_vs_L_map = {}
        bat_vs_R_map = {}

    # Get SP handedness map (physical attribute, stable across games)
    pitcher_hand_map = {}
    if "pitcher_hand" in pa.columns:
        ph = pa.groupby("pitcher_id")["pitcher_hand"].agg(
            lambda x: x.mode().iloc[0] if len(x) > 0 else "R"
        )
        pitcher_hand_map = ph.to_dict()

    # ── Independent shrunk ratings (batter quality, SP quality) ──
    bat_map = dict(zip(batter_ratings["batter_id"], batter_ratings["shrunk_woba"]))
    lineup_rated = starting_lineup.copy()
    lineup_rated["hb_woba"] = lineup_rated["batter_id"].map(bat_map)

    team_bat = []
    for is_home in [0, 1]:
        side = lineup_rated[lineup_rated["is_home"] == is_home]
        agg = side.groupby("game_id")["hb_woba"].mean().reset_index()
        prefix = "home" if is_home == 1 else "away"
        agg = agg.rename(columns={"hb_woba": f"{prefix}_hb_woba"})
        team_bat.append(agg)

    bat_feats = team_bat[0].merge(team_bat[1], on="game_id", how="outer")
    bat_feats["hb_woba_diff"] = bat_feats["home_hb_woba"] - bat_feats["away_hb_woba"]

    pit_map = dict(zip(pitcher_ratings["pitcher_id"], pitcher_ratings["shrunk_woba_against"]))
    sp_rated = starting_pitchers.copy()
    sp_rated["hb_woba_against"] = sp_rated["pitcher_id"].map(pit_map)

    team_pit = []
    for is_home in [0, 1]:
        side = sp_rated[sp_rated["is_home"] == is_home]
        agg = side.groupby("game_id")["hb_woba_against"].first().reset_index()
        prefix = "home" if is_home == 1 else "away"
        agg = agg.rename(columns={"hb_woba_against": f"{prefix}_hb_woba_against"})
        team_pit.append(agg)

    pit_feats = team_pit[0].merge(team_pit[1], on="game_id", how="outer")
    pit_feats["hb_woba_against_diff"] = pit_feats["home_hb_woba_against"] - pit_feats["away_hb_woba_against"]

    # ── Platoon-matchup adjusted batting wOBA ──
    # For each game: home lineup wOBA vs away SP hand, away lineup wOBA vs home SP hand
    if bat_vs_L_map and bat_vs_R_map:
        # Build SP hand per game per side
        sp_hand_game = {}  # (game_id, is_home) -> "L" or "R"
        for _, row in starting_pitchers.iterrows():
            hand = pitcher_hand_map.get(row["pitcher_id"], "R")
            sp_hand_game[(row["game_id"], row["is_home"])] = hand

        platoon_records = []
        for gid in lineup_rated["game_id"].unique():
            rec = {"game_id": gid}
            # Home batters face away SP
            away_sp_hand = sp_hand_game.get((gid, 0), "R")
            split_map = bat_vs_L_map if away_sp_hand == "L" else bat_vs_R_map
            home_batters = lineup_rated[(lineup_rated["game_id"] == gid) & (lineup_rated["is_home"] == 1)]
            home_split_woba = home_batters["batter_id"].map(split_map).dropna()
            rec["home_hb_platoon_woba"] = home_split_woba.mean() if len(home_split_woba) > 0 else np.nan

            # Away batters face home SP
            home_sp_hand = sp_hand_game.get((gid, 1), "R")
            split_map = bat_vs_L_map if home_sp_hand == "L" else bat_vs_R_map
            away_batters = lineup_rated[(lineup_rated["game_id"] == gid) & (lineup_rated["is_home"] == 0)]
            away_split_woba = away_batters["batter_id"].map(split_map).dropna()
            rec["away_hb_platoon_woba"] = away_split_woba.mean() if len(away_split_woba) > 0 else np.nan
            platoon_records.append(rec)

        platoon_feats = pd.DataFrame(platoon_records)
        platoon_feats["hb_platoon_woba_diff"] = platoon_feats["home_hb_platoon_woba"] - platoon_feats["away_hb_platoon_woba"]
    else:
        platoon_feats = pd.DataFrame()

    # Merge onto games
    result = games.copy()
    new_cols = []
    for feats_df in [bat_feats, pit_feats] + ([platoon_feats] if len(platoon_feats) > 0 else []):
        for col in feats_df.columns:
            if col != "game_id":
                new_cols.append(col)
        result = result.merge(feats_df, on="game_id", how="left")

    actual_cols = [c for c in new_cols if c in result.columns]
    print(f"    Hierarchical Bayes features added: {len(actual_cols)} columns")
    return result, actual_cols


def get_hierarchical_feature_columns(games: pd.DataFrame) -> list[str]:
    """Return hierarchical Bayes feature columns."""
    return [c for c in games.columns if "hb_" in c]
