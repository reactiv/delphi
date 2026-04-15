"""xwOBA model: expected weighted on-base average from batted ball physics.

Trains XGBoost on exit_velocity + launch_angle (+ bat_speed when available)
to predict the run-weighted value of each batted ball. This is the "per-ball
expected value" layer of the SOTA analytics stack.

Unlike the API-provided expected_batting_average (xBA) which only predicts
hit vs out, xwOBA weights outcomes by their run value (HR worth more than single).

Walk-forward safe: model trained only on pre-test-season data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from mlb import config
from mlb.statcast_features import (
    _ewma_smooth, _get_starting_lineup, _get_starting_pitchers,
    _aggregate_batters_to_team, _aggregate_sp_to_team,
    SEASON_REGRESS,
)


# ── wOBA linear weights (standard 2019-2024 scale) ──

WOBA_WEIGHTS = {
    "Walk": 0.69, "Intentional Walk": 0.69,
    "Hit By Pitch": 0.72,
    "Single": 0.88, "Field Error": 0.88,
    "Double": 1.24,
    "Triple": 1.56,
    "Home Run": 2.01,
    # Outs
    "Groundout": 0.0, "Flyout": 0.0, "Lineout": 0.0, "Pop Out": 0.0,
    "Forceout": 0.0, "GIDP": -0.36, "Double Play": -0.36,
    "Sac Fly": 0.0, "Sac Bunt": 0.0,
    "Fielders Choice": 0.0, "Fielders Choice Out": 0.0,
    "Strikeout": 0.0,  # shouldn't appear in batted balls but just in case
}

# Features for xwOBA model
XWOBA_FEATURES_CORE = ["exit_velocity", "launch_angle"]
XWOBA_FEATURES_EXTENDED = ["exit_velocity", "launch_angle", "bat_speed"]


def _map_pa_to_woba(result: pd.Series) -> pd.Series:
    """Map PA result strings to wOBA values."""
    return result.map(WOBA_WEIGHTS).fillna(0.0)


def prepare_xwoba_data(pitches: pd.DataFrame,
                        pa: pd.DataFrame) -> pd.DataFrame:
    """Build training data: batted balls with wOBA outcome labels.

    Returns DataFrame with exit_velocity, launch_angle, bat_speed,
    and woba_value for each batted ball event.
    """
    # Filter to batted balls (have exit velocity)
    bb = pitches[pitches["exit_velocity"].notna()].copy()
    if len(bb) == 0:
        return pd.DataFrame()

    # Join PA result
    bb = bb.merge(
        pa[["game_id", "pa_number", "result"]],
        on=["game_id", "pa_number"], how="left"
    )

    # Map to wOBA value
    bb["woba_value"] = _map_pa_to_woba(bb["result"])

    # Keep rows with valid features
    bb = bb[bb["launch_angle"].notna()].copy()

    return bb


def train_xwoba_model(pitches: pd.DataFrame,
                       pa: pd.DataFrame,
                       train_game_ids: set) -> tuple[xgb.XGBRegressor | None, list[str]]:
    """Train xwOBA XGBoost model on batted ball physics.

    Returns (model, feature_list) or (None, []) if insufficient data.
    """
    train_pitches = pitches[pitches["game_id"].isin(train_game_ids)]
    train_pa = pa[pa["game_id"].isin(train_game_ids)]

    data = prepare_xwoba_data(train_pitches, train_pa)
    if len(data) < 1000:
        print(f"    xwOBA training: only {len(data)} batted balls — skipping")
        return None, []

    # Choose features based on availability
    bat_speed_avail = data["bat_speed"].notna().mean()
    if bat_speed_avail > 0.2:
        features = XWOBA_FEATURES_EXTENDED
        # Fill missing bat_speed with median for rows that have it
        data["bat_speed"] = data["bat_speed"].fillna(data["bat_speed"].median())
    else:
        features = XWOBA_FEATURES_CORE

    X = data[features].values
    y = data["woba_value"].values

    # Drop rows with NaN
    valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    X, y = X[valid], y[valid]

    if len(X) < 1000:
        return None, []

    print(f"    Training xwOBA on {len(X):,} batted balls ({len(features)} features)...")

    model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X, y)
    model._xwoba_features = features
    return model, features


def score_xwoba(pitches: pd.DataFrame,
                pa: pd.DataFrame,
                model: xgb.XGBRegressor) -> pd.DataFrame:
    """Score all batted balls with xwOBA model.

    Returns DataFrame with (game_id, batter_id, pitcher_id, xwoba, actual_woba).
    """
    data = prepare_xwoba_data(pitches, pa)
    if len(data) == 0 or model is None:
        return pd.DataFrame()

    features = model._xwoba_features

    # Fill bat_speed if needed
    if "bat_speed" in features:
        data["bat_speed"] = data["bat_speed"].fillna(data["bat_speed"].median())

    X = data[features].values
    valid = ~np.isnan(X).any(axis=1)
    xwoba = np.full(len(X), np.nan)
    if valid.sum() > 0:
        xwoba[valid] = model.predict(X[valid]).clip(0, 2.5)

    data = data.copy()
    data["xwoba"] = xwoba

    return data[["game_id", "season", "batter_id", "pitcher_id",
                  "xwoba", "woba_value"]].copy()


# ── Aggregate to player-game level ──

def _aggregate_to_player_game(scored: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate batted-ball xwOBA to batter-game and pitcher-game level."""
    batter_game = scored.groupby(["game_id", "batter_id"]).agg(
        xwoba_mean=("xwoba", "mean"),
        xwoba_max=("xwoba", "max"),
        actual_woba_mean=("woba_value", "mean"),
        n_batted_balls=("xwoba", "count"),
    ).reset_index()

    pitcher_game = scored.groupby(["game_id", "pitcher_id"]).agg(
        xwoba_against_mean=("xwoba", "mean"),
        actual_woba_against=("woba_value", "mean"),
        n_batted_balls_against=("xwoba", "count"),
    ).reset_index()

    return batter_game, pitcher_game


# ── EWMA + team aggregation ──

BATTER_XWOBA_METRICS = ["xwoba_mean"]
PITCHER_XWOBA_METRICS = ["xwoba_against_mean"]

HALFLIFE_XWOBA = 15  # games — batted ball quality is process-like

# Register halflifes for EWMA
_METRIC_HALFLIFE = {
    "xwoba_mean": HALFLIFE_XWOBA,
    "xwoba_against_mean": HALFLIFE_XWOBA,
}


def _ewma_smooth_xwoba(player_game_stats: pd.DataFrame,
                         player_col: str,
                         metrics: list[str],
                         game_dates: pd.DataFrame) -> pd.DataFrame:
    """EWMA smooth xwOBA metrics. Same logic as statcast_features._ewma_smooth."""
    df = player_game_stats.merge(game_dates[["game_id", "game_date", "season"]],
                                  on="game_id", how="left")
    df = df.sort_values([player_col, "game_date"])

    league_means = {}
    for m in metrics:
        vals = df[m].dropna()
        league_means[m] = vals.mean() if len(vals) > 0 else 0.0

    records = []
    for pid, pdf in df.groupby(player_col):
        if len(pdf) < 2:
            continue

        gids = pdf["game_id"].values
        seasons = pdf["season"].values
        n = len(pdf)

        ewma_raw = {m: np.full(n, np.nan) for m in metrics}

        for m in metrics:
            halflife = _METRIC_HALFLIFE.get(m, HALFLIFE_XWOBA)
            alpha = 1 - np.exp(-np.log(2) / halflife)
            mean = league_means[m]

            for i in range(n):
                val = pdf[m].values[i]
                if i == 0:
                    ewma_raw[m][i] = val if not np.isnan(val) else np.nan
                elif seasons[i] != seasons[i - 1]:
                    prev = ewma_raw[m][i - 1]
                    regressed = mean + (prev - mean) * SEASON_REGRESS if not np.isnan(prev) else mean
                    if not np.isnan(val):
                        ewma_raw[m][i] = alpha * val + (1 - alpha) * regressed
                    else:
                        ewma_raw[m][i] = regressed
                else:
                    if np.isnan(val):
                        ewma_raw[m][i] = ewma_raw[m][i - 1]
                    elif np.isnan(ewma_raw[m][i - 1]):
                        ewma_raw[m][i] = val
                    else:
                        ewma_raw[m][i] = alpha * val + (1 - alpha) * ewma_raw[m][i - 1]

        # Shift by 1: entering[i] = ewma[i-1]
        for i in range(n):
            rec = {"game_id": gids[i], player_col: pid}
            for m in metrics:
                rec[f"xw_{m}"] = ewma_raw[m][i - 1] if i > 0 else np.nan
            records.append(rec)

    return pd.DataFrame(records)


# ── Public API ──

def compute_xwoba_features(games: pd.DataFrame,
                            pitches: pd.DataFrame,
                            pa: pd.DataFrame,
                            test_season: int,
                            projected: pd.DataFrame | None = None,
                            ) -> tuple[pd.DataFrame, list[str]]:
    """Full xwOBA pipeline: train → score → EWMA → team features.

    Walk-forward safe: model trained on seasons < test_season.
    """
    if pitches is None or len(pitches) == 0:
        return games, []

    train_gids = set(games[games["season"] < test_season]["game_id"])

    print(f"    Training xwOBA model (seasons < {test_season})...")
    model, features = train_xwoba_model(pitches, pa, train_gids)
    if model is None:
        print("    xwOBA model training failed — skipping")
        return games, []

    print(f"    Scoring batted balls with xwOBA...")
    scored = score_xwoba(pitches, pa, model)
    if len(scored) == 0:
        return games, []

    # Aggregate to player-game
    batter_game, pitcher_game = _aggregate_to_player_game(scored)

    # EWMA smooth
    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    print(f"    EWMA smoothing xwOBA ratings...")
    batter_ewma = _ewma_smooth_xwoba(batter_game, "batter_id",
                                       BATTER_XWOBA_METRICS, game_dates)
    pitcher_ewma = _ewma_smooth_xwoba(pitcher_game, "pitcher_id",
                                        PITCHER_XWOBA_METRICS, game_dates)

    # Use projected rosters (leakage-free)
    if projected is not None and len(projected) > 0:
        starting_lineup = projected[projected["is_sp"] == 0][
            ["game_id", "player_id", "is_home"]].rename(columns={"player_id": "batter_id"})
        starting_pitchers = projected[projected["is_sp"] == 1][
            ["game_id", "player_id", "is_home"]].rename(columns={"player_id": "pitcher_id"})
    else:
        starting_lineup = _get_starting_lineup(pa)
        starting_pitchers = _get_starting_pitchers(pa)

    # _aggregate_batters_to_team expects columns prefixed with "sc_"
    # Rename xw_ to sc_ for compatibility with the shared helper
    batter_ewma_compat = batter_ewma.rename(
        columns={f"xw_{m}": f"sc_{m}" for m in BATTER_XWOBA_METRICS}
    )
    pitcher_ewma_compat = pitcher_ewma.rename(
        columns={f"xw_{m}": f"sc_{m}" for m in PITCHER_XWOBA_METRICS}
    )

    # Aggregate batters to team level
    bat_team = _aggregate_batters_to_team(batter_ewma_compat, starting_lineup,
                                           BATTER_XWOBA_METRICS, "xw_bat")
    # Aggregate SP to team level
    pit_team = _aggregate_sp_to_team(pitcher_ewma_compat, starting_pitchers,
                                      PITCHER_XWOBA_METRICS, "xw_pit")

    # Rename columns to be cleaner
    rename_map = {
        "home_xw_bat_xwoba_mean": "home_xwoba",
        "away_xw_bat_xwoba_mean": "away_xwoba",
        "xw_bat_xwoba_mean_diff": "xwoba_diff",
        "home_xw_pit_xwoba_against_mean": "home_xwoba_against",
        "away_xw_pit_xwoba_against_mean": "away_xwoba_against",
        "xw_pit_xwoba_against_mean_diff": "xwoba_against_diff",
    }

    # Merge onto games
    result = games.copy()
    new_cols = []

    if len(bat_team) > 0:
        bat_team = bat_team.rename(columns=rename_map)
        for col in bat_team.columns:
            if col != "game_id":
                new_cols.append(col)
        result = result.merge(bat_team, on="game_id", how="left")

    if len(pit_team) > 0:
        pit_team = pit_team.rename(columns=rename_map)
        for col in pit_team.columns:
            if col != "game_id" and col not in new_cols:
                new_cols.append(col)
        result = result.merge(pit_team, on="game_id", how="left")

    print(f"    xwOBA features added: {len(new_cols)} columns")
    return result, new_cols


def get_xwoba_feature_columns(games: pd.DataFrame) -> list[str]:
    """Return xwOBA feature columns present in games."""
    return [c for c in games.columns if "xwoba" in c.lower()]


# ── Diagnostics ──

def run_diagnostics(pitches: pd.DataFrame, pa: pd.DataFrame,
                     games: pd.DataFrame) -> dict:
    """Run diagnostic checks on xwOBA model.

    Returns dict of diagnostic results for validation.
    """
    print("\n" + "=" * 60)
    print("xwOBA MODEL DIAGNOSTICS")
    print("=" * 60)

    # Train on all available data for diagnostics
    all_gids = set(games["game_id"])
    model, features = train_xwoba_model(pitches, pa, all_gids)
    if model is None:
        print("  Model training failed!")
        return {}

    scored = score_xwoba(pitches, pa, model)
    if len(scored) == 0:
        print("  Scoring failed!")
        return {}

    results = {}

    # 1. Compare with API xBA
    bb = pitches[pitches["exit_velocity"].notna()].copy()
    bb = bb.merge(pa[["game_id", "pa_number", "result"]], on=["game_id", "pa_number"], how="left")
    bb["woba_value"] = _map_pa_to_woba(bb["result"])

    # Score with model
    if "bat_speed" in features:
        bb["bat_speed"] = bb["bat_speed"].fillna(bb["bat_speed"].median())
    X = bb[features].values
    valid_mask = ~np.isnan(X).any(axis=1) & bb["expected_batting_average"].notna()
    if valid_mask.sum() > 1000:
        xwoba_pred = model.predict(X[valid_mask]).clip(0, 2.5)
        xba_api = bb.loc[valid_mask, "expected_batting_average"].values

        corr = np.corrcoef(xwoba_pred, xba_api)[0, 1]
        results["xwoba_vs_xba_corr"] = corr
        print(f"\n  1. xwOBA vs API xBA correlation: r={corr:.3f}")
        print(f"     (Both use EV+LA; ours predicts run value, API predicts hit prob)")

    # 2. Top batters by xwOBA
    batter_agg = scored.groupby("batter_id").agg(
        xwoba=("xwoba", "mean"),
        actual_woba=("woba_value", "mean"),
        n_bb=("xwoba", "count"),
    ).reset_index()
    # Minimum 200 batted balls
    qualified = batter_agg[batter_agg["n_bb"] >= 200].sort_values("xwoba", ascending=False)

    print(f"\n  2. Top 15 batters by xwOBA (min 200 batted balls):")
    print(f"     {'Batter ID':>12s}  {'xwOBA':>6s}  {'Actual wOBA':>11s}  {'N_BB':>5s}  {'Diff':>6s}")
    for _, row in qualified.head(15).iterrows():
        diff = row["actual_woba"] - row["xwoba"]
        luck = "lucky" if diff > 0.02 else ("unlucky" if diff < -0.02 else "")
        print(f"     {int(row['batter_id']):>12d}  {row['xwoba']:.3f}  {row['actual_woba']:.3f}"
              f"       {int(row['n_bb']):>5d}  {diff:+.3f}  {luck}")

    results["top_batters"] = qualified.head(15)["batter_id"].tolist()

    # 3. Top pitchers by xwOBA-against (lowest = best)
    pitcher_agg = scored.groupby("pitcher_id").agg(
        xwoba_against=("xwoba", "mean"),
        actual_woba_against=("woba_value", "mean"),
        n_bb=("xwoba", "count"),
    ).reset_index()
    qualified_p = pitcher_agg[pitcher_agg["n_bb"] >= 200].sort_values("xwoba_against")

    print(f"\n  3. Top 15 pitchers by xwOBA-against (min 200 BB, lowest = best):")
    print(f"     {'Pitcher ID':>12s}  {'xwOBA-ag':>8s}  {'Actual':>8s}  {'N_BB':>5s}")
    for _, row in qualified_p.head(15).iterrows():
        print(f"     {int(row['pitcher_id']):>12d}  {row['xwoba_against']:.3f}"
              f"     {row['actual_woba_against']:.3f}     {int(row['n_bb']):>5d}")

    # 4. Year-to-year stability comparison
    if scored["season"].nunique() >= 2:
        seasons = sorted(scored["season"].unique())
        r2_xwoba_list = []
        r2_woba_list = []

        for i in range(len(seasons) - 1):
            s1, s2 = seasons[i], seasons[i + 1]
            b1 = scored[scored["season"] == s1].groupby("batter_id")["xwoba"].mean()
            b2 = scored[scored["season"] == s2].groupby("batter_id")["xwoba"].mean()
            common = b1.index.intersection(b2.index)
            if len(common) > 30:
                r2_xwoba_list.append(np.corrcoef(b1[common], b2[common])[0, 1] ** 2)

            w1 = scored[scored["season"] == s1].groupby("batter_id")["woba_value"].mean()
            w2 = scored[scored["season"] == s2].groupby("batter_id")["woba_value"].mean()
            common_w = w1.index.intersection(w2.index)
            if len(common_w) > 30:
                r2_woba_list.append(np.corrcoef(w1[common_w], w2[common_w])[0, 1] ** 2)

        if r2_xwoba_list and r2_woba_list:
            r2_xwoba = np.mean(r2_xwoba_list)
            r2_woba = np.mean(r2_woba_list)
            results["yoy_r2_xwoba"] = r2_xwoba
            results["yoy_r2_woba"] = r2_woba
            print(f"\n  4. Year-to-year stability (batter-level R²):")
            print(f"     xwOBA:        R² = {r2_xwoba:.3f}")
            print(f"     Actual wOBA:  R² = {r2_woba:.3f}")
            print(f"     xwOBA {'MORE' if r2_xwoba > r2_woba else 'LESS'} stable "
                  f"({'✓ PASS' if r2_xwoba > r2_woba else '✗ FAIL'})")

    # 5. Feature importance
    print(f"\n  5. Feature importances:")
    for feat, imp in zip(features, model.feature_importances_):
        print(f"     {feat:>20s}: {imp:.3f}")

    # 6. Model R² on training data
    data = prepare_xwoba_data(pitches, pa)
    if "bat_speed" in features:
        data["bat_speed"] = data["bat_speed"].fillna(data["bat_speed"].median())
    X_all = data[features].values
    y_all = data["woba_value"].values
    valid_all = ~np.isnan(X_all).any(axis=1) & ~np.isnan(y_all)
    if valid_all.sum() > 0:
        pred = model.predict(X_all[valid_all])
        ss_res = np.sum((y_all[valid_all] - pred) ** 2)
        ss_tot = np.sum((y_all[valid_all] - y_all[valid_all].mean()) ** 2)
        r2 = 1 - ss_res / ss_tot
        results["train_r2"] = r2
        print(f"\n  6. Training R²: {r2:.4f}")
        print(f"     (Low R² is expected — single batted ball outcomes are noisy)")
        print(f"     (Value comes from aggregation over many batted balls)")

    print("\n" + "=" * 60)
    return results
