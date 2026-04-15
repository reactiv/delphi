"""Player ratings: EWMA of run values → team strength features.

MLB port of vaep/player_ratings.py with key adaptations:
- Separate batter and pitcher ratings (different halflifes)
- Starters vs relievers get different smoothing
- Per-PA normalization for batters, per-BF for pitchers
- Starting pitcher identity is known pre-game (major advantage over NBA)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb import config


def compute_player_ratings(player_game_rv: pd.DataFrame,
                            game_dates: pd.DataFrame | None = None,
                            ) -> pd.DataFrame:
    """Compute rolling player ratings from per-game run values.

    player_game_rv must have: game_id, player_id, season, batting_rv, pitching_rv,
                              batting_pa, batters_faced, is_pitcher

    Returns DataFrame with one row per (game_id, player_id) representing the
    player's rating *entering* that game (no leakage).
    """
    if game_dates is not None:
        date_cols = ["game_id", "game_date"] + (["season"] if "season" in game_dates.columns else [])
        rv = player_game_rv.merge(game_dates[date_cols], on="game_id")
        rv = rv.sort_values(["player_id", "game_date"])
    else:
        rv = player_game_rv.sort_values(["player_id", "game_id"])

    # EWMA alphas
    alpha_bat = 1 - np.exp(-np.log(2) / config.EWMA_HALFLIFE_BATTER)
    alpha_sp = 1 - np.exp(-np.log(2) / config.EWMA_HALFLIFE_SP)
    alpha_rp = 1 - np.exp(-np.log(2) / config.EWMA_HALFLIFE_RP)

    rating_records = []

    for pid, pdf in rv.groupby("player_id"):
        if len(pdf) < 2:
            continue

        gids = pdf["game_id"].values
        seasons = pdf["season"].values

        # Batting: per-PA normalized
        bat_rv = pdf["batting_rv"].values
        bat_pa = pdf["batting_pa"].values.clip(min=1)
        bat_rate = bat_rv / bat_pa

        # Pitching: per-BF normalized
        pitch_rv = pdf["pitching_rv"].values
        bf = pdf["batters_faced"].values.clip(min=1)
        pitch_rate = pitch_rv / bf

        # Determine if primarily a pitcher (for halflife selection)
        is_pitcher = pdf["is_pitcher"].values
        # Use longer halflife for starters (games_started proxy)
        is_starter = pdf["batters_faced"].values >= 15  # ~5 IP minimum

        # EWMA for batting (same halflife for all batters)
        ewma_bat = np.zeros(len(pdf))
        ewma_pitch = np.zeros(len(pdf))
        SEASON_REGRESS = 0.6  # regress 40% toward mean at season boundary

        for i in range(1, len(pdf)):
            # Start from previous value; regress at season boundary
            prior_bat = ewma_bat[i - 1]
            prior_pitch = ewma_pitch[i - 1]
            if seasons[i] != seasons[i - 1]:
                prior_bat *= SEASON_REGRESS
                prior_pitch *= SEASON_REGRESS

            # Batting EWMA — PA-volume-weighted alpha
            # A 5-PA game gets ~full alpha; a 1-PA pinch hit gets ~1/4 alpha
            n_pa = pdf["batting_pa"].values[i - 1]
            if n_pa > 0:
                pa_weight = min(n_pa / 4.0, 1.0)  # normalize: 4 PA = full weight
                alpha_adj = alpha_bat * pa_weight
                ewma_bat[i] = alpha_adj * bat_rate[i - 1] + (1 - alpha_adj) * prior_bat
            else:
                ewma_bat[i] = prior_bat

            # Pitching EWMA — BF-volume-weighted alpha
            n_bf = pdf["batters_faced"].values[i - 1]
            if n_bf > 0:
                alpha_p = alpha_sp if is_starter[i - 1] else alpha_rp
                bf_weight = min(n_bf / 15.0, 1.0)  # normalize: 15 BF = full weight
                alpha_adj_p = alpha_p * bf_weight
                ewma_pitch[i] = alpha_adj_p * pitch_rate[i - 1] + (1 - alpha_adj_p) * prior_pitch
            else:
                ewma_pitch[i] = prior_pitch

        for i in range(len(pdf)):
            rating_records.append({
                "game_id": gids[i],
                "player_id": pid,
                "season": seasons[i],
                "batting_rating": ewma_bat[i],
                "pitching_rating": ewma_pitch[i],
                "total_rating": ewma_bat[i] + ewma_pitch[i],
                "is_pitcher": int(is_pitcher[i]),
                "games_played": i,
            })

    return pd.DataFrame(rating_records)


def compute_statcast_ratings(pitches: pd.DataFrame,
                              game_dates: pd.DataFrame | None = None,
                              ) -> pd.DataFrame:
    """Compute rolling Statcast quality metrics per player per game.

    For batters: avg exit velocity, barrel rate, hard hit rate
    For pitchers: avg velo, whiff rate, chase rate

    These capture underlying skill better than outcome-based run values.
    """
    if pitches is None or len(pitches) == 0:
        return pd.DataFrame()

    # Only pitches with batted ball data
    batted = pitches[pitches["exit_velocity"].notna()].copy()

    # Batter Statcast aggregates per game
    batter_stats = batted.groupby(["game_id", "batter_id"]).agg(
        avg_exit_velo=("exit_velocity", "mean"),
        max_exit_velo=("exit_velocity", "max"),
        avg_launch_angle=("launch_angle", "mean"),
        barrel_count=("is_barrel", "sum"),
        batted_balls=("exit_velocity", "count"),
    ).reset_index()
    batter_stats["barrel_rate"] = batter_stats["barrel_count"] / batter_stats["batted_balls"].clip(lower=1)
    batter_stats["hard_hit_rate"] = batted.groupby(["game_id", "batter_id"]).apply(
        lambda x: (x["exit_velocity"] >= 95).mean()
    ).reset_index(drop=True) if len(batted) > 0 else 0

    # Pitcher Statcast aggregates per game
    pitcher_stats = pitches.groupby(["game_id", "pitcher_id"]).agg(
        avg_pitch_velo=("release_speed", "mean"),
        avg_spin_rate=("spin_rate", "mean"),
        total_pitches=("pitch_number", "count"),
    ).reset_index()

    # Whiff rate: swinging strikes / total pitches
    swinging_strikes = pitches[pitches["pitch_call"] == "S"].groupby(
        ["game_id", "pitcher_id"]
    ).size().reset_index(name="whiffs")

    pitcher_stats = pitcher_stats.merge(swinging_strikes, on=["game_id", "pitcher_id"], how="left")
    pitcher_stats["whiffs"] = pitcher_stats["whiffs"].fillna(0)
    pitcher_stats["whiff_rate"] = pitcher_stats["whiffs"] / pitcher_stats["total_pitches"].clip(lower=1)

    # EWMA smoothing for Statcast metrics
    alpha = 1 - np.exp(-np.log(2) / 10)  # halflife=10 games

    # Sort by game date if available
    if game_dates is not None:
        batter_stats = batter_stats.merge(game_dates[["game_id", "game_date"]], on="game_id")
        batter_stats = batter_stats.sort_values(["batter_id", "game_date"])
        pitcher_stats = pitcher_stats.merge(game_dates[["game_id", "game_date"]], on="game_id")
        pitcher_stats = pitcher_stats.sort_values(["pitcher_id", "game_date"])

    # Apply EWMA to batter stats
    batter_records = []
    for pid, pdf in batter_stats.groupby("batter_id"):
        if len(pdf) < 2:
            continue
        ewma_ev = np.zeros(len(pdf))
        ewma_barrel = np.zeros(len(pdf))
        for i in range(1, len(pdf)):
            ewma_ev[i] = alpha * pdf["avg_exit_velo"].values[i - 1] + (1 - alpha) * ewma_ev[i - 1]
            ewma_barrel[i] = alpha * pdf["barrel_rate"].values[i - 1] + (1 - alpha) * ewma_barrel[i - 1]
        for i in range(len(pdf)):
            batter_records.append({
                "game_id": pdf["game_id"].values[i],
                "player_id": pid,
                "sc_exit_velo": ewma_ev[i],
                "sc_barrel_rate": ewma_barrel[i],
            })

    # Apply EWMA to pitcher stats
    pitcher_records = []
    for pid, pdf in pitcher_stats.groupby("pitcher_id"):
        if len(pdf) < 2:
            continue
        ewma_velo = np.zeros(len(pdf))
        ewma_whiff = np.zeros(len(pdf))
        ewma_spin = np.zeros(len(pdf))
        for i in range(1, len(pdf)):
            ewma_velo[i] = alpha * pdf["avg_pitch_velo"].values[i - 1] + (1 - alpha) * ewma_velo[i - 1]
            ewma_whiff[i] = alpha * pdf["whiff_rate"].values[i - 1] + (1 - alpha) * ewma_whiff[i - 1]
            ewma_spin[i] = alpha * pdf["avg_spin_rate"].values[i - 1] + (1 - alpha) * ewma_spin[i - 1]
        for i in range(len(pdf)):
            pitcher_records.append({
                "game_id": pdf["game_id"].values[i],
                "player_id": pid,
                "sc_pitch_velo": ewma_velo[i],
                "sc_whiff_rate": ewma_whiff[i],
                "sc_spin_rate": ewma_spin[i],
            })

    batter_sc = pd.DataFrame(batter_records) if batter_records else pd.DataFrame()
    pitcher_sc = pd.DataFrame(pitcher_records) if pitcher_records else pd.DataFrame()

    if len(batter_sc) > 0 and len(pitcher_sc) > 0:
        return pd.concat([batter_sc, pitcher_sc], ignore_index=True)
    elif len(batter_sc) > 0:
        return batter_sc
    elif len(pitcher_sc) > 0:
        return pitcher_sc
    return pd.DataFrame()


def build_action_share_predictions(pa: pd.DataFrame,
                                    games: pd.DataFrame,
                                    halflife: int = 5) -> dict[int, dict[int, float]]:
    """Build predicted PA share per batter per game via EWMA.

    MLB analogue of src/action_share.py. Used to weight player ratings
    when aggregating to team-level features.
    """
    # Compute actual PA share per batter per game
    batter_pa = pa[pa["batter_id"] > 0].groupby(
        ["game_id", "batter_id"]
    ).size().reset_index(name="pa_count")

    # We need team assignment — infer from batting side
    # For now, use team_id if available, or derive from game data
    team_total = batter_pa.groupby("game_id")["pa_count"].transform("sum")
    batter_pa["pa_share"] = batter_pa["pa_count"] / team_total

    # Sort by game date
    game_order = games.sort_values("game_date")["game_id"].tolist()
    gid_to_order = {gid: i for i, gid in enumerate(game_order)}
    batter_pa["_order"] = batter_pa["game_id"].map(gid_to_order)
    batter_pa = batter_pa.dropna(subset=["_order"]).sort_values(["batter_id", "_order"])

    alpha = 1 - np.exp(-np.log(2) / halflife)
    predictions: dict[int, dict[int, float]] = {}

    for pid, pdf in batter_pa.groupby("batter_id"):
        shares = pdf["pa_share"].values
        gids = pdf["game_id"].values
        preds = {}
        ewma = 0.0
        for i in range(len(shares)):
            preds[int(gids[i])] = ewma
            ewma = alpha * shares[i] + (1 - alpha) * ewma
        predictions[int(pid)] = preds

    return predictions
