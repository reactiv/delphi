"""Starting pitcher features for MLB game prediction.

The starting pitcher is the single most important pre-game signal in MLB.
Unlike NBA where lineup is uncertain, the SP is announced hours before
gametime and faces ~25 of ~35 batters.

This module:
1. Identifies the SP for each game from per-game stats (games_started)
2. Computes SP-specific rolling features (ERA, K-rate, WHIP, etc.)
3. Builds EWMA SP ratings from RE-based pitching values
4. Creates home_sp/away_sp/sp_diff features for the ensemble
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb import config


def identify_starting_pitchers(player_stats: pd.DataFrame,
                                games: pd.DataFrame) -> pd.DataFrame:
    """Identify the starting pitcher for each team in each game.

    Returns DataFrame with: game_id, home_sp_id, away_sp_id, plus
    SP stats for both.
    """
    # SP = player with games_started > 0 and pitching IP
    sp = player_stats[
        (player_stats["games_started"].notna()) &
        (player_stats["games_started"] > 0) &
        (player_stats["ip"].notna()) &
        (player_stats["ip"] > 0)
    ].copy()

    # Match to home/away via team_name
    sp = sp.merge(
        games[["game_id", "home_team_name", "away_team_name", "game_date", "season"]],
        on="game_id", how="inner"
    )

    sp["is_home"] = sp["team_name"] == sp["home_team_name"]
    sp["is_away"] = sp["team_name"] == sp["away_team_name"]

    # For each game, pick the SP with most IP per side (handles rare multi-start cases)
    home_sp = sp[sp["is_home"]].sort_values("ip", ascending=False).drop_duplicates("game_id", keep="first")
    away_sp = sp[sp["is_away"]].sort_values("ip", ascending=False).drop_duplicates("game_id", keep="first")

    home_sp = home_sp.rename(columns={"player_id": "home_sp_id"})
    away_sp = away_sp.rename(columns={"player_id": "away_sp_id"})

    # Build SP lookup
    sp_cols = ["ip", "er", "p_k", "p_bb", "p_hr", "p_hits", "pitch_count",
               "strikes", "batters_faced", "p_runs"]

    home_renamed = {c: f"home_sp_{c}" for c in sp_cols}
    away_renamed = {c: f"away_sp_{c}" for c in sp_cols}

    home_out = home_sp[["game_id", "home_sp_id"] + sp_cols].rename(columns=home_renamed)
    away_out = away_sp[["game_id", "away_sp_id"] + sp_cols].rename(columns=away_renamed)

    result = home_out.merge(away_out, on="game_id", how="outer")
    return result


def compute_sp_rolling_features(games: pd.DataFrame,
                                 player_stats: pd.DataFrame,
                                 window: int = 5,
                                 roster_assignments: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute rolling SP-specific features per game.

    For each SP appearance, compute EWMA of:
    - ERA proxy (ER / IP * 9)
    - K rate (K / BF)
    - BB rate (BB / BF)
    - HR rate (HR / BF)
    - WHIP proxy ((H + BB) / IP)
    - Pitch efficiency (pitches / IP)
    - Quality start rate (IP >= 6 and ER <= 3)

    Then look up the home/away SP's rolling stats entering each game.
    """
    # Get SP identity per game: from roster assignments if provided, else actual
    if roster_assignments is not None and len(roster_assignments) > 0:
        sp_proj = roster_assignments[roster_assignments["is_sp"] == 1].copy()
        home_sp = sp_proj[sp_proj["is_home"] == 1][["game_id", "player_id"]].rename(
            columns={"player_id": "home_sp_id"})
        away_sp = sp_proj[sp_proj["is_home"] == 0][["game_id", "player_id"]].rename(
            columns={"player_id": "away_sp_id"})
        sp_data = home_sp.merge(away_sp, on="game_id", how="outer")
    else:
        sp_data = identify_starting_pitchers(player_stats, games)
    result = games.copy()

    if len(sp_data) == 0:
        return result

    # Build per-start stats for all SPs (always from actual starts for EWMA history)
    sp_starts = player_stats[
        (player_stats["games_started"].notna()) &
        (player_stats["games_started"] > 0) &
        (player_stats["ip"].notna()) &
        (player_stats["ip"] > 0)
    ].copy()

    if "season" in sp_starts.columns:
        sp_starts = sp_starts.drop(columns=["season"])
    sp_starts = sp_starts.merge(
        games[["game_id", "game_date", "season"]].drop_duplicates(),
        on="game_id", how="inner"
    ).sort_values(["player_id", "game_date"])

    # Compute per-start metrics
    ip = sp_starts["ip"].clip(lower=0.1)
    bf = sp_starts["batters_faced"].fillna(0).clip(lower=1)

    sp_starts["sp_era_game"] = sp_starts["er"].fillna(0) / ip * 9
    sp_starts["sp_k_rate"] = sp_starts["p_k"].fillna(0) / bf
    sp_starts["sp_bb_rate"] = sp_starts["p_bb"].fillna(0) / bf
    sp_starts["sp_hr_rate"] = sp_starts["p_hr"].fillna(0) / bf
    sp_starts["sp_whip_game"] = (sp_starts["p_hits"].fillna(0) + sp_starts["p_bb"].fillna(0)) / ip
    sp_starts["sp_pitch_eff"] = sp_starts["pitch_count"].fillna(0) / ip
    sp_starts["sp_qs"] = ((sp_starts["ip"] >= 6) & (sp_starts["er"].fillna(99) <= 3)).astype(float)
    sp_starts["sp_ip"] = sp_starts["ip"]

    # FIP (Fielding Independent Pitching) — isolates what pitcher controls: K, BB, HR
    # FIP = (13×HR + 3×BB - 2×K) / IP + constant (~3.10)
    sp_starts["sp_fip_game"] = (
        13 * sp_starts["p_hr"].fillna(0)
        + 3 * sp_starts["p_bb"].fillna(0)
        - 2 * sp_starts["p_k"].fillna(0)
    ) / ip + 3.10

    # ERA-FIP gap: positive = ERA worse than FIP predicts (unlucky/bad defense, expect improvement)
    sp_starts["sp_era_fip_gap"] = sp_starts["sp_era_game"] - sp_starts["sp_fip_game"]

    # EWMA per pitcher (shifted by 1 to avoid leakage)
    alpha = 1 - np.exp(-np.log(2) / window)
    metrics = ["sp_era_game", "sp_k_rate", "sp_bb_rate", "sp_hr_rate",
               "sp_whip_game", "sp_pitch_eff", "sp_qs", "sp_ip",
               "sp_fip_game", "sp_era_fip_gap"]

    SEASON_REGRESS = 0.6  # consistent with player_ratings and other modules
    # League-mean priors for season regression (regress toward mean, not 0)
    METRIC_MEAN = {
        "sp_era_game": 4.50, "sp_k_rate": 0.22, "sp_bb_rate": 0.08,
        "sp_hr_rate": 0.03, "sp_whip_game": 1.30, "sp_pitch_eff": 16.0,
        "sp_qs": 0.30, "sp_ip": 5.5, "sp_fip_game": 4.20, "sp_era_fip_gap": 0.0,
    }
    sp_ewma = {}  # player_id -> {metric: ewma_value, game_id: ...}

    for pid, pdf in sp_starts.groupby("player_id"):
        if len(pdf) < 2:
            continue

        ewma_vals = {m: np.full(len(pdf), np.nan) for m in metrics}
        gids = pdf["game_id"].values
        szns = pdf["season"].values

        for m in metrics:
            vals = pdf[m].values
            for i in range(1, len(pdf)):
                if np.isnan(ewma_vals[m][i - 1]):
                    # First valid observation seeds the EWMA
                    ewma_vals[m][i] = vals[i - 1]
                else:
                    prior = ewma_vals[m][i - 1]
                    if szns[i] != szns[i - 1]:
                        mean = METRIC_MEAN.get(m, 0.0)
                        prior = mean + (prior - mean) * SEASON_REGRESS
                    ewma_vals[m][i] = alpha * vals[i - 1] + (1 - alpha) * prior

        for i in range(len(pdf)):
            key = (int(pid), int(gids[i]))
            sp_ewma[key] = {m: ewma_vals[m][i] for m in metrics}
            sp_ewma[key]["starts_count"] = i

    # Map SP rolling features to games
    sp_lookup = sp_data[["game_id", "home_sp_id", "away_sp_id"]].copy()

    for side, sp_col in [("home", "home_sp_id"), ("away", "away_sp_id")]:
        for m in metrics + ["starts_count"]:
            col_name = f"{side}_sp_ewma_{m}"
            vals = []
            for _, row in sp_lookup.iterrows():
                sp_id = row.get(sp_col)
                gid = row["game_id"]
                if pd.notna(sp_id):
                    key = (int(sp_id), int(gid))
                    ewma = sp_ewma.get(key, {})
                    vals.append(ewma.get(m, 0))
                else:
                    vals.append(0)
            sp_lookup[col_name] = vals

    # Merge onto games
    merge_cols = ["game_id", "home_sp_id", "away_sp_id"]
    merge_cols += [c for c in sp_lookup.columns if c.startswith(("home_sp_ewma_", "away_sp_ewma_"))]
    result = result.merge(sp_lookup[merge_cols], on="game_id", how="left")

    # Compute differentials
    for m in metrics + ["starts_count"]:
        h = f"home_sp_ewma_{m}"
        a = f"away_sp_ewma_{m}"
        if h in result.columns and a in result.columns:
            result[f"sp_diff_{m}"] = result[h].fillna(0) - result[a].fillna(0)

    return result


def compute_sp_velocity_features(games: pd.DataFrame,
                                   pitches: pd.DataFrame,
                                   player_stats: pd.DataFrame,
                                   halflife: int = 3,
                                   roster_assignments: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute SP fastball velocity trend features.

    A SP whose velocity drops 1+ mph from baseline is a leading indicator
    of fatigue, injury, or mechanical issues — shows up 1-2 starts before
    it appears in ERA or K-rate.

    Walk-forward safe: EWMA shifted by 1 start.
    """
    result = games.copy()

    if pitches is None or len(pitches) == 0:
        return result

    FASTBALL_TYPES = {"4-Seam Fastball", "Sinker", "Cutter", "Fastball"}

    # Filter to fastballs with valid velocity
    fb = pitches[
        pitches["pitch_type"].isin(FASTBALL_TYPES) &
        pitches["release_speed"].notna() &
        (pitches["release_speed"] > 60)  # filter bad data
    ].copy()

    if len(fb) == 0:
        return result

    # Per-pitcher per-game average fastball velocity
    velo_per_game = fb.groupby(["game_id", "pitcher_id"]).agg(
        avg_velo=("release_speed", "mean"),
        n_fb=("release_speed", "count"),
    ).reset_index()

    # Identify SPs: from roster assignments if provided, else actual
    if roster_assignments is not None and len(roster_assignments) > 0:
        sp_proj = roster_assignments[roster_assignments["is_sp"] == 1].copy()
        home_sp = sp_proj[sp_proj["is_home"] == 1][["game_id", "player_id"]].rename(
            columns={"player_id": "home_sp_id"})
        away_sp = sp_proj[sp_proj["is_home"] == 0][["game_id", "player_id"]].rename(
            columns={"player_id": "away_sp_id"})
        sp_data = home_sp.merge(away_sp, on="game_id", how="outer")
    else:
        sp_data = identify_starting_pitchers(player_stats, games)
    if len(sp_data) == 0:
        return result

    # Get all SP IDs from ACTUAL starts for EWMA history (need all pitchers
    # who ever started, not just those in sp_data which may be projected)
    actual_sp_data = identify_starting_pitchers(player_stats, games)
    all_sp_ids = set()
    all_sp_ids.update(actual_sp_data["home_sp_id"].dropna().astype(int).values)
    all_sp_ids.update(actual_sp_data["away_sp_id"].dropna().astype(int).values)
    # Also include any projected SPs not in actual history
    all_sp_ids.update(sp_data["home_sp_id"].dropna().astype(int).values)
    all_sp_ids.update(sp_data["away_sp_id"].dropna().astype(int).values)

    # Filter to SP fastball velo only
    sp_velo = velo_per_game[velo_per_game["pitcher_id"].isin(all_sp_ids)].copy()
    sp_velo = sp_velo.merge(
        games[["game_id", "game_date"]].drop_duplicates(), on="game_id"
    ).sort_values(["pitcher_id", "game_date"])

    # EWMA per SP (shifted by 1) + season baseline
    alpha = 1 - np.exp(-np.log(2) / halflife)
    sp_velo_ewma = {}  # (pitcher_id, game_id) -> {ewma_velo, velo_trend}

    for pid, pdf in sp_velo.groupby("pitcher_id"):
        if len(pdf) < 2:
            continue

        velos = pdf["avg_velo"].values
        gids = pdf["game_id"].values
        seasons = pdf.merge(games[["game_id", "season"]].drop_duplicates(), on="game_id")["season"].values

        ewma = np.zeros(len(pdf))
        season_sum = 0.0
        season_count = 0
        prev_season = None

        for i in range(len(pdf)):
            if prev_season is not None and seasons[i] != prev_season:
                season_sum = 0.0
                season_count = 0
            prev_season = seasons[i]

            # EWMA (shifted by 1)
            if i > 0:
                ewma[i] = alpha * velos[i - 1] + (1 - alpha) * ewma[i - 1]
            else:
                ewma[i] = 0

            # Season baseline (from starts before this one)
            season_avg = season_sum / max(season_count, 1) if season_count > 0 else 0

            sp_velo_ewma[(int(pid), int(gids[i]))] = {
                "ewma_velo": ewma[i],
                "season_avg_velo": season_avg,
                "velo_trend": ewma[i] - season_avg if ewma[i] > 0 and season_avg > 0 else 0,
            }

            season_sum += velos[i]
            season_count += 1

    # Map to games via SP identity
    sp_lookup = sp_data[["game_id", "home_sp_id", "away_sp_id"]].copy()

    for side, sp_col in [("home", "home_sp_id"), ("away", "away_sp_id")]:
        for metric in ["ewma_velo", "velo_trend"]:
            col_name = f"{side}_sp_{metric}"
            vals = []
            for _, row in sp_lookup.iterrows():
                sp_id = row.get(sp_col)
                gid = row["game_id"]
                if pd.notna(sp_id):
                    data = sp_velo_ewma.get((int(sp_id), int(gid)), {})
                    vals.append(data.get(metric, 0))
                else:
                    vals.append(0)
            sp_lookup[col_name] = vals

    velo_cols = [c for c in sp_lookup.columns if c.endswith(("_ewma_velo", "_velo_trend"))]
    result = result.merge(sp_lookup[["game_id"] + velo_cols], on="game_id", how="left")

    # Differentials
    result["sp_diff_velo"] = result["home_sp_ewma_velo"].fillna(0) - result["away_sp_ewma_velo"].fillna(0)
    result["sp_diff_velo_trend"] = result["home_sp_velo_trend"].fillna(0) - result["away_sp_velo_trend"].fillna(0)

    return result


def get_sp_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return SP feature column names."""
    return [c for c in df.columns
            if c.startswith(("home_sp_ewma_", "away_sp_ewma_", "sp_diff_",
                            "home_sp_velo", "away_sp_velo"))]
