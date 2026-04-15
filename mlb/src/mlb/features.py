"""Rolling box score and Statcast features for MLB game prediction.

MLB port of src/features.py. Computes rolling team-level statistics
over multiple windows, plus MLB-specific Statcast aggregates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb import config


# Rolling windows (in games)
WINDOWS = [5, 10, 20, 40]

# Team batting stats to roll
BATTING_STATS = [
    "home_runs", "home_hits", "away_runs", "away_hits",
]

# Per-game team stats derived from player stats
TEAM_BATTING_COLS = [
    "runs", "hits", "doubles", "triples", "hr", "bb", "k", "at_bats",
    "total_bases", "plate_appearances",
    "stolen_bases", "gidp",
    "fly_outs", "ground_outs",
]

TEAM_PITCHING_COLS = [
    "p_hits", "p_runs", "er", "p_bb", "p_k", "p_hr",
    "pitch_count", "strikes", "batters_faced",
    "wild_pitches",
]


def compute_team_game_stats(player_stats: pd.DataFrame,
                             games: pd.DataFrame) -> pd.DataFrame:
    """Aggregate player-game stats to team-game stats.

    Returns one row per (game_id, team_name) with batting and pitching totals.
    """
    # Sum player stats by team per game
    team_bat = player_stats.groupby(["game_id", "team_name"]).agg(
        **{c: (c, "sum") for c in TEAM_BATTING_COLS if c in player_stats.columns}
    ).reset_index()

    team_pitch = player_stats.groupby(["game_id", "team_name"]).agg(
        **{c: (c, "sum") for c in TEAM_PITCHING_COLS if c in player_stats.columns}
    ).reset_index()

    team = team_bat.merge(team_pitch, on=["game_id", "team_name"], how="outer",
                           suffixes=("", "_pitch"))

    # Derived rates
    if "at_bats" in team.columns and "hits" in team.columns:
        team["avg"] = team["hits"] / team["at_bats"].clip(lower=1)
    if "plate_appearances" in team.columns:
        pa = team["plate_appearances"].clip(lower=1)
        if "hits" in team.columns and "bb" in team.columns:
            team["obp"] = (team["hits"] + team["bb"]) / pa
        if "total_bases" in team.columns and "at_bats" in team.columns:
            team["slg"] = team["total_bases"] / team["at_bats"].clip(lower=1)
        if "k" in team.columns:
            team["k_rate"] = team["k"] / pa
        if "bb" in team.columns:
            team["bb_rate"] = team["bb"] / pa
        if "hr" in team.columns:
            team["iso"] = team["slg"] - team["avg"] if "slg" in team.columns and "avg" in team.columns else 0

    # wOBA (weighted on-base average — proper run-value weighting of outcomes)
    if all(c in team.columns for c in ["hits", "doubles", "triples", "hr", "bb", "plate_appearances"]):
        singles = (team["hits"] - team["doubles"].fillna(0) - team["triples"].fillna(0) - team["hr"]).clip(lower=0)
        team["woba"] = (
            0.69 * team["bb"].fillna(0)
            + 0.88 * singles
            + 1.24 * team["doubles"].fillna(0)
            + 1.56 * team["triples"].fillna(0)
            + 2.07 * team["hr"].fillna(0)
        ) / pa

    # Pitching rates
    if "batters_faced" in team.columns:
        bf = team["batters_faced"].clip(lower=1)
        if "p_k" in team.columns:
            team["p_k_rate"] = team["p_k"] / bf
        if "p_bb" in team.columns:
            team["p_bb_rate"] = team["p_bb"] / bf
        if "p_hr" in team.columns:
            team["p_hr_rate"] = team["p_hr"] / bf
        if "pitch_count" in team.columns and "strikes" in team.columns:
            team["strike_pct"] = team["strikes"] / team["pitch_count"].clip(lower=1)

    # Team FIP (fielding-independent pitching)
    if all(c in team.columns for c in ["p_hr", "p_bb", "p_k"]) and "batters_faced" in team.columns:
        ip_approx = (team["batters_faced"] - team["p_hits"].fillna(0) - team["p_bb"].fillna(0)).clip(lower=1) / 3
        team["team_fip"] = (
            13 * team["p_hr"].fillna(0)
            + 3 * team["p_bb"].fillna(0)
            - 2 * team["p_k"].fillna(0)
        ) / ip_approx.clip(lower=0.1) + 3.10

    return team


def compute_rolling_features(games: pd.DataFrame,
                              team_stats: pd.DataFrame) -> pd.DataFrame:
    """Compute rolling team features over multiple windows.

    Returns games DataFrame with added rolling feature columns.
    """
    result = games.sort_values("game_date").copy()

    # Map team names to IDs for each game
    # Build rolling stats for each team, then join to home/away
    all_team_games = []

    # Home team appearances
    home_games = result[["game_id", "game_date", "home_team_id", "home_team_name",
                          "home_runs", "away_runs", "home_hits", "away_hits",
                          "home_errors", "home_win", "season"]].copy()
    home_games.rename(columns={
        "home_team_id": "team_id", "home_team_name": "team_name",
        "home_runs": "runs_scored", "away_runs": "runs_allowed",
        "home_hits": "hits", "away_hits": "hits_allowed",
        "home_errors": "errors_committed",
    }, inplace=True)
    home_games["is_home"] = 1
    home_games["win"] = home_games["home_win"]

    # Away team appearances
    away_games = result[["game_id", "game_date", "away_team_id", "away_team_name",
                          "away_runs", "home_runs", "away_hits", "home_hits",
                          "away_errors", "home_win", "season"]].copy()
    away_games.rename(columns={
        "away_team_id": "team_id", "away_team_name": "team_name",
        "away_runs": "runs_scored", "home_runs": "runs_allowed",
        "away_hits": "hits", "home_hits": "hits_allowed",
        "away_errors": "errors_committed",
    }, inplace=True)
    away_games["is_home"] = 0
    away_games["win"] = 1 - away_games["home_win"]

    all_team = pd.concat([home_games, away_games]).sort_values("game_date")

    # Compute rolling stats per team
    roll_cols = ["runs_scored", "runs_allowed", "hits", "hits_allowed",
                 "errors_committed", "win"]

    # Merge team-level stats if available
    if team_stats is not None and len(team_stats) > 0:
        extra_cols = [c for c in ["avg", "obp", "slg", "iso", "k_rate", "bb_rate",
                                   "p_k_rate", "p_bb_rate", "p_hr_rate", "strike_pct",
                                   "woba", "team_fip"]
                      if c in team_stats.columns]
        if extra_cols:
            merge_cols = ["game_id", "team_name"] + extra_cols
            available = [c for c in merge_cols if c in team_stats.columns]
            all_team = all_team.merge(
                team_stats[available], on=["game_id", "team_name"], how="left"
            )
            roll_cols.extend(extra_cols)

    # Compute rolling means for each window (shifted to avoid leakage)
    feature_maps = {}  # (team_id, game_id) -> features dict

    for tid, tdf in all_team.groupby("team_id"):
        tdf = tdf.sort_values("game_date")
        for w in WINDOWS:
            for col in roll_cols:
                if col in tdf.columns:
                    # Group by season so rolling windows don't span offseasons
                    rolled = tdf.groupby("season")[col].transform(
                        lambda s: s.shift(1).rolling(w, min_periods=1).mean()
                    )
                    for gid, val in zip(tdf["game_id"], rolled):
                        key = (tid, gid)
                        if key not in feature_maps:
                            feature_maps[key] = {}
                        feature_maps[key][f"r{w}_{col}"] = val

        # Win streak
        tdf_shifted = tdf["win"].shift(1)
        streak = np.zeros(len(tdf))
        for i in range(1, len(tdf)):
            if tdf_shifted.iloc[i] == 1:
                streak[i] = streak[i - 1] + 1
            elif tdf_shifted.iloc[i] == 0:
                streak[i] = streak[i - 1] - 1
            else:
                streak[i] = 0
        for gid, s in zip(tdf["game_id"], streak):
            feature_maps[(tid, gid)]["win_streak"] = s

    # Attach features to games DataFrame
    feature_cols = set()
    for feats in feature_maps.values():
        feature_cols.update(feats.keys())

    for col in sorted(feature_cols):
        home_vals = []
        away_vals = []
        for _, row in result.iterrows():
            h_feats = feature_maps.get((row["home_team_id"], row["game_id"]), {})
            a_feats = feature_maps.get((row["away_team_id"], row["game_id"]), {})
            home_vals.append(h_feats.get(col, 0))
            away_vals.append(a_feats.get(col, 0))
        result[f"home_{col}"] = home_vals
        result[f"away_{col}"] = away_vals
        result[f"diff_{col}"] = result[f"home_{col}"] - result[f"away_{col}"]

    # ── Strength of schedule: rolling average of opponent Elo ──
    # Requires elo_home/elo_away to already be on the games DataFrame
    if "elo_home" in result.columns and "elo_away" in result.columns:
        # For each team-game, the opponent's Elo entering that game
        # Home team's opponent = away Elo; Away team's opponent = home Elo
        opp_elo_map = {}  # (team_id, game_id) -> opponent_elo
        for _, row in result.iterrows():
            gid = row["game_id"]
            opp_elo_map[(row["home_team_id"], gid)] = row["elo_away"]
            opp_elo_map[(row["away_team_id"], gid)] = row["elo_home"]

        # Compute rolling avg opponent Elo per team (shifted by 1, season-bounded)
        for tid, tdf in all_team.groupby("team_id"):
            tdf = tdf.sort_values("game_date")
            opp_elos = np.array([opp_elo_map.get((tid, gid), 1500.0) for gid in tdf["game_id"]])
            opp_series = pd.Series(opp_elos, index=tdf.index)
            for w in [10, 20]:
                rolled = tdf.groupby("season").apply(
                    lambda g: opp_series.loc[g.index].shift(1).rolling(w, min_periods=3).mean()
                )
                if hasattr(rolled, 'droplevel'):
                    rolled = rolled.droplevel(0)
                for gid, val in zip(tdf["game_id"], rolled):
                    key = (tid, gid)
                    if key not in feature_maps:
                        feature_maps[key] = {}
                    feature_maps[key][f"r{w}_opp_elo"] = val

        # Re-attach the new features
        for col in [f"r{w}_opp_elo" for w in [10, 20]]:
            home_vals = []
            away_vals = []
            for _, row in result.iterrows():
                h_feats = feature_maps.get((row["home_team_id"], row["game_id"]), {})
                a_feats = feature_maps.get((row["away_team_id"], row["game_id"]), {})
                home_vals.append(h_feats.get(col, 1500.0))
                away_vals.append(a_feats.get(col, 1500.0))
            result[f"home_{col}"] = home_vals
            result[f"away_{col}"] = away_vals
            result[f"diff_{col}"] = result[f"home_{col}"] - result[f"away_{col}"]

    # ── Pythagorean expectation (derived from rolling runs) ──
    # Pythag win% = RS^exp / (RS^exp + RA^exp), exp ≈ 1.83 for MLB
    PYTHAG_EXP = 1.83
    for w in WINDOWS:
        rs_col = f"r{w}_runs_scored"
        ra_col = f"r{w}_runs_allowed"
        win_col = f"r{w}_win"
        for side in ("home", "away"):
            rs = result[f"{side}_{rs_col}"].clip(lower=0.01)
            ra = result[f"{side}_{ra_col}"].clip(lower=0.01)
            pythag = rs ** PYTHAG_EXP / (rs ** PYTHAG_EXP + ra ** PYTHAG_EXP)
            result[f"{side}_r{w}_pythag"] = pythag
            # Luck = actual win rate - Pythagorean (positive = lucky, expect regression)
            result[f"{side}_r{w}_pythag_luck"] = result[f"{side}_{win_col}"] - pythag
        result[f"diff_r{w}_pythag"] = result[f"home_r{w}_pythag"] - result[f"away_r{w}_pythag"]
        result[f"diff_r{w}_pythag_luck"] = result[f"home_r{w}_pythag_luck"] - result[f"away_r{w}_pythag_luck"]

    return result


def compute_statcast_team_features(pitches: pd.DataFrame,
                                    games: pd.DataFrame,
                                    pa: pd.DataFrame,
                                    player_stats: pd.DataFrame | None = None,
                                    ) -> pd.DataFrame:
    """Compute team-level rolling Statcast features from pitch data.

    These have no NBA equivalent — physics-based underlying quality metrics.
    Uses player_stats team_name for home/away assignment (not PA half_inning).
    """
    if pitches is None or len(pitches) == 0:
        return games.copy()

    result = games.sort_values("game_date").copy()

    # Aggregate Statcast metrics per game per team
    batted = pitches[pitches["exit_velocity"].notna()].copy()
    if len(batted) == 0:
        return result

    # Determine home/away for each batter via player_stats team_name
    if player_stats is not None and len(player_stats) > 0:
        bt = player_stats[
            (player_stats["plate_appearances"].notna()) &
            (player_stats["plate_appearances"] > 0)
        ][["game_id", "player_id", "team_name"]].drop_duplicates()
        bt = bt.merge(
            games[["game_id", "home_team_name"]].drop_duplicates(), on="game_id"
        )
        bt["is_home"] = (bt["team_name"] == bt["home_team_name"]).astype(int)
        batted = batted.merge(
            bt[["game_id", "player_id", "is_home"]].rename(columns={"player_id": "batter_id"}),
            on=["game_id", "batter_id"], how="left"
        )
    elif pa is not None and "half_inning" in pa.columns:
        batter_team = pa[["game_id", "batter_id", "half_inning"]].drop_duplicates()
        batter_team["is_home"] = (batter_team["half_inning"].str.lower() == "bottom").astype(int)
        batted = batted.merge(
            batter_team[["game_id", "batter_id", "is_home"]],
            on=["game_id", "batter_id"], how="left"
        )
    else:
        return result

    # Team batting Statcast per game
    for side, side_val in [("home", 1), ("away", 0)]:
        side_batted = batted[batted["is_home"] == side_val]
        team_sc = side_batted.groupby("game_id").agg(
            avg_ev=("exit_velocity", "mean"),
            barrel_rate=("is_barrel", "mean"),
            avg_la=("launch_angle", "mean"),
        ).reset_index()

        # Rolling EWMA (shifted)
        team_sc = team_sc.merge(games[["game_id", "game_date"]], on="game_id")
        team_sc = team_sc.sort_values("game_date")

        for col in ["avg_ev", "barrel_rate", "avg_la"]:
            for w in [10, 20]:
                rolled = team_sc[col].shift(1).rolling(w, min_periods=3).mean()
                result_col = f"{side}_sc_{col}_r{w}"
                gid_to_val = dict(zip(team_sc["game_id"], rolled))
                result[result_col] = result["game_id"].map(gid_to_val).fillna(0)

    return result


def get_rolling_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return all rolling feature column names (including sabermetric)."""
    import re
    rolling_pat = re.compile(r"^(home|away|diff)_r\d+_")
    streak_pat = re.compile(r"^(home|away|diff)_win_streak$")
    sc_pat = re.compile(r"^(home|away)_sc_")
    return [c for c in df.columns
            if rolling_pat.match(c) or streak_pat.match(c) or sc_pat.match(c)]
