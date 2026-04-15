"""Projected rosters and starting pitchers for pre-game prediction.

Replaces the post-hoc PA-based team assignment with forward-looking
projections built entirely from historical data. This lets the model
price games before lineups are announced.

Batters: top 9 by exponentially decayed recent PA per team.
SP: most recent starter in each rotation slot, projected via 5-day cycle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ── Batter Roster Projection ──

def project_batting_rosters(
    player_stats: pd.DataFrame,
    games: pd.DataFrame,
    decay: float = 0.9,
) -> dict[tuple[str, int], list[int]]:
    """Project top-9 batting lineup per team per game.

    Uses exponential decay of recent PA counts — identical logic to
    player_skill.py but extracted for reuse across models.

    Returns {(team_name, game_id): [player_id, ...]} with up to 9 batters.
    """
    # Batters: players with plate_appearances > 0
    bat = player_stats[
        (player_stats["plate_appearances"].notna()) &
        (player_stats["plate_appearances"] > 0)
    ][["game_id", "player_id", "team_name", "plate_appearances"]].copy()

    bat = bat.merge(
        games[["game_id", "game_date", "season"]].drop_duplicates(), on="game_id"
    ).sort_values("game_date")

    recent_pa: dict[tuple[int, str], float] = {}
    team_roster: dict[tuple[str, int], list[int]] = {}
    prev_season: int | None = None

    for gid in bat["game_id"].unique():
        game_bat = bat[bat["game_id"] == gid]
        cur_season = int(game_bat["season"].iloc[0])

        # Season boundary: clear accumulated PA so offseason moves take effect
        if prev_season is not None and cur_season != prev_season:
            recent_pa.clear()
        prev_season = cur_season

        for team in game_bat["team_name"].unique():
            # Collect all recent players for this team (from prior games)
            all_candidates: dict[int, float] = {}
            for (pid, tn), pa_count in recent_pa.items():
                if tn == team:
                    all_candidates[pid] = pa_count

            # Top 9 by recent PA (projection = before this game's data)
            top9 = sorted(all_candidates.items(), key=lambda x: -x[1])[:9]
            team_roster[(team, gid)] = [pid for pid, _ in top9]

        # Update recent PA counts AFTER projection (no leakage)
        for _, row in game_bat.iterrows():
            key = (int(row["player_id"]), str(row["team_name"]))
            pa = row.get("plate_appearances", 1) or 1
            recent_pa[key] = recent_pa.get(key, 0) * decay + pa

    return team_roster


# ── Starting Pitcher Projection ──

def project_starting_pitchers(
    player_stats: pd.DataFrame,
    games: pd.DataFrame,
) -> dict[tuple[str, int], int]:
    """Project the starting pitcher per team per game.

    Uses most-recent-start heuristic: for each team, track the last 5
    pitchers who started, and project the one whose turn is up in the
    5-man rotation cycle.

    Returns {(team_name, game_id): pitcher_id}.
    """
    # Get all starts: games_started > 0 and pitched
    sp = player_stats[
        (player_stats["games_started"].notna()) &
        (player_stats["games_started"] > 0) &
        (player_stats["ip"].notna()) &
        (player_stats["ip"] > 0)
    ][["game_id", "player_id", "team_name"]].copy()

    sp = sp.merge(
        games[["game_id", "game_date", "season"]].drop_duplicates(), on="game_id"
    ).sort_values("game_date")

    # Track each team's recent rotation
    # rotation = deque of last 5 SPs who started, most recent last
    team_rotations: dict[str, list[tuple[int, int]]] = {}  # team -> [(pid, game_id), ...]
    team_season: dict[str, int] = {}
    projected_sp: dict[tuple[str, int], int] = {}

    # Process games chronologically
    game_order = games.sort_values("game_date")[["game_id", "game_date", "season",
                                                  "home_team_name", "away_team_name"]].drop_duplicates("game_id")

    # Build a lookup: game_id -> [(team_name, pitcher_id)] for actual starts
    starts_by_game: dict[int, list[tuple[str, int]]] = {}
    for _, row in sp.iterrows():
        gid = int(row["game_id"])
        starts_by_game.setdefault(gid, []).append(
            (str(row["team_name"]), int(row["player_id"]))
        )

    for _, grow in game_order.iterrows():
        gid = int(grow["game_id"])
        season = int(grow["season"])

        for team in [str(grow["home_team_name"]), str(grow["away_team_name"])]:
            # Season reset: clear rotation
            if team_season.get(team) != season:
                team_rotations[team] = []
                team_season[team] = season

            rotation = team_rotations.get(team, [])

            # Project: who's most likely to start?
            if len(rotation) >= 5:
                # 5-man rotation: the pitcher who started 5 starts ago
                projected_sp[(team, gid)] = rotation[-5][0]
            elif len(rotation) > 0:
                # Not enough history — use the pitcher furthest from last start
                projected_sp[(team, gid)] = rotation[0][0]
            # else: no projection available (season start)

        # Record actual starts AFTER projection
        if gid in starts_by_game:
            for team_name, pid in starts_by_game[gid]:
                rotation = team_rotations.setdefault(team_name, [])
                rotation.append((pid, gid))
                # Keep last 10 starts (covers rotation + spot starters)
                if len(rotation) > 10:
                    team_rotations[team_name] = rotation[-10:]

    return projected_sp


# ── Combined: Build Team Assignments ──

def build_projected_team_assignments(
    player_stats: pd.DataFrame,
    games: pd.DataFrame,
) -> pd.DataFrame:
    """Build pre-game team assignments for all games.

    Returns DataFrame with (game_id, player_id, is_home, is_sp) suitable
    for use in compute_game_features.
    """
    batting_rosters = project_batting_rosters(player_stats, games)
    sp_projections = project_starting_pitchers(player_stats, games)

    records = []

    for _, row in games.iterrows():
        gid = int(row["game_id"])
        home_team = str(row["home_team_name"])
        away_team = str(row["away_team_name"])

        # Home batters
        for pid in batting_rosters.get((home_team, gid), []):
            records.append({"game_id": gid, "player_id": pid, "is_home": 1, "is_sp": 0})

        # Away batters
        for pid in batting_rosters.get((away_team, gid), []):
            records.append({"game_id": gid, "player_id": pid, "is_home": 0, "is_sp": 0})

        # Home SP
        home_sp = sp_projections.get((home_team, gid))
        if home_sp is not None:
            records.append({"game_id": gid, "player_id": home_sp, "is_home": 1, "is_sp": 1})

        # Away SP
        away_sp = sp_projections.get((away_team, gid))
        if away_sp is not None:
            records.append({"game_id": gid, "player_id": away_sp, "is_home": 0, "is_sp": 1})

    df = pd.DataFrame(records)
    if len(df) > 0:
        df = df.drop_duplicates(subset=["game_id", "player_id"], keep="last")
    return df


def build_actual_team_assignments(
    pa: pd.DataFrame,
    games: pd.DataFrame,
) -> pd.DataFrame:
    """Build actual team assignments from plate appearance data.

    Uses who actually played: starting 9 batters (first 9 distinct per side)
    and starting pitcher (first pitcher per side). Same output schema as
    build_projected_team_assignments for drop-in replacement.

    Returns DataFrame with (game_id, player_id, is_home, is_sp).
    """
    from mlb.statcast_features import _get_starting_lineup, _get_starting_pitchers

    lineup = _get_starting_lineup(pa)
    sps = _get_starting_pitchers(pa)

    records = []

    # Batters
    for _, row in lineup.iterrows():
        records.append({
            "game_id": int(row["game_id"]),
            "player_id": int(row["batter_id"]),
            "is_home": int(row["is_home"]),
            "is_sp": 0,
        })

    # Starting pitchers
    for _, row in sps.iterrows():
        records.append({
            "game_id": int(row["game_id"]),
            "player_id": int(row["pitcher_id"]),
            "is_home": int(row["is_home"]),
            "is_sp": 1,
        })

    df = pd.DataFrame(records)
    if len(df) > 0:
        df = df.drop_duplicates(subset=["game_id", "player_id"], keep="last")
    return df
