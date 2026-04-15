"""Bullpen availability features for MLB game prediction.

The bullpen is a depletable resource with no NBA equivalent. If relievers
pitched recently, tonight's effective pitching quality drops dramatically.
This changes every single day.

Tracks per-reliever workload over trailing windows and computes team-level
bullpen freshness scores.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np
import pandas as pd


def compute_bullpen_features(games: pd.DataFrame,
                              player_stats: pd.DataFrame) -> pd.DataFrame:
    """Compute bullpen availability features per game.

    Walk-forward safe: uses only prior game data for workload tracking.
    """
    result = games.sort_values("game_date").copy()

    if player_stats is None or len(player_stats) == 0:
        return result

    # Identify all pitching appearances (non-SP relievers)
    pitchers = player_stats[
        (player_stats["batters_faced"].notna()) &
        (player_stats["batters_faced"] > 0)
    ].copy()

    # SP = games_started > 0; relievers = the rest
    pitchers["is_sp"] = (
        pitchers["games_started"].notna() & (pitchers["games_started"] > 0)
    ).astype(int)

    pitchers = pitchers.merge(
        games[["game_id", "game_date", "home_team_name", "away_team_name"]].drop_duplicates(),
        on="game_id", how="inner"
    ).sort_values("game_date")

    # Build per-reliever appearance history
    # Track: (team_name, player_id) -> list of (game_date, pitch_count, batters_faced)
    reliever_history = defaultdict(list)

    # Process games chronologically
    game_dates = result[["game_id", "game_date"]].drop_duplicates().set_index("game_id")["game_date"].to_dict()

    home_bp_avail = np.zeros(len(result))
    away_bp_avail = np.zeros(len(result))
    home_bp_tired = np.zeros(len(result))
    away_bp_tired = np.zeros(len(result))

    for pos, (idx, row) in enumerate(result.iterrows()):
        gid = row["game_id"]
        gdate = pd.Timestamp(row["game_date"])
        home_name = row["home_team_name"]
        away_name = row["away_team_name"]

        # Compute bullpen availability from history (pre-game)
        home_bp_avail[pos] = _team_bp_availability(home_name, gdate, reliever_history)
        away_bp_avail[pos] = _team_bp_availability(away_name, gdate, reliever_history)
        home_bp_tired[pos] = _team_bp_tired_pct(home_name, gdate, reliever_history)
        away_bp_tired[pos] = _team_bp_tired_pct(away_name, gdate, reliever_history)

        # Update reliever history with this game's appearances
        game_pitchers = pitchers[pitchers["game_id"] == gid]
        for _, p in game_pitchers.iterrows():
            if p["is_sp"] == 1:
                continue  # skip starters
            team = p["team_name"]
            pid = p["player_id"]
            pc = p.get("pitch_count", 0) or 0
            bf = p.get("batters_faced", 0) or 0
            reliever_history[(team, pid)].append((gdate, pc, bf))
            # Keep last 30 days of history
            reliever_history[(team, pid)] = [
                (d, pc_, bf_) for d, pc_, bf_ in reliever_history[(team, pid)]
                if (gdate - d).days <= 30
            ]

    result["home_bp_avail"] = home_bp_avail
    result["away_bp_avail"] = away_bp_avail
    result["bp_avail_diff"] = home_bp_avail - away_bp_avail
    result["home_bp_tired_pct"] = home_bp_tired
    result["away_bp_tired_pct"] = away_bp_tired
    result["bp_tired_diff"] = home_bp_tired - away_bp_tired

    return result


def _team_bp_availability(team_name: str, game_date: pd.Timestamp,
                           history: dict) -> float:
    """Compute team bullpen availability score (0-1, higher = more fresh).

    Availability per reliever:
    - 1.0: 3+ days since last appearance
    - 0.7: 2 days rest
    - 0.4: 1 day rest
    - 0.1: pitched yesterday with 20+ pitches
    - 0.0: pitched 2+ of last 3 days
    """
    scores = []
    for (tn, pid), apps in history.items():
        if tn != team_name or not apps:
            continue

        recent = [(d, pc, bf) for d, pc, bf in apps if (game_date - d).days <= 7]
        if not recent:
            continue

        last_date, last_pc, last_bf = recent[-1]
        days_rest = (game_date - last_date).days

        # Count appearances in last 3 days
        apps_last_3 = sum(1 for d, _, _ in recent if (game_date - d).days <= 3)

        if apps_last_3 >= 3:
            score = 0.0
        elif days_rest == 0:
            # Pitched today already (shouldn't happen for pre-game, but safety)
            score = 0.0
        elif days_rest == 1:
            score = 0.1 if last_pc >= 20 else 0.4
        elif days_rest == 2:
            score = 0.7
        else:
            score = 1.0

        scores.append(score)

    if not scores:
        return 0.7  # default: league average availability

    return float(np.mean(scores))


def _team_bp_tired_pct(team_name: str, game_date: pd.Timestamp,
                        history: dict) -> float:
    """Compute % of bullpen arms that are tired (pitched in last 2 days)."""
    total = 0
    tired = 0
    for (tn, pid), apps in history.items():
        if tn != team_name or not apps:
            continue

        recent = [(d, pc, bf) for d, pc, bf in apps if (game_date - d).days <= 14]
        if not recent:
            continue

        total += 1
        last_date = recent[-1][0]
        if (game_date - last_date).days <= 2:
            tired += 1

    return tired / max(total, 1)


def get_bullpen_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if c.startswith(("home_bp_avail", "away_bp_avail", "bp_avail",
                            "home_bp_tired", "away_bp_tired", "bp_tired"))]
