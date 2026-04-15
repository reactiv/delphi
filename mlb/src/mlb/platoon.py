"""Platoon advantage features for MLB game prediction.

The platoon effect (~30 OPS points for opposite-hand advantage) is one of
the most reliable effects in baseball — a physics consequence of pitch angle
and ball visibility, not a statistical artifact.

Features:
- Team's rolling left-batting % (from PA data)
- Platoon advantage vs opposing SP handedness
- SP's own L/R split differential
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb.starting_pitcher import identify_starting_pitchers


# ── Fastball types for velocity features ──
FASTBALL_TYPES = {"4-Seam Fastball", "Sinker", "Cutter", "Fastball"}


def compute_platoon_features(games: pd.DataFrame,
                              player_stats: pd.DataFrame,
                              pa: pd.DataFrame,
                              projected: pd.DataFrame | None = None,
                              ) -> pd.DataFrame:
    """Compute platoon advantage features per game.

    Walk-forward safe: uses rolling team batting-side distribution
    from games strictly before the current game.
    """
    result = games.sort_values("game_date").copy()

    if pa is None or len(pa) == 0:
        return result

    # 1. Identify SP per game and their handedness
    # Use projected SP when available to avoid using post-game IP data
    if projected is not None and len(projected) > 0:
        proj_sp = projected[projected["is_sp"] == 1][["game_id", "player_id", "is_home"]].copy()
        home_sp = proj_sp[proj_sp["is_home"] == 1].rename(columns={"player_id": "home_sp_id"})
        away_sp = proj_sp[proj_sp["is_home"] == 0].rename(columns={"player_id": "away_sp_id"})
        sp_data = home_sp[["game_id", "home_sp_id"]].merge(
            away_sp[["game_id", "away_sp_id"]], on="game_id", how="outer"
        )
    else:
        sp_data = identify_starting_pitchers(player_stats, games)
    if len(sp_data) == 0:
        return result

    # SP handedness from PA data (physical attribute, stable)
    pitcher_hand_map = {}
    if "pitcher_hand" in pa.columns:
        ph = pa.groupby("pitcher_id")["pitcher_hand"].agg(
            lambda x: x.mode().iloc[0] if len(x) > 0 else None
        )
        pitcher_hand_map = ph.to_dict()

    sp_hand = {}  # game_id -> (home_sp_hand, away_sp_hand)
    for _, row in sp_data.iterrows():
        gid = row["game_id"]
        h_hand = pitcher_hand_map.get(row.get("home_sp_id"))
        a_hand = pitcher_hand_map.get(row.get("away_sp_id"))
        sp_hand[gid] = (h_hand, a_hand)

    # 2. Compute per-team per-game left-batting % from PA data
    if "batter_side" not in pa.columns:
        return result

    pa_merged = pa.merge(
        games[["game_id", "game_date", "home_team_name", "away_team_name"]].drop_duplicates(),
        on="game_id", how="inner"
    )

    # Determine batter's team from player_stats team_name (not half_inning)
    batter_team = player_stats[
        (player_stats["plate_appearances"].notna()) &
        (player_stats["plate_appearances"] > 0)
    ][["game_id", "player_id", "team_name"]].drop_duplicates()
    pa_merged = pa_merged.merge(
        batter_team.rename(columns={"player_id": "batter_id"}),
        on=["game_id", "batter_id"], how="left"
    )
    pa_merged["is_left"] = (pa_merged["batter_side"] == "L").astype(float)

    # Team-game left-batting percentage
    team_game_left = pa_merged.groupby(["game_id", "team_name"]).agg(
        left_pct=("is_left", "mean"),
        n_pa=("is_left", "count"),
    ).reset_index()

    team_game_left = team_game_left.merge(
        games[["game_id", "game_date"]].drop_duplicates(), on="game_id"
    ).sort_values("game_date")

    # 3. Rolling left-batting % per team (shifted by 1, walk-forward safe)
    WINDOW = 15
    team_rolling_left = {}  # (team_id_or_name, game_id) -> rolling_left_pct

    for team, tdf in team_game_left.groupby("team_name"):
        tdf = tdf.sort_values("game_date")
        rolled = tdf["left_pct"].shift(1).rolling(WINDOW, min_periods=3).mean()
        for gid, val in zip(tdf["game_id"], rolled):
            team_rolling_left[(team, gid)] = val

    # 4. SP L/R split differential from PA data
    # For each SP, compute their performance split: batting avg against L vs R
    sp_ids = set()
    for gid, (h, a) in sp_hand.items():
        sp_ids.update(sp_data[sp_data["game_id"] == gid][["home_sp_id", "away_sp_id"]].values.flatten())
    sp_ids = {int(x) for x in sp_ids if pd.notna(x)}

    # Compute SP L/R split incrementally (walk-forward safe: only prior PA)
    sp_split_by_game: dict[tuple[int, int], float] = {}  # (pitcher_id, game_id) -> split
    if "result" in pa.columns:
        hit_results = {"Single", "Double", "Triple", "Home Run"}
        sp_pa = pa[pa["pitcher_id"].isin(sp_ids)].copy()
        sp_pa = sp_pa.merge(
            games[["game_id", "game_date"]].drop_duplicates(), on="game_id"
        ).sort_values("game_date")
        sp_pa["is_hit"] = sp_pa["result"].isin(hit_results).astype(float)

        # Accumulate per-pitcher per-side hit counts, snapshot before each game
        from collections import defaultdict
        pitcher_counts: dict[int, dict[str, list[int]]] = defaultdict(
            lambda: {"L": [0, 0], "R": [0, 0]}  # [hits, pa]
        )

        for gid in sp_pa["game_id"].unique():
            game_pa = sp_pa[sp_pa["game_id"] == gid]
            # Snapshot current split for each pitcher in this game BEFORE updating
            for pid in game_pa["pitcher_id"].unique():
                pid = int(pid)
                c = pitcher_counts[pid]
                l_pa, r_pa = c["L"][1], c["R"][1]
                if l_pa >= 10 and r_pa >= 10:
                    l_avg = c["L"][0] / l_pa
                    r_avg = c["R"][0] / r_pa
                    sp_split_by_game[(pid, gid)] = l_avg - r_avg

            # Update counts with this game's PA
            for _, row in game_pa.iterrows():
                pid = int(row["pitcher_id"])
                side = row["batter_side"]
                if side in ("L", "R"):
                    pitcher_counts[pid][side][1] += 1
                    pitcher_counts[pid][side][0] += int(row["is_hit"])

    # 5. Compute features per game
    home_platoon = np.full(len(result), 0.5)
    away_platoon = np.full(len(result), 0.5)
    home_sp_split = np.zeros(len(result))
    away_sp_split = np.zeros(len(result))

    for pos, (idx, row) in enumerate(result.iterrows()):
        gid = row["game_id"]
        home_name = row["home_team_name"]
        away_name = row["away_team_name"]

        h_sp_hand, a_sp_hand = sp_hand.get(gid, (None, None))

        # Home team faces away SP
        home_left_pct = team_rolling_left.get((home_name, gid), 0.42)  # league avg ~42% L
        if a_sp_hand == "R":
            home_platoon[pos] = home_left_pct  # More lefties = more advantage vs RHP
        elif a_sp_hand == "L":
            home_platoon[pos] = 1.0 - home_left_pct  # More righties = more advantage vs LHP

        # Away team faces home SP
        away_left_pct = team_rolling_left.get((away_name, gid), 0.42)
        if h_sp_hand == "R":
            away_platoon[pos] = away_left_pct
        elif h_sp_hand == "L":
            away_platoon[pos] = 1.0 - away_left_pct

        # SP L/R split differential (walk-forward: only prior PA)
        sp_info = sp_data[sp_data["game_id"] == gid]
        if len(sp_info) > 0:
            h_sp_id = sp_info["home_sp_id"].values[0] if "home_sp_id" in sp_info.columns else None
            a_sp_id = sp_info["away_sp_id"].values[0] if "away_sp_id" in sp_info.columns else None
            if pd.notna(h_sp_id):
                home_sp_split[pos] = sp_split_by_game.get((int(h_sp_id), gid), 0.0)
            if pd.notna(a_sp_id):
                away_sp_split[pos] = sp_split_by_game.get((int(a_sp_id), gid), 0.0)

    result["home_platoon_adv"] = home_platoon
    result["away_platoon_adv"] = away_platoon
    result["platoon_diff"] = home_platoon - away_platoon
    result["home_sp_lr_split"] = home_sp_split
    result["away_sp_lr_split"] = away_sp_split
    result["sp_lr_split_diff"] = home_sp_split - away_sp_split

    return result


def get_platoon_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if c.startswith(("home_platoon", "away_platoon", "platoon_diff",
                            "home_sp_lr", "away_sp_lr", "sp_lr_split"))]
