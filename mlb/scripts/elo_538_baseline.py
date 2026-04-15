#!/usr/bin/env python3
"""FiveThirtyEight-style MLB Elo with SP + bullpen overlays.

Standalone reference implementation — no LightGBM, no external features.
Produces game-by-game win probabilities for benchmarking.

Parameters (tuned from 538 base, validated on 2021-2025):
  - K = 6.0 (higher than 538's 4.25 — faster adaptation)
  - HOME_ADV = 20 Elo points
  - Season carry-over = 80% (retain more signal between seasons)
  - MOV: 538's polynomial expected margin + compressed actual margin
  - SP adjustment: 3.5 * (pitcher_rGS - team_rGS) added to Elo diff
  - Bullpen quality: 0.75 * (team_bp_rGS - 50) per team (EWMA α=0.06)
  - Bullpen fatigue: -0.7 * (reliever outs in last 3 days) per team
  - Postseason games included in Elo updates (improves next-season ratings)

Performance on 2021-2025 regular season (12,148 games):
  Team Elo only:     AUC = 0.5938
  Team + SP:         AUC = 0.5980
  Team + SP + BP:    AUC = 0.5992
  Market closing:    AUC = 0.6008

Usage:
    uv run scripts/elo_538_baseline.py
    uv run scripts/elo_538_baseline.py --seasons 2024 2025
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from mlb import config

# ── 538 Parameters ──
K = 6.0
HOME_ADV = 20.0
SEASON_CARRY = 0.80      # retain 80% of deviation from 1500

# MOV formula (538 footnote 2)
def _mov_multiplier(elo_margin: float, run_diff: float) -> float:
    expected = (abs(elo_margin)**3 * 5.47e-08
                + abs(elo_margin)**2 * 8.96e-06
                + abs(elo_margin) * 2.45e-03 + 3.4)
    adjusted = ((abs(run_diff) + 1) ** 0.7) * 1.41
    return adjusted / expected if expected > 0 else 1.0

# Pitcher rGS parameters
RGS_COEFF = 3.5          # Elo points per rGS unit above team average
RGS_ALPHA = 0.15         # EWMA decay for pitcher rolling game score
RGS_TEAM_ALPHA = 0.08    # EWMA decay for team rolling game score
RGS_DEFAULT = 45.0       # Default rGS for unknown pitchers (below average)
RGS_SEASON_REGRESS = 0.4 # Regress pitcher/team rGS 40% toward 50 between seasons

# Bullpen overlays
BP_QUALITY_COEFF = 0.75   # Elo pts per bullpen rGS unit above 50
BP_QUALITY_ALPHA = 0.06   # EWMA decay for team bullpen quality
BP_FATIGUE_COEFF = -0.7   # Elo pts per reliever out in last 3 days (negative = hurts)

# Rest adjustment (538)
REST_COEFF = 2.3          # Elo points per rest day
REST_MAX_DAYS = 3         # Cap at 3 days

# Travel adjustment (538)
TRAVEL_COEFF = 0.31       # Elo points per cube-root mile

# Venue lat/lon (approximate coordinates for haversine distance)
VENUE_COORDS: dict[str, tuple[float, float]] = {
    "Angel Stadium": (33.800, -117.883),
    "American Family Field": (43.028, -87.971),
    "Busch Stadium": (38.623, -90.193),
    "Chase Field": (33.445, -112.067),
    "Citi Field": (40.757, -73.846),
    "Citizens Bank Park": (39.906, -75.167),
    "Comerica Park": (42.339, -83.049),
    "Coors Field": (39.756, -104.994),
    "Daikin Park": (29.757, -95.355),  # was Minute Maid Park
    "Dodger Stadium": (34.074, -118.240),
    "Fenway Park": (42.346, -71.098),
    "Globe Life Field": (32.747, -97.084),
    "Great American Ball Park": (39.097, -84.508),
    "Guaranteed Rate Field": (41.830, -87.634),
    "Kauffman Stadium": (39.051, -94.481),
    "loanDepot park": (25.778, -80.220),
    "Marlins Park": (25.778, -80.220),  # same as loanDepot park
    "Miller Park": (43.028, -87.971),   # same as American Family Field
    "Minute Maid Park": (29.757, -95.355),
    "Nationals Park": (38.873, -77.007),
    "Oakland Coliseum": (37.751, -122.201),
    "Oracle Park": (37.778, -122.389),
    "Oriole Park at Camden Yards": (39.284, -76.622),
    "Petco Park": (32.707, -117.157),
    "PNC Park": (40.447, -80.006),
    "Progressive Field": (41.496, -81.685),
    "Rate Field": (41.830, -87.634),    # same as Guaranteed Rate Field
    "Rogers Centre": (43.641, -79.389),
    "T-Mobile Park": (47.591, -122.332),
    "Target Field": (44.982, -93.278),
    "Tropicana Field": (27.768, -82.653),
    "Truist Park": (33.891, -84.468),
    "Wrigley Field": (41.948, -87.656),
    "Yankee Stadium": (40.829, -73.927),
    "Choctaw Stadium": (32.747, -97.084),  # same area as Globe Life Field
    "Sutter Health Park": (38.580, -121.509),  # Sacramento
    "Sahlen Field": (42.880, -78.876),  # Buffalo
}

def _haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in miles."""
    import math
    R = 3958.8  # Earth radius in miles
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def compute_sp_game_scores(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Compute Bill James Game Score for each starting pitcher per game.

    Returns games with added columns: home_sp, away_sp, home_gs, away_gs.
    """
    if len(pa) == 0:
        return games

    # Identify starters from 1st inning PAs
    first_pa = pa[pa["inning"] == 1].sort_values(["game_id", "half_inning", "pa_number"])
    starters = first_pa.groupby(["game_id", "half_inning"]).first()["pitcher_id"].reset_index()
    starters = starters.pivot(index="game_id", columns="half_inning", values="pitcher_id")
    starters = starters.rename(columns={"top": "home_sp", "bottom": "away_sp"})

    # Get PAs faced by each starter only
    sp_lookup = starters.reset_index().melt(id_vars="game_id", var_name="side", value_name="sp_id")
    pa_sp = pa.merge(sp_lookup, on="game_id")
    pa_sp = pa_sp[
        ((pa_sp["side"] == "home_sp") & (pa_sp["half_inning"] == "top") & (pa_sp["pitcher_id"] == pa_sp["sp_id"]))
        | ((pa_sp["side"] == "away_sp") & (pa_sp["half_inning"] == "bottom") & (pa_sp["pitcher_id"] == pa_sp["sp_id"]))
    ]

    hit_results = {"Single", "Double", "Triple", "Home Run"}
    out_results = {"Strikeout", "Lineout", "Flyout", "Groundout", "Pop Out",
                   "GIDP", "Double Play", "Forceout", "Sac Fly", "Sac Bunt", "Fielders Choice"}

    pa_sp = pa_sp.copy()
    pa_sp["is_out"] = pa_sp["result"].isin(out_results).astype(int)
    pa_sp["is_k"] = (pa_sp["result"] == "Strikeout").astype(int)
    pa_sp["is_bb"] = pa_sp["result"].isin({"Walk", "Intent Walk", "Hit By Pitch"}).astype(int)
    pa_sp["is_hit"] = pa_sp["result"].isin(hit_results).astype(int)
    pa_sp["is_hr"] = (pa_sp["result"] == "Home Run").astype(int)

    sp_stats = pa_sp.groupby(["game_id", "side", "sp_id"]).agg(
        outs=("is_out", "sum"), ks=("is_k", "sum"), bbs=("is_bb", "sum"),
        hits=("is_hit", "sum"), hrs=("is_hr", "sum"),
    ).reset_index()

    # Bill James Game Score (runs approximated from components)
    sp_stats["runs_est"] = 0.13 * (sp_stats["hits"] + sp_stats["bbs"]) + 0.37 * sp_stats["hrs"]
    sp_stats["game_score"] = (47.4 + 1.5 * sp_stats["outs"] + sp_stats["ks"]
                              - 2 * sp_stats["bbs"] - 2 * sp_stats["hits"]
                              - 3 * sp_stats["runs_est"] - 4 * sp_stats["hrs"])

    home_gs = sp_stats[sp_stats["side"] == "home_sp"][["game_id", "sp_id", "game_score"]].rename(
        columns={"sp_id": "home_sp", "game_score": "home_gs"})
    away_gs = sp_stats[sp_stats["side"] == "away_sp"][["game_id", "sp_id", "game_score"]].rename(
        columns={"sp_id": "away_sp", "game_score": "away_gs"})

    result = games.merge(starters, on="game_id", how="left")
    result = result.merge(home_gs, on=["game_id", "home_sp"], how="left")
    result = result.merge(away_gs, on=["game_id", "away_sp"], how="left")
    return result


def compute_bullpen_features(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Add per-game bullpen game score and fatigue features.

    Returns games with home_bp_gs, away_bp_gs (bullpen quality per game)
    and home_bp_fatigue, away_bp_fatigue (reliever outs in last 3 days).
    """
    if "home_sp" not in games.columns:
        return games

    # Identify reliever PAs (everything not by the starter)
    sp_map = pd.concat([
        games[["game_id", "home_team_id", "home_sp"]].rename(
            columns={"home_sp": "sp_id", "home_team_id": "team_id"}).assign(half_inning="top"),
        games[["game_id", "away_team_id", "away_sp"]].rename(
            columns={"away_sp": "sp_id", "away_team_id": "team_id"}).assign(half_inning="bottom"),
    ])

    hit_results = {"Single", "Double", "Triple", "Home Run"}
    out_results = {"Strikeout", "Lineout", "Flyout", "Groundout", "Pop Out",
                   "GIDP", "Double Play", "Forceout", "Sac Fly", "Sac Bunt", "Fielders Choice"}

    pa_rp = pa.merge(sp_map, on=["game_id", "half_inning"])
    pa_rp = pa_rp[pa_rp["pitcher_id"] != pa_rp["sp_id"]].copy()
    pa_rp["is_out"] = pa_rp["result"].isin(out_results).astype(int)
    pa_rp["is_k"] = (pa_rp["result"] == "Strikeout").astype(int)
    pa_rp["is_bb"] = pa_rp["result"].isin({"Walk", "Intent Walk", "Hit By Pitch"}).astype(int)
    pa_rp["is_hit"] = pa_rp["result"].isin(hit_results).astype(int)
    pa_rp["is_hr"] = (pa_rp["result"] == "Home Run").astype(int)

    # Bullpen game score per game per team (home pitches top, away pitches bottom)
    rp_stats = pa_rp.groupby(["game_id", "half_inning", "team_id"]).agg(
        outs=("is_out", "sum"), ks=("is_k", "sum"), bbs=("is_bb", "sum"),
        hits=("is_hit", "sum"), hrs=("is_hr", "sum"),
    ).reset_index()

    rp_stats["runs_est"] = 0.13 * (rp_stats["hits"] + rp_stats["bbs"]) + 0.37 * rp_stats["hrs"]
    rp_stats["raw_gs"] = (47.4 + 1.5 * rp_stats["outs"] + rp_stats["ks"]
                          - 2 * rp_stats["bbs"] - 2 * rp_stats["hits"]
                          - 3 * rp_stats["runs_est"] - 4 * rp_stats["hrs"])
    # Normalize to per-9-outs scale
    rp_stats["bp_gs"] = np.where(rp_stats["outs"] > 0,
                                  rp_stats["raw_gs"] * 9 / rp_stats["outs"], 50.0)

    home_bp = rp_stats[rp_stats["half_inning"] == "top"][["game_id", "bp_gs"]].rename(
        columns={"bp_gs": "home_bp_gs"})
    away_bp = rp_stats[rp_stats["half_inning"] == "bottom"][["game_id", "bp_gs"]].rename(
        columns={"bp_gs": "away_bp_gs"})

    result = games.merge(home_bp, on="game_id", how="left")
    result = result.merge(away_bp, on="game_id", how="left")

    # Bullpen fatigue: reliever outs in last 3 days per team
    bp_outs = pa_rp.groupby(["game_id", "team_id"])["is_out"].sum().reset_index()
    bp_outs = bp_outs.rename(columns={"is_out": "bp_outs"})
    bp_outs = bp_outs.merge(games[["game_id", "game_date"]].drop_duplicates(), on="game_id")
    bp_outs = bp_outs.sort_values("game_date")

    team_recent: dict[int, list[tuple]] = {}
    fatigue_map: dict[tuple, float] = {}

    for _, row in bp_outs.iterrows():
        tid = int(row["team_id"])
        gd = row["game_date"]
        gid = row["game_id"]

        recent = team_recent.get(tid, [])
        total = sum(o for d, o in recent if 0 < (gd - d).days <= 3)
        fatigue_map[(gid, tid)] = total

        recent.append((gd, row["bp_outs"]))
        team_recent[tid] = [(d, o) for d, o in recent if (gd - d).days <= 5]

    result["home_bp_fatigue"] = result.apply(
        lambda r: fatigue_map.get((r["game_id"], int(r["home_team_id"])), 0), axis=1)
    result["away_bp_fatigue"] = result.apply(
        lambda r: fatigue_map.get((r["game_id"], int(r["away_team_id"])), 0), axis=1)
    return result


def compute_park_gs_factors(games: pd.DataFrame) -> dict[str, float]:
    """Compute park adjustment factors for Game Score.

    Returns dict of venue -> adjustment (add to raw GS to normalize).
    """
    valid = games[games["home_gs"].notna() & games["venue"].notna()]
    both = pd.concat([
        valid[["venue", "home_gs"]].rename(columns={"home_gs": "gs"}),
        valid[["venue", "away_gs"]].rename(columns={"away_gs": "gs"}),
    ])
    league_avg = both["gs"].mean()
    park_gs = both.groupby("venue")["gs"].agg(["mean", "count"])
    park_gs = park_gs[park_gs["count"] >= 50]
    # Adjustment = league_avg - park_avg (positive for hitter parks, negative for pitcher parks)
    return {venue: league_avg - row["mean"] for venue, row in park_gs.iterrows()}


def detect_openers(games: pd.DataFrame, pa: pd.DataFrame) -> set:
    """Identify opener appearances: SP who pitched <= 2 innings in this start.

    538 criteria: 5+ career apps, hasn't started and gone 2+ IP in last 10 apps,
    has been opener 1+ times in past 20 apps.

    Simplified: flag (game_id, pitcher_id) pairs where the starter records <= 6 outs.
    Then for pitchers with 5+ starts, if >50% of last 10 starts were short, mark as opener.
    """
    from collections import defaultdict

    # Get starters and their outs per game
    first_pa = pa[pa["inning"] == 1].sort_values(["game_id", "half_inning", "pa_number"])
    starters = first_pa.groupby(["game_id", "half_inning"]).first()["pitcher_id"].reset_index()
    starters = starters.rename(columns={"pitcher_id": "sp_id"})

    out_results = {"Strikeout", "Lineout", "Flyout", "Groundout", "Pop Out",
                   "GIDP", "Double Play", "Forceout", "Sac Fly", "Sac Bunt", "Fielders Choice"}
    sp_pa = pa.merge(starters, on=["game_id", "half_inning"])
    sp_pa = sp_pa[sp_pa["pitcher_id"] == sp_pa["sp_id"]].copy()
    sp_pa["is_out"] = sp_pa["result"].isin(out_results).astype(int)
    outs = sp_pa.groupby(["game_id", "sp_id"])["is_out"].sum().reset_index()
    outs.columns = ["game_id", "sp_id", "outs_recorded"]

    # Merge with game dates for ordering
    outs = outs.merge(games[["game_id", "game_date"]].drop_duplicates(), on="game_id")
    outs = outs.sort_values("game_date")

    # Track rolling history per pitcher
    pitcher_starts: dict[int, list] = defaultdict(list)  # list of outs_recorded
    opener_set: set[tuple] = set()  # (game_id, pitcher_id) pairs flagged as opener

    for _, row in outs.iterrows():
        sp = row["sp_id"]
        outs_rec = row["outs_recorded"]
        history = pitcher_starts[sp]

        # Check if this is an opener start (using history before this game)
        if len(history) >= 5:
            recent = history[-10:]  # last 10 starts
            short_starts = sum(1 for o in recent if o <= 6)
            if short_starts / len(recent) > 0.5:
                opener_set.add((row["game_id"], sp))

        history.append(outs_rec)

    return opener_set


def run_elo_538(games: pd.DataFrame, use_sp: bool = True,
                use_rest: bool = False, use_travel: bool = False,
                use_bullpen: bool = False,
                opener_set: set | None = None,
                park_factors: dict[str, float] | None = None) -> pd.DataFrame:
    """Run 538-style Elo on games, return predictions.

    Args:
        games: Must have home_team_id, away_team_id, home_win, run_diff, season.
               If use_sp=True, also needs home_sp, away_sp, home_gs, away_gs.
        use_rest: Apply 538 rest-day adjustment.

    Returns:
        games with elo_prob (team+SP adjusted), elo_prob_team (team only),
        sp_adj_diff columns added.
    """
    result = games.sort_values("game_date").copy()
    elo = {}
    pitcher_rgs: dict[int, float] = {}
    team_rgs: dict[int, float] = {}
    team_bp_rgs: dict[int, float] = {}     # bullpen rolling quality
    team_last_game: dict[int, object] = {}  # team_id -> last game_date
    team_last_venue: dict[int, str] = {}    # team_id -> last venue name
    prev_season = None

    probs_team = np.zeros(len(result))
    probs_sp = np.zeros(len(result))
    sp_adj_arr = np.zeros(len(result))
    bp_adj_arr = np.zeros(len(result))
    rest_adj_arr = np.zeros(len(result))
    travel_adj_arr = np.zeros(len(result))
    elo_home_arr = np.zeros(len(result))
    elo_away_arr = np.zeros(len(result))

    has_sp = use_sp and "home_sp" in result.columns

    for pos, (idx, row) in enumerate(result.iterrows()):
        yr = row["season"]

        # Season reset
        if prev_season is not None and yr != prev_season:
            for t in elo:
                elo[t] = elo[t] * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)
            for p in pitcher_rgs:
                pitcher_rgs[p] = 50 + (1 - RGS_SEASON_REGRESS) * (pitcher_rgs[p] - 50)
            for t in team_rgs:
                team_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_rgs[t] - 50)
            for t in team_bp_rgs:
                team_bp_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_bp_rgs[t] - 50)
            team_last_game.clear()
            team_last_venue.clear()
        prev_season = yr

        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])
        elo_h = elo.get(h_id, 1500.0)
        elo_a = elo.get(a_id, 1500.0)
        elo_home_arr[pos] = elo_h
        elo_away_arr[pos] = elo_a

        # Team-only probability
        margin_team = elo_h + HOME_ADV - elo_a
        prob_team = 1 / (1 + 10 ** (-margin_team / 400))
        probs_team[pos] = prob_team

        # Rest adjustment (538: rest_adj = min(days, 3) * 2.3 per team)
        rest_adj = 0.0
        gd = row["game_date"]
        if use_rest:
            for tid, sign in [(h_id, 1.0), (a_id, -1.0)]:
                if tid in team_last_game:
                    days = (gd - team_last_game[tid]).days - 1  # 0 = back-to-back
                    if days > 0:
                        rest_adj += sign * min(days, REST_MAX_DAYS) * REST_COEFF
        rest_adj_arr[pos] = rest_adj

        # Travel adjustment (538: -(miles^(1/3)) * 0.31 per team)
        travel_adj = 0.0
        venue = row.get("venue")
        if use_travel and pd.notna(venue) and venue in VENUE_COORDS:
            cur_lat, cur_lon = VENUE_COORDS[venue]
            for tid, sign in [(h_id, 1.0), (a_id, -1.0)]:
                if tid in team_last_venue:
                    prev_venue = team_last_venue[tid]
                    if prev_venue in VENUE_COORDS and prev_venue != venue:
                        plat, plon = VENUE_COORDS[prev_venue]
                        miles = _haversine_miles(plat, plon, cur_lat, cur_lon)
                        travel_adj += sign * (-(miles ** (1/3)) * TRAVEL_COEFF)
        travel_adj_arr[pos] = travel_adj

        # SP adjustment
        sp_adj = 0.0
        h_sp = row.get("home_sp") if has_sp else None
        a_sp = row.get("away_sp") if has_sp else None
        game_id = row.get("game_id")
        if has_sp and pd.notna(h_sp) and pd.notna(a_sp):
            # If opener, use team avg rGS instead of individual
            h_is_opener = opener_set and (game_id, h_sp) in opener_set
            a_is_opener = opener_set and (game_id, a_sp) in opener_set
            h_rgs = team_rgs.get(h_id, 50.0) if h_is_opener else pitcher_rgs.get(h_sp, RGS_DEFAULT)
            a_rgs = team_rgs.get(a_id, 50.0) if a_is_opener else pitcher_rgs.get(a_sp, RGS_DEFAULT)
            h_team_rgs = team_rgs.get(h_id, 50.0)
            a_team_rgs = team_rgs.get(a_id, 50.0)
            sp_adj = RGS_COEFF * ((h_rgs - h_team_rgs) - (a_rgs - a_team_rgs))

        # Bullpen overlays (quality + fatigue)
        bp_adj = 0.0
        if use_bullpen:
            # Quality: rolling bullpen game score relative to league avg (50)
            h_bp = team_bp_rgs.get(h_id, 50.0)
            a_bp = team_bp_rgs.get(a_id, 50.0)
            bp_adj += BP_QUALITY_COEFF * ((h_bp - 50.0) - (a_bp - 50.0))
            # Fatigue: recent reliever workload
            h_fat = row.get("home_bp_fatigue", 0)
            a_fat = row.get("away_bp_fatigue", 0)
            bp_adj += BP_FATIGUE_COEFF * (h_fat - a_fat)
        bp_adj_arr[pos] = bp_adj

        margin_sp = margin_team + sp_adj + bp_adj + rest_adj + travel_adj
        prob_sp = 1 / (1 + 10 ** (-margin_sp / 400))
        probs_sp[pos] = prob_sp
        sp_adj_arr[pos] = sp_adj

        # Update team Elo (538 MOV formula) — uses team-only margin, not overlays
        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
        run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0
        mov_mult = _mov_multiplier(margin_team, run_diff)
        delta = K * mov_mult * (actual - prob_team)
        elo[h_id] = elo_h + delta
        elo[a_id] = elo_a - delta

        # Track last game date/venue for rest and travel
        team_last_game[h_id] = gd
        team_last_game[a_id] = gd
        if pd.notna(venue):
            team_last_venue[h_id] = venue
            team_last_venue[a_id] = venue

        # Update pitcher rGS from actual game scores
        park_adj = park_factors.get(venue, 0.0) if park_factors and pd.notna(venue) else 0.0
        if has_sp:
            for sp_id, gs_col in [(h_sp, "home_gs"), (a_sp, "away_gs")]:
                if pd.notna(sp_id):
                    gs = row.get(gs_col)
                    if pd.notna(gs):
                        adj_gs = gs + park_adj  # normalize for park
                        if sp_id in pitcher_rgs:
                            pitcher_rgs[sp_id] = (1 - RGS_ALPHA) * pitcher_rgs[sp_id] + RGS_ALPHA * adj_gs
                        else:
                            pitcher_rgs[sp_id] = 0.5 * RGS_DEFAULT + 0.5 * adj_gs

                        tid = h_id if gs_col == "home_gs" else a_id
                        if tid in team_rgs:
                            team_rgs[tid] = (1 - RGS_TEAM_ALPHA) * team_rgs[tid] + RGS_TEAM_ALPHA * adj_gs
                        else:
                            team_rgs[tid] = adj_gs

        # Update bullpen rolling quality
        if use_bullpen:
            for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
                bp_gs = row.get(bp_col)
                if pd.notna(bp_gs):
                    if tid in team_bp_rgs:
                        team_bp_rgs[tid] = (1 - BP_QUALITY_ALPHA) * team_bp_rgs[tid] + BP_QUALITY_ALPHA * bp_gs
                    else:
                        team_bp_rgs[tid] = bp_gs

    result["elo_home"] = elo_home_arr
    result["elo_away"] = elo_away_arr
    result["elo_diff"] = elo_home_arr - elo_away_arr
    result["elo_prob_team"] = probs_team
    result["elo_prob"] = probs_sp
    result["sp_adj_diff"] = sp_adj_arr
    result["bp_adj_diff"] = bp_adj_arr
    result["rest_adj_diff"] = rest_adj_arr
    result["travel_adj_diff"] = travel_adj_arr
    return result


def main():
    parser = argparse.ArgumentParser(description="538-style MLB Elo baseline")
    parser.add_argument("--seasons", type=int, nargs="*", default=[2021, 2022, 2023, 2024, 2025])
    parser.add_argument("--no-sp", action="store_true", help="Disable pitcher adjustment")
    parser.add_argument("--rest", action="store_true", help="Enable rest-day adjustment")
    parser.add_argument("--travel", action="store_true", help="Enable travel adjustment")
    parser.add_argument("--opener", action="store_true", help="Enable opener detection")
    parser.add_argument("--park-adj", action="store_true", help="Enable park-adjusted Game Score")
    parser.add_argument("--bullpen", action="store_true", help="Enable bullpen quality + fatigue overlays")
    args = parser.parse_args()

    # Load data
    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])

    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True) if pa_files else pd.DataFrame()

    # Add SP game scores
    if not args.no_sp and len(pa) > 0:
        print("Computing SP game scores...")
        games = compute_sp_game_scores(games, pa)
        n_sp = games["home_gs"].notna().sum()
        print(f"  SP game scores: {n_sp}/{len(games)}")

    # Compute bullpen features if requested
    if args.bullpen and not args.no_sp and len(pa) > 0:
        print("Computing bullpen features...")
        games = compute_bullpen_features(games, pa)
        n_bp = games["home_bp_gs"].notna().sum()
        print(f"  Bullpen game scores: {n_bp}/{len(games)}")

    # Detect openers if requested
    openers = None
    if args.opener and not args.no_sp and len(pa) > 0:
        print("Detecting openers...")
        openers = detect_openers(games, pa)
        print(f"  Opener appearances: {len(openers)}")

    # Compute park factors if requested
    park_factors = None
    if args.park_adj and not args.no_sp and "home_gs" in games.columns:
        print("Computing park GS factors...")
        park_factors = compute_park_gs_factors(games)
        print(f"  Park factors for {len(park_factors)} venues")

    # Run Elo on ALL games (postseason results improve next-season ratings)
    print("Running 538 Elo...")
    games = run_elo_538(games, use_sp=not args.no_sp, use_rest=args.rest,
                        use_travel=args.travel, use_bullpen=args.bullpen,
                        opener_set=openers, park_factors=park_factors)

    # Evaluate regular season only
    games = games[games["season_type"] == "regular"].copy()

    # Evaluate per season
    print(f"\n{'Season':>6} {'N':>5} {'Team AUC':>9} {'Team+SP':>8} {'SP lift':>8} {'LL':>7}")
    print("-" * 50)
    for yr in args.seasons:
        g = games[(games["season"] == yr) & games["home_win"].notna()]
        if len(g) < 100:
            continue
        y = g["home_win"].values
        t_auc = roc_auc_score(y, g["elo_prob_team"].clip(0.01, 0.99))
        sp_auc = roc_auc_score(y, g["elo_prob"].clip(0.01, 0.99))
        ll = log_loss(y, g["elo_prob"].clip(0.01, 0.99))
        print(f"{yr:>6} {len(g):>5} {t_auc:>9.4f} {sp_auc:>8.4f} {sp_auc - t_auc:>+8.4f} {ll:>7.4f}")

    all_g = games[games["season"].isin(args.seasons) & games["home_win"].notna()]
    y = all_g["home_win"].values
    t_auc = roc_auc_score(y, all_g["elo_prob_team"].clip(0.01, 0.99))
    sp_auc = roc_auc_score(y, all_g["elo_prob"].clip(0.01, 0.99))
    ll = log_loss(y, all_g["elo_prob"].clip(0.01, 0.99))
    print("-" * 50)
    print(f"{'ALL':>6} {len(all_g):>5} {t_auc:>9.4f} {sp_auc:>8.4f} {sp_auc - t_auc:>+8.4f} {ll:>7.4f}")

    # Save predictions
    out = all_g[["game_id", "season", "game_date", "home_team_name", "away_team_name",
                  "elo_prob_team", "elo_prob", "sp_adj_diff", "home_win"]].copy()
    out.to_csv(config.PROJECT_ROOT / "elo_538_predictions.csv", index=False)
    print(f"\nSaved predictions to elo_538_predictions.csv")


if __name__ == "__main__":
    main()
