#!/usr/bin/env python3
"""Systematic ablation of Elo overlay features.

Precomputes per-game features from PA data, then tests each as an
additive overlay on top of the tuned 538 baseline (K=6, carry=0.80,
RGS_COEFF=3.5, AUC=0.5980).

Usage:
    uv run scripts/elo_experiments.py
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mlb import config

# ── Baseline parameters (from tuned elo_538_baseline.py) ──
K = 6.0
HOME_ADV = 20.0
SEASON_CARRY = 0.80
RGS_COEFF = 3.5
RGS_ALPHA = 0.15
RGS_TEAM_ALPHA = 0.08
RGS_DEFAULT = 45.0
RGS_SEASON_REGRESS = 0.4

# ── Experiment parameters ──
BULLPEN_COEFF = 2.0       # Elo pts per bullpen rGS unit above team avg
BULLPEN_ALPHA = 0.05      # EWMA decay for team bullpen quality
OFFENSE_COEFF = 8.0       # Elo pts per offensive z-score
OFFENSE_ALPHA = 0.04      # EWMA decay for team offense (per game)
SP_REST_PENALTY = -3.0    # Elo pts for short rest (<=3 days since last start)
SP_REST_BONUS = 0.0       # Elo pts for normal rest (no bonus)
PLATOON_COEFF = 15.0      # Elo pts for full platoon advantage
MOMENTUM_COEFF = 1.5      # Elo pts per residual win in last N games
MOMENTUM_N = 10           # lookback window
BLOWOUT_CAP = 8           # max run_diff for MOV
SP_VOL_COEFF = -0.3       # Elo pts per unit of GS std
FATIGUE_COEFF = -0.5      # Elo pts per bullpen out in last 3 days
ROSTER_COEFF = 3.0        # Elo pts per missing regular
ADAPTIVE_ALPHA_BOOST = 2.0  # multiplier for extreme starts


def _mov_multiplier(elo_margin: float, run_diff: float) -> float:
    expected = (abs(elo_margin)**3 * 5.47e-08
                + abs(elo_margin)**2 * 8.96e-06
                + abs(elo_margin) * 2.45e-03 + 3.4)
    adjusted = ((abs(run_diff) + 1) ** 0.7) * 1.41
    return adjusted / expected if expected > 0 else 1.0


def precompute_features(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Add per-game features from PA data to games dataframe."""
    print("  Precomputing SP game scores...")
    games = _add_sp_game_scores(games, pa)

    print("  Precomputing bullpen quality...")
    games = _add_bullpen_quality(games, pa)

    print("  Precomputing offense quality...")
    games = _add_offense_quality(games, pa)

    print("  Precomputing SP rest days...")
    games = _add_sp_rest(games)

    print("  Precomputing platoon advantage...")
    games = _add_platoon(games, pa)

    print("  Precomputing bullpen fatigue...")
    games = _add_bullpen_fatigue(games, pa)

    print("  Precomputing roster continuity...")
    games = _add_roster_continuity(games, pa)

    return games


def _add_sp_game_scores(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Compute Bill James Game Score for each SP per game."""
    first_pa = pa[pa["inning"] == 1].sort_values(["game_id", "half_inning", "pa_number"])
    starters = first_pa.groupby(["game_id", "half_inning"]).first()["pitcher_id"].reset_index()
    starters = starters.pivot(index="game_id", columns="half_inning", values="pitcher_id")
    starters = starters.rename(columns={"top": "home_sp", "bottom": "away_sp"})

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

    sp_stats["runs_est"] = 0.13 * (sp_stats["hits"] + sp_stats["bbs"]) + 0.37 * sp_stats["hrs"]
    sp_stats["game_score"] = (47.4 + 1.5 * sp_stats["outs"] + sp_stats["ks"]
                              - 2 * sp_stats["bbs"] - 2 * sp_stats["hits"]
                              - 3 * sp_stats["runs_est"] - 4 * sp_stats["hrs"])

    home_gs = sp_stats[sp_stats["side"] == "home_sp"][["game_id", "sp_id", "game_score"]].rename(
        columns={"sp_id": "home_sp", "game_score": "home_gs"})
    away_gs = sp_stats[sp_stats["side"] == "away_sp"][["game_id", "sp_id", "game_score"]].rename(
        columns={"sp_id": "away_sp", "game_score": "away_gs"})

    # Also store SP outs for fatigue/rest
    sp_outs = sp_stats.groupby(["game_id", "side", "sp_id"])["outs"].sum().reset_index()
    home_sp_outs = sp_outs[sp_outs["side"] == "home_sp"][["game_id", "sp_id", "outs"]].rename(
        columns={"sp_id": "home_sp", "outs": "home_sp_outs"})
    away_sp_outs = sp_outs[sp_outs["side"] == "away_sp"][["game_id", "sp_id", "outs"]].rename(
        columns={"sp_id": "away_sp", "outs": "away_sp_outs"})

    result = games.merge(starters, on="game_id", how="left")
    result = result.merge(home_gs, on=["game_id", "home_sp"], how="left")
    result = result.merge(away_gs, on=["game_id", "away_sp"], how="left")
    result = result.merge(home_sp_outs, on=["game_id", "home_sp"], how="left")
    result = result.merge(away_sp_outs, on=["game_id", "away_sp"], how="left")
    return result


def _add_bullpen_quality(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Compute per-game bullpen game score equivalent for each team."""
    if "home_sp" not in games.columns:
        return games

    # Identify reliever PAs
    sp_map = pd.concat([
        games[["game_id", "home_sp"]].rename(columns={"home_sp": "sp_id"}).assign(half_inning="top"),
        games[["game_id", "away_sp"]].rename(columns={"away_sp": "sp_id"}).assign(half_inning="bottom"),
    ])
    pa_rp = pa.merge(sp_map, on=["game_id", "half_inning"])
    pa_rp = pa_rp[pa_rp["pitcher_id"] != pa_rp["sp_id"]].copy()

    hit_results = {"Single", "Double", "Triple", "Home Run"}
    out_results = {"Strikeout", "Lineout", "Flyout", "Groundout", "Pop Out",
                   "GIDP", "Double Play", "Forceout", "Sac Fly", "Sac Bunt", "Fielders Choice"}

    pa_rp["is_out"] = pa_rp["result"].isin(out_results).astype(int)
    pa_rp["is_k"] = (pa_rp["result"] == "Strikeout").astype(int)
    pa_rp["is_bb"] = pa_rp["result"].isin({"Walk", "Intent Walk", "Hit By Pitch"}).astype(int)
    pa_rp["is_hit"] = pa_rp["result"].isin(hit_results).astype(int)
    pa_rp["is_hr"] = (pa_rp["result"] == "Home Run").astype(int)

    # Aggregate per game per team's bullpen (home team pitches top half)
    rp_stats = pa_rp.groupby(["game_id", "half_inning"]).agg(
        outs=("is_out", "sum"), ks=("is_k", "sum"), bbs=("is_bb", "sum"),
        hits=("is_hit", "sum"), hrs=("is_hr", "sum"),
    ).reset_index()

    # Bullpen game score (same formula, normalized per 9 outs)
    rp_stats["runs_est"] = 0.13 * (rp_stats["hits"] + rp_stats["bbs"]) + 0.37 * rp_stats["hrs"]
    rp_stats["raw_gs"] = (47.4 + 1.5 * rp_stats["outs"] + rp_stats["ks"]
                          - 2 * rp_stats["bbs"] - 2 * rp_stats["hits"]
                          - 3 * rp_stats["runs_est"] - 4 * rp_stats["hrs"])
    # Normalize to per-9-outs (same scale as SP game score)
    rp_stats["bp_gs"] = np.where(
        rp_stats["outs"] > 0,
        rp_stats["raw_gs"] * 9 / rp_stats["outs"],
        50.0  # default for no outs
    )

    home_bp = rp_stats[rp_stats["half_inning"] == "top"][["game_id", "bp_gs", "outs"]].rename(
        columns={"bp_gs": "home_bp_gs", "outs": "home_bp_outs"})
    away_bp = rp_stats[rp_stats["half_inning"] == "bottom"][["game_id", "bp_gs", "outs"]].rename(
        columns={"bp_gs": "away_bp_gs", "outs": "away_bp_outs"})

    result = games.merge(home_bp, on="game_id", how="left")
    result = result.merge(away_bp, on="game_id", how="left")
    return result


def _add_offense_quality(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Compute per-game offensive quality for each team.

    Uses a simple wOBA-like metric from PA results.
    """
    weights = {
        "Walk": 0.69, "Hit By Pitch": 0.72, "Intent Walk": 0.69,
        "Single": 0.88, "Double": 1.27, "Triple": 1.62, "Home Run": 2.10,
        "Strikeout": 0.0, "Groundout": 0.0, "Flyout": 0.0, "Lineout": 0.0,
        "Pop Out": 0.0, "GIDP": 0.0, "Double Play": 0.0, "Forceout": 0.0,
        "Sac Fly": 0.0, "Fielders Choice": 0.0, "Field Error": 0.0,
        "Sac Bunt": 0.0,
    }

    pa_copy = pa.copy()
    pa_copy["woba_val"] = pa_copy["result"].map(weights)
    pa_copy = pa_copy.dropna(subset=["woba_val"])

    # Home team bats in bottom half
    home_off = pa_copy[pa_copy["half_inning"] == "bottom"].groupby("game_id")["woba_val"].mean()
    away_off = pa_copy[pa_copy["half_inning"] == "top"].groupby("game_id")["woba_val"].mean()

    games = games.copy()
    games["home_off_woba"] = games["game_id"].map(home_off)
    games["away_off_woba"] = games["game_id"].map(away_off)
    return games


def _add_sp_rest(games: pd.DataFrame) -> pd.DataFrame:
    """Compute days since last start for each SP."""
    if "home_sp" not in games.columns:
        return games

    g = games.sort_values("game_date")
    sp_last_start: dict[int, object] = {}
    home_rest = []
    away_rest = []

    for _, row in g.iterrows():
        h_sp, a_sp = row.get("home_sp"), row.get("away_sp")
        gd = row["game_date"]

        h_rest = (gd - sp_last_start[h_sp]).days if pd.notna(h_sp) and h_sp in sp_last_start else None
        a_rest = (gd - sp_last_start[a_sp]).days if pd.notna(a_sp) and a_sp in sp_last_start else None
        home_rest.append(h_rest)
        away_rest.append(a_rest)

        if pd.notna(h_sp):
            sp_last_start[h_sp] = gd
        if pd.notna(a_sp):
            sp_last_start[a_sp] = gd

    g["home_sp_rest"] = home_rest
    g["away_sp_rest"] = away_rest
    return g


def _add_platoon(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Compute platoon advantage for each team.

    Platoon advantage = fraction of opposing PAs where batter has hand advantage.
    LHB vs RHP or RHB vs LHP = advantaged.
    """
    if "home_sp" not in games.columns:
        return games

    # Get SP handedness per game
    sp_hand = pd.concat([
        games[["game_id", "home_sp"]].rename(columns={"home_sp": "sp_id"}).assign(side="home"),
        games[["game_id", "away_sp"]].rename(columns={"away_sp": "sp_id"}).assign(side="away"),
    ])

    # Recent batting hand distribution per batter (most recent hand used)
    # For simplicity, use per-game lineup hand composition
    # Home batters face away SP, away batters face home SP
    first_inning = pa[pa["inning"] <= 2]  # early innings = more likely full lineup

    # Home lineup batting hand distribution (they bat in bottom half)
    home_batters = first_inning[first_inning["half_inning"] == "bottom"]
    away_batters = first_inning[first_inning["half_inning"] == "top"]

    # Fraction of each side that bats L
    home_lhb = home_batters.groupby("game_id")["batter_side"].apply(
        lambda x: (x == "L").mean()).rename("home_lhb_frac")
    away_lhb = away_batters.groupby("game_id")["batter_side"].apply(
        lambda x: (x == "L").mean()).rename("away_lhb_frac")

    # Get SP handedness from PA data (pitcher_hand in first PA)
    sp_hands = first_inning.groupby(["game_id", "half_inning"]).first()["pitcher_hand"].reset_index()
    sp_hands_pivot = sp_hands.pivot(index="game_id", columns="half_inning", values="pitcher_hand")
    sp_hands_pivot = sp_hands_pivot.rename(columns={"top": "home_sp_hand", "bottom": "away_sp_hand"})

    games = games.merge(home_lhb, on="game_id", how="left")
    games = games.merge(away_lhb, on="game_id", how="left")
    games = games.merge(sp_hands_pivot, on="game_id", how="left")

    # Platoon advantage: home batters vs away SP
    # If away SP is R, home LHB have advantage → platoon = home_lhb_frac
    # If away SP is L, home RHB have advantage → platoon = 1 - home_lhb_frac
    games["home_platoon"] = np.where(
        games["away_sp_hand"] == "R",
        games["home_lhb_frac"],
        1 - games["home_lhb_frac"]
    )
    games["away_platoon"] = np.where(
        games["home_sp_hand"] == "R",
        games["away_lhb_frac"],
        1 - games["away_lhb_frac"]
    )
    return games


def _add_bullpen_fatigue(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Compute recent bullpen workload (outs in last 3 days) per team."""
    if "home_sp" not in games.columns:
        return games

    # Get reliever outs per game per team
    sp_map = pd.concat([
        games[["game_id", "home_team_id", "home_sp"]].rename(
            columns={"home_sp": "sp_id", "home_team_id": "team_id"}).assign(half_inning="top"),
        games[["game_id", "away_team_id", "away_sp"]].rename(
            columns={"away_sp": "sp_id", "away_team_id": "team_id"}).assign(half_inning="bottom"),
    ])

    out_results = {"Strikeout", "Lineout", "Flyout", "Groundout", "Pop Out",
                   "GIDP", "Double Play", "Forceout", "Sac Fly", "Sac Bunt", "Fielders Choice"}

    pa_rp = pa.merge(sp_map, on=["game_id", "half_inning"])
    pa_rp = pa_rp[pa_rp["pitcher_id"] != pa_rp["sp_id"]].copy()
    pa_rp["is_out"] = pa_rp["result"].isin(out_results).astype(int)

    bp_outs = pa_rp.groupby(["game_id", "team_id"])["is_out"].sum().reset_index()
    bp_outs = bp_outs.rename(columns={"is_out": "bp_outs"})
    bp_outs = bp_outs.merge(games[["game_id", "game_date"]].drop_duplicates(), on="game_id")
    bp_outs = bp_outs.sort_values("game_date")

    # Rolling 3-day bullpen outs per team
    team_recent: dict[int, list[tuple]] = defaultdict(list)  # team -> [(date, outs), ...]
    fatigue_map: dict[tuple, float] = {}  # (game_id, team_id) -> recent_bp_outs

    for _, row in bp_outs.iterrows():
        tid = int(row["team_id"])
        gd = row["game_date"]
        gid = row["game_id"]

        # Sum outs from last 3 days (before this game)
        recent = team_recent[tid]
        total = sum(o for d, o in recent if (gd - d).days <= 3 and (gd - d).days > 0)
        fatigue_map[(gid, tid)] = total

        recent.append((gd, row["bp_outs"]))
        # Prune old entries
        team_recent[tid] = [(d, o) for d, o in recent if (gd - d).days <= 5]

    games = games.copy()
    games["home_bp_fatigue"] = games.apply(
        lambda r: fatigue_map.get((r["game_id"], int(r["home_team_id"])), 0), axis=1)
    games["away_bp_fatigue"] = games.apply(
        lambda r: fatigue_map.get((r["game_id"], int(r["away_team_id"])), 0), axis=1)
    return games


def _add_roster_continuity(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Track how many 'regular' batters appear in each game.

    Regular = top 9 batters by PA count in last 20 games for that team.
    """
    g = games.sort_values("game_date")

    # Map game to team for batting side (home bats bottom, away bats top)
    game_teams = pd.concat([
        g[["game_id", "home_team_id", "game_date"]].rename(
            columns={"home_team_id": "team_id"}).assign(half="bottom"),
        g[["game_id", "away_team_id", "game_date"]].rename(
            columns={"away_team_id": "team_id"}).assign(half="top"),
    ])

    pa_team = pa.merge(game_teams, left_on=["game_id", "half_inning"],
                       right_on=["game_id", "half"])

    # Get unique batters per game per team
    game_batters = pa_team.groupby(["game_id", "team_id"])["batter_id"].apply(set).reset_index()
    game_batters = game_batters.merge(
        g[["game_id", "game_date"]].drop_duplicates(), on="game_id")
    game_batters = game_batters.sort_values("game_date")

    # Rolling: track last 20 games' batters per team, count missing regulars
    team_history: dict[int, list[set]] = defaultdict(list)
    continuity_map: dict[tuple, int] = {}

    for _, row in game_batters.iterrows():
        tid = int(row["team_id"])
        gid = row["game_id"]
        today_batters = row["batter_id"]
        history = team_history[tid]

        if len(history) >= 10:
            # Count PA frequency across recent games
            from collections import Counter
            freq = Counter()
            for past_batters in history[-20:]:
                freq.update(past_batters)
            # Top 9 most frequent = "regulars"
            regulars = {b for b, _ in freq.most_common(9)}
            missing = len(regulars - today_batters)
            continuity_map[(gid, tid)] = missing
        else:
            continuity_map[(gid, tid)] = 0

        history.append(today_batters)

    g = g.copy()
    g["home_missing_regulars"] = g.apply(
        lambda r: continuity_map.get((r["game_id"], int(r["home_team_id"])), 0), axis=1)
    g["away_missing_regulars"] = g.apply(
        lambda r: continuity_map.get((r["game_id"], int(r["away_team_id"])), 0), axis=1)
    return g


def run_experiment(games: pd.DataFrame, experiments: dict[str, bool]) -> pd.DataFrame:
    """Run Elo with selected experiment overlays enabled.

    Args:
        games: Pre-processed games with all feature columns.
        experiments: Dict of experiment name -> enabled.

    Returns:
        games with elo_prob added.
    """
    result = games.sort_values("game_date").copy()
    elo = {}
    pitcher_rgs: dict[int, float] = {}
    pitcher_rgs_history: dict[int, list[float]] = defaultdict(list)  # for volatility
    team_rgs: dict[int, float] = {}
    team_bp_rgs: dict[int, float] = {}   # bullpen rolling quality
    team_off: dict[int, float] = {}      # offense rolling wOBA
    team_momentum: dict[int, list[float]] = defaultdict(list)  # recent (actual - expected)
    prev_season = None

    probs = np.zeros(len(result))
    has_sp = "home_sp" in result.columns

    for pos, (idx, row) in enumerate(result.iterrows()):
        yr = row["season"]

        if prev_season is not None and yr != prev_season:
            for t in elo:
                elo[t] = elo[t] * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)
            for p in pitcher_rgs:
                pitcher_rgs[p] = 50 + (1 - RGS_SEASON_REGRESS) * (pitcher_rgs[p] - 50)
            for t in team_rgs:
                team_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_rgs[t] - 50)
            for t in team_bp_rgs:
                team_bp_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_bp_rgs[t] - 50)
            team_off.clear()
            team_momentum.clear()
        prev_season = yr

        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])
        elo_h = elo.get(h_id, 1500.0)
        elo_a = elo.get(a_id, 1500.0)

        margin = elo_h + HOME_ADV - elo_a

        # ── SP overlay (always on) ──
        sp_adj = 0.0
        h_sp = row.get("home_sp") if has_sp else None
        a_sp = row.get("away_sp") if has_sp else None
        if has_sp and pd.notna(h_sp) and pd.notna(a_sp):
            h_rgs = pitcher_rgs.get(h_sp, RGS_DEFAULT)
            a_rgs = pitcher_rgs.get(a_sp, RGS_DEFAULT)
            h_team_rgs = team_rgs.get(h_id, 50.0)
            a_team_rgs = team_rgs.get(a_id, 50.0)
            sp_adj = RGS_COEFF * ((h_rgs - h_team_rgs) - (a_rgs - a_team_rgs))

        # ── Experiment A: Bullpen quality ──
        bp_adj = 0.0
        if experiments.get("bullpen_quality"):
            h_bp = team_bp_rgs.get(h_id, 50.0)
            a_bp = team_bp_rgs.get(a_id, 50.0)
            bp_adj = BULLPEN_COEFF * ((h_bp - 50.0) - (a_bp - 50.0))

        # ── Experiment B: Offense rolling ──
        off_adj = 0.0
        if experiments.get("offense"):
            h_off = team_off.get(h_id, 0.32)  # ~league avg wOBA
            a_off = team_off.get(a_id, 0.32)
            # Z-score relative to league avg
            off_adj = OFFENSE_COEFF * ((h_off - 0.32) / 0.03 - (a_off - 0.32) / 0.03)

        # ── Experiment C: SP rest ──
        sp_rest_adj = 0.0
        if experiments.get("sp_rest"):
            for sp, rest_col, sign in [(h_sp, "home_sp_rest", 1.0), (a_sp, "away_sp_rest", -1.0)]:
                rest = row.get(rest_col)
                if pd.notna(rest):
                    if rest <= 3:
                        sp_rest_adj += sign * SP_REST_PENALTY
                    # Normal rest (4-5 days) = no adjustment

        # ── Experiment D: Platoon ──
        platoon_adj = 0.0
        if experiments.get("platoon"):
            h_plat = row.get("home_platoon")
            a_plat = row.get("away_platoon")
            if pd.notna(h_plat) and pd.notna(a_plat):
                # Center at 0.5 (neutral), positive means home has more platoon advantage
                platoon_adj = PLATOON_COEFF * ((h_plat - 0.5) - (a_plat - 0.5))

        # ── Experiment E: Momentum ──
        momentum_adj = 0.0
        if experiments.get("momentum"):
            h_mom = team_momentum.get(h_id, [])
            a_mom = team_momentum.get(a_id, [])
            h_res = sum(h_mom[-MOMENTUM_N:]) if h_mom else 0
            a_res = sum(a_mom[-MOMENTUM_N:]) if a_mom else 0
            momentum_adj = MOMENTUM_COEFF * (h_res - a_res)

        # ── Experiment G: SP volatility ──
        vol_adj = 0.0
        if experiments.get("sp_volatility") and has_sp:
            for sp, sign in [(h_sp, 1.0), (a_sp, -1.0)]:
                if pd.notna(sp) and sp in pitcher_rgs_history and len(pitcher_rgs_history[sp]) >= 3:
                    vol_adj += sign * SP_VOL_COEFF * np.std(pitcher_rgs_history[sp][-10:])

        # ── Experiment H: Bullpen fatigue ──
        fatigue_adj = 0.0
        if experiments.get("bp_fatigue"):
            h_fat = row.get("home_bp_fatigue", 0)
            a_fat = row.get("away_bp_fatigue", 0)
            fatigue_adj = FATIGUE_COEFF * (h_fat - a_fat)

        # ── Experiment I: Roster continuity ──
        roster_adj = 0.0
        if experiments.get("roster"):
            h_miss = row.get("home_missing_regulars", 0)
            a_miss = row.get("away_missing_regulars", 0)
            roster_adj = ROSTER_COEFF * (a_miss - h_miss)  # missing regulars hurts

        # ── Total margin ──
        total_margin = margin + sp_adj + bp_adj + off_adj + sp_rest_adj + platoon_adj + momentum_adj + vol_adj + fatigue_adj + roster_adj
        prob = 1 / (1 + 10 ** (-total_margin / 400))
        probs[pos] = prob

        # ── Elo update ──
        prob_team = 1 / (1 + 10 ** (-margin / 400))
        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5

        # Experiment F: Blowout dampening
        rd = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0
        if experiments.get("blowout_cap"):
            rd = min(rd, BLOWOUT_CAP)

        mov_mult = _mov_multiplier(margin, rd)
        delta = K * mov_mult * (actual - prob_team)
        elo[h_id] = elo_h + delta
        elo[a_id] = elo_a - delta

        # ── Update rolling features ──
        # SP rGS
        if has_sp:
            for sp_id, gs_col in [(h_sp, "home_gs"), (a_sp, "away_gs")]:
                if pd.notna(sp_id):
                    gs = row.get(gs_col)
                    if pd.notna(gs):
                        alpha = RGS_ALPHA
                        # Experiment J: adaptive alpha
                        if experiments.get("adaptive_alpha"):
                            if gs > 80 or gs < 20:
                                alpha = min(alpha * ADAPTIVE_ALPHA_BOOST, 0.5)

                        if sp_id in pitcher_rgs:
                            pitcher_rgs[sp_id] = (1 - alpha) * pitcher_rgs[sp_id] + alpha * gs
                        else:
                            pitcher_rgs[sp_id] = 0.5 * RGS_DEFAULT + 0.5 * gs

                        pitcher_rgs_history[sp_id].append(gs)

                        tid = h_id if gs_col == "home_gs" else a_id
                        if tid in team_rgs:
                            team_rgs[tid] = (1 - RGS_TEAM_ALPHA) * team_rgs[tid] + RGS_TEAM_ALPHA * gs
                        else:
                            team_rgs[tid] = gs

        # Bullpen rGS update
        for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
            bp_gs = row.get(bp_col)
            if pd.notna(bp_gs):
                if tid in team_bp_rgs:
                    team_bp_rgs[tid] = (1 - BULLPEN_ALPHA) * team_bp_rgs[tid] + BULLPEN_ALPHA * bp_gs
                else:
                    team_bp_rgs[tid] = bp_gs

        # Offense rolling update
        for tid, off_col in [(h_id, "home_off_woba"), (a_id, "away_off_woba")]:
            off = row.get(off_col)
            if pd.notna(off):
                if tid in team_off:
                    team_off[tid] = (1 - OFFENSE_ALPHA) * team_off[tid] + OFFENSE_ALPHA * off
                else:
                    team_off[tid] = off

        # Momentum update
        team_momentum[h_id].append(actual - prob_team)
        team_momentum[a_id].append((1 - actual) - (1 - prob_team))

    result["elo_prob"] = probs
    return result


def evaluate(games: pd.DataFrame, label: str, seasons=range(2021, 2026)):
    """Print per-season and overall AUC."""
    valid = games[games["season"].isin(seasons) & games["home_win"].notna()
                  & (games["season_type"] == "regular")]
    if len(valid) == 0:
        print(f"  {label}: no valid games")
        return 0.0

    y = valid["home_win"].values
    p = valid["elo_prob"].clip(0.01, 0.99)
    auc = roc_auc_score(y, p)

    per_yr = []
    for yr in seasons:
        g = valid[valid["season"] == yr]
        if len(g) > 100:
            per_yr.append(roc_auc_score(g["home_win"].values, g["elo_prob"].clip(0.01, 0.99)))
        else:
            per_yr.append(float("nan"))

    yr_str = " ".join(f"{a:.4f}" for a in per_yr)
    print(f"  {label:30s}  {yr_str}  ALL={auc:.4f}")
    return auc


def main():
    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    print("Precomputing features...")
    games = precompute_features(games, pa)

    print(f"\n{'':>32}  {'2021':>6} {'2022':>6} {'2023':>6} {'2024':>6} {'2025':>6}  {'ALL':>10}")
    print("-" * 95)

    # Baseline (no experiments)
    out = run_experiment(games, {})
    baseline_auc = evaluate(out, "Baseline (SP only)")

    # Individual experiments
    experiments = {
        "bullpen_quality": "A: Bullpen quality rGS",
        "offense": "B: Offense rolling wOBA",
        "sp_rest": "C: SP rest days",
        "platoon": "D: Platoon advantage",
        "momentum": "E: Elo residual momentum",
        "blowout_cap": "F: Blowout dampening",
        "sp_volatility": "G: SP volatility penalty",
        "bp_fatigue": "H: Bullpen fatigue",
        "roster": "I: Roster continuity",
        "adaptive_alpha": "J: Adaptive rGS decay",
    }

    results = {}
    for key, label in experiments.items():
        out = run_experiment(games, {key: True})
        auc = evaluate(out, label)
        results[key] = auc

    # Summary
    print("\n" + "=" * 60)
    print(f"{'Experiment':>35}    {'AUC':>7}  {'ΔAUC':>7}")
    print("-" * 60)
    print(f"{'Baseline':>35}    {baseline_auc:.4f}")
    for key, label in experiments.items():
        delta = results[key] - baseline_auc
        marker = " ***" if delta > 0.0005 else ""
        print(f"{label:>35}    {results[key]:.4f}  {delta:+.4f}{marker}")

    # Stack all winners
    winners = {k for k, v in results.items() if v > baseline_auc + 0.0003}
    if winners:
        print(f"\nStacking winners: {winners}")
        out = run_experiment(games, {k: True for k in winners})
        stacked_auc = evaluate(out, "STACKED WINNERS")
        print(f"\n  Stacked ΔAUC: {stacked_auc - baseline_auc:+.4f}")


if __name__ == "__main__":
    main()
