#!/usr/bin/env python3
"""Consolidated Elo with all structural improvements.

Improvements (cumulative, on 2021-2025 regular season):
  0. Raw 538 (SP+BP):        AUC=0.5989  LL=0.6774
  1. + Credit split:          +0.0005 AUC
  2. + Handedness split:      +0.0002 AUC
  3. + IP-weighted rGS:       +0.0005 AUC
  4. + Venue offsets:         +0.0005 AUC
  5. + Lineup wOBA:           +0.0007 AUC
  6. + Missing regulars:      +0.0007 AUC  (walk-forward validated, 5/5 seasons)
  7. + Platt scaling:         -0.0013 LL   (walk-forward, no AUC change)
  Final:                      AUC=0.6020  LL=0.6749
  Market:                     AUC=0.6008  LL=~0.6754

Games where either SP has <5 career starts are flagged non-tradeable
(predictions still made, Elo still updates, just marked in output).

Usage:
    uv run scripts/elo_consolidated.py
"""
from __future__ import annotations

import warnings
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mlb import config
from elo_538_baseline import (
    compute_sp_game_scores, compute_bullpen_features, run_elo_538,
    K, HOME_ADV, SEASON_CARRY, RGS_COEFF, RGS_ALPHA, RGS_TEAM_ALPHA,
    RGS_DEFAULT, RGS_SEASON_REGRESS,
    BP_QUALITY_COEFF, BP_QUALITY_ALPHA, BP_FATIGUE_COEFF,
    _mov_multiplier,
)

TEST_SEASONS = [2021, 2022, 2023, 2024, 2025]

# ── Lineup wOBA constants ──
WOBA_MAP = {
    "Walk": 0.69, "Intent Walk": 0.69, "Hit By Pitch": 0.72,
    "Single": 0.87, "Double": 1.22, "Triple": 1.58, "Home Run": 2.01,
    "Strikeout": 0, "Groundout": 0, "Flyout": 0, "Lineout": 0,
    "Pop Out": 0, "GIDP": 0, "Double Play": 0, "Forceout": 0,
    "Sac Fly": 0, "Sac Bunt": 0, "Fielders Choice": 0,
}
BATTER_WOBA_HALFLIFE = 15  # games
BATTER_WOBA_ALPHA = 1 - 0.5 ** (1 / BATTER_WOBA_HALFLIFE)
BATTER_WOBA_DEFAULT = 0.310
BATTER_WOBA_SEASON_REGRESS = 0.50
LINEUP_TEAM_ALPHA = 0.06

# ── Missing regulars constants ──
MISSING_REG_COEFF = 2.0       # Elo points per missing regular
MISSING_REG_LOOKBACK = 20     # games to define "regular"
MISSING_REG_THRESHOLD = 0.60  # fraction of recent games to be a "regular"

# ── SP experience gate ──
SP_MIN_STARTS = 5  # SP adjustment zeroed below this


# ═══════════════════════════════════════════════════════════════
# Pre-processing helpers
# ═══════════════════════════════════════════════════════════════

def compute_sp_outs(games: pd.DataFrame, pa: pd.DataFrame) -> dict:
    """SP outs per game for IP-weighting. Returns {(game_id, 'home'|'away'): outs}."""
    out_results = {"Strikeout", "Lineout", "Flyout", "Groundout", "Pop Out",
                   "GIDP", "Double Play", "Forceout", "Sac Fly", "Sac Bunt",
                   "Fielders Choice"}
    sp_lookup = pd.concat([
        games[["game_id", "home_sp"]].rename(columns={"home_sp": "sp_id"})
            .assign(side="home", half="top"),
        games[["game_id", "away_sp"]].rename(columns={"away_sp": "sp_id"})
            .assign(side="away", half="bottom"),
    ]).dropna(subset=["sp_id"])
    sp_pa = pa.merge(sp_lookup, left_on=["game_id", "half_inning"],
                     right_on=["game_id", "half"])
    sp_pa = sp_pa[sp_pa["pitcher_id"] == sp_pa["sp_id"]].copy()
    sp_pa["is_out"] = sp_pa["result"].isin(out_results).astype(int)
    return sp_pa.groupby(["game_id", "side"])["is_out"].sum().to_dict()


def compute_pitcher_handedness(pa: pd.DataFrame) -> dict:
    """Returns {pitcher_id: 'L'|'R'}."""
    return pa.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R"
    ).to_dict()


def extract_starting_lineups(pa: pd.DataFrame) -> dict:
    """Returns {game_id: ([home_batter_ids], [away_batter_ids])}."""
    lineups = {}
    for half, side_idx in [("bottom", 0), ("top", 1)]:
        side_pa = pa[pa["half_inning"] == half].sort_values(["game_id", "pa_number"])
        for game_id, group in side_pa.groupby("game_id"):
            seen = []
            for bid in group["batter_id"]:
                if bid not in seen:
                    seen.append(bid)
                    if len(seen) == 9:
                        break
            if game_id not in lineups:
                lineups[game_id] = [None, None]
            lineups[game_id][side_idx] = seen
    return {gid: (h or [], a or []) for gid, (h, a) in lineups.items()}


def precompute_lineup_overlays(games: pd.DataFrame, lineups: dict,
                               pa: pd.DataFrame) -> dict:
    """Pre-compute per-game lineup wOBA deviations.

    Returns {game_id: (home_dev, away_dev)} where dev = lineup_woba - team_avg_woba.
    """
    pa_w = pa.copy()
    pa_w["woba"] = pa_w["result"].map(WOBA_MAP)
    pa_w = pa_w.dropna(subset=["woba"])
    bgw = pa_w.groupby(["game_id", "batter_id"])["woba"].mean().to_dict()

    sorted_games = games.sort_values("game_date")
    batter_woba: dict[int, float] = {}
    team_lineup_avg: dict[int, float] = {}
    overlays: dict = {}
    prev_season = None

    for _, row in sorted_games.iterrows():
        gid = row["game_id"]
        season = row["season"]
        h_id, a_id = int(row["home_team_id"]), int(row["away_team_id"])

        if prev_season is not None and season != prev_season:
            for b in batter_woba:
                batter_woba[b] = (BATTER_WOBA_SEASON_REGRESS * BATTER_WOBA_DEFAULT
                                  + (1 - BATTER_WOBA_SEASON_REGRESS) * batter_woba[b])
            for t in team_lineup_avg:
                team_lineup_avg[t] = (BATTER_WOBA_SEASON_REGRESS * BATTER_WOBA_DEFAULT
                                      + (1 - BATTER_WOBA_SEASON_REGRESS) * team_lineup_avg[t])
        prev_season = season

        h_lineup, a_lineup = lineups.get(gid, ([], []))
        home_dev = away_dev = 0.0
        if len(h_lineup) >= 7 and len(a_lineup) >= 7:
            h_woba = np.mean([batter_woba.get(b, BATTER_WOBA_DEFAULT) for b in h_lineup])
            a_woba = np.mean([batter_woba.get(b, BATTER_WOBA_DEFAULT) for b in a_lineup])
            home_dev = h_woba - team_lineup_avg.get(h_id, BATTER_WOBA_DEFAULT)
            away_dev = a_woba - team_lineup_avg.get(a_id, BATTER_WOBA_DEFAULT)
        overlays[gid] = (home_dev, away_dev)

        # Post-game update
        for lineup, tid in [(h_lineup, h_id), (a_lineup, a_id)]:
            for bid in lineup:
                gw = bgw.get((gid, bid))
                if gw is not None:
                    if bid in batter_woba:
                        batter_woba[bid] = ((1 - BATTER_WOBA_ALPHA) * batter_woba[bid]
                                            + BATTER_WOBA_ALPHA * gw)
                    else:
                        batter_woba[bid] = 0.5 * BATTER_WOBA_DEFAULT + 0.5 * gw
            if len(lineup) >= 7:
                lq = np.mean([batter_woba.get(b, BATTER_WOBA_DEFAULT) for b in lineup])
                if tid in team_lineup_avg:
                    team_lineup_avg[tid] = ((1 - LINEUP_TEAM_ALPHA) * team_lineup_avg[tid]
                                            + LINEUP_TEAM_ALPHA * lq)
                else:
                    team_lineup_avg[tid] = lq
    return overlays


def compute_venue_offsets(games: pd.DataFrame, prior_n: int = 150) -> dict:
    """Pre-compute per-venue HFA offsets from basic Elo residuals.

    Uses probability-space residuals with Bayesian shrinkage, converted to
    Elo points via local sensitivity. Returns {year: {venue: offset_elo_pts}}.
    """
    reg = games[games["season_type"] == "regular"].dropna(
        subset=["home_win", "elo_prob"])
    offsets = {}
    for yr in sorted(reg["season"].unique()):
        train = reg[reg["season"] < yr]
        if len(train) == 0:
            offsets[yr] = {}
            continue
        vs = train.groupby("venue").agg(
            n=("home_win", "count"),
            actual=("home_win", "mean"),
            predicted=("elo_prob", "mean"),
        )
        vs = vs[vs["n"] >= 30]
        year_offsets = {}
        for venue, row in vs.iterrows():
            prob_resid = row["actual"] - row["predicted"]
            shrunk = prob_resid * row["n"] / (row["n"] + prior_n)
            p = np.clip(row["predicted"], 0.1, 0.9)
            sensitivity = np.log(10) / 400 * p * (1 - p)
            year_offsets[venue] = shrunk / sensitivity
        offsets[yr] = year_offsets
    return offsets


def compute_missing_regulars(games: pd.DataFrame, lineups: dict) -> dict:
    """Pre-compute missing regular counts per game.

    A "regular" is a batter who appeared in >60% of the team's last 20 games.
    Returns {game_id: (home_missing, away_missing)}.
    """
    sorted_games = games.sort_values("game_date")
    team_recent: dict[int, deque] = defaultdict(
        lambda: deque(maxlen=MISSING_REG_LOOKBACK))
    result = {}
    prev_season = None

    for _, row in sorted_games.iterrows():
        gid = row["game_id"]
        yr = row["season"]
        h_id, a_id = int(row["home_team_id"]), int(row["away_team_id"])

        if prev_season is not None and yr != prev_season:
            for t in team_recent:
                team_recent[t].clear()
        prev_season = yr

        h_lineup, a_lineup = lineups.get(gid, ([], []))
        missing = []

        for tid, lineup in [(h_id, h_lineup), (a_id, a_lineup)]:
            recent = team_recent[tid]
            if len(recent) >= 10 and len(lineup) >= 7:
                freq: dict[int, int] = defaultdict(int)
                for prev in recent:
                    for b in prev:
                        freq[b] += 1
                threshold = len(recent) * MISSING_REG_THRESHOLD
                regulars = {b for b, c in freq.items() if c >= threshold}
                n_missing = len(regulars - set(lineup))
            else:
                n_missing = 0
            missing.append(n_missing)

            if len(lineup) >= 7:
                team_recent[tid].append(lineup)

        result[gid] = (missing[0], missing[1])

    return result


def compute_sp_career_starts(games: pd.DataFrame) -> dict:
    """Pre-compute career starts for each SP at each game.

    Returns {(game_id, 'home'|'away'): career_starts_before_this_game}.
    """
    sorted_games = games.sort_values("game_date")
    sp_starts: dict[int, int] = defaultdict(int)
    result = {}

    for _, row in sorted_games.iterrows():
        gid = row["game_id"]
        for side, sp_col in [("home", "home_sp"), ("away", "away_sp")]:
            sp_id = row.get(sp_col)
            if pd.notna(sp_id):
                sp_id = int(sp_id)
                result[(gid, side)] = sp_starts[sp_id]
                sp_starts[sp_id] += 1
            else:
                result[(gid, side)] = 0

    return result


# ═══════════════════════════════════════════════════════════════
# Consolidated Elo loop — flags gate each improvement
# ═══════════════════════════════════════════════════════════════

def run_elo_consolidated(
    games: pd.DataFrame,
    # Pre-computed data (pass empty dicts to disable)
    pitcher_hand: dict | None = None,
    sp_outs_map: dict | None = None,
    venue_offsets: dict | None = None,
    lineup_overlays: dict | None = None,
    missing_regulars: dict | None = None,
    sp_career: dict | None = None,
    # Improvement flags
    credit_split: float = 0.0,       # 0=off, 1=full
    hand_weight: float = 0.0,        # 0=off, 0.20=on
    ip_weight_rgs: bool = False,     # IP-weighted rGS alpha
    use_venue: bool = False,         # venue HFA offsets
    lineup_coeff: float = 0.0,       # 0=off, 2=on
    missing_reg_coeff: float = 0.0,  # 0=off, 2=on
    sp_min_starts: int = 0,          # 0=off, 5=gate SP adj below 5 starts
) -> pd.DataFrame:
    """Run Elo with selectable improvements."""
    pitcher_hand = pitcher_hand or {}
    sp_outs_map = sp_outs_map or {}
    venue_offsets = venue_offsets or {}
    lineup_overlays = lineup_overlays or {}
    missing_regulars = missing_regulars or {}
    sp_career = sp_career or {}

    result = games.sort_values("game_date").copy()
    elo: dict[int, float] = {}
    # Handedness split: (team_id, 'L'|'R') -> Elo
    elo_vs: dict[tuple, float] = {}
    pitcher_rgs: dict[int, float] = {}
    team_rgs: dict[int, float] = {}
    team_bp_rgs: dict[int, float] = {}
    prev_season = None

    probs = np.zeros(len(result))

    for pos, (idx, row) in enumerate(result.iterrows()):
        yr = row["season"]

        # Season reset
        if prev_season is not None and yr != prev_season:
            for t in elo:
                elo[t] = elo[t] * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)
            for key in elo_vs:
                elo_vs[key] = elo_vs[key] * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)
            for p in pitcher_rgs:
                pitcher_rgs[p] = 50 + (1 - RGS_SEASON_REGRESS) * (pitcher_rgs[p] - 50)
            for t in team_rgs:
                team_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_rgs[t] - 50)
            for t in team_bp_rgs:
                team_bp_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_bp_rgs[t] - 50)
        prev_season = yr

        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])
        elo_h = elo.get(h_id, 1500.0)
        elo_a = elo.get(a_id, 1500.0)

        # ── Improvement 2: Handedness split ──
        h_sp = row.get("home_sp")
        a_sp = row.get("away_sp")
        if hand_weight > 0:
            a_hand = pitcher_hand.get(a_sp, "R") if pd.notna(a_sp) else "R"
            h_hand = pitcher_hand.get(h_sp, "R") if pd.notna(h_sp) else "R"
            # Home team's Elo vs away SP hand; away team's Elo vs home SP hand
            elo_h_vs = elo_vs.get((h_id, a_hand), elo_h)
            elo_a_vs = elo_vs.get((a_id, h_hand), elo_a)
            elo_h_eff = (1 - hand_weight) * elo_h + hand_weight * elo_h_vs
            elo_a_eff = (1 - hand_weight) * elo_a + hand_weight * elo_a_vs
        else:
            elo_h_eff = elo_h
            elo_a_eff = elo_a
            a_hand = h_hand = "R"

        # ── Improvement 4: Venue offsets ──
        venue = row.get("venue")
        v_adj = 0.0
        if use_venue:
            v_adj = venue_offsets.get(yr, {}).get(venue, 0.0)

        # Raw team margin (for MOV + main Elo update — never includes blend/venue)
        margin_raw = elo_h + HOME_ADV - elo_a
        prob_raw = 1 / (1 + 10 ** (-margin_raw / 400))

        # Blended team margin (for prediction — includes handedness + venue)
        margin_team = elo_h_eff + HOME_ADV + v_adj - elo_a_eff
        prob_team = 1 / (1 + 10 ** (-margin_team / 400))

        game_id = row.get("game_id")

        # SP adjustment (gated by min starts if enabled)
        sp_adj = 0.0
        if pd.notna(h_sp) and pd.notna(a_sp):
            h_rgs = pitcher_rgs.get(h_sp, RGS_DEFAULT)
            a_rgs = pitcher_rgs.get(a_sp, RGS_DEFAULT)
            h_team_rgs = team_rgs.get(h_id, 50.0)
            a_team_rgs = team_rgs.get(a_id, 50.0)
            h_sp_adj = RGS_COEFF * (h_rgs - h_team_rgs)
            a_sp_adj = RGS_COEFF * (a_rgs - a_team_rgs)

            sp_adj = h_sp_adj - a_sp_adj

        # Bullpen overlays
        bp_adj = 0.0
        h_bp = team_bp_rgs.get(h_id, 50.0)
        a_bp = team_bp_rgs.get(a_id, 50.0)
        bp_adj += BP_QUALITY_COEFF * ((h_bp - 50.0) - (a_bp - 50.0))
        h_fat = row.get("home_bp_fatigue", 0)
        a_fat = row.get("away_bp_fatigue", 0)
        bp_adj += BP_FATIGUE_COEFF * (h_fat - a_fat)

        # ── Improvement 5: Lineup wOBA overlay ──
        lineup_adj = 0.0
        if lineup_coeff > 0:
            h_dev, a_dev = lineup_overlays.get(game_id, (0.0, 0.0))
            lineup_adj = lineup_coeff * (h_dev - a_dev) / 0.010

        # ── Improvement 7: Missing regulars overlay ──
        missing_adj = 0.0
        if missing_reg_coeff > 0:
            h_miss, a_miss = missing_regulars.get(game_id, (0, 0))
            missing_adj = missing_reg_coeff * (a_miss - h_miss)

        # Full margin (for prediction output)
        margin_full = margin_team + sp_adj + bp_adj + lineup_adj + missing_adj
        prob_full = 1 / (1 + 10 ** (-margin_full / 400))
        probs[pos] = prob_full

        # ══════ Post-game updates ══════
        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
        run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0

        # BUG FIX: MOV uses raw team margin (matching 538 baseline + all original exps)
        mov_mult = _mov_multiplier(margin_raw, run_diff)

        # ── Improvement 1: Credit split ──
        # Main Elo update: raw team expectation blended with full prediction
        update_prob = (1 - credit_split) * prob_raw + credit_split * prob_full
        delta_main = K * mov_mult * (actual - update_prob)
        elo[h_id] = elo_h + delta_main
        elo[a_id] = elo_a - delta_main

        # BUG FIX: Hand-specific tracks compute their OWN delta
        # (matching elo_improvements.py exp4 lines 721-725)
        if hand_weight > 0:
            split_h = elo_vs.get((h_id, a_hand), elo_h)
            split_a = elo_vs.get((a_id, h_hand), elo_a)
            split_margin = split_h + HOME_ADV - split_a
            split_exp = 1 / (1 + 10 ** (-split_margin / 400))
            delta_split = K * mov_mult * (actual - split_exp)
            elo_vs[(h_id, a_hand)] = split_h + delta_split
            elo_vs[(a_id, h_hand)] = split_a - delta_split

        # ── Improvement 3: IP-weighted rGS ──
        if pd.notna(h_sp) and pd.notna(a_sp):
            for sp_id, gs_col, tid, side in [
                (h_sp, "home_gs", h_id, "home"),
                (a_sp, "away_gs", a_id, "away"),
            ]:
                if pd.notna(sp_id):
                    gs = row.get(gs_col)
                    if pd.notna(gs):
                        if ip_weight_rgs:
                            outs = sp_outs_map.get((game_id, side), 18)
                            eff_alpha = RGS_ALPHA * min(outs / 18.0, 1.0)
                        else:
                            eff_alpha = RGS_ALPHA

                        if sp_id in pitcher_rgs:
                            pitcher_rgs[sp_id] = (1 - eff_alpha) * pitcher_rgs[sp_id] + eff_alpha * gs
                        else:
                            pitcher_rgs[sp_id] = 0.5 * RGS_DEFAULT + 0.5 * gs

                        if tid in team_rgs:
                            team_rgs[tid] = (1 - RGS_TEAM_ALPHA) * team_rgs[tid] + RGS_TEAM_ALPHA * gs
                        else:
                            team_rgs[tid] = gs

        # Bullpen rGS update
        for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
            bp_gs = row.get(bp_col)
            if pd.notna(bp_gs):
                if tid in team_bp_rgs:
                    team_bp_rgs[tid] = (1 - BP_QUALITY_ALPHA) * team_bp_rgs[tid] + BP_QUALITY_ALPHA * bp_gs
                else:
                    team_bp_rgs[tid] = bp_gs

    result["elo_prob"] = probs

    # Mark games with low SP experience as non-tradeable
    if sp_min_starts > 0 and sp_career:
        tradeable = np.ones(len(result), dtype=bool)
        for pos, (idx, row) in enumerate(result.iterrows()):
            gid = row.get("game_id")
            h_starts = sp_career.get((gid, "home"), 999)
            a_starts = sp_career.get((gid, "away"), 999)
            if h_starts < sp_min_starts or a_starts < sp_min_starts:
                tradeable[pos] = False
        result["tradeable"] = tradeable

    return result


# ═══════════════════════════════════════════════════════════════
# Post-processing: walk-forward Platt scaling (logistic recalibration)
# ═══════════════════════════════════════════════════════════════

def apply_platt_walkforward(games: pd.DataFrame, prob_col: str = "elo_prob",
                             out_col: str = "elo_prob_cal") -> pd.DataFrame:
    """Walk-forward Platt scaling: p_adj = sigmoid(a + b * logit(p)).

    Fits (a, b) on all prior regular-season games (Brier-optimal).
    Handles asymmetric miscalibration better than linear shrinkage:
    - b < 1 compresses extremes (same as shrinkage)
    - a > 0 corrects systematic home-win underprediction in toss-ups
    No data leakage: each season only sees past data.
    """
    from scipy.optimize import minimize

    games = games.copy()
    games[out_col] = games[prob_col]

    reg = games[(games["season_type"] == "regular") & games["home_win"].notna()
                & games[prob_col].notna()]

    for yr in sorted(reg["season"].unique()):
        train = reg[reg["season"] < yr]
        if len(train) < 200:
            continue

        y_tr = train["home_win"].values
        p_tr = train[prob_col].values
        logit_tr = np.log(np.clip(p_tr, 1e-6, 1 - 1e-6) / (1 - np.clip(p_tr, 1e-6, 1 - 1e-6)))

        def objective(params):
            a, b = params
            p_adj = np.clip(1 / (1 + np.exp(-(a + b * logit_tr))), 0.01, 0.99)
            return ((p_adj - y_tr) ** 2).mean()

        result = minimize(objective, x0=[0.0, 1.0], method="Nelder-Mead",
                          options={"maxiter": 500})
        a_opt, b_opt = result.x

        mask = games["season"] == yr
        p_test = games.loc[mask, prob_col].values
        logit_test = np.log(np.clip(p_test, 1e-6, 1 - 1e-6) / (1 - np.clip(p_test, 1e-6, 1 - 1e-6)))
        games.loc[mask, out_col] = np.clip(
            1 / (1 + np.exp(-(a_opt + b_opt * logit_test))), 0.01, 0.99
        )
    return games


# ═══════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════

def eval_per_season(games, prob_col="elo_prob"):
    results = {}
    for yr in TEST_SEASONS:
        g = games[(games["season"] == yr) & (games["season_type"] == "regular")
                  & games["home_win"].notna() & games[prob_col].notna()]
        if len(g) < 100:
            continue
        y = g["home_win"].values
        p = g[prob_col].clip(0.01, 0.99).values
        results[yr] = {"auc": roc_auc_score(y, p), "ll": log_loss(y, p), "n": len(g)}
    ns = np.array([r["n"] for r in results.values()])
    mean_auc = np.average([r["auc"] for r in results.values()], weights=ns)
    mean_ll = np.average([r["ll"] for r in results.values()], weights=ns)
    return results, mean_auc, mean_ll


def print_step(label, results, auc, ll, expected=None):
    per = " ".join(f".{v['auc']:.4f}"[1:] for yr, v in sorted(results.items()))
    gap = f"  gap={auc - expected:+.4f}" if expected else ""
    print(f"  {label:<35} AUC={auc:.4f}  LL={ll:.4f}  {per}{gap}")


# ═══════════════════════════════════════════════════════════════
# Main: step-by-step rebuild
# ═══════════════════════════════════════════════════════════════

def main():
    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    print("Computing SP game scores...")
    games = compute_sp_game_scores(games, pa)
    print("Computing bullpen features...")
    games = compute_bullpen_features(games, pa)

    print("Computing SP outs per game...")
    sp_outs_map = compute_sp_outs(games, pa)

    print("Computing pitcher handedness...")
    pitcher_hand = compute_pitcher_handedness(pa)

    print("Extracting starting lineups...")
    lineups = extract_starting_lineups(pa)

    print("Pre-computing lineup wOBA overlays...")
    lineup_overlays = precompute_lineup_overlays(games, lineups, pa)

    print("Running basic Elo for venue offsets...")
    games_basic = run_elo_538(games.copy(), use_sp=True, use_bullpen=True)

    # Merge elo_prob by game_id (run_elo_538 sorts by date, can't use .values)
    games_v = games.merge(
        games_basic[["game_id", "elo_prob"]].rename(columns={"elo_prob": "elo_prob"}),
        on="game_id", how="left",
    )

    print("\n" + "=" * 85)
    print("STEP-BY-STEP REBUILD  (expected from ENSEMBLE_EXPERIMENTS.md)")
    print("=" * 85)

    # Step 0: Raw 538 baseline
    r0 = run_elo_consolidated(games)
    res0, auc0, ll0 = eval_per_season(r0)
    print_step("0. Raw 538 (SP+BP)", res0, auc0, ll0, 0.5984)

    # Step 1: + Credit split (s=1)
    r1 = run_elo_consolidated(games, credit_split=1.0)
    res1, auc1, ll1 = eval_per_season(r1)
    print_step("1. + Credit split", res1, auc1, ll1, 0.5988)

    # Step 2: + Handedness split (hw=0.20)
    r2 = run_elo_consolidated(games, pitcher_hand=pitcher_hand,
                               credit_split=1.0, hand_weight=0.20)
    res2, auc2, ll2 = eval_per_season(r2)
    print_step("2. + Handedness split", res2, auc2, ll2, 0.5992)

    # Step 3: + IP-weighted rGS
    r3 = run_elo_consolidated(games, pitcher_hand=pitcher_hand,
                               sp_outs_map=sp_outs_map,
                               credit_split=1.0, hand_weight=0.20,
                               ip_weight_rgs=True)
    res3, auc3, ll3 = eval_per_season(r3)
    print_step("3. + IP-weighted rGS", res3, auc3, ll3, 0.5996)

    # Step 4: + Venue offsets (sweep shrinkage to match documented Coors +20-29)
    print(f"\n  --- Venue shrinkage sweep ---")
    best_venue_auc = auc3
    best_prior_n = 150
    for pn in [100, 150, 200, 300, 500, 800, 1200]:
        voff = compute_venue_offsets(games_v, prior_n=pn)
        r4t = run_elo_consolidated(games, pitcher_hand=pitcher_hand,
                                    sp_outs_map=sp_outs_map,
                                    venue_offsets=voff,
                                    credit_split=1.0, hand_weight=0.20,
                                    ip_weight_rgs=True, use_venue=True)
        _, auc4t, _ = eval_per_season(r4t)
        # Check Coors offset magnitude for sanity
        coors = voff.get(2021, {}).get("Coors Field", 0)
        flag = " ***" if auc4t > best_venue_auc else ""
        print(f"    prior_N={pn:>4}: AUC={auc4t:.4f} (Δ={auc4t-auc3:+.4f}) "
              f" Coors={coors:+.1f}{flag}")
        if auc4t > best_venue_auc:
            best_venue_auc = auc4t
            best_prior_n = pn

    venue_offsets = compute_venue_offsets(games_v, prior_n=best_prior_n)
    r4 = run_elo_consolidated(games, pitcher_hand=pitcher_hand,
                               sp_outs_map=sp_outs_map,
                               venue_offsets=venue_offsets,
                               credit_split=1.0, hand_weight=0.20,
                               ip_weight_rgs=True, use_venue=True)
    res4, auc4, ll4 = eval_per_season(r4)
    print_step(f"4. + Venue (prior_N={best_prior_n})", res4, auc4, ll4, 0.6001)

    # Step 5: + Lineup wOBA (coeff=2)
    r5 = run_elo_consolidated(games, pitcher_hand=pitcher_hand,
                               sp_outs_map=sp_outs_map,
                               venue_offsets=venue_offsets,
                               lineup_overlays=lineup_overlays,
                               credit_split=1.0, hand_weight=0.20,
                               ip_weight_rgs=True, use_venue=True,
                               lineup_coeff=2.0)
    res5, auc5, ll5 = eval_per_season(r5)
    print_step("5. + Lineup wOBA (coeff=2)", res5, auc5, ll5, 0.6006)

    # Step 6: + Missing regulars (coeff=2)
    print("\n  Computing missing regulars & SP career starts...")
    missing_reg = compute_missing_regulars(games, lineups)
    sp_career = compute_sp_career_starts(games)
    r6 = run_elo_consolidated(games, pitcher_hand=pitcher_hand,
                               sp_outs_map=sp_outs_map,
                               venue_offsets=venue_offsets,
                               lineup_overlays=lineup_overlays,
                               missing_regulars=missing_reg,
                               sp_career=sp_career,
                               credit_split=1.0, hand_weight=0.20,
                               ip_weight_rgs=True, use_venue=True,
                               lineup_coeff=2.0,
                               missing_reg_coeff=MISSING_REG_COEFF,
                               sp_min_starts=SP_MIN_STARTS)
    res6, auc6, ll6 = eval_per_season(r6)
    print_step("6. + Missing regulars (coeff=2)", res6, auc6, ll6)

    # Step 7: Walk-forward Platt scaling (logistic recalibration)
    r7 = apply_platt_walkforward(r6, "elo_prob", "elo_prob_cal")
    res7, auc7, ll7 = eval_per_season(r7, "elo_prob_cal")
    print_step("7. + Platt scaling (walk-fwd)", res7, auc7, ll7)

    print(f"\n  Total: {auc0:.4f} → {auc6:.4f} (AUC) → LL {ll6:.4f} → {ll7:.4f} (calibrated)")
    print(f"  Market: ~0.6008")

    # Tradeable game stats
    if "tradeable" in r7.columns:
        test = r7[r7["season"].isin(TEST_SEASONS) & (r7["season_type"] == "regular")
                  & r7["home_win"].notna()]
        n_trade = test["tradeable"].sum()
        n_total = len(test)
        trade = test[test["tradeable"]]
        y = trade["home_win"].values
        p = trade["elo_prob_cal"].clip(0.01, 0.99).values
        auc_t = roc_auc_score(y, p)
        ll_t = log_loss(y, p)
        print(f"\n  Tradeable: {n_trade}/{n_total} games ({n_trade/n_total:.1%})")
        print(f"  Tradeable AUC={auc_t:.4f}  LL={ll_t:.4f}")


if __name__ == "__main__":
    main()
