#!/usr/bin/env python3
"""Elo lineup adjustment: RAPM-style player ratings for batters.

Extends the credit-split idea to individual position players. Instead of
team Elo absorbing all credit for lineup quality, each batter gets a rating
that's updated from game residuals (RAPM-style, equal weight per player).

Pre-game: lineup_adj = COEFF * (mean(batter_ratings) - team_avg_lineup)
Post-game: each batter's rating updated from game residual / 9

This lets the model distinguish "Yankees with Judge" from "Yankees without Judge"
— the biggest information gap between our Elo and market prices.

Usage:
    uv run scripts/elo_lineup_exp.py
"""
from __future__ import annotations

import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mlb import config
from elo_538_baseline import (
    compute_sp_game_scores, compute_bullpen_features,
    K, HOME_ADV, SEASON_CARRY, RGS_COEFF, RGS_ALPHA, RGS_TEAM_ALPHA,
    RGS_DEFAULT, RGS_SEASON_REGRESS,
    BP_QUALITY_COEFF, BP_QUALITY_ALPHA, BP_FATIGUE_COEFF,
    _mov_multiplier,
)

TEST_SEASONS = [2021, 2022, 2023, 2024, 2025]


def extract_starting_lineups(pa: pd.DataFrame) -> dict[int, tuple[list[int], list[int]]]:
    """Extract starting lineups (first 9 unique batters per side) for each game.

    Returns dict of game_id -> (home_lineup, away_lineup) where each lineup
    is a list of up to 9 batter_ids in batting order.
    """
    lineups = {}

    for half, side_name in [("bottom", "home"), ("top", "away")]:
        side_pa = pa[pa["half_inning"] == half].sort_values(["game_id", "pa_number"])
        for game_id, group in side_pa.groupby("game_id"):
            # First 9 unique batters in PA order = starting lineup
            seen = []
            for bid in group["batter_id"]:
                if bid not in seen:
                    seen.append(bid)
                    if len(seen) == 9:
                        break
            if game_id not in lineups:
                lineups[game_id] = [None, None]
            if side_name == "home":
                lineups[game_id][0] = seen
            else:
                lineups[game_id][1] = seen

    return {gid: (h or [], a or []) for gid, (h, a) in lineups.items()}


def run_elo_with_lineup(games: pd.DataFrame,
                         lineups: dict,
                         credit_split: float = 1.0,
                         lineup_coeff: float = 1.0,
                         k_batter: float = 0.5,
                         batter_regress: float = 0.6,
                         ) -> pd.DataFrame:
    """Run Elo with lineup quality adjustment.

    Each batter gets a rating (like a mini-Elo) updated from game residuals.
    The lineup adjustment is the mean batter rating deviation from team average.

    Args:
        lineup_coeff: Elo points per unit of lineup quality deviation
        k_batter: learning rate for individual batter ratings (per game, split by 9)
        batter_regress: season-to-season regression toward 0 (0.6 = regress 60%)
    """
    result = games.sort_values("game_date").copy()
    elo = {}
    pitcher_rgs: dict[int, float] = {}
    team_rgs: dict[int, float] = {}
    team_bp_rgs: dict[int, float] = {}
    batter_rating: dict[int, float] = {}   # per-batter RAPM rating
    team_lineup_avg: dict[int, float] = {}  # rolling avg of team's lineup ratings
    prev_season = None

    LINEUP_TEAM_ALPHA = 0.06  # EWMA for team avg lineup quality

    probs = np.full(len(result), np.nan)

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
            # Regress batter ratings toward 0
            for b in batter_rating:
                batter_rating[b] *= (1 - batter_regress)
            # Regress team lineup averages
            for t in team_lineup_avg:
                team_lineup_avg[t] *= (1 - batter_regress)
        prev_season = yr

        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])
        elo_h = elo.get(h_id, 1500.0)
        elo_a = elo.get(a_id, 1500.0)

        # Standard team margin
        margin_team = elo_h + HOME_ADV - elo_a
        prob_team = 1 / (1 + 10 ** (-margin_team / 400))

        # SP adjustment
        sp_adj = 0.0
        h_sp = row.get("home_sp")
        a_sp = row.get("away_sp")
        if pd.notna(h_sp) and pd.notna(a_sp):
            h_rgs = pitcher_rgs.get(h_sp, RGS_DEFAULT)
            a_rgs = pitcher_rgs.get(a_sp, RGS_DEFAULT)
            h_team_rgs = team_rgs.get(h_id, 50.0)
            a_team_rgs = team_rgs.get(a_id, 50.0)
            sp_adj = RGS_COEFF * ((h_rgs - h_team_rgs) - (a_rgs - a_team_rgs))

        # BP overlays
        bp_adj = 0.0
        if "home_bp_gs" in result.columns:
            h_bp = team_bp_rgs.get(h_id, 50.0)
            a_bp = team_bp_rgs.get(a_id, 50.0)
            bp_adj += BP_QUALITY_COEFF * ((h_bp - 50.0) - (a_bp - 50.0))
            h_fat = row.get("home_bp_fatigue", 0)
            a_fat = row.get("away_bp_fatigue", 0)
            if pd.notna(h_fat) and pd.notna(a_fat):
                bp_adj += BP_FATIGUE_COEFF * (h_fat - a_fat)

        # ── LINEUP ADJUSTMENT ──
        lineup_adj = 0.0
        game_id = row.get("game_id")
        h_lineup, a_lineup = lineups.get(game_id, ([], []))

        if lineup_coeff > 0 and len(h_lineup) >= 7 and len(a_lineup) >= 7:
            # Mean batter rating for today's lineup
            h_lineup_quality = np.mean([batter_rating.get(b, 0.0) for b in h_lineup])
            a_lineup_quality = np.mean([batter_rating.get(b, 0.0) for b in a_lineup])

            # Deviation from team's average lineup quality
            h_team_avg = team_lineup_avg.get(h_id, 0.0)
            a_team_avg = team_lineup_avg.get(a_id, 0.0)

            lineup_adj = lineup_coeff * ((h_lineup_quality - h_team_avg) -
                                          (a_lineup_quality - a_team_avg))

        # Full margin
        margin_full = margin_team + sp_adj + bp_adj + lineup_adj
        prob_full = 1 / (1 + 10 ** (-margin_full / 400))
        probs[pos] = prob_full

        # ── Post-game updates ──
        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
        run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0

        # Credit split: team update uses full margin
        update_prob = (1 - credit_split) * prob_team + credit_split * prob_full
        mov_mult = _mov_multiplier(elo_h + HOME_ADV - elo_a, run_diff)
        delta = K * mov_mult * (actual - update_prob)
        elo[h_id] = elo_h + delta
        elo[a_id] = elo_a - delta

        # SP rGS update
        if pd.notna(h_sp) and pd.notna(a_sp):
            for sp_id, gs_col in [(h_sp, "home_gs"), (a_sp, "away_gs")]:
                if pd.notna(sp_id):
                    gs = row.get(gs_col)
                    if pd.notna(gs):
                        if sp_id in pitcher_rgs:
                            pitcher_rgs[sp_id] = (1 - RGS_ALPHA) * pitcher_rgs[sp_id] + RGS_ALPHA * gs
                        else:
                            pitcher_rgs[sp_id] = 0.5 * RGS_DEFAULT + 0.5 * gs
                        tid = h_id if gs_col == "home_gs" else a_id
                        if tid in team_rgs:
                            team_rgs[tid] = (1 - RGS_TEAM_ALPHA) * team_rgs[tid] + RGS_TEAM_ALPHA * gs
                        else:
                            team_rgs[tid] = gs

        # BP update
        if "home_bp_gs" in result.columns:
            for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
                bp_gs = row.get(bp_col)
                if pd.notna(bp_gs):
                    if tid in team_bp_rgs:
                        team_bp_rgs[tid] = (1 - BP_QUALITY_ALPHA) * team_bp_rgs[tid] + BP_QUALITY_ALPHA * bp_gs
                    else:
                        team_bp_rgs[tid] = bp_gs

        # ── BATTER RATING UPDATE (RAPM-style) ──
        if k_batter > 0:
            # Game residual from full prediction
            game_residual = actual - prob_full

            # Each batter gets equal credit for the residual
            if len(h_lineup) >= 7:
                per_batter = k_batter * game_residual / len(h_lineup)
                for bid in h_lineup:
                    batter_rating[bid] = batter_rating.get(bid, 0.0) + per_batter
            if len(a_lineup) >= 7:
                per_batter = k_batter * game_residual / len(a_lineup)
                for bid in a_lineup:
                    batter_rating[bid] = batter_rating.get(bid, 0.0) - per_batter

            # Update team lineup averages
            if len(h_lineup) >= 7:
                h_lq = np.mean([batter_rating.get(b, 0.0) for b in h_lineup])
                if h_id in team_lineup_avg:
                    team_lineup_avg[h_id] = (1 - LINEUP_TEAM_ALPHA) * team_lineup_avg[h_id] + LINEUP_TEAM_ALPHA * h_lq
                else:
                    team_lineup_avg[h_id] = h_lq
            if len(a_lineup) >= 7:
                a_lq = np.mean([batter_rating.get(b, 0.0) for b in a_lineup])
                if a_id in team_lineup_avg:
                    team_lineup_avg[a_id] = (1 - LINEUP_TEAM_ALPHA) * team_lineup_avg[a_id] + LINEUP_TEAM_ALPHA * a_lq
                else:
                    team_lineup_avg[a_id] = a_lq

    result["elo_lineup_prob"] = probs
    return result


def eval_per_season(games, prob_col):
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

    print("Extracting starting lineups...")
    lineups = extract_starting_lineups(pa)
    games_with_lineup = sum(1 for gid in games["game_id"] if gid in lineups
                            and len(lineups[gid][0]) >= 7 and len(lineups[gid][1]) >= 7)
    print(f"  {games_with_lineup}/{len(games)} games have full lineups")

    # Baseline (credit_split=1, no lineup)
    print("\n--- Baseline (credit_split=1, no lineup) ---")
    baseline = run_elo_with_lineup(games, lineups, credit_split=1.0,
                                    lineup_coeff=0.0, k_batter=0.0)
    base_results, base_auc, base_ll = eval_per_season(baseline, "elo_lineup_prob")
    total_n = sum(r["n"] for r in base_results.values())
    print(f"  AUC={base_auc:.4f}, LL={base_ll:.4f}")

    # ── Sweep lineup_coeff and k_batter ──
    print(f"\n{'='*65}")
    print("RAPM-style lineup adjustment")
    print(f"{'='*65}")

    # First: sweep k_batter at fixed lineup_coeff=1.0
    print("\n  --- k_batter sweep (lineup_coeff=1.0) ---")
    for kb in [0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0]:
        result = run_elo_with_lineup(games, lineups, credit_split=1.0,
                                      lineup_coeff=1.0, k_batter=kb)
        results, auc, ll = eval_per_season(result, "elo_lineup_prob")
        per = " ".join(f"{yr}:{v['auc']:.4f}" for yr, v in sorted(results.items()))
        print(f"    k={kb:.1f}: AUC={auc:.4f} (Δ={auc-base_auc:+.4f})  {per}")

    # Then: sweep lineup_coeff at best k_batter
    print("\n  --- lineup_coeff sweep (k_batter=1.0) ---")
    for lc in [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0]:
        result = run_elo_with_lineup(games, lineups, credit_split=1.0,
                                      lineup_coeff=lc, k_batter=1.0)
        results, auc, ll = eval_per_season(result, "elo_lineup_prob")
        per = " ".join(f"{yr}:{v['auc']:.4f}" for yr, v in sorted(results.items()))
        print(f"    coeff={lc:.1f}: AUC={auc:.4f} (Δ={auc-base_auc:+.4f})  {per}")

    # Regression sweep
    print("\n  --- batter_regress sweep (k=1.0, coeff=1.0) ---")
    for reg in [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]:
        result = run_elo_with_lineup(games, lineups, credit_split=1.0,
                                      lineup_coeff=1.0, k_batter=1.0,
                                      batter_regress=reg)
        results, auc, ll = eval_per_season(result, "elo_lineup_prob")
        print(f"    regress={reg:.1f}: AUC={auc:.4f} (Δ={auc-base_auc:+.4f})")


if __name__ == "__main__":
    main()
