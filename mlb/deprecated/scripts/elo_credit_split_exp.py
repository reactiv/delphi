#!/usr/bin/env python3
"""Elo credit-split experiment: attribute wins to SP vs team properly.

Currently the team Elo update uses prob_team (team-only), ignoring that the
SP/BP overlays already explain part of the outcome. This double-counts: the
team gets full credit for wins its ace drove, AND the ace's rGS goes up.

Fix: blend prob_team with prob_full (including SP/BP) for the team update.
  update_prob = (1-s)*prob_team + s*prob_full
  delta = K * MOV * (actual - update_prob)

When s=0: current behavior (team gets full credit for everything)
When s=1: team only gets credit for the RESIDUAL after SP/BP is accounted for

This should reduce redundancy between team Elo and SP ratings.

Usage:
    uv run scripts/elo_credit_split_exp.py
"""
from __future__ import annotations

import warnings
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


def load_data():
    """Load games + PA data, compute SP game scores and bullpen features."""
    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])

    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    print("Computing SP game scores...")
    games = compute_sp_game_scores(games, pa)

    print("Computing bullpen features...")
    games = compute_bullpen_features(games, pa)

    return games


def eval_per_season(games: pd.DataFrame, prob_col: str):
    """Return dict of season -> AUC and weighted mean."""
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


def print_results(label: str, results: dict, mean_auc: float, mean_ll: float):
    total_n = sum(r["n"] for r in results.values())
    print(f"\n  {label}")
    print(f"    {'Yr':>4} {'N':>5} {'AUC':>7} {'LL':>7}")
    print(f"  {'-'*28}")
    for yr in sorted(results):
        r = results[yr]
        print(f"  {yr:>6} {r['n']:>5} {r['auc']:>7.4f} {r['ll']:>7.4f}")
    print(f"  {'-'*28}")
    print(f"  {'AVG':>6} {total_n:>5} {mean_auc:>7.4f} {mean_ll:>7.4f}")


def run_elo_credit_split(games: pd.DataFrame, split: float = 0.0) -> pd.DataFrame:
    """Run 538 Elo with credit-split between team and SP/BP.

    split=0: current behavior (team update ignores SP/BP)
    split=1: team update uses full margin (SP/BP reduce team credit)

    The key change is ONE line in the update:
      update_prob = (1-split)*prob_team + split*prob_full
      delta = K * MOV * (actual - update_prob)
    """
    result = games.sort_values("game_date").copy()
    elo = {}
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

        # Team-only margin and probability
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

        # Bullpen overlays
        bp_adj = 0.0
        h_bp = team_bp_rgs.get(h_id, 50.0)
        a_bp = team_bp_rgs.get(a_id, 50.0)
        bp_adj += BP_QUALITY_COEFF * ((h_bp - 50.0) - (a_bp - 50.0))
        h_fat = row.get("home_bp_fatigue", 0)
        a_fat = row.get("away_bp_fatigue", 0)
        bp_adj += BP_FATIGUE_COEFF * (h_fat - a_fat)

        # Full margin (for prediction)
        margin_full = margin_team + sp_adj + bp_adj
        prob_full = 1 / (1 + 10 ** (-margin_full / 400))
        probs[pos] = prob_full

        # ── Post-game updates ──
        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
        run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0

        # KEY CHANGE: team update uses blended probability
        # When split > 0, the team gets less credit for outcomes
        # already explained by SP/BP quality
        update_prob = (1 - split) * prob_team + split * prob_full
        mov_mult = _mov_multiplier(margin_team, run_diff)
        delta = K * mov_mult * (actual - update_prob)
        elo[h_id] = elo_h + delta
        elo[a_id] = elo_a - delta

        # Pitcher rGS update (unchanged)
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

        # Bullpen rGS update (unchanged)
        for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
            bp_gs = row.get(bp_col)
            if pd.notna(bp_gs):
                if tid in team_bp_rgs:
                    team_bp_rgs[tid] = (1 - BP_QUALITY_ALPHA) * team_bp_rgs[tid] + BP_QUALITY_ALPHA * bp_gs
                else:
                    team_bp_rgs[tid] = bp_gs

    result["elo_split_prob"] = probs
    return result


def main():
    games = load_data()

    # ── Baseline ──
    print("\n--- Baseline: Standard 538 Elo (K=6, SP+BP) ---")
    baseline = run_elo_538(games, use_sp=True, use_bullpen=True)
    base_results, base_auc, base_ll = eval_per_season(baseline, "elo_prob")
    print_results("Baseline (team gets full credit, split=0)", base_results, base_auc, base_ll)

    # ── Credit split sweep ──
    print(f"\n{'='*65}")
    print("Experiment: Credit split between team Elo and SP/BP")
    print("update_prob = (1-s)*prob_team + s*prob_full")
    print("s=0: team ignores SP/BP (current)")
    print("s=1: team only gets residual credit")
    print(f"{'='*65}")

    print("\n  --- split sweep ---")
    best_s = 0.0
    best_auc = base_auc
    all_sweep = {}
    for s in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        result = run_elo_credit_split(games, split=s)
        results, mean_auc, mean_ll = eval_per_season(result, "elo_split_prob")
        delta = mean_auc - base_auc
        all_sweep[s] = (results, mean_auc, mean_ll)
        print(f"    s={s:.1f}: AUC={mean_auc:.4f}, LL={mean_ll:.4f} (ΔAUC={delta:+.4f})")
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_s = s

    print(f"\n  Best split: {best_s:.1f}, AUC={best_auc:.4f} (Δ={best_auc - base_auc:+.4f})")

    # Fine-tune around best
    if best_s > 0:
        print(f"\n  --- fine-tuning around s={best_s:.1f} ---")
        lo = max(0.0, best_s - 0.1)
        hi = min(1.0, best_s + 0.1)
        for s in np.arange(lo, hi + 0.01, 0.02):
            s = round(s, 2)
            if s in all_sweep:
                continue
            result = run_elo_credit_split(games, split=s)
            results, mean_auc, mean_ll = eval_per_season(result, "elo_split_prob")
            delta = mean_auc - base_auc
            all_sweep[s] = (results, mean_auc, mean_ll)
            print(f"    s={s:.2f}: AUC={mean_auc:.4f} (ΔAUC={delta:+.4f})")
            if mean_auc > best_auc:
                best_auc = mean_auc
                best_s = s

        print(f"\n  Best split (fine): {best_s}, AUC={best_auc:.4f} (Δ={best_auc - base_auc:+.4f})")

    # Per-season breakdown for best
    if best_s in all_sweep:
        results, mean_auc, mean_ll = all_sweep[best_s]
        print_results(f"Credit split (s={best_s})", results, mean_auc, mean_ll)
        print("\n  Per-season deltas:")
        for yr in sorted(results):
            b = base_results[yr]["auc"]
            t = results[yr]["auc"]
            print(f"    {yr}: {b:.4f} → {t:.4f} (Δ={t-b:+.4f})")

    # Also show s=0.5 and s=1.0 per-season
    for s_show in [0.5, 1.0]:
        if s_show in all_sweep and s_show != best_s:
            results, mean_auc, mean_ll = all_sweep[s_show]
            print(f"\n  s={s_show} per-season:")
            for yr in sorted(results):
                b = base_results[yr]["auc"]
                t = results[yr]["auc"]
                print(f"    {yr}: {b:.4f} → {t:.4f} (Δ={t-b:+.4f})")


if __name__ == "__main__":
    main()
