#!/usr/bin/env python3
"""Experiment: career-average pitcher regression instead of league average.

Current baseline: pitcher rGS regresses 40% toward 50 (league avg) between
seasons, and unknown pitchers default to 45.

Insight from nfeloqb (NFL): regress toward rolling career average instead.
An ace with career rGS=65 should regress toward 65, not 50. A journeyman
with career rGS=40 should regress toward 40, not 50.

This also affects within-season initialization: a pitcher's first appearance
should use their career average (if known) rather than RGS_DEFAULT=45.

Variants tested:
  A. Career-avg season regression (between seasons, regress toward career avg)
  B. Career-avg initialization (first appearance uses career avg, not 45)
  C. Both A + B
  D. Varying the regression strength

Usage:
    uv run scripts/elo_career_avg_experiment.py
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mlb import config

# ── Elo parameters (from tuned baseline) ──
K = 6.0
HOME_ADV = 20.0
SEASON_CARRY = 0.80
RGS_COEFF = 3.5
RGS_ALPHA = 0.15
RGS_TEAM_ALPHA = 0.08
RGS_DEFAULT = 45.0
RGS_SEASON_REGRESS = 0.4
BP_QUALITY_COEFF = 0.75
BP_ALPHA = 0.06
BP_FATIGUE_COEFF = -0.7


def _mov_multiplier(elo_margin: float, run_diff: float) -> float:
    expected = (abs(elo_margin) ** 3 * 5.47e-08
                + abs(elo_margin) ** 2 * 8.96e-06
                + abs(elo_margin) * 2.45e-03 + 3.4)
    adjusted = ((abs(run_diff) + 1) ** 0.7) * 1.41
    return adjusted / expected if expected > 0 else 1.0


def precompute_sp_bp(games: pd.DataFrame, pa: pd.DataFrame) -> pd.DataFrame:
    """Compute SP game score and bullpen features."""
    first_pa = pa[pa["inning"] == 1].sort_values(["game_id", "half_inning", "pa_number"])
    starters = first_pa.groupby(["game_id", "half_inning"]).first()["pitcher_id"].reset_index()
    starters = starters.pivot(index="game_id", columns="half_inning", values="pitcher_id")
    starters = starters.rename(columns={"top": "home_sp", "bottom": "away_sp"})
    games = games.merge(starters, on="game_id", how="left")

    hit_results = {"Single", "Double", "Triple", "Home Run"}
    out_results = {"Strikeout", "Lineout", "Flyout", "Groundout", "Pop Out",
                   "GIDP", "Double Play", "Forceout", "Sac Fly", "Sac Bunt",
                   "Fielders Choice", "Fielders Choice Out", "Bunt Groundout",
                   "Bunt Pop Out", "Bunt Lineout", "Field Out", "Batter Out",
                   "Triple Play", "Strikeout Double Play",
                   "Sac Bunt Double Play", "Sac Fly Double Play", "Runner Double Play"}

    pa_c = pa.copy()
    pa_c["is_out"] = pa_c["result"].isin(out_results).astype(int)
    pa_c["is_k"] = pa_c["result"].str.startswith("Strikeout").astype(int)
    pa_c["is_bb"] = pa_c["result"].isin({"Walk", "Intent Walk", "Hit By Pitch"}).astype(int)
    pa_c["is_hit"] = pa_c["result"].isin(hit_results).astype(int)
    pa_c["is_hr"] = (pa_c["result"] == "Home Run").astype(int)

    sp_lookup = games[["game_id", "home_sp", "away_sp"]].dropna(subset=["home_sp", "away_sp"])
    pa_sp = pa_c.merge(sp_lookup, on="game_id")

    for side, sp_col, half in [("home", "home_sp", "top"), ("away", "away_sp", "bottom")]:
        mask = (pa_sp["half_inning"] == half) & (pa_sp["pitcher_id"] == pa_sp[sp_col])
        sp_stats = pa_sp[mask].groupby("game_id").agg(
            outs=("is_out", "sum"), ks=("is_k", "sum"), bbs=("is_bb", "sum"),
            hits=("is_hit", "sum"), hrs=("is_hr", "sum")).reset_index()
        sp_stats["runs_est"] = 0.13 * (sp_stats["hits"] + sp_stats["bbs"]) + 0.37 * sp_stats["hrs"]
        sp_stats[f"{side}_gs"] = (47.4 + 1.5 * sp_stats["outs"] + sp_stats["ks"]
                                  - 2 * sp_stats["bbs"] - 2 * sp_stats["hits"]
                                  - 3 * sp_stats["runs_est"] - 4 * sp_stats["hrs"])
        games = games.merge(sp_stats[["game_id", f"{side}_gs"]], on="game_id", how="left")

    for side, sp_col, half in [("home", "home_sp", "top"), ("away", "away_sp", "bottom")]:
        mask = (pa_sp["half_inning"] == half) & (pa_sp["pitcher_id"] != pa_sp[sp_col])
        rp_stats = pa_sp[mask].groupby("game_id").agg(
            outs=("is_out", "sum"), ks=("is_k", "sum"), bbs=("is_bb", "sum"),
            hits=("is_hit", "sum"), hrs=("is_hr", "sum")).reset_index()
        rp_stats["runs_est"] = 0.13 * (rp_stats["hits"] + rp_stats["bbs"]) + 0.37 * rp_stats["hrs"]
        raw_gs = (47.4 + 1.5 * rp_stats["outs"] + rp_stats["ks"]
                  - 2 * rp_stats["bbs"] - 2 * rp_stats["hits"]
                  - 3 * rp_stats["runs_est"] - 4 * rp_stats["hrs"])
        rp_stats[f"{side}_bp_gs"] = np.where(rp_stats["outs"] > 0, raw_gs * 9.0 / rp_stats["outs"], 50.0)
        games = games.merge(rp_stats[["game_id", f"{side}_bp_gs"]], on="game_id", how="left")

    games = games.sort_values("game_date")
    bp_outs = {}
    for side, sp_col, half in [("home", "home_sp", "top"), ("away", "away_sp", "bottom")]:
        mask = (pa_sp["half_inning"] == half) & (pa_sp["pitcher_id"] != pa_sp[sp_col])
        bp_outs[side] = pa_sp[mask].groupby("game_id")["is_out"].sum()

    team_recent: dict[int, list[tuple]] = {}
    h_fat, a_fat = [], []
    for _, row in games.iterrows():
        gid, gd = row["game_id"], row["game_date"]
        h_id, a_id = int(row["home_team_id"]), int(row["away_team_id"])
        for tid, fat_list, side in [(h_id, h_fat, "home"), (a_id, a_fat, "away")]:
            recent = team_recent.get(tid, [])
            total = sum(o for d, o in recent if 0 < (gd - d).days <= 3)
            fat_list.append(total)
            outs = bp_outs[side].get(gid, 0)
            recent.append((gd, float(outs)))
            team_recent[tid] = [(d, o) for d, o in recent if (gd - d).days <= 5]

    games["home_bp_fatigue"] = h_fat
    games["away_bp_fatigue"] = a_fat
    return games


def run_elo(
    games: pd.DataFrame,
    career_init: bool = False,
    career_regress: bool = False,
    regress_strength: float = RGS_SEASON_REGRESS,
    career_alpha: float = 0.05,
    sp_alpha: float = RGS_ALPHA,
    team_sp_alpha: float = RGS_TEAM_ALPHA,
    bp_alpha: float = BP_ALPHA,
) -> pd.DataFrame:
    """Run Elo with configurable EWMA alphas and optional career regression."""
    result = games.sort_values("game_date").copy()

    elo: dict[int, float] = {}
    pitcher_rgs: dict[int, float] = {}
    team_rgs: dict[int, float] = {}
    team_bp_rgs: dict[int, float] = {}

    # Career tracking: separate slow EWMA for each pitcher's career average
    pitcher_career: dict[int, float] = {}  # career rolling GS average
    pitcher_starts: dict[int, int] = {}    # number of starts tracked

    prev_season = None
    probs = np.zeros(len(result))

    for pos, (idx, row) in enumerate(result.iterrows()):
        yr = row["season"]

        if prev_season is not None and yr != prev_season:
            for t in elo:
                elo[t] = elo[t] * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)

            if career_regress:
                # Regress toward career average instead of 50
                for p in pitcher_rgs:
                    target = pitcher_career.get(p, 50.0)
                    pitcher_rgs[p] = target + (1 - regress_strength) * (pitcher_rgs[p] - target)
            else:
                for p in pitcher_rgs:
                    pitcher_rgs[p] = 50 + (1 - regress_strength) * (pitcher_rgs[p] - 50)

            for t in team_rgs:
                team_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_rgs[t] - 50)
            for t in team_bp_rgs:
                team_bp_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_bp_rgs[t] - 50)
        prev_season = yr

        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])
        elo_h = elo.get(h_id, 1500.0)
        elo_a = elo.get(a_id, 1500.0)

        margin = elo_h + HOME_ADV - elo_a

        # SP overlay
        sp_adj = 0.0
        h_sp = row.get("home_sp")
        a_sp = row.get("away_sp")
        if pd.notna(h_sp) and pd.notna(a_sp):
            # Get pitcher rGS — use career avg for unknown pitchers if career_init
            if career_init:
                h_default = pitcher_career.get(h_sp, RGS_DEFAULT)
                a_default = pitcher_career.get(a_sp, RGS_DEFAULT)
            else:
                h_default = RGS_DEFAULT
                a_default = RGS_DEFAULT

            h_rgs = pitcher_rgs.get(h_sp, h_default)
            a_rgs = pitcher_rgs.get(a_sp, a_default)
            h_team_rgs = team_rgs.get(h_id, 50.0)
            a_team_rgs = team_rgs.get(a_id, 50.0)
            sp_adj = RGS_COEFF * ((h_rgs - h_team_rgs) - (a_rgs - a_team_rgs))

        # BP quality overlay
        h_bp = team_bp_rgs.get(h_id, 50.0)
        a_bp = team_bp_rgs.get(a_id, 50.0)
        bp_adj = BP_QUALITY_COEFF * ((h_bp - 50.0) - (a_bp - 50.0))

        # BP fatigue overlay
        fat_diff = row.get("home_bp_fatigue", 0) - row.get("away_bp_fatigue", 0)
        bp_adj += BP_FATIGUE_COEFF * fat_diff

        total_margin = margin + sp_adj + bp_adj
        prob = 1 / (1 + 10 ** (-total_margin / 400))
        probs[pos] = prob

        # Elo update
        prob_team = 1 / (1 + 10 ** (-margin / 400))
        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
        rd = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0
        mov_mult = _mov_multiplier(margin, rd)
        delta = K * mov_mult * (actual - prob_team)
        elo[h_id] = elo_h + delta
        elo[a_id] = elo_a - delta

        # Update pitcher rGS and career tracker
        for sp_id, gs_col, tid in [(h_sp, "home_gs", h_id), (a_sp, "away_gs", a_id)]:
            if pd.notna(sp_id):
                gs = row.get(gs_col)
                if pd.notna(gs):
                    # Update rGS (fast EWMA)
                    if sp_id in pitcher_rgs:
                        pitcher_rgs[sp_id] = (1 - sp_alpha) * pitcher_rgs[sp_id] + sp_alpha * gs
                    else:
                        if career_init and sp_id in pitcher_career:
                            # First appearance this context: blend career avg with game
                            pitcher_rgs[sp_id] = 0.5 * pitcher_career[sp_id] + 0.5 * gs
                        else:
                            pitcher_rgs[sp_id] = 0.5 * RGS_DEFAULT + 0.5 * gs

                    # Update career tracker (slow EWMA — long memory)
                    n = pitcher_starts.get(sp_id, 0)
                    if sp_id in pitcher_career:
                        pitcher_career[sp_id] = (1 - career_alpha) * pitcher_career[sp_id] + career_alpha * gs
                    else:
                        # First start ever: strong prior toward league avg
                        pitcher_career[sp_id] = 0.7 * 50.0 + 0.3 * gs
                    pitcher_starts[sp_id] = n + 1

                    # Update team rGS
                    if tid in team_rgs:
                        team_rgs[tid] = (1 - team_sp_alpha) * team_rgs[tid] + team_sp_alpha * gs
                    else:
                        team_rgs[tid] = gs

        # Update bullpen rGS
        for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
            bp_gs = row.get(bp_col)
            if pd.notna(bp_gs):
                if tid in team_bp_rgs:
                    team_bp_rgs[tid] = (1 - bp_alpha) * team_bp_rgs[tid] + bp_alpha * bp_gs
                else:
                    team_bp_rgs[tid] = bp_gs

    result["elo_prob"] = probs
    return result


def evaluate(games: pd.DataFrame, label: str, seasons=range(2021, 2026)) -> float:
    valid = games[games["season"].isin(seasons) & games["home_win"].notna()
                  & (games["season_type"] == "regular")]
    if len(valid) == 0:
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
    print(f"  {label:45s}  {yr_str}  ALL={auc:.4f}")
    return auc


def main():
    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    print("Precomputing SP + BP features...")
    games = precompute_sp_bp(games, pa)

    print(f"\n{'':>47}  {'2021':>6} {'2022':>6} {'2023':>6} {'2024':>6} {'2025':>6}  {'ALL':>10}")
    print("-" * 110)

    # Baseline
    out = run_elo(games)
    baseline = evaluate(out, "Baseline (sp=0.15, team=0.08, bp=0.06)")

    # V1 torch alphas (all three at once)
    print()
    out = run_elo(games, sp_alpha=0.077, team_sp_alpha=0.020, bp_alpha=0.132)
    evaluate(out, "V1 torch all 3 (sp=.077 team=.020 bp=.132)")

    # Individual alpha sweeps
    print("\n  --- SP alpha sweep (others at baseline) ---")
    for a in [0.05, 0.077, 0.10, 0.12, 0.15, 0.20, 0.25]:
        out = run_elo(games, sp_alpha=a)
        evaluate(out, f"SP alpha={a:.3f}")

    print("\n  --- Team SP alpha sweep ---")
    for a in [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]:
        out = run_elo(games, team_sp_alpha=a)
        evaluate(out, f"Team SP alpha={a:.2f}")

    print("\n  --- BP alpha sweep ---")
    for a in [0.03, 0.06, 0.09, 0.12, 0.15, 0.20]:
        out = run_elo(games, bp_alpha=a)
        evaluate(out, f"BP alpha={a:.2f}")

    print(f"\n  Baseline AUC: {baseline:.4f}")
    print(f"  Market AUC:   0.6008")


if __name__ == "__main__":
    main()
