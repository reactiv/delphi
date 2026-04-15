#!/usr/bin/env python3
"""Focused experiments to improve the base Elo model.

Tests ideas that were either untried or poorly tested in the 538 baseline:
  1. Probability shrinkage (cheapest remaining win per Birdland Metrics)
  2. SP handedness split (different RGS_COEFF for LHP vs RHP)
  3. Lineup platoon score (interaction: lineup handedness vs SP hand)
  4. Split Elo by opposing SP handedness (structural change)

All experiments modify the Elo loop directly — no LGB, no market.
Evaluated on 2021-2025 regular season, same as ELO_538_BASELINE.md.

Usage:
    uv run scripts/elo_improvements.py
"""
from __future__ import annotations

import warnings
from collections import defaultdict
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

    return games, pa


def eval_predictions(games: pd.DataFrame, prob_col: str, label: str):
    """Evaluate a probability column across test seasons."""
    results = []
    for yr in TEST_SEASONS:
        g = games[(games["season"] == yr) & (games["season_type"] == "regular")
                  & games["home_win"].notna()]
        if len(g) < 100:
            continue
        y = g["home_win"].values
        p = g[prob_col].clip(0.01, 0.99).values
        auc = roc_auc_score(y, p)
        ll = log_loss(y, p)
        results.append({"season": yr, "n": len(g), "auc": auc, "ll": ll})

    ns = np.array([r["n"] for r in results])
    mean_auc = np.average([r["auc"] for r in results], weights=ns)
    mean_ll = np.average([r["ll"] for r in results], weights=ns)

    print(f"\n  {label}")
    print(f"  {'Season':>6} {'N':>5} {'AUC':>7} {'LL':>7}")
    print(f"  {'-'*30}")
    for r in results:
        print(f"  {r['season']:>6} {r['n']:>5} {r['auc']:>7.4f} {r['ll']:>7.4f}")
    print(f"  {'-'*30}")
    print(f"  {'MEAN':>6} {ns.sum():>5} {mean_auc:>7.4f} {mean_ll:>7.4f}")
    return mean_auc


# ── Experiment 1: Probability Shrinkage ──

def exp1_shrinkage(games: pd.DataFrame):
    """Test shrinking Elo probabilities toward 50%.

    p' = alpha * p + (1 - alpha) * 0.5

    Also test Platt scaling: p' = sigmoid(a * logit(p) + b)
    """
    print(f"\n{'#'*65}")
    print(f"# EXPERIMENT 1: Probability Shrinkage")
    print(f"{'#'*65}")

    # First run baseline Elo to get elo_prob
    games = run_elo_538(games, use_sp=True, use_bullpen=True)
    baseline = eval_predictions(games, "elo_prob", "Baseline (no shrinkage)")

    # Simple shrinkage sweep
    print(f"\n  --- Shrinkage sweep: p' = α*p + (1-α)*0.5 ---")
    best_alpha, best_auc = 1.0, baseline
    for alpha in np.arange(0.80, 1.01, 0.01):
        games[f"shrunk_{alpha:.2f}"] = alpha * games["elo_prob"] + (1 - alpha) * 0.5
        reg = games[(games["season_type"] == "regular") & games["home_win"].notna()]
        auc = roc_auc_score(reg["home_win"].values,
                            reg[f"shrunk_{alpha:.2f}"].clip(0.01, 0.99).values)
        delta = auc - baseline
        print(f"    α={alpha:.2f}: AUC={auc:.4f} (Δ={delta:+.4f})")
        if auc > best_auc:
            best_auc = auc
            best_alpha = alpha
        games.drop(columns=[f"shrunk_{alpha:.2f}"], inplace=True)

    print(f"  Best: α={best_alpha:.2f}, AUC={best_auc:.4f}")

    # Walk-forward Platt scaling: learn a, b on seasons < test_yr
    print(f"\n  --- Walk-forward Platt scaling: p' = sigmoid(a*logit(p) + b) ---")
    from scipy.optimize import minimize

    def logit(p):
        p = np.clip(p, 0.001, 0.999)
        return np.log(p / (1 - p))

    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -20, 20)))

    def platt_loss(params, X, y):
        a, b = params
        p = sigmoid(a * X + b)
        return log_loss(y, p)

    reg = games[(games["season_type"] == "regular") & games["home_win"].notna()].copy()
    reg["logit_elo"] = logit(reg["elo_prob"].values)
    platt_results = []

    for test_yr in TEST_SEASONS:
        train = reg[reg["season"] < test_yr]
        test = reg[reg["season"] == test_yr]
        if len(train) < 200 or len(test) < 100:
            continue

        res = minimize(platt_loss, [1.0, 0.0],
                       args=(train["logit_elo"].values, train["home_win"].values),
                       method="Nelder-Mead")
        a, b = res.x
        pred = sigmoid(a * test["logit_elo"].values + b)
        auc = roc_auc_score(test["home_win"].values, pred)
        base_auc = roc_auc_score(test["home_win"].values,
                                  test["elo_prob"].clip(0.01, 0.99).values)
        print(f"    {test_yr}: a={a:.3f} b={b:.4f}  AUC={auc:.4f} (Δ={auc - base_auc:+.4f})")
        platt_results.append({"season": test_yr, "auc": auc, "base_auc": base_auc,
                              "n": len(test)})

    if platt_results:
        ns = np.array([r["n"] for r in platt_results])
        mean_platt = np.average([r["auc"] for r in platt_results], weights=ns)
        mean_base = np.average([r["base_auc"] for r in platt_results], weights=ns)
        print(f"    Mean: Platt={mean_platt:.4f}  Base={mean_base:.4f}  "
              f"Δ={mean_platt - mean_base:+.4f}")

    return games


# ── Experiment 2: SP Handedness Split ──

def exp2_sp_hand_split(games: pd.DataFrame, pa: pd.DataFrame):
    """Test different RGS coefficients for LHP vs RHP starters.

    Also test: a constant LHP bonus/penalty overlay.
    """
    print(f"\n{'#'*65}")
    print(f"# EXPERIMENT 2: SP Handedness Split")
    print(f"{'#'*65}")

    # Get pitcher handedness from PA data
    pitcher_hand = pa.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R"
    ).to_dict()

    # Get SP IDs per game (may already exist from compute_sp_game_scores)
    if "home_sp" not in games.columns:
        first_pa = pa[pa["inning"] == 1].sort_values(["game_id", "half_inning", "pa_number"])
        starters = first_pa.groupby(["game_id", "half_inning"]).first()["pitcher_id"].reset_index()
        starters = starters.pivot(index="game_id", columns="half_inning", values="pitcher_id")
        starters = starters.rename(columns={"top": "home_sp", "bottom": "away_sp"})
        games = games.merge(starters, on="game_id", how="left")

    games["home_sp_hand"] = games["home_sp"].map(pitcher_hand).fillna("R")
    games["away_sp_hand"] = games["away_sp"].map(pitcher_hand).fillna("R")

    # Run modified Elo with split RGS coefficients
    def run_elo_split_rgs(games_df, rgs_lhp, rgs_rhp, lhp_bonus=0.0):
        """Run Elo with separate RGS coefficients by SP handedness."""
        result = games_df.sort_values("game_date").copy()
        elo = {}
        pitcher_rgs = {}
        team_rgs = {}
        team_bp_rgs = {}
        prev_season = None

        probs = np.zeros(len(result))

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
            prev_season = yr

            h_id = int(row["home_team_id"])
            a_id = int(row["away_team_id"])
            elo_h = elo.get(h_id, 1500.0)
            elo_a = elo.get(a_id, 1500.0)

            margin_team = elo_h + HOME_ADV - elo_a
            prob_team = 1 / (1 + 10 ** (-margin_team / 400))

            # SP adjustment with handedness-split coefficients
            sp_adj = 0.0
            h_sp = row.get("home_sp")
            a_sp = row.get("away_sp")
            if pd.notna(h_sp) and pd.notna(a_sp):
                h_hand = row.get("home_sp_hand", "R")
                a_hand = row.get("away_sp_hand", "R")
                h_coeff = rgs_lhp if h_hand == "L" else rgs_rhp
                a_coeff = rgs_lhp if a_hand == "L" else rgs_rhp

                h_rgs = pitcher_rgs.get(h_sp, RGS_DEFAULT)
                a_rgs = pitcher_rgs.get(a_sp, RGS_DEFAULT)
                h_team_rgs = team_rgs.get(h_id, 50.0)
                a_team_rgs = team_rgs.get(a_id, 50.0)

                sp_adj = h_coeff * (h_rgs - h_team_rgs) - a_coeff * (a_rgs - a_team_rgs)

                # LHP bonus: constant adjustment when facing a LHP
                # Positive = being home against a LHP away starter is good
                # (because you set your lineup to exploit the platoon)
                if a_hand == "L":
                    sp_adj += lhp_bonus  # home team facing LHP
                if h_hand == "L":
                    sp_adj -= lhp_bonus  # away team facing LHP

            # Bullpen overlay
            bp_adj = 0.0
            h_bp = team_bp_rgs.get(h_id, 50.0)
            a_bp = team_bp_rgs.get(a_id, 50.0)
            bp_adj += BP_QUALITY_COEFF * ((h_bp - 50.0) - (a_bp - 50.0))
            h_fat = row.get("home_bp_fatigue", 0)
            a_fat = row.get("away_bp_fatigue", 0)
            bp_adj += BP_FATIGUE_COEFF * (h_fat - a_fat)

            margin_sp = margin_team + sp_adj + bp_adj
            probs[pos] = 1 / (1 + 10 ** (-margin_sp / 400))

            # Update Elo (team only, using team margin)
            actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
            run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0
            mov_mult = _mov_multiplier(margin_team, run_diff)
            delta = K * mov_mult * (actual - prob_team)
            elo[h_id] = elo_h + delta
            elo[a_id] = elo_a - delta

            # Update pitcher rGS
            if pd.notna(h_sp) and pd.notna(a_sp):
                h_gs = row.get("home_gs")
                a_gs = row.get("away_gs")
                for sp_id, gs, tid in [(h_sp, h_gs, h_id), (a_sp, a_gs, a_id)]:
                    if pd.notna(gs):
                        if sp_id in pitcher_rgs:
                            pitcher_rgs[sp_id] = (1 - RGS_ALPHA) * pitcher_rgs[sp_id] + RGS_ALPHA * gs
                        else:
                            pitcher_rgs[sp_id] = 0.5 * RGS_DEFAULT + 0.5 * gs
                        if tid in team_rgs:
                            team_rgs[tid] = (1 - RGS_TEAM_ALPHA) * team_rgs[tid] + RGS_TEAM_ALPHA * gs
                        else:
                            team_rgs[tid] = gs

            # Update bullpen quality
            for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
                bp_gs = row.get(bp_col)
                if pd.notna(bp_gs):
                    if tid in team_bp_rgs:
                        team_bp_rgs[tid] = (1 - BP_QUALITY_ALPHA) * team_bp_rgs[tid] + BP_QUALITY_ALPHA * bp_gs
                    else:
                        team_bp_rgs[tid] = bp_gs

        result["elo_prob_split"] = probs
        return result

    # Baseline
    games_base = run_elo_538(games.copy(), use_sp=True, use_bullpen=True)
    baseline = eval_predictions(games_base, "elo_prob", "Baseline (RGS_COEFF=3.5 for all)")

    # Count LHP/RHP starts
    reg = games[(games["season_type"] == "regular") & games["home_win"].notna()]
    n_lhp = ((reg["home_sp_hand"] == "L") | (reg["away_sp_hand"] == "L")).sum()
    print(f"\n  Games with at least one LHP starter: {n_lhp}/{len(reg)} ({n_lhp/len(reg)*100:.0f}%)")

    # Sweep RGS coefficients
    print(f"\n  --- RGS coefficient sweep (LHP/RHP) ---")
    best_auc, best_params = baseline, (3.5, 3.5, 0.0)
    for rgs_lhp in np.arange(2.0, 6.0, 0.5):
        for rgs_rhp in np.arange(2.0, 6.0, 0.5):
            g = run_elo_split_rgs(games.copy(), rgs_lhp, rgs_rhp)
            r = g[(g["season_type"] == "regular") & g["home_win"].notna()]
            auc = roc_auc_score(r["home_win"].values,
                                r["elo_prob_split"].clip(0.01, 0.99).values)
            if auc > best_auc:
                best_auc = auc
                best_params = (rgs_lhp, rgs_rhp, 0.0)

    print(f"  Best split: LHP={best_params[0]:.1f}, RHP={best_params[1]:.1f}  "
          f"AUC={best_auc:.4f} (Δ={best_auc - baseline:+.4f})")

    # Show best per-season
    if best_params != (3.5, 3.5, 0.0):
        g = run_elo_split_rgs(games.copy(), best_params[0], best_params[1])
        eval_predictions(g, "elo_prob_split",
                         f"Split RGS: LHP={best_params[0]:.1f}, RHP={best_params[1]:.1f}")

    # Test LHP bonus overlay
    print(f"\n  --- LHP facing bonus sweep ---")
    best_bonus_auc, best_bonus = baseline, 0.0
    for bonus in np.arange(-5.0, 5.5, 0.5):
        g = run_elo_split_rgs(games.copy(), 3.5, 3.5, lhp_bonus=bonus)
        r = g[(g["season_type"] == "regular") & g["home_win"].notna()]
        auc = roc_auc_score(r["home_win"].values,
                            r["elo_prob_split"].clip(0.01, 0.99).values)
        delta = auc - baseline
        if abs(bonus) < 0.1 or auc > best_bonus_auc or abs(delta) > 0.0003:
            print(f"    bonus={bonus:+.1f}: AUC={auc:.4f} (Δ={delta:+.4f})")
        if auc > best_bonus_auc:
            best_bonus_auc = auc
            best_bonus = bonus

    print(f"  Best LHP bonus: {best_bonus:+.1f} Elo pts, AUC={best_bonus_auc:.4f} "
          f"(Δ={best_bonus_auc - baseline:+.4f})")

    return games


# ── Experiment 3: Lineup Platoon Score ──

def exp3_lineup_platoon(games: pd.DataFrame, pa: pd.DataFrame):
    """Lineup platoon deviation: how well-suited is today's lineup to face the opposing SP's hand?

    For each batter, compute rolling platoon split (wOBA vs LHP - wOBA vs RHP).
    For today's lineup, average the platoon-relevant wOBA and compare to team average.
    Express as deviation: positive = lineup is unusually good against this SP's hand.
    """
    print(f"\n{'#'*65}")
    print(f"# EXPERIMENT 3: Lineup Platoon Score")
    print(f"{'#'*65}")

    # Compute per-batter rolling platoon wOBA
    # wOBA weights: BB=0.69, HBP=0.72, 1B=0.87, 2B=1.22, 3B=1.58, HR=2.01
    woba_map = {
        "Walk": 0.69, "Intent Walk": 0.69, "Hit By Pitch": 0.72,
        "Single": 0.87, "Double": 1.22, "Triple": 1.58, "Home Run": 2.01,
        "Strikeout": 0, "Groundout": 0, "Flyout": 0, "Lineout": 0,
        "Pop Out": 0, "GIDP": 0, "Double Play": 0, "Forceout": 0,
        "Sac Fly": 0, "Sac Bunt": 0, "Fielders Choice": 0,
    }

    pa_sorted = pa.merge(
        games[["game_id", "game_date", "season", "season_type"]].drop_duplicates(),
        on="game_id"
    ).sort_values(["game_date", "game_id", "pa_number"])

    # Only regular season PAs
    pa_sorted = pa_sorted[pa_sorted["season_type"] == "regular"].copy()
    pa_sorted["woba"] = pa_sorted["result"].map(woba_map)
    pa_sorted = pa_sorted.dropna(subset=["woba"])

    # Compute per-batter EWMA wOBA split by opposing pitcher hand
    HALFLIFE = 80  # PAs
    alpha = 1 - 0.5 ** (1 / HALFLIFE)

    print("  Computing per-batter platoon wOBA (EWMA)...")
    batter_woba_vs = {}  # (batter_id, pitcher_hand) -> ewma wOBA
    batter_woba_all = {}  # batter_id -> ewma wOBA (overall)

    # Store per-game snapshots BEFORE updating (shift by 1)
    game_batter_snapshots = {}  # (game_id, batter_id) -> {vs_L, vs_R, overall}

    for _, row in pa_sorted.iterrows():
        bid = row["batter_id"]
        phand = row["pitcher_hand"]
        gid = row["game_id"]
        w = row["woba"]

        # Snapshot before update
        key = (gid, bid)
        if key not in game_batter_snapshots:
            game_batter_snapshots[key] = {
                "vs_L": batter_woba_vs.get((bid, "L"), 0.32),
                "vs_R": batter_woba_vs.get((bid, "R"), 0.32),
                "overall": batter_woba_all.get(bid, 0.32),
                "pitcher_hand": phand,
            }

        # EWMA update
        k_vs = (bid, phand)
        if k_vs in batter_woba_vs:
            batter_woba_vs[k_vs] = (1 - alpha) * batter_woba_vs[k_vs] + alpha * w
        else:
            batter_woba_vs[k_vs] = 0.5 * 0.32 + 0.5 * w

        if bid in batter_woba_all:
            batter_woba_all[bid] = (1 - alpha) * batter_woba_all[bid] + alpha * w
        else:
            batter_woba_all[bid] = 0.5 * 0.32 + 0.5 * w

    print(f"    Tracked {len(game_batter_snapshots)} batter-game snapshots")

    # Now compute per-game lineup platoon score
    # Get starting lineups (inning 1 batters only)
    starters_bat = pa_sorted[pa_sorted["inning"] == 1].groupby(
        ["game_id", "half_inning"]
    )["batter_id"].apply(set).reset_index()
    starters_bat = starters_bat.rename(columns={"batter_id": "batter_ids"})

    # Get SP handedness per game
    first_pitch = pa_sorted[pa_sorted["inning"] == 1].sort_values(
        ["game_id", "half_inning", "pa_number"]
    )
    sp_per_game = first_pitch.groupby(["game_id", "half_inning"]).first()[
        ["pitcher_id", "pitcher_hand"]
    ].reset_index()

    # Merge: for each game, get home batters facing away SP, away batters facing home SP
    # Home batters bat in "bottom" half, face "top" SP (away SP)
    # Away batters bat in "top" half, face "bottom" SP (home SP)
    home_bat = starters_bat[starters_bat["half_inning"] == "bottom"].set_index("game_id")["batter_ids"]
    away_bat = starters_bat[starters_bat["half_inning"] == "top"].set_index("game_id")["batter_ids"]
    away_sp_hand = sp_per_game[sp_per_game["half_inning"] == "top"].set_index("game_id")["pitcher_hand"]
    home_sp_hand = sp_per_game[sp_per_game["half_inning"] == "bottom"].set_index("game_id")["pitcher_hand"]

    # Compute platoon score per game
    platoon_scores = {}

    for gid in games["game_id"].unique():
        h_bats = home_bat.get(gid, set())
        a_bats = away_bat.get(gid, set())
        a_sp_h = away_sp_hand.get(gid, "R")  # hand of away SP (faced by home batters)
        h_sp_h = home_sp_hand.get(gid, "R")  # hand of home SP (faced by away batters)

        # Home lineup platoon score: avg wOBA vs this SP hand - avg overall wOBA
        h_scores = []
        for bid in h_bats:
            snap = game_batter_snapshots.get((gid, bid))
            if snap:
                vs_hand = snap[f"vs_{a_sp_h}"]
                overall = snap["overall"]
                h_scores.append(vs_hand - overall)

        a_scores = []
        for bid in a_bats:
            snap = game_batter_snapshots.get((gid, bid))
            if snap:
                vs_hand = snap[f"vs_{h_sp_h}"]
                overall = snap["overall"]
                a_scores.append(vs_hand - overall)

        h_platoon = np.mean(h_scores) if h_scores else 0.0
        a_platoon = np.mean(a_scores) if a_scores else 0.0
        platoon_scores[gid] = h_platoon - a_platoon  # positive = home lineup has platoon edge

    games["platoon_diff"] = games["game_id"].map(platoon_scores).fillna(0.0)

    # Stats
    reg = games[(games["season_type"] == "regular") & games["home_win"].notna()]
    print(f"  Platoon diff stats: mean={reg['platoon_diff'].mean():.4f}, "
          f"std={reg['platoon_diff'].std():.4f}, "
          f"min={reg['platoon_diff'].min():.4f}, max={reg['platoon_diff'].max():.4f}")

    # Run Elo with platoon overlay
    def run_elo_with_platoon(games_df, platoon_coeff):
        """Add platoon_diff * coeff to the Elo margin."""
        result = games_df.sort_values("game_date").copy()
        elo = {}
        pitcher_rgs = {}
        team_rgs = {}
        team_bp_rgs = {}
        prev_season = None

        probs = np.zeros(len(result))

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
            prev_season = yr

            h_id = int(row["home_team_id"])
            a_id = int(row["away_team_id"])
            elo_h = elo.get(h_id, 1500.0)
            elo_a = elo.get(a_id, 1500.0)

            margin_team = elo_h + HOME_ADV - elo_a
            prob_team = 1 / (1 + 10 ** (-margin_team / 400))

            # SP adjustment
            sp_adj = 0.0
            h_sp = row.get("home_sp")
            a_sp = row.get("away_sp")
            if pd.notna(h_sp) and pd.notna(a_sp):
                h_rgs = pitcher_rgs.get(h_sp, RGS_DEFAULT)
                a_rgs = pitcher_rgs.get(a_sp, RGS_DEFAULT)
                sp_adj = RGS_COEFF * ((h_rgs - team_rgs.get(h_id, 50.0))
                                       - (a_rgs - team_rgs.get(a_id, 50.0)))

            # Bullpen overlay
            bp_adj = 0.0
            h_bp = team_bp_rgs.get(h_id, 50.0)
            a_bp = team_bp_rgs.get(a_id, 50.0)
            bp_adj += BP_QUALITY_COEFF * ((h_bp - 50.0) - (a_bp - 50.0))
            bp_adj += BP_FATIGUE_COEFF * (row.get("home_bp_fatigue", 0) - row.get("away_bp_fatigue", 0))

            # Platoon overlay
            platoon_adj = platoon_coeff * row.get("platoon_diff", 0.0)

            margin_sp = margin_team + sp_adj + bp_adj + platoon_adj
            probs[pos] = 1 / (1 + 10 ** (-margin_sp / 400))

            # Update Elo
            actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
            run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0
            mov_mult = _mov_multiplier(margin_team, run_diff)
            delta = K * mov_mult * (actual - prob_team)
            elo[h_id] = elo_h + delta
            elo[a_id] = elo_a - delta

            # Update pitcher/team/BP rGS
            if pd.notna(h_sp) and pd.notna(a_sp):
                for sp_id, gs_col, tid in [(h_sp, "home_gs", h_id), (a_sp, "away_gs", a_id)]:
                    gs = row.get(gs_col)
                    if pd.notna(gs):
                        if sp_id in pitcher_rgs:
                            pitcher_rgs[sp_id] = (1 - RGS_ALPHA) * pitcher_rgs[sp_id] + RGS_ALPHA * gs
                        else:
                            pitcher_rgs[sp_id] = 0.5 * RGS_DEFAULT + 0.5 * gs
                        if tid in team_rgs:
                            team_rgs[tid] = (1 - RGS_TEAM_ALPHA) * team_rgs[tid] + RGS_TEAM_ALPHA * gs
                        else:
                            team_rgs[tid] = gs

            for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
                bp_gs = row.get(bp_col)
                if pd.notna(bp_gs):
                    if tid in team_bp_rgs:
                        team_bp_rgs[tid] = (1 - BP_QUALITY_ALPHA) * team_bp_rgs[tid] + BP_QUALITY_ALPHA * bp_gs
                    else:
                        team_bp_rgs[tid] = bp_gs

        result["elo_prob_platoon"] = probs
        return result

    # Baseline
    games_base = run_elo_538(games.copy(), use_sp=True, use_bullpen=True)
    baseline = eval_predictions(games_base, "elo_prob", "Baseline (no platoon)")

    # Sweep platoon coefficient
    print(f"\n  --- Platoon coefficient sweep ---")
    # The platoon_diff is in wOBA units (~0.01-0.03 range).
    # Need to convert to Elo points. 1 wOBA point ≈ ? Elo points.
    # Try a wide range.
    best_coeff_auc, best_coeff = baseline, 0.0
    for coeff in np.arange(-500, 550, 50):
        g = run_elo_with_platoon(games.copy(), coeff)
        r = g[(g["season_type"] == "regular") & g["home_win"].notna()]
        auc = roc_auc_score(r["home_win"].values,
                            r["elo_prob_platoon"].clip(0.01, 0.99).values)
        delta = auc - baseline
        if abs(coeff) < 1 or auc > best_coeff_auc or abs(delta) > 0.0003:
            print(f"    coeff={coeff:>5.0f}: AUC={auc:.4f} (Δ={delta:+.4f})")
        if auc > best_coeff_auc:
            best_coeff_auc = auc
            best_coeff = coeff

    print(f"  Best platoon coeff: {best_coeff:.0f}, AUC={best_coeff_auc:.4f} "
          f"(Δ={best_coeff_auc - baseline:+.4f})")

    # Show best per-season
    if best_coeff != 0:
        g = run_elo_with_platoon(games.copy(), best_coeff)
        eval_predictions(g, "elo_prob_platoon", f"Platoon coeff={best_coeff:.0f}")

    return games


# ── Experiment 4: Split Elo by Opposing SP Hand ──

def exp4_split_elo(games: pd.DataFrame, pa: pd.DataFrame):
    """Maintain separate Elo ratings for performance vs LHP and vs RHP.

    Each team has elo_vs_L and elo_vs_R. When facing a LHP, use elo_vs_L.
    Update the appropriate rating after each game.
    """
    print(f"\n{'#'*65}")
    print(f"# EXPERIMENT 4: Split Elo by Opposing SP Handedness")
    print(f"{'#'*65}")

    # Ensure SP handedness is on games
    if "home_sp_hand" not in games.columns:
        pitcher_hand = pa.groupby("pitcher_id")["pitcher_hand"].agg(
            lambda x: x.mode().iloc[0] if len(x) > 0 else "R"
        ).to_dict()
        first_pa = pa[pa["inning"] == 1].sort_values(["game_id", "half_inning", "pa_number"])
        starters = first_pa.groupby(["game_id", "half_inning"]).first()["pitcher_id"].reset_index()
        starters = starters.pivot(index="game_id", columns="half_inning", values="pitcher_id")
        starters = starters.rename(columns={"top": "home_sp", "bottom": "away_sp"})
        games = games.merge(starters, on="game_id", how="left")
        games["home_sp_hand"] = games["home_sp"].map(pitcher_hand).fillna("R")
        games["away_sp_hand"] = games["away_sp"].map(pitcher_hand).fillna("R")

    def run_split_elo(games_df, split_weight=0.5):
        """Blend main Elo with hand-specific Elo.

        split_weight: how much to weight the hand-specific Elo vs main Elo.
        0 = ignore split, 1 = only use split.
        """
        result = games_df.sort_values("game_date").copy()
        elo_main = {}
        elo_vs = {"L": {}, "R": {}}  # team -> Elo vs LHP/RHP
        pitcher_rgs = {}
        team_rgs = {}
        team_bp_rgs = {}
        prev_season = None

        probs = np.zeros(len(result))

        for pos, (idx, row) in enumerate(result.iterrows()):
            yr = row["season"]
            if prev_season is not None and yr != prev_season:
                for t in elo_main:
                    elo_main[t] = elo_main[t] * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)
                for hand in ["L", "R"]:
                    for t in elo_vs[hand]:
                        elo_vs[hand][t] = elo_vs[hand][t] * SEASON_CARRY + 1500 * (1 - SEASON_CARRY)
                for p in pitcher_rgs:
                    pitcher_rgs[p] = 50 + (1 - RGS_SEASON_REGRESS) * (pitcher_rgs[p] - 50)
                for t in team_rgs:
                    team_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_rgs[t] - 50)
                for t in team_bp_rgs:
                    team_bp_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_bp_rgs[t] - 50)
            prev_season = yr

            h_id = int(row["home_team_id"])
            a_id = int(row["away_team_id"])

            # Main Elo
            main_h = elo_main.get(h_id, 1500.0)
            main_a = elo_main.get(a_id, 1500.0)

            # Hand-specific: home team's Elo vs away SP hand, away team's Elo vs home SP hand
            a_sp_h = row.get("away_sp_hand", "R")
            h_sp_h = row.get("home_sp_hand", "R")
            split_h = elo_vs[a_sp_h].get(h_id, 1500.0)  # home team's rating vs away SP's hand
            split_a = elo_vs[h_sp_h].get(a_id, 1500.0)  # away team's rating vs home SP's hand

            # Blend
            eff_h = (1 - split_weight) * main_h + split_weight * split_h
            eff_a = (1 - split_weight) * main_a + split_weight * split_a

            margin_team = eff_h + HOME_ADV - eff_a
            prob_team = 1 / (1 + 10 ** (-margin_team / 400))

            # SP + BP overlays (same as baseline)
            sp_adj = 0.0
            h_sp = row.get("home_sp")
            a_sp = row.get("away_sp")
            if pd.notna(h_sp) and pd.notna(a_sp):
                h_rgs = pitcher_rgs.get(h_sp, RGS_DEFAULT)
                a_rgs = pitcher_rgs.get(a_sp, RGS_DEFAULT)
                sp_adj = RGS_COEFF * ((h_rgs - team_rgs.get(h_id, 50.0))
                                       - (a_rgs - team_rgs.get(a_id, 50.0)))

            bp_adj = 0.0
            h_bp = team_bp_rgs.get(h_id, 50.0)
            a_bp = team_bp_rgs.get(a_id, 50.0)
            bp_adj += BP_QUALITY_COEFF * ((h_bp - 50.0) - (a_bp - 50.0))
            bp_adj += BP_FATIGUE_COEFF * (row.get("home_bp_fatigue", 0) - row.get("away_bp_fatigue", 0))

            margin_full = margin_team + sp_adj + bp_adj
            probs[pos] = 1 / (1 + 10 ** (-margin_full / 400))

            # Update ALL Elo ratings
            actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
            run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0

            # Main Elo update (using main margin only)
            main_margin = main_h + HOME_ADV - main_a
            main_exp = 1 / (1 + 10 ** (-main_margin / 400))
            mov_mult = _mov_multiplier(main_margin, run_diff)
            delta_main = K * mov_mult * (actual - main_exp)
            elo_main[h_id] = main_h + delta_main
            elo_main[a_id] = main_a - delta_main

            # Split Elo update
            split_margin_h = split_h + HOME_ADV - split_a
            split_exp = 1 / (1 + 10 ** (-split_margin_h / 400))
            delta_split = K * mov_mult * (actual - split_exp)
            elo_vs[a_sp_h][h_id] = split_h + delta_split
            elo_vs[h_sp_h][a_id] = split_a - delta_split

            # Update pitcher/team/BP rGS (same as baseline)
            if pd.notna(h_sp) and pd.notna(a_sp):
                for sp_id, gs_col, tid in [(h_sp, "home_gs", h_id), (a_sp, "away_gs", a_id)]:
                    gs = row.get(gs_col)
                    if pd.notna(gs):
                        if sp_id in pitcher_rgs:
                            pitcher_rgs[sp_id] = (1 - RGS_ALPHA) * pitcher_rgs[sp_id] + RGS_ALPHA * gs
                        else:
                            pitcher_rgs[sp_id] = 0.5 * RGS_DEFAULT + 0.5 * gs
                        if tid in team_rgs:
                            team_rgs[tid] = (1 - RGS_TEAM_ALPHA) * team_rgs[tid] + RGS_TEAM_ALPHA * gs
                        else:
                            team_rgs[tid] = gs

            for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
                bp_gs = row.get(bp_col)
                if pd.notna(bp_gs):
                    if tid in team_bp_rgs:
                        team_bp_rgs[tid] = (1 - BP_QUALITY_ALPHA) * team_bp_rgs[tid] + BP_QUALITY_ALPHA * bp_gs
                    else:
                        team_bp_rgs[tid] = bp_gs

        result["elo_prob_split"] = probs
        return result

    # Baseline
    games_base = run_elo_538(games.copy(), use_sp=True, use_bullpen=True)
    baseline = eval_predictions(games_base, "elo_prob", "Baseline (single Elo)")

    # Sweep split weight
    print(f"\n  --- Split Elo weight sweep ---")
    best_sw_auc, best_sw = baseline, 0.0
    for sw in np.arange(0.0, 0.55, 0.05):
        g = run_split_elo(games.copy(), split_weight=sw)
        r = g[(g["season_type"] == "regular") & g["home_win"].notna()]
        auc = roc_auc_score(r["home_win"].values,
                            r["elo_prob_split"].clip(0.01, 0.99).values)
        delta = auc - baseline
        print(f"    split_wt={sw:.2f}: AUC={auc:.4f} (Δ={delta:+.4f})")
        if auc > best_sw_auc:
            best_sw_auc = auc
            best_sw = sw

    print(f"  Best split_weight: {best_sw:.2f}, AUC={best_sw_auc:.4f} "
          f"(Δ={best_sw_auc - baseline:+.4f})")

    if best_sw > 0:
        g = run_split_elo(games.copy(), split_weight=best_sw)
        eval_predictions(g, "elo_prob_split", f"Split Elo (weight={best_sw:.2f})")


def main():
    games, pa = load_data()

    games = exp1_shrinkage(games)
    games = exp2_sp_hand_split(games, pa)
    games = exp3_lineup_platoon(games, pa)
    exp4_split_elo(games, pa)


if __name__ == "__main__":
    main()
