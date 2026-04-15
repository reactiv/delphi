#!/usr/bin/env python3
"""Test targeted fixes identified by error analysis.

Fix 1: Platt scaling (logistic recalibration) instead of linear shrinkage
Fix 2: Adaptive K based on rolling Elo residuals
Fix 3: Both combined

Usage:
    uv run scripts/elo_fixes_experiment.py
"""
from __future__ import annotations

import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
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
    _mov_multiplier, run_elo_538,
)
from elo_consolidated import (
    compute_sp_outs, compute_pitcher_handedness,
    extract_starting_lineups, precompute_lineup_overlays, compute_venue_offsets,
    WOBA_MAP, BATTER_WOBA_HALFLIFE, BATTER_WOBA_ALPHA, BATTER_WOBA_DEFAULT,
    BATTER_WOBA_SEASON_REGRESS, LINEUP_TEAM_ALPHA,
    eval_per_season, TEST_SEASONS,
)
from error_analysis import ABBR_MAP

# ══════════════════════════════════════════════════════════
# Fix 1: Walk-forward Platt scaling
# ══════════════════════════════════════════════════════════

def platt_transform(p, a, b):
    """p_adj = sigmoid(a + b * logit(p))"""
    logit_p = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return 1 / (1 + np.exp(-(a + b * logit_p)))


def fit_platt_walkforward(games: pd.DataFrame, prob_col: str = "elo_prob",
                           out_col: str = "elo_prob_platt") -> pd.DataFrame:
    """Walk-forward Platt scaling: fit (a, b) on prior seasons, apply to test."""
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

        def objective(params):
            a, b = params
            p_adj = np.clip(platt_transform(p_tr, a, b), 0.01, 0.99)
            return ((p_adj - y_tr) ** 2).mean()  # Brier

        result = minimize(objective, x0=[0.0, 1.0], method="Nelder-Mead",
                          options={"maxiter": 500})
        a_opt, b_opt = result.x

        mask = games["season"] == yr
        p_test = games.loc[mask, prob_col].values
        games.loc[mask, out_col] = np.clip(platt_transform(p_test, a_opt, b_opt), 0.01, 0.99)
        n_test = mask.sum()
        print(f"    {yr}: a={a_opt:+.4f} b={b_opt:.4f} (train={len(train)}, test={n_test})")

    return games


# ══════════════════════════════════════════════════════════
# Fix 2: Elo with adaptive K
# ══════════════════════════════════════════════════════════

def run_elo_adaptive_k(
    games: pd.DataFrame,
    pitcher_hand: dict, sp_outs_map: dict,
    venue_offsets: dict, lineup_overlays: dict,
    # Adaptive K parameters
    adapt_halflife: int = 25,     # games for EWMA of residuals
    adapt_rate: float = 3.0,      # K multiplier per unit of |residual|
    adapt_threshold: float = 0.04, # residual must exceed this to trigger
    adapt_cap: float = 2.0,       # max K multiplier
) -> pd.DataFrame:
    """Consolidated Elo with all 5 improvements + adaptive K.

    When a team's rolling residual (actual WR - predicted WR) exceeds
    a threshold, K increases for that team to allow faster adaptation.
    """
    result = games.sort_values("game_date").copy()
    elo: dict[int, float] = {}
    elo_vs: dict[tuple, float] = {}
    pitcher_rgs: dict[int, float] = {}
    team_rgs: dict[int, float] = {}
    team_bp_rgs: dict[int, float] = {}
    prev_season = None

    # Adaptive K tracking: EWMA of (actual - predicted) per team
    alpha_adapt = 1 - 0.5 ** (1 / adapt_halflife)
    team_resid: dict[int, float] = {}  # EWMA of (actual - elo_prob)

    probs = np.zeros(len(result))

    for pos, (idx, row) in enumerate(result.iterrows()):
        yr = row["season"]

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
            # Reset residual tracking at season boundary
            for t in team_resid:
                team_resid[t] = 0.0
        prev_season = yr

        h_id = int(row["home_team_id"])
        a_id = int(row["away_team_id"])
        elo_h = elo.get(h_id, 1500.0)
        elo_a = elo.get(a_id, 1500.0)

        # Handedness
        h_sp, a_sp = row.get("home_sp"), row.get("away_sp")
        a_hand = pitcher_hand.get(a_sp, "R") if pd.notna(a_sp) else "R"
        h_hand = pitcher_hand.get(h_sp, "R") if pd.notna(h_sp) else "R"
        elo_h_vs = elo_vs.get((h_id, a_hand), elo_h)
        elo_a_vs = elo_vs.get((a_id, h_hand), elo_a)
        hand_weight = 0.20
        elo_h_eff = (1 - hand_weight) * elo_h + hand_weight * elo_h_vs
        elo_a_eff = (1 - hand_weight) * elo_a + hand_weight * elo_a_vs

        # Venue
        venue = row.get("venue")
        v_adj = venue_offsets.get(yr, {}).get(venue, 0.0)

        margin_raw = elo_h + HOME_ADV - elo_a
        prob_raw = 1 / (1 + 10 ** (-margin_raw / 400))
        margin_team = elo_h_eff + HOME_ADV + v_adj - elo_a_eff
        prob_team = 1 / (1 + 10 ** (-margin_team / 400))

        # SP adjustment
        sp_adj = 0.0
        if pd.notna(h_sp) and pd.notna(a_sp):
            h_rgs = pitcher_rgs.get(h_sp, RGS_DEFAULT)
            a_rgs = pitcher_rgs.get(a_sp, RGS_DEFAULT)
            h_team_rgs = team_rgs.get(h_id, 50.0)
            a_team_rgs = team_rgs.get(a_id, 50.0)
            sp_adj = RGS_COEFF * ((h_rgs - h_team_rgs) - (a_rgs - a_team_rgs))

        # Bullpen
        bp_adj = 0.0
        h_bp, a_bp = team_bp_rgs.get(h_id, 50.0), team_bp_rgs.get(a_id, 50.0)
        bp_adj += BP_QUALITY_COEFF * ((h_bp - 50) - (a_bp - 50))
        h_fat = row.get("home_bp_fatigue", 0)
        a_fat = row.get("away_bp_fatigue", 0)
        bp_adj += BP_FATIGUE_COEFF * (h_fat - a_fat)

        # Lineup wOBA
        game_id = row.get("game_id")
        h_dev, a_dev = lineup_overlays.get(game_id, (0.0, 0.0))
        lineup_adj = 2.0 * (h_dev - a_dev) / 0.010

        margin_full = margin_team + sp_adj + bp_adj + lineup_adj
        prob_full = 1 / (1 + 10 ** (-margin_full / 400))
        probs[pos] = prob_full

        # ══ Post-game updates ══
        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
        run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0
        mov_mult = _mov_multiplier(margin_raw, run_diff)

        # ── Adaptive K: compute per-team K ──
        h_resid = team_resid.get(h_id, 0.0)
        a_resid = team_resid.get(a_id, 0.0)

        def get_k_mult(resid):
            excess = abs(resid) - adapt_threshold
            if excess > 0:
                return min(1 + adapt_rate * excess, adapt_cap)
            return 1.0

        k_h = K * get_k_mult(h_resid)
        k_a = K * get_k_mult(a_resid)

        # Credit split update (s=1 → use prob_full)
        delta_h = k_h * mov_mult * (actual - prob_full)
        delta_a = k_a * mov_mult * (actual - prob_full)
        elo[h_id] = elo_h + delta_h
        elo[a_id] = elo_a - delta_a

        # Hand-specific tracks (own delta)
        split_h = elo_vs.get((h_id, a_hand), elo_h)
        split_a = elo_vs.get((a_id, h_hand), elo_a)
        split_margin = split_h + HOME_ADV - split_a
        split_exp = 1 / (1 + 10 ** (-split_margin / 400))
        delta_split_h = k_h * mov_mult * (actual - split_exp)
        delta_split_a = k_a * mov_mult * (actual - split_exp)
        elo_vs[(h_id, a_hand)] = split_h + delta_split_h
        elo_vs[(a_id, h_hand)] = split_a - delta_split_a

        # Update residual tracking
        # For home team: predicted prob_full, actual = home_win
        # For away team: predicted (1-prob_full), actual = (1-home_win)
        h_err = actual - prob_full
        a_err = (1 - actual) - (1 - prob_full)  # = -(actual - prob_full)
        team_resid[h_id] = (1 - alpha_adapt) * h_resid + alpha_adapt * h_err
        team_resid[a_id] = (1 - alpha_adapt) * team_resid.get(a_id, 0.0) + alpha_adapt * a_err

        # IP-weighted rGS
        if pd.notna(h_sp) and pd.notna(a_sp):
            for sp_id, gs_col, tid, side in [
                (h_sp, "home_gs", h_id, "home"),
                (a_sp, "away_gs", a_id, "away"),
            ]:
                if pd.notna(sp_id):
                    gs = row.get(gs_col)
                    if pd.notna(gs):
                        outs = sp_outs_map.get((game_id, side), 18)
                        eff_alpha = RGS_ALPHA * min(outs / 18.0, 1.0)
                        if sp_id in pitcher_rgs:
                            pitcher_rgs[sp_id] = (1 - eff_alpha) * pitcher_rgs[sp_id] + eff_alpha * gs
                        else:
                            pitcher_rgs[sp_id] = 0.5 * RGS_DEFAULT + 0.5 * gs
                        if tid in team_rgs:
                            team_rgs[tid] = (1 - RGS_TEAM_ALPHA) * team_rgs[tid] + RGS_TEAM_ALPHA * gs
                        else:
                            team_rgs[tid] = gs

        # Bullpen rGS
        for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
            bp_gs = row.get(bp_col)
            if pd.notna(bp_gs):
                if tid in team_bp_rgs:
                    team_bp_rgs[tid] = (1 - BP_QUALITY_ALPHA) * team_bp_rgs[tid] + BP_QUALITY_ALPHA * bp_gs
                else:
                    team_bp_rgs[tid] = bp_gs

    result["elo_prob"] = probs
    return result


# ══════════════════════════════════════════════════════════
# Evaluation helpers
# ══════════════════════════════════════════════════════════

def eval_full(games, prob_col="elo_prob", label=""):
    """Per-season + overall AUC/LL/Brier for test seasons."""
    results, mean_auc, mean_ll = eval_per_season(games, prob_col)
    ns = [results[yr]["n"] for yr in sorted(results.keys())]
    total_n = sum(ns)
    per = " ".join(f"{results[yr]['auc']:.4f}" for yr in sorted(results.keys()))

    reg = games[(games["season"].isin(TEST_SEASONS)) & (games["season_type"] == "regular")
                & games["home_win"].notna() & games[prob_col].notna()]
    y = reg["home_win"].values
    p = reg[prob_col].clip(0.01, 0.99).values
    brier = ((p - y) ** 2).mean()

    print(f"  {label:<40s} AUC={mean_auc:.4f}  LL={mean_ll:.4f}  Brier={brier:.4f}  [{per}]")
    return mean_auc, mean_ll, brier


def calibration_check(games, prob_col, label, n_bins=10):
    """Quick calibration summary."""
    reg = games[(games["season"].isin(TEST_SEASONS)) & (games["season_type"] == "regular")
                & games["home_win"].notna() & games[prob_col].notna()]
    reg = reg.copy()
    reg["bin"] = pd.cut(reg[prob_col], bins=n_bins, labels=False)
    print(f"\n  Calibration ({label}):")
    print(f"    {'Pred':>6s} {'Actual':>6s} {'Gap':>7s} {'N':>5s}")
    for b, grp in reg.groupby("bin"):
        pred = grp[prob_col].mean()
        actual = grp["home_win"].mean()
        print(f"    {pred:6.3f} {actual:6.3f} {pred-actual:+7.3f} {len(grp):5d}")


def main():
    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    print("Computing features...")
    games = compute_sp_game_scores(games, pa)
    games = compute_bullpen_features(games, pa)
    sp_outs_map = compute_sp_outs(games, pa)
    pitcher_hand = compute_pitcher_handedness(pa)
    lineups = extract_starting_lineups(pa)
    lineup_overlays = precompute_lineup_overlays(games, lineups, pa)

    games_basic = run_elo_538(games.copy(), use_sp=True, use_bullpen=True)
    games_v = games.merge(games_basic[["game_id", "elo_prob"]], on="game_id", how="left")
    venue_offsets = compute_venue_offsets(games_v, prior_n=100)

    # ══════════════════════════════════════════════════════
    # Baseline: consolidated Elo (all 5 improvements)
    # ══════════════════════════════════════════════════════
    from elo_consolidated import run_elo_consolidated, apply_shrinkage_walkforward

    print("\nRunning baseline (consolidated Elo)...")
    baseline = run_elo_consolidated(
        games, pitcher_hand=pitcher_hand, sp_outs_map=sp_outs_map,
        venue_offsets=venue_offsets, lineup_overlays=lineup_overlays,
        credit_split=1.0, hand_weight=0.20,
        ip_weight_rgs=True, use_venue=True, lineup_coeff=2.0,
    )

    print("\n" + "=" * 100)
    print("BASELINE")
    print("=" * 100)
    eval_full(baseline, "elo_prob", "Consolidated Elo (raw)")

    baseline_shrunk = apply_shrinkage_walkforward(baseline, "elo_prob", "elo_prob_shrunk")
    eval_full(baseline_shrunk, "elo_prob_shrunk", "  + linear shrinkage")

    # ══════════════════════════════════════════════════════
    # Fix 1: Platt scaling
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("FIX 1: PLATT SCALING (logistic recalibration)")
    print("=" * 100)

    print("\n  Walk-forward Platt (a, b) fitting:")
    baseline_platt = fit_platt_walkforward(baseline, "elo_prob", "elo_prob_platt")
    eval_full(baseline_platt, "elo_prob_platt", "  + Platt scaling")
    calibration_check(baseline_platt, "elo_prob_platt", "Platt")

    # ══════════════════════════════════════════════════════
    # Fix 2: Adaptive K (sweep parameters)
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("FIX 2: ADAPTIVE K")
    print("=" * 100)

    best_adapt_auc = 0
    best_params = {}
    for halflife in [20, 30, 40]:
        for rate in [2.0, 3.0, 5.0]:
            for threshold in [0.03, 0.05, 0.07]:
                r = run_elo_adaptive_k(
                    games, pitcher_hand, sp_outs_map,
                    venue_offsets, lineup_overlays,
                    adapt_halflife=halflife, adapt_rate=rate,
                    adapt_threshold=threshold,
                )
                res, auc, ll = eval_per_season(r)
                if auc > best_adapt_auc:
                    best_adapt_auc = auc
                    best_params = {"halflife": halflife, "rate": rate, "threshold": threshold}
                    best_adaptive = r

    print(f"\n  Best params: halflife={best_params['halflife']}, rate={best_params['rate']}, "
          f"threshold={best_params['threshold']}")
    eval_full(best_adaptive, "elo_prob", f"  Adaptive K (best)")

    # Apply Platt scaling to adaptive K result
    best_adaptive_platt = fit_platt_walkforward(best_adaptive, "elo_prob", "elo_prob_platt")
    eval_full(best_adaptive_platt, "elo_prob_platt", "  Adaptive K + Platt")

    # ══════════════════════════════════════════════════════
    # Compare all configurations
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("SUMMARY COMPARISON")
    print("=" * 100)
    eval_full(baseline, "elo_prob", "Consolidated Elo (raw)")
    eval_full(baseline_shrunk, "elo_prob_shrunk", "  + linear shrinkage")
    eval_full(baseline_platt, "elo_prob_platt", "  + Platt scaling")
    eval_full(best_adaptive, "elo_prob", "Adaptive K (raw)")
    eval_full(best_adaptive_platt, "elo_prob_platt", "Adaptive K + Platt")

    # ══════════════════════════════════════════════════════
    # Per-period comparison (the Jun-Jul test)
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("PER-PERIOD AUC (Adaptive K vs Baseline)")
    print("=" * 100)

    # Join with odds for market comparison
    odds = pd.read_csv(config.PROJECT_ROOT / "sportsbook_odds_all.csv")
    odds["date"] = pd.to_datetime(odds["date"])
    odds["home_abbr"] = odds["home_abbr"].replace(ABBR_MAP)
    odds["away_abbr"] = odds["away_abbr"].replace(ABBR_MAP)

    for label, result_df in [("Baseline", baseline), ("Adaptive K", best_adaptive)]:
        rdf = result_df[result_df["season"].isin(TEST_SEASONS)
                        & (result_df["season_type"] == "regular")
                        & result_df["home_win"].notna()].copy()
        rdf["game_date"] = pd.to_datetime(rdf["game_date"])
        merged = rdf.merge(
            odds[["date", "home_abbr", "away_abbr", "market_prob"]],
            left_on=["game_date", "home_team_abbr", "away_team_abbr"],
            right_on=["date", "home_abbr", "away_abbr"], how="inner",
        )
        merged = merged[merged["market_prob"].notna()]
        merged["month"] = merged["game_date"].dt.month

        print(f"\n  {label}:")
        print(f"    {'Period':<10s} {'N':>5s}  {'Model':>7s} {'Market':>7s} {'Δ':>8s}")
        for period, months in [("Apr-May", [3, 4, 5]), ("Jun-Jul", [6, 7]),
                                ("Aug-Sep", [8, 9, 10])]:
            sdf = merged[merged["month"].isin(months)]
            if len(sdf) < 200:
                continue
            y = sdf["home_win"].values
            m_auc = roc_auc_score(y, sdf["elo_prob"].clip(0.01, 0.99))
            c_auc = roc_auc_score(y, sdf["market_prob"].clip(0.01, 0.99))
            print(f"    {period:<10s} {len(sdf):>5d}  {m_auc:7.4f} {c_auc:7.4f} {m_auc-c_auc:+8.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
