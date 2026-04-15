#!/usr/bin/env python3
"""Re-tune K with credit_split=1 and Platt scaling.

Hypothesis: credit_split=1 reduces effective Elo updates because
|actual - prob_full| < |actual - prob_raw|. K=6 was tuned pre-credit-split.
A higher K + Platt recalibration might give better adaptation AND calibration.

Usage:
    uv run scripts/elo_k_retune.py
"""
from __future__ import annotations

import warnings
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
    HOME_ADV, SEASON_CARRY, RGS_COEFF, RGS_ALPHA, RGS_TEAM_ALPHA,
    RGS_DEFAULT, RGS_SEASON_REGRESS,
    BP_QUALITY_COEFF, BP_QUALITY_ALPHA, BP_FATIGUE_COEFF,
    _mov_multiplier, run_elo_538,
)
from elo_consolidated import (
    compute_sp_outs, compute_pitcher_handedness,
    extract_starting_lineups, precompute_lineup_overlays, compute_venue_offsets,
    eval_per_season, TEST_SEASONS,
    BATTER_WOBA_HALFLIFE, BATTER_WOBA_ALPHA, BATTER_WOBA_DEFAULT,
    BATTER_WOBA_SEASON_REGRESS, LINEUP_TEAM_ALPHA, WOBA_MAP,
)
from elo_fixes_experiment import platt_transform
from error_analysis import ABBR_MAP


def run_elo_with_k(
    games: pd.DataFrame, k_val: float,
    pitcher_hand: dict, sp_outs_map: dict,
    venue_offsets: dict, lineup_overlays: dict,
) -> pd.DataFrame:
    """Run consolidated Elo with a specific K value. All 5 improvements on."""
    result = games.sort_values("game_date").copy()
    elo: dict[int, float] = {}
    elo_vs: dict[tuple, float] = {}
    pitcher_rgs: dict[int, float] = {}
    team_rgs: dict[int, float] = {}
    team_bp_rgs: dict[int, float] = {}
    prev_season = None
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
        prev_season = yr

        h_id, a_id = int(row["home_team_id"]), int(row["away_team_id"])
        elo_h, elo_a = elo.get(h_id, 1500.0), elo.get(a_id, 1500.0)

        # Handedness
        h_sp, a_sp = row.get("home_sp"), row.get("away_sp")
        a_hand = pitcher_hand.get(a_sp, "R") if pd.notna(a_sp) else "R"
        h_hand = pitcher_hand.get(h_sp, "R") if pd.notna(h_sp) else "R"
        elo_h_vs = elo_vs.get((h_id, a_hand), elo_h)
        elo_a_vs = elo_vs.get((a_id, h_hand), elo_a)
        elo_h_eff = 0.80 * elo_h + 0.20 * elo_h_vs
        elo_a_eff = 0.80 * elo_a + 0.20 * elo_a_vs

        # Venue
        v_adj = venue_offsets.get(yr, {}).get(row.get("venue"), 0.0)

        margin_raw = elo_h + HOME_ADV - elo_a
        prob_raw = 1 / (1 + 10 ** (-margin_raw / 400))
        margin_team = elo_h_eff + HOME_ADV + v_adj - elo_a_eff

        # SP
        sp_adj = 0.0
        if pd.notna(h_sp) and pd.notna(a_sp):
            h_rgs = pitcher_rgs.get(h_sp, RGS_DEFAULT)
            a_rgs = pitcher_rgs.get(a_sp, RGS_DEFAULT)
            sp_adj = RGS_COEFF * ((h_rgs - team_rgs.get(h_id, 50.0)) -
                                   (a_rgs - team_rgs.get(a_id, 50.0)))

        # BP
        bp_adj = BP_QUALITY_COEFF * ((team_bp_rgs.get(h_id, 50.0) - 50) -
                                      (team_bp_rgs.get(a_id, 50.0) - 50))
        bp_adj += BP_FATIGUE_COEFF * (row.get("home_bp_fatigue", 0) - row.get("away_bp_fatigue", 0))

        # Lineup
        game_id = row.get("game_id")
        h_dev, a_dev = lineup_overlays.get(game_id, (0.0, 0.0))
        lineup_adj = 2.0 * (h_dev - a_dev) / 0.010

        margin_full = margin_team + sp_adj + bp_adj + lineup_adj
        prob_full = 1 / (1 + 10 ** (-margin_full / 400))
        probs[pos] = prob_full

        # Post-game
        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
        run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0
        mov_mult = _mov_multiplier(margin_raw, run_diff)

        # Credit split (s=1)
        delta = k_val * mov_mult * (actual - prob_full)
        elo[h_id] = elo_h + delta
        elo[a_id] = elo_a - delta

        # Hand tracks (own delta)
        split_h = elo_vs.get((h_id, a_hand), elo_h)
        split_a = elo_vs.get((a_id, h_hand), elo_a)
        split_exp = 1 / (1 + 10 ** (-(split_h + HOME_ADV - split_a) / 400))
        delta_split = k_val * mov_mult * (actual - split_exp)
        elo_vs[(h_id, a_hand)] = split_h + delta_split
        elo_vs[(a_id, h_hand)] = split_a - delta_split

        # IP-weighted rGS
        if pd.notna(h_sp) and pd.notna(a_sp):
            for sp_id, gs_col, tid, side in [
                (h_sp, "home_gs", h_id, "home"), (a_sp, "away_gs", a_id, "away"),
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

        for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
            bp_gs = row.get(bp_col)
            if pd.notna(bp_gs):
                if tid in team_bp_rgs:
                    team_bp_rgs[tid] = (1 - BP_QUALITY_ALPHA) * team_bp_rgs[tid] + BP_QUALITY_ALPHA * bp_gs
                else:
                    team_bp_rgs[tid] = bp_gs

    result["elo_prob"] = probs
    return result


def fit_platt(games, prob_col="elo_prob", out_col="elo_prob_platt"):
    """Walk-forward Platt scaling."""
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
            return ((p_adj - y_tr) ** 2).mean()

        result_opt = minimize(objective, x0=[0.0, 1.0], method="Nelder-Mead",
                              options={"maxiter": 500})
        a, b = result_opt.x
        mask = games["season"] == yr
        games.loc[mask, out_col] = np.clip(
            platt_transform(games.loc[mask, prob_col].values, a, b), 0.01, 0.99
        )
    return games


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

    # Load odds for period analysis
    odds = pd.read_csv(config.PROJECT_ROOT / "sportsbook_odds_all.csv")
    odds["date"] = pd.to_datetime(odds["date"])
    odds["home_abbr"] = odds["home_abbr"].replace(ABBR_MAP)
    odds["away_abbr"] = odds["away_abbr"].replace(ABBR_MAP)

    print("\n" + "=" * 100)
    print("K SWEEP with credit_split=1 + Platt scaling")
    print("=" * 100)
    print(f"\n  {'K':>5s}  {'AUC_raw':>8s} {'LL_raw':>8s} │ {'AUC_platt':>10s} {'LL_platt':>10s} {'Brier_p':>8s} │ per-season AUC")
    print("  " + "─" * 85)

    best_auc = 0
    best_k = 6.0
    best_ll = 1.0
    best_k_ll = 6.0

    for k_val in [4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0, 12.0]:
        r = run_elo_with_k(games, k_val, pitcher_hand, sp_outs_map,
                           venue_offsets, lineup_overlays)
        res_raw, auc_raw, ll_raw = eval_per_season(r)

        r_platt = fit_platt(r)
        res_platt, auc_platt, ll_platt = eval_per_season(r_platt, "elo_prob_platt")

        reg = r_platt[(r_platt["season"].isin(TEST_SEASONS)) & (r_platt["season_type"] == "regular")
                      & r_platt["home_win"].notna()]
        brier = ((reg["elo_prob_platt"].clip(0.01, 0.99) - reg["home_win"]) ** 2).mean()

        per = " ".join(f"{res_platt[yr]['auc']:.4f}" for yr in sorted(res_platt.keys()))

        flag = ""
        if auc_platt > best_auc:
            best_auc = auc_platt
            best_k = k_val
            flag = " ← best AUC"
        if ll_platt < best_ll:
            best_ll = ll_platt
            best_k_ll = k_val
            if "best" not in flag:
                flag += " ← best LL"

        print(f"  {k_val:5.1f}  {auc_raw:8.4f} {ll_raw:8.4f} │ {auc_platt:10.4f} {ll_platt:10.4f} "
              f"{brier:8.4f} │ {per}{flag}")

    print(f"\n  Best AUC at K={best_k:.1f}: AUC={best_auc:.4f}")
    print(f"  Best LL  at K={best_k_ll:.1f}: LL={best_ll:.4f}")

    # ── Run best K with period analysis ──
    if best_k != 6.0:
        print(f"\n  --- Period analysis for K={best_k} + Platt ---")
        r_best = run_elo_with_k(games, best_k, pitcher_hand, sp_outs_map,
                                venue_offsets, lineup_overlays)
        r_best_platt = fit_platt(r_best)

        for label, rdf in [("K=6 baseline", run_elo_with_k(games, 6.0, pitcher_hand,
                            sp_outs_map, venue_offsets, lineup_overlays)),
                           (f"K={best_k}", r_best_platt)]:
            prob_col = "elo_prob_platt" if "platt" in label or label != "K=6 baseline" else "elo_prob"
            if label == "K=6 baseline":
                rdf = fit_platt(rdf)
                prob_col = "elo_prob_platt"

            rdf_test = rdf[rdf["season"].isin(TEST_SEASONS)
                           & (rdf["season_type"] == "regular")
                           & rdf["home_win"].notna()].copy()
            rdf_test["game_date"] = pd.to_datetime(rdf_test["game_date"])
            merged = rdf_test.merge(
                odds[["date", "home_abbr", "away_abbr", "market_prob"]],
                left_on=["game_date", "home_team_abbr", "away_team_abbr"],
                right_on=["date", "home_abbr", "away_abbr"], how="inner",
            )
            merged = merged[merged["market_prob"].notna()]
            merged["month"] = merged["game_date"].dt.month

            print(f"\n    {label} + Platt:")
            for period, months in [("Apr-May", [3, 4, 5]), ("Jun-Jul", [6, 7]),
                                    ("Aug-Sep", [8, 9, 10])]:
                sdf = merged[merged["month"].isin(months)]
                if len(sdf) < 200:
                    continue
                y = sdf["home_win"].values
                m_auc = roc_auc_score(y, sdf[prob_col].clip(0.01, 0.99))
                c_auc = roc_auc_score(y, sdf["market_prob"].clip(0.01, 0.99))
                print(f"      {period:<10s}: n={len(sdf):>5d}  Model={m_auc:.4f}  "
                      f"Market={c_auc:.4f}  Δ={m_auc-c_auc:+.4f}")

    # ── Also try: K sweep with different SEASON_CARRY ──
    print("\n" + "=" * 100)
    print("K × CARRY INTERACTION (selected combos)")
    print("=" * 100)
    print(f"\n  {'K':>5s} {'Carry':>6s}  {'AUC_platt':>10s} {'LL_platt':>10s}")
    print("  " + "─" * 40)

    for k_val in [6.0, 7.0, 8.0]:
        for carry in [0.70, 0.75, 0.80, 0.85]:
            # Temporarily modify SEASON_CARRY
            import elo_538_baseline
            old_carry = elo_538_baseline.SEASON_CARRY
            elo_538_baseline.SEASON_CARRY = carry

            # Need to also modify the local constant used in run_elo_with_k
            # Since we import SEASON_CARRY at top, we need to patch it
            import elo_consolidated
            old_carry2 = elo_consolidated.SEASON_CARRY if hasattr(elo_consolidated, 'SEASON_CARRY') else None

            # Just inline the carry change
            r = run_elo_with_k_carry(games, k_val, carry, pitcher_hand, sp_outs_map,
                                     venue_offsets, lineup_overlays)
            r_p = fit_platt(r)
            _, auc, ll = eval_per_season(r_p, "elo_prob_platt")
            flag = " ← current" if k_val == 6.0 and carry == 0.80 else ""
            print(f"  {k_val:5.1f} {carry:6.2f}  {auc:10.4f} {ll:10.4f}{flag}")

            elo_538_baseline.SEASON_CARRY = old_carry

    print("\nDone.")


def run_elo_with_k_carry(games, k_val, carry, pitcher_hand, sp_outs_map,
                          venue_offsets, lineup_overlays):
    """Run Elo with specific K and carry values."""
    result = games.sort_values("game_date").copy()
    elo: dict[int, float] = {}
    elo_vs: dict[tuple, float] = {}
    pitcher_rgs: dict[int, float] = {}
    team_rgs: dict[int, float] = {}
    team_bp_rgs: dict[int, float] = {}
    prev_season = None
    probs = np.zeros(len(result))

    for pos, (idx, row) in enumerate(result.iterrows()):
        yr = row["season"]
        if prev_season is not None and yr != prev_season:
            for t in elo:
                elo[t] = elo[t] * carry + 1500 * (1 - carry)
            for key in elo_vs:
                elo_vs[key] = elo_vs[key] * carry + 1500 * (1 - carry)
            for p in pitcher_rgs:
                pitcher_rgs[p] = 50 + (1 - RGS_SEASON_REGRESS) * (pitcher_rgs[p] - 50)
            for t in team_rgs:
                team_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_rgs[t] - 50)
            for t in team_bp_rgs:
                team_bp_rgs[t] = 50 + (1 - RGS_SEASON_REGRESS) * (team_bp_rgs[t] - 50)
        prev_season = yr

        h_id, a_id = int(row["home_team_id"]), int(row["away_team_id"])
        elo_h, elo_a = elo.get(h_id, 1500.0), elo.get(a_id, 1500.0)

        h_sp, a_sp = row.get("home_sp"), row.get("away_sp")
        a_hand = pitcher_hand.get(a_sp, "R") if pd.notna(a_sp) else "R"
        h_hand = pitcher_hand.get(h_sp, "R") if pd.notna(h_sp) else "R"
        elo_h_vs = elo_vs.get((h_id, a_hand), elo_h)
        elo_a_vs = elo_vs.get((a_id, h_hand), elo_a)
        elo_h_eff = 0.80 * elo_h + 0.20 * elo_h_vs
        elo_a_eff = 0.80 * elo_a + 0.20 * elo_a_vs

        v_adj = venue_offsets.get(yr, {}).get(row.get("venue"), 0.0)
        margin_raw = elo_h + HOME_ADV - elo_a
        margin_team = elo_h_eff + HOME_ADV + v_adj - elo_a_eff

        sp_adj = 0.0
        if pd.notna(h_sp) and pd.notna(a_sp):
            sp_adj = RGS_COEFF * ((pitcher_rgs.get(h_sp, RGS_DEFAULT) - team_rgs.get(h_id, 50.0)) -
                                   (pitcher_rgs.get(a_sp, RGS_DEFAULT) - team_rgs.get(a_id, 50.0)))

        bp_adj = BP_QUALITY_COEFF * ((team_bp_rgs.get(h_id, 50.0) - 50) -
                                      (team_bp_rgs.get(a_id, 50.0) - 50))
        bp_adj += BP_FATIGUE_COEFF * (row.get("home_bp_fatigue", 0) - row.get("away_bp_fatigue", 0))

        game_id = row.get("game_id")
        h_dev, a_dev = lineup_overlays.get(game_id, (0.0, 0.0))
        lineup_adj = 2.0 * (h_dev - a_dev) / 0.010

        margin_full = margin_team + sp_adj + bp_adj + lineup_adj
        prob_full = 1 / (1 + 10 ** (-margin_full / 400))
        probs[pos] = prob_full

        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
        run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0
        mov_mult = _mov_multiplier(margin_raw, run_diff)

        delta = k_val * mov_mult * (actual - prob_full)
        elo[h_id] = elo_h + delta
        elo[a_id] = elo_a - delta

        split_h = elo_vs.get((h_id, a_hand), elo_h)
        split_a = elo_vs.get((a_id, h_hand), elo_a)
        split_exp = 1 / (1 + 10 ** (-(split_h + HOME_ADV - split_a) / 400))
        delta_split = k_val * mov_mult * (actual - split_exp)
        elo_vs[(h_id, a_hand)] = split_h + delta_split
        elo_vs[(a_id, h_hand)] = split_a - delta_split

        if pd.notna(h_sp) and pd.notna(a_sp):
            for sp_id, gs_col, tid, side in [
                (h_sp, "home_gs", h_id, "home"), (a_sp, "away_gs", a_id, "away"),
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

        for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
            bp_gs = row.get(bp_col)
            if pd.notna(bp_gs):
                if tid in team_bp_rgs:
                    team_bp_rgs[tid] = (1 - BP_QUALITY_ALPHA) * team_bp_rgs[tid] + BP_QUALITY_ALPHA * bp_gs
                else:
                    team_bp_rgs[tid] = bp_gs

    result["elo_prob"] = probs
    return result


if __name__ == "__main__":
    main()
