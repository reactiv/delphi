#!/usr/bin/env python3
"""Test roster-informed fixes identified by diagnostic.

Fix A: SP experience dampening — shrink SP adjustment when career starts < threshold
Fix B: Missing regulars adjustment — penalize teams with missing regular batters
Fix C: Both combined

Usage:
    uv run scripts/elo_roster_fixes.py
"""
from __future__ import annotations

import warnings
from collections import defaultdict, deque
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
    eval_per_season, TEST_SEASONS,
    BATTER_WOBA_HALFLIFE, BATTER_WOBA_ALPHA, BATTER_WOBA_DEFAULT,
    BATTER_WOBA_SEASON_REGRESS, LINEUP_TEAM_ALPHA, WOBA_MAP,
    apply_platt_walkforward,
)
from error_analysis import ABBR_MAP


def compute_missing_regulars(games: pd.DataFrame, lineups: dict,
                              lookback: int = 20, reg_threshold: float = 0.6,
                              ) -> dict:
    """Pre-compute missing regular counts per game.

    Returns {game_id: (home_missing, away_missing)}.
    """
    sorted_games = games.sort_values("game_date")
    team_recent: dict[int, deque] = defaultdict(lambda: deque(maxlen=lookback))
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
                threshold = len(recent) * reg_threshold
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


def run_elo_roster_aware(
    games: pd.DataFrame,
    pitcher_hand: dict, sp_outs_map: dict,
    venue_offsets: dict, lineup_overlays: dict,
    sp_career: dict, missing_regulars: dict,
    # Fix parameters
    sp_ramp_starts: int = 0,         # 0 = off; N = ramp SP adj over N starts
    missing_reg_coeff: float = 0.0,  # Elo points penalty per missing regular
) -> pd.DataFrame:
    """Consolidated Elo with all 5 improvements + roster-aware fixes."""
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
        game_id = row.get("game_id")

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

        # ── SP adjustment with experience dampening ──
        sp_adj = 0.0
        if pd.notna(h_sp) and pd.notna(a_sp):
            h_rgs = pitcher_rgs.get(h_sp, RGS_DEFAULT)
            a_rgs = pitcher_rgs.get(a_sp, RGS_DEFAULT)
            h_team_rgs = team_rgs.get(h_id, 50.0)
            a_team_rgs = team_rgs.get(a_id, 50.0)

            h_sp_adj = RGS_COEFF * (h_rgs - h_team_rgs)
            a_sp_adj = RGS_COEFF * (a_rgs - a_team_rgs)

            if sp_ramp_starts > 0:
                h_starts = sp_career.get((game_id, "home"), 0)
                a_starts = sp_career.get((game_id, "away"), 0)
                h_confidence = min(h_starts / sp_ramp_starts, 1.0)
                a_confidence = min(a_starts / sp_ramp_starts, 1.0)
                h_sp_adj *= h_confidence
                a_sp_adj *= a_confidence

            sp_adj = h_sp_adj - a_sp_adj

        # BP
        bp_adj = BP_QUALITY_COEFF * ((team_bp_rgs.get(h_id, 50.0) - 50) -
                                      (team_bp_rgs.get(a_id, 50.0) - 50))
        bp_adj += BP_FATIGUE_COEFF * (row.get("home_bp_fatigue", 0) - row.get("away_bp_fatigue", 0))

        # Lineup
        h_dev, a_dev = lineup_overlays.get(game_id, (0.0, 0.0))
        lineup_adj = 2.0 * (h_dev - a_dev) / 0.010

        # ── Missing regulars adjustment ──
        missing_adj = 0.0
        if missing_reg_coeff != 0.0:
            h_miss, a_miss = missing_regulars.get(game_id, (0, 0))
            # Negative for the team with more missing (penalty)
            missing_adj = missing_reg_coeff * (a_miss - h_miss)  # positive = favors home

        margin_full = margin_team + sp_adj + bp_adj + lineup_adj + missing_adj
        prob_full = 1 / (1 + 10 ** (-margin_full / 400))
        probs[pos] = prob_full

        # Post-game updates (same as consolidated)
        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
        run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0
        mov_mult = _mov_multiplier(margin_raw, run_diff)

        delta = K * mov_mult * (actual - prob_full)
        elo[h_id] = elo_h + delta
        elo[a_id] = elo_a - delta

        split_h = elo_vs.get((h_id, a_hand), elo_h)
        split_a = elo_vs.get((a_id, h_hand), elo_a)
        split_exp = 1 / (1 + 10 ** (-(split_h + HOME_ADV - split_a) / 400))
        delta_split = K * mov_mult * (actual - split_exp)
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


def eval_full(games, prob_col="elo_prob", label=""):
    results, mean_auc, mean_ll = eval_per_season(games, prob_col)
    reg = games[(games["season"].isin(TEST_SEASONS)) & (games["season_type"] == "regular")
                & games["home_win"].notna() & games[prob_col].notna()]
    brier = ((reg[prob_col].clip(0.01, 0.99) - reg["home_win"]) ** 2).mean()
    per = " ".join(f"{results[yr]['auc']:.4f}" for yr in sorted(results.keys()))
    print(f"  {label:<45s} AUC={mean_auc:.4f}  LL={mean_ll:.4f}  Brier={brier:.4f}  [{per}]")
    return mean_auc, mean_ll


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

    print("Computing roster signals...")
    missing_reg = compute_missing_regulars(games, lineups)
    sp_career = compute_sp_career_starts(games)

    # ═══════════════════════════════════════════════════════
    # Baseline
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 110)
    print("BASELINE (consolidated Elo, 5 improvements)")
    print("=" * 110)
    baseline = run_elo_roster_aware(
        games, pitcher_hand, sp_outs_map, venue_offsets, lineup_overlays,
        sp_career, missing_reg,
        sp_ramp_starts=0, missing_reg_coeff=0.0,
    )
    eval_full(baseline, "elo_prob", "Baseline (raw)")
    baseline_cal = apply_platt_walkforward(baseline, "elo_prob", "elo_prob_cal")
    eval_full(baseline_cal, "elo_prob_cal", "Baseline + Platt")

    # ═══════════════════════════════════════════════════════
    # Fix A: SP experience ramp (sweep ramp_starts)
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 110)
    print("FIX A: SP EXPERIENCE DAMPENING")
    print("=" * 110)

    for ramp in [3, 5, 6, 8, 10, 15, 20]:
        r = run_elo_roster_aware(
            games, pitcher_hand, sp_outs_map, venue_offsets, lineup_overlays,
            sp_career, missing_reg,
            sp_ramp_starts=ramp,
        )
        r_cal = apply_platt_walkforward(r, "elo_prob", "elo_prob_cal")
        eval_full(r_cal, "elo_prob_cal", f"  SP ramp={ramp} + Platt")

    # ═══════════════════════════════════════════════════════
    # Fix B: Missing regulars (sweep coefficient)
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 110)
    print("FIX B: MISSING REGULARS ADJUSTMENT")
    print("=" * 110)

    for coeff in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
        r = run_elo_roster_aware(
            games, pitcher_hand, sp_outs_map, venue_offsets, lineup_overlays,
            sp_career, missing_reg,
            missing_reg_coeff=coeff,
        )
        r_cal = apply_platt_walkforward(r, "elo_prob", "elo_prob_cal")
        eval_full(r_cal, "elo_prob_cal", f"  missing_coeff={coeff:.1f} + Platt")

    # ═══════════════════════════════════════════════════════
    # Fix C: Both combined (best of each)
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 110)
    print("FIX C: COMBINED (best params from above)")
    print("=" * 110)

    # Try a grid of promising combos
    for ramp in [5, 8, 10]:
        for coeff in [1.0, 2.0, 3.0]:
            r = run_elo_roster_aware(
                games, pitcher_hand, sp_outs_map, venue_offsets, lineup_overlays,
                sp_career, missing_reg,
                sp_ramp_starts=ramp, missing_reg_coeff=coeff,
            )
            r_cal = apply_platt_walkforward(r, "elo_prob", "elo_prob_cal")
            eval_full(r_cal, "elo_prob_cal", f"  ramp={ramp} + miss={coeff:.1f} + Platt")

    # ═══════════════════════════════════════════════════════
    # Period analysis of best combo
    # ═══════════════════════════════════════════════════════
    print("\n" + "=" * 110)
    print("PERIOD ANALYSIS")
    print("=" * 110)

    odds = pd.read_csv(config.PROJECT_ROOT / "sportsbook_odds_all.csv")
    odds["date"] = pd.to_datetime(odds["date"])
    odds["home_abbr"] = odds["home_abbr"].replace(ABBR_MAP)
    odds["away_abbr"] = odds["away_abbr"].replace(ABBR_MAP)

    configs = [
        ("Baseline + Platt", 0, 0.0),
        ("SP ramp=8 + Platt", 8, 0.0),
        ("Miss=2 + Platt", 0, 2.0),
        ("Ramp=8 + Miss=2 + Platt", 8, 2.0),
    ]

    for label, ramp, coeff in configs:
        r = run_elo_roster_aware(
            games, pitcher_hand, sp_outs_map, venue_offsets, lineup_overlays,
            sp_career, missing_reg,
            sp_ramp_starts=ramp, missing_reg_coeff=coeff,
        )
        r_cal = apply_platt_walkforward(r, "elo_prob", "elo_prob_cal")
        rdf = r_cal[r_cal["season"].isin(TEST_SEASONS) & (r_cal["season_type"] == "regular")
                     & r_cal["home_win"].notna()].copy()
        rdf["game_date"] = pd.to_datetime(rdf["game_date"])
        merged = rdf.merge(
            odds[["date", "home_abbr", "away_abbr", "market_prob"]],
            left_on=["game_date", "home_team_abbr", "away_team_abbr"],
            right_on=["date", "home_abbr", "away_abbr"], how="inner",
        )
        merged = merged[merged["market_prob"].notna()]
        merged["month"] = merged["game_date"].dt.month

        print(f"\n  {label}:")
        for period, months in [("Apr-May", [3, 4, 5]), ("Jun-Jul", [6, 7]),
                                ("Aug-Sep", [8, 9, 10])]:
            sdf = merged[merged["month"].isin(months)]
            if len(sdf) < 200:
                continue
            y = sdf["home_win"].values
            m_auc = roc_auc_score(y, sdf["elo_prob_cal"].clip(0.01, 0.99))
            c_auc = roc_auc_score(y, sdf["market_prob"].clip(0.01, 0.99))
            print(f"    {period}: n={len(sdf):>5d}  Model={m_auc:.4f}  Market={c_auc:.4f}  Δ={m_auc-c_auc:+.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
