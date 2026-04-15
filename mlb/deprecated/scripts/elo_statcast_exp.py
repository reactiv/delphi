#!/usr/bin/env python3
"""Statcast-in-Elo experiments: structural integration of pitch-level data.

Experiment 3: Barrel-rate Elo track
  Maintain a separate "contact quality" Elo per team, updated each game
  based on barrel rate + hard-hit rate differential (not W/L).
  Blend with standard Elo for prediction.

  This follows the structural pattern that worked for handedness splits:
  separate rating dimensions, not additive overlays.

Usage:
    uv run scripts/elo_statcast_exp.py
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
    """Load games + PA + pitches data."""
    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])

    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    pitch_files = sorted(config.PARSED_DIR.glob("pitches_*.parquet"))
    pitches = pd.concat([pd.read_parquet(f) for f in pitch_files], ignore_index=True)

    print("Computing SP game scores...")
    games = compute_sp_game_scores(games, pa)

    print("Computing bullpen features...")
    games = compute_bullpen_features(games, pa)

    return games, pa, pitches


def compute_game_contact_quality(games: pd.DataFrame, pitches: pd.DataFrame) -> pd.DataFrame:
    """Compute per-team per-game contact quality metrics from pitch data.

    Returns games with added columns:
      home_barrel_rate, away_barrel_rate  (barrels / BIP)
      home_hard_hit_rate, away_hard_hit_rate  (EV > 95 / BIP)
      home_mean_ev, away_mean_ev  (mean exit velocity on BIP)
    """
    # Filter to balls in play with valid data
    bip = pitches[(pitches["pitch_call"] == "X") & pitches["exit_velocity"].notna()].copy()

    # half_inning: top = away batting, bottom = home batting
    # So home team's batting contact = bottom half
    bip["batting_side"] = np.where(bip["half_inning"] == "bottom", "home", "away")
    bip["is_hard_hit"] = (bip["exit_velocity"] >= 95.0).astype(int)
    bip["is_barrel_clean"] = bip["is_barrel"].fillna(False).astype(int)

    # Aggregate per game per side
    agg = bip.groupby(["game_id", "batting_side"]).agg(
        n_bip=("exit_velocity", "count"),
        n_barrels=("is_barrel_clean", "sum"),
        n_hard_hit=("is_hard_hit", "sum"),
        mean_ev=("exit_velocity", "mean"),
    ).reset_index()

    agg["barrel_rate"] = agg["n_barrels"] / agg["n_bip"]
    agg["hard_hit_rate"] = agg["n_hard_hit"] / agg["n_bip"]

    home = agg[agg["batting_side"] == "home"][["game_id", "barrel_rate", "hard_hit_rate", "mean_ev", "n_bip"]].rename(
        columns={"barrel_rate": "home_barrel_rate", "hard_hit_rate": "home_hard_hit_rate",
                 "mean_ev": "home_mean_ev", "n_bip": "home_n_bip"})
    away = agg[agg["batting_side"] == "away"][["game_id", "barrel_rate", "hard_hit_rate", "mean_ev", "n_bip"]].rename(
        columns={"barrel_rate": "away_barrel_rate", "hard_hit_rate": "away_hard_hit_rate",
                 "mean_ev": "away_mean_ev", "n_bip": "away_n_bip"})

    result = games.merge(home, on="game_id", how="left")
    result = result.merge(away, on="game_id", how="left")
    return result


def eval_per_season(games: pd.DataFrame, prob_col: str):
    """Return dict of season -> AUC and weighted mean AUC."""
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


def run_elo_with_contact_track(games: pd.DataFrame,
                                contact_weight: float = 0.10,
                                contact_metric: str = "barrel_rate",
                                k_contact: float = 6.0,
                                contact_carry: float = 0.80,
                                ) -> pd.DataFrame:
    """Run 538 Elo with an additional contact-quality Elo track.

    The contact Elo is updated each game based on contact quality differential
    (barrel rate, hard-hit rate, or mean EV), NOT on win/loss.
    It's blended with standard Elo for the pre-game prediction.
    """
    result = games.sort_values("game_date").copy()
    elo = {}                         # standard team Elo
    elo_contact = {}                 # contact quality Elo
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
            for t in elo_contact:
                elo_contact[t] = elo_contact[t] * contact_carry + 1500 * (1 - contact_carry)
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
        elo_c_h = elo_contact.get(h_id, 1500.0)
        elo_c_a = elo_contact.get(a_id, 1500.0)

        # Standard team margin
        margin_team = elo_h + HOME_ADV - elo_a

        # SP adjustment (same as baseline)
        sp_adj = 0.0
        h_sp = row.get("home_sp")
        a_sp = row.get("away_sp")
        if pd.notna(h_sp) and pd.notna(a_sp):
            h_rgs = pitcher_rgs.get(h_sp, RGS_DEFAULT)
            a_rgs = pitcher_rgs.get(a_sp, RGS_DEFAULT)
            h_team_rgs = team_rgs.get(h_id, 50.0)
            a_team_rgs = team_rgs.get(a_id, 50.0)
            sp_adj = RGS_COEFF * ((h_rgs - h_team_rgs) - (a_rgs - a_team_rgs))

        # Bullpen overlays (same as baseline)
        bp_adj = 0.0
        h_bp = team_bp_rgs.get(h_id, 50.0)
        a_bp = team_bp_rgs.get(a_id, 50.0)
        bp_adj += BP_QUALITY_COEFF * ((h_bp - 50.0) - (a_bp - 50.0))
        h_fat = row.get("home_bp_fatigue", 0)
        a_fat = row.get("away_bp_fatigue", 0)
        bp_adj += BP_FATIGUE_COEFF * (h_fat - a_fat)

        # Contact quality Elo dimension
        contact_margin = elo_c_h - elo_c_a  # no home advantage for contact quality

        # Blended margin
        margin_full = (1 - contact_weight) * (margin_team + sp_adj + bp_adj) + contact_weight * contact_margin
        # Add home advantage back (was scaled down by (1-contact_weight))
        # Actually let's keep it simple: just add contact dimension to standard margin
        margin_full = margin_team + sp_adj + bp_adj + contact_weight * contact_margin

        prob = 1 / (1 + 10 ** (-margin_full / 400))
        probs[pos] = prob

        # ── Post-game updates ──
        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
        run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0

        # Standard Elo update (unchanged)
        prob_team = 1 / (1 + 10 ** (-margin_team / 400))
        mov_mult = _mov_multiplier(margin_team, run_diff)
        delta = K * mov_mult * (actual - prob_team)
        elo[h_id] = elo_h + delta
        elo[a_id] = elo_a - delta

        # Contact Elo update (based on contact quality, NOT W/L)
        if contact_metric == "barrel_rate":
            h_cq = row.get("home_barrel_rate")
            a_cq = row.get("away_barrel_rate")
        elif contact_metric == "hard_hit_rate":
            h_cq = row.get("home_hard_hit_rate")
            a_cq = row.get("away_hard_hit_rate")
        elif contact_metric == "mean_ev":
            # Normalize mean EV to 0-1 scale (roughly 80-100 mph range)
            h_ev = row.get("home_mean_ev")
            a_ev = row.get("away_mean_ev")
            h_cq = (h_ev - 80) / 20 if pd.notna(h_ev) else None
            a_cq = (a_ev - 80) / 20 if pd.notna(a_ev) else None
        elif contact_metric == "combined":
            # barrel_rate + hard_hit_rate (both 0-1 scale)
            h_br = row.get("home_barrel_rate")
            h_hh = row.get("home_hard_hit_rate")
            a_br = row.get("away_barrel_rate")
            a_hh = row.get("away_hard_hit_rate")
            h_cq = (h_br + h_hh) / 2 if pd.notna(h_br) and pd.notna(h_hh) else None
            a_cq = (a_br + a_hh) / 2 if pd.notna(a_br) and pd.notna(a_hh) else None
        else:
            h_cq = a_cq = None

        if h_cq is not None and a_cq is not None and not (np.isnan(h_cq) or np.isnan(a_cq)):
            # Contact "result": who had better contact? Map to 0-1.
            # Use sigmoid of the difference, scaled
            cq_diff = h_cq - a_cq
            contact_result = 1 / (1 + np.exp(-cq_diff * 10))  # scale=10 for barrel_rate diffs (~0.05-0.15)

            # Expected from contact Elo
            contact_expected = 1 / (1 + 10 ** (-contact_margin / 400))
            contact_delta = k_contact * (contact_result - contact_expected)
            elo_contact[h_id] = elo_c_h + contact_delta
            elo_contact[a_id] = elo_c_a - contact_delta

        # Pitcher rGS update (unchanged)
        venue = row.get("venue")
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

    result["elo_contact_prob"] = probs
    return result


def main():
    games, pa, pitches = load_data()

    print("\nComputing per-game contact quality metrics...")
    games = compute_game_contact_quality(games, pitches)

    # Check coverage
    valid = games[games["season"].isin(TEST_SEASONS) & (games["season_type"] == "regular")]
    has_cq = valid["home_barrel_rate"].notna().sum()
    print(f"  Contact quality coverage: {has_cq}/{len(valid)} games ({has_cq/len(valid)*100:.1f}%)")

    # Quick stats on barrel rate
    print(f"  Home barrel rate: mean={valid['home_barrel_rate'].mean():.4f}, std={valid['home_barrel_rate'].std():.4f}")
    print(f"  Away barrel rate: mean={valid['away_barrel_rate'].mean():.4f}, std={valid['away_barrel_rate'].std():.4f}")
    print(f"  Home-Away barrel diff: mean={((valid['home_barrel_rate'] - valid['away_barrel_rate']).mean()):.4f}, "
          f"std={((valid['home_barrel_rate'] - valid['away_barrel_rate']).std()):.4f}")

    # ── Baseline ──
    print("\n--- Baseline: Standard 538 Elo (K=6, SP+BP) ---")
    baseline = run_elo_538(games, use_sp=True, use_bullpen=True)
    base_results, base_auc, base_ll = eval_per_season(baseline, "elo_prob")
    print_results("Baseline (single Elo, K=6, SP+BP)", base_results, base_auc, base_ll)

    # ── Experiment 3: Barrel-rate Elo track ──
    print(f"\n{'='*65}")
    print("Experiment: Contact-quality Elo track (barrel_rate)")
    print(f"{'='*65}")

    # Sweep contact_weight
    print("\n  --- contact_weight sweep (barrel_rate metric) ---")
    best_w = 0.0
    best_auc = base_auc
    for w in [0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30]:
        result = run_elo_with_contact_track(games, contact_weight=w, contact_metric="barrel_rate")
        results, mean_auc, mean_ll = eval_per_season(result, "elo_contact_prob")
        delta = mean_auc - base_auc
        print(f"    w={w:.3f}: AUC={mean_auc:.4f} (Δ={delta:+.4f})")
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_w = w

    print(f"\n  Best contact_weight: {best_w:.3f}, AUC={best_auc:.4f} (Δ={best_auc - base_auc:+.4f})")

    # Print per-season breakdown for best
    if best_w > 0:
        result = run_elo_with_contact_track(games, contact_weight=best_w, contact_metric="barrel_rate")
        results, mean_auc, mean_ll = eval_per_season(result, "elo_contact_prob")
        print_results(f"Barrel-rate Elo track (w={best_w:.3f})", results, mean_auc, mean_ll)

        # Per-season deltas
        print("\n  Per-season deltas:")
        for yr in sorted(results):
            b = base_results[yr]["auc"]
            t = results[yr]["auc"]
            print(f"    {yr}: {b:.4f} → {t:.4f} (Δ={t-b:+.4f})")

    # Also try other contact metrics
    print(f"\n  --- metric comparison (at best w={best_w:.3f}) ---")
    if best_w == 0:
        best_w = 0.10  # use a reasonable default for comparison
    for metric in ["barrel_rate", "hard_hit_rate", "mean_ev", "combined"]:
        result = run_elo_with_contact_track(games, contact_weight=best_w, contact_metric=metric)
        results, mean_auc, mean_ll = eval_per_season(result, "elo_contact_prob")
        delta = mean_auc - base_auc
        print(f"    {metric:>15}: AUC={mean_auc:.4f} (Δ={delta:+.4f})")

    # If best metric != barrel_rate, do a weight sweep with best metric
    # (handled manually in follow-up)

    # ── Sensitivity: K_contact ──
    print(f"\n  --- k_contact sweep (w={best_w:.3f}, barrel_rate) ---")
    for k_c in [2.0, 4.0, 6.0, 8.0, 10.0, 15.0]:
        result = run_elo_with_contact_track(games, contact_weight=best_w,
                                             contact_metric="barrel_rate", k_contact=k_c)
        results, mean_auc, mean_ll = eval_per_season(result, "elo_contact_prob")
        delta = mean_auc - base_auc
        print(f"    K_contact={k_c:.1f}: AUC={mean_auc:.4f} (Δ={delta:+.4f})")


if __name__ == "__main__":
    main()
