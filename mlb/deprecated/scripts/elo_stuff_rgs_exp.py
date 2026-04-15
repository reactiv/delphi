#!/usr/bin/env python3
"""Statcast-in-Elo Experiment 1: Stuff+ rGS blend.

Replace (or blend) outcome-based Bill James Game Score with our Stuff+ model
scores per start. Stuff+ rates each pitch based on physical characteristics
(velocity, movement, spin, release point) — ignoring outcomes. This should
produce a more stable SP rating since it's less noisy per-start than GS.

Method:
  1. Train Stuff+ on pre-2021 data (walk-forward safe)
  2. Score all pitches → aggregate to per-start mean Stuff+
  3. Map Stuff+ (100-scale) to Game Score-like scale
  4. Blend: rGS_input = (1-β)*game_score + β*stuff_gs
  5. Feed into existing EWMA → pitcher_rgs → sp_adj
  6. Sweep β from 0.0 to 1.0

Usage:
    uv run scripts/elo_stuff_rgs_exp.py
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
from mlb.stuff_model import train_stuff_model, score_stuff_plus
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


def compute_sp_stuff_plus(games: pd.DataFrame, pitches: pd.DataFrame,
                           pa: pd.DataFrame) -> pd.DataFrame:
    """Score all pitches with Stuff+ and aggregate to per-start mean.

    Uses walk-forward training: model trained on seasons < 2021 (pre-eval period).
    Scores all pitches with that single model for consistency.

    Returns games with home_stuff_gs, away_stuff_gs columns on GS-like scale.
    """
    # Train Stuff+ on pre-eval data
    train_gids = set(games[games["season"] < min(TEST_SEASONS)]["game_id"])
    print(f"  Training Stuff+ model on {len(train_gids)} pre-{min(TEST_SEASONS)} games...")
    model = train_stuff_model(pitches, pa, train_gids)
    if model is None:
        raise RuntimeError("Stuff+ model training failed")

    # Score ALL pitches
    print(f"  Scoring {len(pitches):,} pitches...")
    scored = score_stuff_plus(pitches, model)
    print(f"  Scored: {len(scored):,} pitches with Stuff+")
    print(f"  Stuff+ distribution: mean={scored['stuff_plus'].mean():.1f}, "
          f"std={scored['stuff_plus'].std():.1f}")

    # Aggregate to per-start: identify which pitcher was the starter for each game
    # Use the SP mapping from games (already has home_sp, away_sp)
    sp_map = pd.concat([
        games[["game_id", "home_sp"]].rename(columns={"home_sp": "sp_id"}).assign(side="home"),
        games[["game_id", "away_sp"]].rename(columns={"away_sp": "sp_id"}).assign(side="away"),
    ]).dropna(subset=["sp_id"])

    # Match scored pitches to starters
    # home SP pitches to batters in "top" half (home team fields)
    scored_with_half = scored.merge(
        pitches[["game_id", "pitcher_id", "half_inning"]].drop_duplicates(),
        on=["game_id", "pitcher_id"], how="left"
    )

    # Aggregate per (game_id, pitcher_id)
    pitcher_start_stuff = scored.groupby(["game_id", "pitcher_id"]).agg(
        stuff_plus_mean=("stuff_plus", "mean"),
        n_scored=("stuff_plus", "count"),
    ).reset_index()

    # Map to home/away starters
    home_stuff = sp_map[sp_map["side"] == "home"].merge(
        pitcher_start_stuff, left_on=["game_id", "sp_id"],
        right_on=["game_id", "pitcher_id"], how="left"
    )[["game_id", "stuff_plus_mean"]].rename(columns={"stuff_plus_mean": "home_stuff_plus_raw"})

    away_stuff = sp_map[sp_map["side"] == "away"].merge(
        pitcher_start_stuff, left_on=["game_id", "sp_id"],
        right_on=["game_id", "pitcher_id"], how="left"
    )[["game_id", "stuff_plus_mean"]].rename(columns={"stuff_plus_mean": "away_stuff_plus_raw"})

    result = games.merge(home_stuff, on="game_id", how="left")
    result = result.merge(away_stuff, on="game_id", how="left")

    # Map Stuff+ (100-scale, std≈10) to Game Score scale (mean≈50, std≈12.5)
    # stuff_gs = gs_mean + (stuff+ - 100) * (gs_std / stuff_std)
    gs_mean = result["home_gs"].mean()
    gs_std = result["home_gs"].std()
    stuff_mean = 100.0  # by construction
    stuff_std = max(result["home_stuff_plus_raw"].std(), 1.0)

    scale = gs_std / stuff_std
    for side in ["home", "away"]:
        raw_col = f"{side}_stuff_plus_raw"
        gs_col = f"{side}_stuff_gs"
        result[gs_col] = gs_mean + (result[raw_col] - stuff_mean) * scale
        cov = result[result[gs_col].notna() & result[f"{side}_gs"].notna()]
        if len(cov) > 100:
            r = np.corrcoef(cov[gs_col], cov[f"{side}_gs"])[0, 1]
            print(f"  r({gs_col}, {side}_gs) = {r:.3f}")

    print(f"  Stuff GS scale: mean={result['home_stuff_gs'].mean():.1f}, std={result['home_stuff_gs'].std():.1f}")
    print(f"  Game Score scale: mean={gs_mean:.1f}, std={gs_std:.1f}")
    print(f"  Coverage: {result['home_stuff_gs'].notna().sum()}/{len(result)}")

    return result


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


def run_elo_stuff_blend(games: pd.DataFrame, beta: float = 0.0) -> pd.DataFrame:
    """Run 538 Elo with Stuff+-blended Game Score for SP rGS input.

    rGS_input = (1-beta)*game_score + beta*stuff_gs

    Everything else identical to baseline.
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

        # Standard team margin
        margin_team = elo_h + HOME_ADV - elo_a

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

        margin_full = margin_team + sp_adj + bp_adj
        prob = 1 / (1 + 10 ** (-margin_full / 400))
        probs[pos] = prob

        # ── Post-game updates ──
        actual = float(row["home_win"]) if pd.notna(row["home_win"]) else 0.5
        run_diff = abs(row["run_diff"]) if pd.notna(row["run_diff"]) else 0

        # Standard Elo update
        prob_team = 1 / (1 + 10 ** (-margin_team / 400))
        mov_mult = _mov_multiplier(margin_team, run_diff)
        delta = K * mov_mult * (actual - prob_team)
        elo[h_id] = elo_h + delta
        elo[a_id] = elo_a - delta

        # Pitcher rGS update: blend GS with Stuff+
        for sp_id, gs_col, stuff_col in [
            (h_sp, "home_gs", "home_stuff_gs"),
            (a_sp, "away_gs", "away_stuff_gs"),
        ]:
            if pd.notna(sp_id):
                gs = row.get(gs_col)
                stuff = row.get(stuff_col)
                if pd.notna(gs):
                    if pd.notna(stuff) and beta > 0:
                        blended_gs = (1 - beta) * gs + beta * stuff
                    else:
                        blended_gs = gs

                    if sp_id in pitcher_rgs:
                        pitcher_rgs[sp_id] = (1 - RGS_ALPHA) * pitcher_rgs[sp_id] + RGS_ALPHA * blended_gs
                    else:
                        pitcher_rgs[sp_id] = 0.5 * RGS_DEFAULT + 0.5 * blended_gs

                    tid = h_id if gs_col == "home_gs" else a_id
                    if tid in team_rgs:
                        team_rgs[tid] = (1 - RGS_TEAM_ALPHA) * team_rgs[tid] + RGS_TEAM_ALPHA * blended_gs
                    else:
                        team_rgs[tid] = blended_gs

        # Bullpen rGS update (unchanged)
        for tid, bp_col in [(h_id, "home_bp_gs"), (a_id, "away_bp_gs")]:
            bp_gs = row.get(bp_col)
            if pd.notna(bp_gs):
                if tid in team_bp_rgs:
                    team_bp_rgs[tid] = (1 - BP_QUALITY_ALPHA) * team_bp_rgs[tid] + BP_QUALITY_ALPHA * bp_gs
                else:
                    team_bp_rgs[tid] = bp_gs

    result["elo_stuff_prob"] = probs
    return result


def main():
    games, pa, pitches = load_data()

    print("\nComputing per-start Stuff+ scores...")
    games = compute_sp_stuff_plus(games, pitches, pa)

    # ── Baseline ──
    print("\n--- Baseline: Standard 538 Elo (K=6, SP+BP) ---")
    baseline = run_elo_538(games, use_sp=True, use_bullpen=True)
    base_results, base_auc, base_ll = eval_per_season(baseline, "elo_prob")
    print_results("Baseline", base_results, base_auc, base_ll)

    # ── Diagnostic: predictive value ──
    print(f"\n{'='*65}")
    print("Diagnostic: Game Score vs Stuff+ per-start predictive value")
    print(f"{'='*65}")

    # For each pitcher, check autocorrelation of GS vs Stuff GS
    home = games[["game_id", "game_date", "home_sp", "home_gs", "home_stuff_gs"]].rename(
        columns={"home_sp": "sp_id", "home_gs": "gs", "home_stuff_gs": "stuff_gs"})
    away = games[["game_id", "game_date", "away_sp", "away_gs", "away_stuff_gs"]].rename(
        columns={"away_sp": "sp_id", "away_gs": "gs", "away_stuff_gs": "stuff_gs"})
    starts = pd.concat([home, away]).dropna(subset=["sp_id", "gs"]).sort_values(["sp_id", "game_date"])
    starts["next_gs"] = starts.groupby("sp_id")["gs"].shift(-1)

    valid = starts.dropna(subset=["next_gs", "stuff_gs"])
    print(f"  Valid consecutive starts: {len(valid):,}")
    print(f"  r(current_GS, next_GS)  = {np.corrcoef(valid['gs'], valid['next_gs'])[0,1]:.4f}")
    print(f"  r(stuff_gs, next_GS)    = {np.corrcoef(valid['stuff_gs'], valid['next_gs'])[0,1]:.4f}")
    print(f"  r(stuff_gs, current_GS) = {np.corrcoef(valid['stuff_gs'], valid['gs'])[0,1]:.4f}")

    # Stuff+ autocorrelation
    valid["prev_stuff"] = valid.groupby("sp_id")["stuff_gs"].shift(1)
    v2 = valid.dropna(subset=["prev_stuff"])
    print(f"  r(stuff_gs[t], stuff_gs[t-1]) = {np.corrcoef(v2['stuff_gs'], v2['prev_stuff'])[0,1]:.4f}")
    prev_gs = valid.groupby("sp_id")["gs"].shift(1)
    v3 = valid[prev_gs.notna()]
    print(f"  r(GS[t], GS[t-1])             = {np.corrcoef(v3['gs'], prev_gs[prev_gs.notna()])[0,1]:.4f}")

    # ── Stuff blend sweep ──
    print(f"\n{'='*65}")
    print("Experiment 1: Stuff+ rGS blend")
    print("rGS_input = (1-β)*game_score + β*stuff_gs")
    print(f"{'='*65}")

    print("\n  --- beta sweep ---")
    best_beta = 0.0
    best_auc = base_auc
    for beta in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 1.00]:
        result = run_elo_stuff_blend(games, beta=beta)
        results, mean_auc, mean_ll = eval_per_season(result, "elo_stuff_prob")
        delta = mean_auc - base_auc
        print(f"    β={beta:.2f}: AUC={mean_auc:.4f} (Δ={delta:+.4f})")
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_beta = beta

    print(f"\n  Best β: {best_beta:.2f}, AUC={best_auc:.4f} (Δ={best_auc - base_auc:+.4f})")

    # Per-season breakdown for best (if not baseline)
    if best_beta > 0:
        result = run_elo_stuff_blend(games, beta=best_beta)
        results, mean_auc, mean_ll = eval_per_season(result, "elo_stuff_prob")
        print_results(f"Stuff+ blend (β={best_beta:.2f})", results, mean_auc, mean_ll)
        print("\n  Per-season deltas:")
        for yr in sorted(results):
            b = base_results[yr]["auc"]
            t = results[yr]["auc"]
            print(f"    {yr}: {b:.4f} → {t:.4f} (Δ={t-b:+.4f})")

    # Always show per-season for a few key betas
    for beta in [0.10, 0.25, 1.00]:
        result = run_elo_stuff_blend(games, beta=beta)
        results, mean_auc, mean_ll = eval_per_season(result, "elo_stuff_prob")
        print(f"\n  β={beta:.2f} per-season:")
        for yr in sorted(results):
            b = base_results[yr]["auc"]
            t = results[yr]["auc"]
            print(f"    {yr}: {b:.4f} → {t:.4f} (Δ={t-b:+.4f})")


if __name__ == "__main__":
    main()
