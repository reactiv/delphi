#!/usr/bin/env python3
"""Deep error analysis: diagnose WHY model loses to market in Jun-Jul,
and which teams drive the sluggishness bias.

Usage:
    uv run scripts/error_analysis_deep.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mlb import config
from elo_538_baseline import compute_sp_game_scores, compute_bullpen_features
from elo_consolidated import (
    run_elo_consolidated, compute_sp_outs, compute_pitcher_handedness,
    extract_starting_lineups, precompute_lineup_overlays, compute_venue_offsets,
    run_elo_538, TEST_SEASONS,
)
from error_analysis import ABBR_MAP

SEASONS = TEST_SEASONS


def load_all():
    """Load games, run consolidated Elo, join with odds."""
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    games = compute_sp_game_scores(games, pa)
    games = compute_bullpen_features(games, pa)
    sp_outs_map = compute_sp_outs(games, pa)
    pitcher_hand = compute_pitcher_handedness(pa)
    lineups = extract_starting_lineups(pa)
    lineup_overlays = precompute_lineup_overlays(games, lineups, pa)

    games_basic = run_elo_538(games.copy(), use_sp=True, use_bullpen=True)
    games_v = games.merge(games_basic[["game_id", "elo_prob"]], on="game_id", how="left")
    venue_offsets = compute_venue_offsets(games_v, prior_n=100)

    result = run_elo_consolidated(
        games, pitcher_hand=pitcher_hand, sp_outs_map=sp_outs_map,
        venue_offsets=venue_offsets, lineup_overlays=lineup_overlays,
        credit_split=1.0, hand_weight=0.20,
        ip_weight_rgs=True, use_venue=True, lineup_coeff=2.0,
    )

    result = result[
        result["season"].isin(SEASONS) & (result["season_type"] == "regular")
        & result["home_win"].notna()
    ].copy()

    # Join odds
    odds = pd.read_csv(config.PROJECT_ROOT / "sportsbook_odds_all.csv")
    odds["date"] = pd.to_datetime(odds["date"])
    odds["home_abbr"] = odds["home_abbr"].replace(ABBR_MAP)
    odds["away_abbr"] = odds["away_abbr"].replace(ABBR_MAP)

    df = result.merge(
        odds[["date", "home_abbr", "away_abbr", "market_prob", "open_market_prob"]],
        left_on=["game_date", "home_team_abbr", "away_team_abbr"],
        right_on=["date", "home_abbr", "away_abbr"],
        how="inner",
    )
    df = df[df["market_prob"].notna()].copy()
    return df


def main():
    print("Loading and computing predictions...")
    df = load_all()
    df["month"] = df["game_date"].dt.month
    print(f"Loaded {len(df)} matched games\n")

    # ═══════════════════════════════════════════════════════════
    # 1. Monthly AUC breakdown per season
    # ═══════════════════════════════════════════════════════════
    print("=" * 85)
    print("MONTHLY AUC: MODEL vs MARKET (by season)")
    print("=" * 85)

    print(f"\n  {'Season':<6s} {'Month':>5s} {'N':>5s}  {'Model':>7s} {'Market':>7s} {'Δ':>8s}")
    print("  " + "─" * 45)
    for yr in SEASONS:
        sdf = df[df["season"] == yr]
        for m in sorted(sdf["month"].unique()):
            mdf = sdf[sdf["month"] == m]
            if len(mdf) < 50:
                continue
            y = mdf["home_win"].values
            m_auc = roc_auc_score(y, mdf["elo_prob"].clip(0.01, 0.99))
            c_auc = roc_auc_score(y, mdf["market_prob"].clip(0.01, 0.99))
            print(f"  {yr:<6d} {m:>5d} {len(mdf):>5d}  {m_auc:7.4f} {c_auc:7.4f} {m_auc-c_auc:+8.4f}")
        print()

    # ═══════════════════════════════════════════════════════════
    # 2. Jun-Jul deep dive: which teams drive our losses?
    # ═══════════════════════════════════════════════════════════
    print("=" * 85)
    print("JUN-JUL: PER-TEAM ERROR DECOMPOSITION")
    print("=" * 85)
    print("  (Which teams cost us the most vs market in Jun-Jul?)\n")

    jj = df[df["month"].isin([6, 7])].copy()
    all_teams = sorted(set(jj["home_team_abbr"]) | set(jj["away_team_abbr"]))

    team_rows = []
    for team in all_teams:
        home = jj[jj["home_team_abbr"] == team]
        away = jj[jj["away_team_abbr"] == team]
        model_p = np.concatenate([home["elo_prob"].values, 1 - away["elo_prob"].values])
        market_p = np.concatenate([home["market_prob"].values, 1 - away["market_prob"].values])
        wins = np.concatenate([home["home_win"].values, 1 - away["home_win"].values])
        n = len(model_p)
        if n < 20:
            continue
        model_brier = ((model_p - wins) ** 2).mean()
        market_brier = ((market_p - wins) ** 2).mean()
        team_rows.append({
            "team": team, "n": n,
            "actual_wr": wins.mean(),
            "model_pred": model_p.mean(),
            "market_pred": market_p.mean(),
            "model_brier": model_brier,
            "market_brier": market_brier,
            "brier_gap": model_brier - market_brier,  # positive = model worse
            "brier_contrib": (model_brier - market_brier) * n,  # total damage
        })
    team_df = pd.DataFrame(team_rows).sort_values("brier_gap", ascending=False)

    print(f"  {'Team':<5s} {'N':>4s} {'ActWR':>6s} {'ModPr':>6s} {'MktPr':>6s} │ {'ModBr':>7s} {'MktBr':>7s} {'Gap':>8s}")
    print("  " + "─" * 60)
    for _, r in team_df.iterrows():
        flag = " ◀" if r["brier_gap"] > 0.005 else ""
        print(f"  {r['team']:<5s} {r['n']:4.0f} {r['actual_wr']:6.3f} {r['model_pred']:6.3f} "
              f"{r['market_pred']:6.3f} │ {r['model_brier']:7.4f} {r['market_brier']:7.4f} "
              f"{r['brier_gap']:+8.4f}{flag}")

    print(f"\n  Top 5 teams costing us most in Jun-Jul (Brier gap × N):")
    worst = team_df.nlargest(5, "brier_contrib")
    for _, r in worst.iterrows():
        print(f"    {r['team']}: model pred={r['model_pred']:.3f} vs actual={r['actual_wr']:.3f} "
              f"(market={r['market_pred']:.3f})  gap={r['brier_gap']:+.4f}")

    # ═══════════════════════════════════════════════════════════
    # 3. Breakout/collapse detection: teams that change a lot
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 85)
    print("BREAKOUT/COLLAPSE: Teams that change mid-season")
    print("=" * 85)
    print("  (1st half WR vs 2nd half WR, and how model/market track the shift)\n")

    for yr in SEASONS:
        sdf = df[df["season"] == yr].copy()
        asg_date = pd.Timestamp(f"{yr}-07-15")  # approximate all-star break
        first = sdf[sdf["game_date"] < asg_date]
        second = sdf[sdf["game_date"] >= asg_date]

        shifts = []
        all_teams_yr = sorted(set(sdf["home_team_abbr"]) | set(sdf["away_team_abbr"]))
        for team in all_teams_yr:
            for half, label in [(first, "1H"), (second, "2H")]:
                home = half[half["home_team_abbr"] == team]
                away = half[half["away_team_abbr"] == team]
                wins = np.concatenate([home["home_win"].values, 1 - away["home_win"].values])
                model_p = np.concatenate([home["elo_prob"].values, 1 - away["elo_prob"].values])
                market_p = np.concatenate([home["market_prob"].values, 1 - away["market_prob"].values])
                if len(wins) < 15:
                    continue
                shifts.append({
                    "team": team, "half": label, "n": len(wins),
                    "wr": wins.mean(), "model": model_p.mean(), "market": market_p.mean(),
                })

        sdf2 = pd.DataFrame(shifts)
        if sdf2.empty:
            continue
        h1 = sdf2[sdf2["half"] == "1H"].set_index("team")
        h2 = sdf2[sdf2["half"] == "2H"].set_index("team")
        both = h1.join(h2, lsuffix="_1h", rsuffix="_2h").dropna()
        both["wr_shift"] = both["wr_2h"] - both["wr_1h"]
        both["model_shift"] = both["model_2h"] - both["model_1h"]
        both["market_shift"] = both["market_2h"] - both["market_1h"]
        both["model_tracks"] = both["model_shift"] / both["wr_shift"].replace(0, np.nan)
        both["market_tracks"] = both["market_shift"] / both["wr_shift"].replace(0, np.nan)

        big_shifts = both[both["wr_shift"].abs() > 0.05].sort_values("wr_shift")
        if len(big_shifts) == 0:
            continue

        print(f"  {yr}:")
        print(f"    {'Team':<5s} {'1H WR':>6s} {'2H WR':>6s} {'Shift':>7s} │ {'Mod Δ':>7s} {'Mkt Δ':>7s}")
        print(f"    " + "─" * 45)
        for team, r in big_shifts.iterrows():
            mod_flag = "✓" if abs(r["model_shift"] - r["wr_shift"]) < abs(r["market_shift"] - r["wr_shift"]) else " "
            print(f"    {team:<5s} {r['wr_1h']:6.3f} {r['wr_2h']:6.3f} {r['wr_shift']:+7.3f} │ "
                  f"{r['model_shift']:+7.3f} {r['market_shift']:+7.3f}  {mod_flag}")
        print()

    # ═══════════════════════════════════════════════════════════
    # 4. Adaptive K test: would faster K help in Jun-Jul?
    # ═══════════════════════════════════════════════════════════
    print("=" * 85)
    print("DISAGREE-AND-RIGHT ANALYSIS: When model ≠ market, who wins?")
    print("=" * 85)

    df["disagree"] = (df["elo_prob"] - df["market_prob"]).abs()
    df["model_right"] = (
        ((df["elo_prob"] > df["market_prob"]) & (df["home_win"] == 1))
        | ((df["elo_prob"] < df["market_prob"]) & (df["home_win"] == 0))
    ).astype(int)

    for label, lo, hi in [("Small (<2%)", 0, 0.02), ("Medium (2-5%)", 0.02, 0.05),
                           ("Large (5-10%)", 0.05, 0.10), ("Huge (>10%)", 0.10, 1.0)]:
        mask = (df["disagree"] >= lo) & (df["disagree"] < hi)
        sdf = df[mask]
        if len(sdf) < 50:
            continue
        wr = sdf["model_right"].mean()
        y = sdf["home_win"].values
        m_brier = ((sdf["elo_prob"].values - y) ** 2).mean()
        c_brier = ((sdf["market_prob"].values - y) ** 2).mean()
        print(f"  {label:<20s}: n={len(sdf):>4d}  model right={wr:.1%}  "
              f"ModBrier={m_brier:.4f}  MktBrier={c_brier:.4f}  Δ={m_brier-c_brier:+.4f}")

    # By direction
    print("\n  When model > market (model more bullish on home):")
    bull = df[df["elo_prob"] > df["market_prob"] + 0.02]
    bear = df[df["elo_prob"] < df["market_prob"] - 0.02]
    for label, sdf in [("Model bullish", bull), ("Model bearish", bear)]:
        if len(sdf) < 50:
            continue
        y = sdf["home_win"].values
        m_brier = ((sdf["elo_prob"].values - y) ** 2).mean()
        c_brier = ((sdf["market_prob"].values - y) ** 2).mean()
        actual_hr = y.mean()
        model_hr = sdf["elo_prob"].mean()
        market_hr = sdf["market_prob"].mean()
        print(f"    {label:<18s}: n={len(sdf):>4d}  actual_hw={actual_hr:.3f}  "
              f"model={model_hr:.3f}  market={market_hr:.3f}  "
              f"MBrier={m_brier:.4f}  CBrier={c_brier:.4f}")

    # By period
    print("\n  Disagree-and-right by period:")
    for label, months in [("Apr-May", [3, 4, 5]), ("Jun-Jul", [6, 7]), ("Aug-Sep", [8, 9, 10])]:
        sdf = df[(df["month"].isin(months)) & (df["disagree"] >= 0.02)]
        if len(sdf) < 50:
            continue
        wr = sdf["model_right"].mean()
        y = sdf["home_win"].values
        m_brier = ((sdf["elo_prob"].values - y) ** 2).mean()
        c_brier = ((sdf["market_prob"].values - y) ** 2).mean()
        print(f"    {label:<10s}: n={len(sdf):>4d}  model right={wr:.1%}  "
              f"Brier gap={m_brier-c_brier:+.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
