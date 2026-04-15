#!/usr/bin/env python3
"""Diagnostic: opponent-quality-adjusted EWMA features vs run differential.

Core idea: a batter's raw per-game wOBA is confounded by opposing pitcher quality.
If they faced an ace (wOBA-against=0.270), their .250 wOBA is actually impressive.
Adjusting for opponent quality before EWMA'ing should produce a cleaner signal.

Adjustment formula (batters):
    adjusted_woba = raw_woba + (league_avg_woba_against - opp_pitcher_ewma_woba_against)

Adjustment formula (pitchers):
    adjusted_woba_against = raw_woba_against + (league_avg_woba - opp_lineup_ewma_woba)

Sanity checks:
  A. adjusted_woba should have same mean as raw_woba (adjustment is zero-mean)
  B. adjusted_woba should have LOWER variance (opponent noise removed)
  C. adjusted_woba EWMA should correlate MORE with run_diff than raw EWMA
  D. The adjustment itself should correlate with opponent quality (it's doing something)

Usage:
    cd /Users/james/mlb
    uv run scripts/diagnostic_opponent_adjust.py
    uv run scripts/diagnostic_opponent_adjust.py --test-season 2024
"""
from __future__ import annotations

import sys, argparse, warnings, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from mlb import config
from mlb.pitch_duel.data_prep import WOBA_WEIGHTS
from diagnostic_feature_quality import (
    ewma_smooth, get_starting_lineup, get_starting_pitchers,
    aggregate_to_team_diff, correlate_with_outcome,
)


def run_diagnostic(test_seasons: list[int] | None = None):
    print("=" * 78)
    print("Opponent-Quality Adjustment Diagnostic")
    print("=" * 78)

    # ── Load data ──
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = games[games["season_type"] == "regular"].copy()
    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    pa_frames = []
    for yr in config.SEASONS:
        p = config.PARSED_DIR / f"plate_appearances_{yr}.parquet"
        if p.exists():
            pa_frames.append(pd.read_parquet(p))
    pa = pd.concat(pa_frames, ignore_index=True)

    test_seasons = test_seasons or [2024, 2025]
    available = set(games["season"].unique())
    test_seasons = [s for s in test_seasons if s in available]

    starting_lineup = get_starting_lineup(pa)
    starting_pitchers = get_starting_pitchers(pa)

    # ── Compute raw per-PA wOBA ──
    pa["pa_woba"] = pa["result"].map(WOBA_WEIGHTS).fillna(0.0)

    # ── Step 1: Per-batter-per-game raw wOBA ──
    bat_game = pa.groupby(["game_id", "batter_id", "season"]).agg(
        woba_raw=("pa_woba", "mean"),
        n_pa=("pa_woba", "count"),
    ).reset_index()

    # ── Step 2: Per-pitcher-per-game raw wOBA-against ──
    pit_game = pa.groupby(["game_id", "pitcher_id", "season"]).agg(
        woba_against_raw=("pa_woba", "mean"),
        n_bf=("pa_woba", "count"),
    ).reset_index()

    # ── Step 3: EWMA the raw values (these become opponent quality estimates) ──
    print("\n--- Computing raw EWMA ratings (for opponent quality lookup) ---")
    t0 = time.time()

    # Batter EWMA wOBA (for looking up lineup quality when adjusting pitchers)
    bat_ewma = ewma_smooth(bat_game, "batter_id", ["woba_raw"], game_dates, halflife=15)

    # Pitcher EWMA wOBA-against (for looking up SP quality when adjusting batters)
    pit_ewma = ewma_smooth(pit_game, "pitcher_id", ["woba_against_raw"], game_dates, halflife=10)

    print(f"  Raw EWMA computed in {time.time()-t0:.0f}s")

    # ── Step 4: Identify opposing SP per batter-game ──
    # For each game, top-half batters face bottom-half SP (home SP) and vice versa
    # SP = first pitcher in each half inning
    sp_map = get_starting_pitchers(pa)  # (game_id, pitcher_id, is_home)

    # Build: for each (game_id, is_home_batter), who is the opposing SP?
    # Home batters (bottom) face away SP (is_home=0)
    # Away batters (top) face home SP (is_home=1)
    opp_sp = sp_map.copy()
    opp_sp["opp_batter_is_home"] = 1 - opp_sp["is_home"]  # flip
    opp_sp = opp_sp.rename(columns={"pitcher_id": "opp_sp_id"})
    opp_sp = opp_sp[["game_id", "opp_batter_is_home", "opp_sp_id"]]

    # Attach batter is_home
    bat_roster = starting_lineup.copy()  # (game_id, batter_id, is_home)

    # ── Step 5: Look up opposing SP's EWMA wOBA-against for each batter-game ──
    # pit_ewma has: (game_id, pitcher_id, woba_against_raw)  [EWMA entering that game]
    bat_with_opp = bat_game.merge(bat_roster[["game_id", "batter_id", "is_home"]],
                                   on=["game_id", "batter_id"], how="inner")
    bat_with_opp = bat_with_opp.merge(
        opp_sp.rename(columns={"opp_batter_is_home": "is_home"}),
        on=["game_id", "is_home"], how="left"
    )
    bat_with_opp = bat_with_opp.merge(
        pit_ewma.rename(columns={"pitcher_id": "opp_sp_id", "woba_against_raw": "opp_sp_woba_against"}),
        on=["game_id", "opp_sp_id"], how="left"
    )

    # League average wOBA-against (what an average pitcher allows)
    league_avg_woba_against = pit_game["woba_against_raw"].mean()
    print(f"\n  League avg wOBA-against: {league_avg_woba_against:.3f}")

    # ── Step 6: Compute opponent-adjusted batter wOBA ──
    # If you faced a tough pitcher (low woba_against), you get a boost
    # Use PA-weighted league avg so adjustment is zero-mean in expectation
    league_avg_woba_against = pa["pa_woba"].mean()  # PA-level mean
    print(f"  League avg wOBA (PA-level): {league_avg_woba_against:.3f}")

    bat_with_opp["opp_adj_full"] = league_avg_woba_against - bat_with_opp["opp_sp_woba_against"]

    # Also try dampened adjustment: the SP EWMA is itself noisy (especially early),
    # so only apply a fraction of the adjustment. Shrinkage factor = how much we
    # trust the SP EWMA relative to the noise it contains.
    # With ~30 BF/game and halflife=10, effective sample is ~150 BF.
    # wOBA SD ~0.15 per BF, so EWMA SE ≈ 0.15/sqrt(150) ≈ 0.012
    # True SP woba_against SD ≈ 0.025, so reliability ≈ 0.025^2 / (0.025^2 + 0.012^2) ≈ 0.81
    # But there's also regression to mean in the EWMA itself, so use a more conservative factor.
    SHRINK_FACTORS = [0.3, 0.5, 0.7, 1.0]

    for sf in SHRINK_FACTORS:
        bat_with_opp[f"woba_adj_{int(sf*100)}"] = bat_with_opp["woba_raw"] + sf * bat_with_opp["opp_adj_full"]

    # Default full adjustment for backward compat
    bat_with_opp["opp_adj"] = bat_with_opp["opp_adj_full"]
    bat_with_opp["woba_adj"] = bat_with_opp["woba_raw"] + bat_with_opp["opp_adj"]

    # ── SANITY CHECK A: Mean should be similar ──
    valid_adj = bat_with_opp.dropna(subset=["woba_adj", "woba_raw"])
    print(f"\n  === Sanity Check A: Means ===")
    print(f"    Raw wOBA mean:      {valid_adj['woba_raw'].mean():.4f}")
    print(f"    Adjusted wOBA mean: {valid_adj['woba_adj'].mean():.4f}")
    print(f"    Adjustment mean:    {valid_adj['opp_adj'].mean():+.4f} (should be ~0)")

    # ── SANITY CHECK B: Variance should be lower ──
    print(f"\n  === Sanity Check B: Variance ===")
    print(f"    Raw wOBA std:       {valid_adj['woba_raw'].std():.4f}")
    print(f"    Adjusted wOBA std:  {valid_adj['woba_adj'].std():.4f}")
    var_reduction = 1 - valid_adj['woba_adj'].var() / valid_adj['woba_raw'].var()
    print(f"    Variance reduction: {var_reduction:.1%}")

    # ── SANITY CHECK D: Adjustment correlates with opponent quality ──
    print(f"\n  === Sanity Check D: Adjustment vs opponent quality ===")
    check_d = valid_adj.dropna(subset=["opp_sp_woba_against"])
    r_adj_opp, p_adj = stats.pearsonr(check_d["opp_adj"], check_d["opp_sp_woba_against"])
    print(f"    r(adjustment, opp_sp_quality): {r_adj_opp:+.4f} (p={p_adj:.2e})")
    print(f"    (Should be strongly negative — boost when facing good pitcher)")

    # ── Distribution of adjustments ──
    print(f"\n  === Adjustment distribution ===")
    adj_vals = valid_adj["opp_adj"].dropna()
    print(f"    Mean:   {adj_vals.mean():+.4f}")
    print(f"    Std:    {adj_vals.std():.4f}")
    print(f"    Min:    {adj_vals.min():+.4f}")
    print(f"    Max:    {adj_vals.max():+.4f}")
    print(f"    Q10:    {adj_vals.quantile(0.10):+.4f}")
    print(f"    Q90:    {adj_vals.quantile(0.90):+.4f}")
    print(f"    n with adjustment: {len(adj_vals):,} / {len(bat_with_opp):,}")

    # ── Step 7: Now do the same for pitchers (adjust by opposing lineup quality) ──
    # For each pitcher-game, compute opposing lineup's mean EWMA wOBA
    pit_roster = starting_pitchers.copy()  # (game_id, pitcher_id, is_home)

    # For each game-side, compute the opposing lineup's mean EWMA wOBA
    # Home pitcher faces away batters (is_home=0), away pitcher faces home batters (is_home=1)
    opp_bat_quality = bat_ewma.merge(bat_roster, on=["game_id", "batter_id"], how="inner")
    opp_lineup_mean = opp_bat_quality.groupby(["game_id", "is_home"]).agg(
        lineup_woba=("woba_raw", "mean"),
    ).reset_index()

    # Flip is_home to get opponent's lineup for each pitcher
    opp_lineup_mean["pitcher_is_home"] = 1 - opp_lineup_mean["is_home"]
    opp_lineup_mean = opp_lineup_mean[["game_id", "pitcher_is_home", "lineup_woba"]]

    pit_with_opp = pit_game.merge(pit_roster, on=["game_id", "pitcher_id"], how="inner")
    pit_with_opp = pit_with_opp.merge(
        opp_lineup_mean.rename(columns={"pitcher_is_home": "is_home"}),
        on=["game_id", "is_home"], how="left"
    )

    league_avg_woba = pa["pa_woba"].mean()  # same PA-level mean
    print(f"\n  League avg batter wOBA: {league_avg_woba:.3f}")

    # If pitcher faced a strong lineup (high woba), they get a discount (lower adjusted woba_against)
    pit_with_opp["opp_adj_pit"] = league_avg_woba - pit_with_opp["lineup_woba"]
    pit_with_opp["woba_against_adj"] = pit_with_opp["woba_against_raw"] + pit_with_opp["opp_adj_pit"]

    valid_pit = pit_with_opp.dropna(subset=["woba_against_adj"])
    print(f"\n  === Pitcher adjustment distribution ===")
    print(f"    Raw woba_against std:      {valid_pit['woba_against_raw'].std():.4f}")
    print(f"    Adjusted woba_against std: {valid_pit['woba_against_adj'].std():.4f}")
    pit_var_reduction = 1 - valid_pit['woba_against_adj'].var() / valid_pit['woba_against_raw'].var()
    print(f"    Variance reduction:        {pit_var_reduction:.1%}")

    # ── Step 8: EWMA the adjusted values ──
    print("\n--- Computing EWMA on adjusted values ---")

    # Batter adjusted wOBA → EWMA
    bat_adj_for_ewma = bat_with_opp[["game_id", "batter_id", "season", "woba_adj"]].dropna()
    bat_adj_ewma = ewma_smooth(bat_adj_for_ewma, "batter_id", ["woba_adj"], game_dates, halflife=15)

    # Pitcher adjusted wOBA-against → EWMA
    pit_adj_for_ewma = pit_with_opp[["game_id", "pitcher_id", "season", "woba_against_adj"]].dropna()
    pit_adj_ewma = ewma_smooth(pit_adj_for_ewma, "pitcher_id", ["woba_against_adj"], game_dates, halflife=10)

    # Also EWMA the raw values for baseline comparison (same data, no adjustment)
    bat_raw_for_ewma = bat_with_opp[["game_id", "batter_id", "season", "woba_raw"]].dropna()
    bat_raw_ewma = ewma_smooth(bat_raw_for_ewma, "batter_id", ["woba_raw"], game_dates, halflife=15)

    pit_raw_for_ewma = pit_with_opp[["game_id", "pitcher_id", "season", "woba_against_raw"]].dropna()
    pit_raw_ewma = ewma_smooth(pit_raw_for_ewma, "pitcher_id", ["woba_against_raw"], game_dates, halflife=10)

    # ── Step 9: Aggregate to team differentials ──
    bat_adj_team = aggregate_to_team_diff(bat_adj_ewma, "batter_id", ["woba_adj"], starting_lineup, "mean")
    bat_raw_team = aggregate_to_team_diff(bat_raw_ewma, "batter_id", ["woba_raw"], starting_lineup, "mean")

    pit_adj_team = aggregate_to_team_diff(pit_adj_ewma, "pitcher_id", ["woba_against_adj"], starting_pitchers, "first")
    pit_raw_team = aggregate_to_team_diff(pit_raw_ewma, "pitcher_id", ["woba_against_raw"], starting_pitchers, "first")

    # ── Step 10: Correlate with run_diff per test season ──
    for test_season in test_seasons:
        print(f"\n{'='*78}")
        print(f"Test Season: {test_season}")
        print(f"{'='*78}")

        test_gids = set(games[games["season"] == test_season]["game_id"])

        # ── SANITY CHECK C: Adjusted should beat raw ──
        print(f"\n  === Sanity Check C: Correlation with run_diff ===")
        print(f"  {'Feature':>40s}  {'r(run_diff)':>11s}  {'r(win)':>8s}  {'Q5-Q1 RD':>9s}  {'n':>5s}")
        print(f"  {'-'*40}  {'-'*11}  {'-'*8}  {'-'*9}  {'-'*5}")

        sources = [
            ("Batter wOBA (RAW)",      bat_raw_team, ["woba_raw_diff"]),
            ("Batter wOBA (OPP-ADJ)",  bat_adj_team, ["woba_adj_diff"]),
            ("SP wOBA-against (RAW)",   pit_raw_team, ["woba_against_raw_diff"]),
            ("SP wOBA-against (OPP-ADJ)", pit_adj_team, ["woba_against_adj_diff"]),
        ]

        for label, feat_df, diff_cols in sources:
            if feat_df is None or len(feat_df) == 0:
                continue
            results = correlate_with_outcome(feat_df, games, diff_cols, test_gids, label)
            for col, r in results.items():
                sign = -1 if "against" in col else 1
                r_rd = r["r_run_diff"] * sign
                r_hw = r["r_home_win"] * sign
                sig = "*" if r["p_run_diff"] < 0.05 else " "
                print(f"  {label:>40s}  {r_rd:+.4f}{sig}  {r_hw:+.4f}  "
                      f"{r['quintile_spread']*sign:+.3f}  {r['n_games']:5d}")

        # ── Also test: combined batter + pitcher adjusted ──
        # Merge batter and pitcher adjusted team diffs
        combined_adj = bat_adj_team[["game_id", "woba_adj_diff"]].merge(
            pit_adj_team[["game_id", "woba_against_adj_diff"]], on="game_id", how="inner"
        )
        combined_adj["combined_adj_diff"] = combined_adj["woba_adj_diff"] - combined_adj["woba_against_adj_diff"]

        combined_raw = bat_raw_team[["game_id", "woba_raw_diff"]].merge(
            pit_raw_team[["game_id", "woba_against_raw_diff"]], on="game_id", how="inner"
        )
        combined_raw["combined_raw_diff"] = combined_raw["woba_raw_diff"] - combined_raw["woba_against_raw_diff"]

        combo_sources = [
            ("Combined batter+SP (RAW)", combined_raw, ["combined_raw_diff"]),
            ("Combined batter+SP (OPP-ADJ)", combined_adj, ["combined_adj_diff"]),
        ]

        print()
        for label, feat_df, diff_cols in combo_sources:
            results = correlate_with_outcome(feat_df, games, diff_cols, test_gids, label)
            for col, r in results.items():
                sig = "*" if r["p_run_diff"] < 0.05 else " "
                print(f"  {label:>40s}  {r['r_run_diff']:+.4f}{sig}  {r['r_home_win']:+.4f}  "
                      f"{r['quintile_spread']:+.3f}  {r['n_games']:5d}")

        # ── Shrinkage factor sweep (batter wOBA) ──
        print(f"\n  === Shrinkage factor sweep (batter wOBA, halflife=15) ===")
        print(f"    {'factor':>6s}  {'r(RD)':>7s}  {'r(win)':>7s}  {'Q-spread':>8s}")
        for sf in [0.0, 0.2, 0.3, 0.5, 0.7, 1.0]:
            if sf == 0.0:
                # Raw baseline
                df_ewma = ewma_smooth(bat_raw_for_ewma, "batter_id", ["woba_raw"], game_dates, halflife=15)
                df_team = aggregate_to_team_diff(df_ewma, "batter_id", ["woba_raw"], starting_lineup, "mean")
                results = correlate_with_outcome(df_team, games, ["woba_raw_diff"], test_gids, "")
                col = "woba_raw_diff"
            else:
                col_name = f"woba_adj_{int(sf*100)}"
                if col_name not in bat_with_opp.columns:
                    bat_with_opp[col_name] = bat_with_opp["woba_raw"] + sf * bat_with_opp["opp_adj_full"]
                df_for_ewma = bat_with_opp[["game_id", "batter_id", "season", col_name]].dropna()
                df_ewma = ewma_smooth(df_for_ewma, "batter_id", [col_name], game_dates, halflife=15)
                df_team = aggregate_to_team_diff(df_ewma, "batter_id", [col_name], starting_lineup, "mean")
                col = f"{col_name}_diff"
                results = correlate_with_outcome(df_team, games, [col], test_gids, "")
            if col in results:
                r = results[col]
                sig = "*" if r["p_run_diff"] < 0.05 else " "
                label = "RAW" if sf == 0.0 else f"{sf:.0%}"
                print(f"    {label:>6s}:  {r['r_run_diff']:+.4f}{sig} {r['r_home_win']:+.4f}  {r['quintile_spread']:+.3f}")

        # ── Halflife sweep at best shrinkage factor ──
        print(f"\n  === Halflife sweep (batter wOBA, opp-adjusted sf=0.5) ===")
        for hl in [8, 12, 15, 20, 30]:
            df_ewma = ewma_smooth(
                bat_with_opp[["game_id", "batter_id", "season", "woba_adj_50"]].dropna(),
                "batter_id", ["woba_adj_50"], game_dates, halflife=hl
            )
            df_team = aggregate_to_team_diff(df_ewma, "batter_id", ["woba_adj_50"], starting_lineup, "mean")
            results = correlate_with_outcome(df_team, games, ["woba_adj_50_diff"], test_gids, "")
            if "woba_adj_50_diff" in results:
                r = results["woba_adj_50_diff"]
                sig = "*" if r["p_run_diff"] < 0.05 else " "
                print(f"    halflife={hl:2d}:  r(RD)={r['r_run_diff']:+.4f}{sig}  r(win)={r['r_home_win']:+.4f}")

        print(f"\n  === Halflife sweep (batter wOBA, RAW baseline) ===")
        for hl in [8, 12, 15, 20, 30]:
            df_ewma = ewma_smooth(bat_raw_for_ewma, "batter_id", ["woba_raw"], game_dates, halflife=hl)
            df_team = aggregate_to_team_diff(df_ewma, "batter_id", ["woba_raw"], starting_lineup, "mean")
            results = correlate_with_outcome(df_team, games, ["woba_raw_diff"], test_gids, "")
            if "woba_raw_diff" in results:
                r = results["woba_raw_diff"]
                sig = "*" if r["p_run_diff"] < 0.05 else " "
                print(f"    halflife={hl:2d}:  r(RD)={r['r_run_diff']:+.4f}{sig}  r(win)={r['r_home_win']:+.4f}")

        # ── Bonus: how big is the adjustment effect by opponent tier? ──
        print(f"\n  === Adjustment magnitude by opponent tier ===")
        test_bat = bat_with_opp[bat_with_opp["game_id"].isin(test_gids)].dropna(subset=["opp_sp_woba_against"])
        test_bat["opp_tier"] = pd.qcut(test_bat["opp_sp_woba_against"], 5, labels=["Elite SP", "Good SP", "Avg SP", "Below SP", "Bad SP"])
        tier_stats = test_bat.groupby("opp_tier", observed=True).agg(
            mean_raw_woba=("woba_raw", "mean"),
            mean_adj_woba=("woba_adj", "mean"),
            mean_adjustment=("opp_adj", "mean"),
            n_pa_games=("woba_raw", "count"),
        ).round(4)
        print(tier_stats.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-season", type=int, default=None)
    args = parser.parse_args()

    if args.test_season:
        run_diagnostic([args.test_season])
    else:
        run_diagnostic()
