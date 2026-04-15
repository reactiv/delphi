#!/usr/bin/env python3
"""Diagnostic: paired Bayesian ratings (Elo-style) for batter/pitcher wOBA decomposition.

Core idea: each PA outcome is batter_quality + pitcher_effect + noise.
An online paired update decomposes outcomes without circularity:

    expected = batter_rating[bid] + pitcher_effect[pid]
    residual = actual_woba - expected
    batter_rating[bid]  += α_bat * residual
    pitcher_effect[pid] += α_pit * residual

This gives us opponent-adjusted batter ratings and batter-adjusted pitcher ratings
from the same data, without using one contaminated estimate to fix the other.

Sanity checks:
  A. Batter ratings should correlate with raw EWMA wOBA (capturing same signal)
  B. Pitcher effects should correlate with FIP/CSW (pitcher skill, not batter quality)
  C. Paired ratings should have LOWER variance than raw EWMA (denoised)
  D. Team-aggregated paired ratings should correlate MORE with run_diff than raw EWMA

Usage:
    cd /Users/james/mlb
    uv run scripts/diagnostic_paired_ratings.py
    uv run scripts/diagnostic_paired_ratings.py --test-season 2024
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


def compute_paired_ratings(
    pa: pd.DataFrame,
    game_dates: pd.DataFrame,
    alpha_bat: float = 0.02,
    alpha_pit: float = 0.033,
    season_regress: float = 0.6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute online paired batter/pitcher ratings from PA-level wOBA.

    Returns:
        batter_ratings: (game_id, batter_id, paired_bat_rating) — entering each game
        pitcher_ratings: (game_id, pitcher_id, paired_pit_effect) — entering each game
    """
    # Merge PA with game dates for chronological ordering
    df = pa[["game_id", "batter_id", "pitcher_id", "season", "pa_woba"]].dropna(subset=["pa_woba"])
    df = df.merge(game_dates[["game_id", "game_date"]], on="game_id", how="left")
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    league_mean = df["pa_woba"].mean()

    # State: running ratings per player
    bat_rating = {}   # batter_id -> current rating (centered at league_mean)
    pit_effect = {}   # pitcher_id -> current effect (centered at 0)
    bat_n = {}        # batter_id -> PA count (for confidence tracking)
    pit_n = {}        # pitcher_id -> BF count

    # Snapshot ratings at each game boundary for output
    # We need the rating ENTERING each game (before that game's PAs update it)
    bat_records = []  # (game_id, batter_id, rating_entering)
    pit_records = []  # (game_id, pitcher_id, effect_entering)

    current_game = None
    current_season = None
    game_batters = set()   # batters seen in current game (for snapshotting)
    game_pitchers = set()

    for _, row in df.iterrows():
        gid = row["game_id"]
        bid = row["batter_id"]
        pid = row["pitcher_id"]
        szn = row["season"]
        woba = row["pa_woba"]

        # ── Game boundary: snapshot ratings before processing this game's PAs ──
        if gid != current_game:
            # Season boundary regression
            if current_season is not None and szn != current_season:
                for k in bat_rating:
                    bat_rating[k] = league_mean + (bat_rating[k] - league_mean) * season_regress
                for k in pit_effect:
                    pit_effect[k] *= season_regress

            current_game = gid
            current_season = szn
            game_batters = set()
            game_pitchers = set()

        # Snapshot entering rating for this player-game (first time seen this game)
        if bid not in game_batters:
            game_batters.add(bid)
            bat_records.append({
                "game_id": gid,
                "batter_id": bid,
                "paired_bat_rating": bat_rating.get(bid, league_mean),
                "bat_n_pa": bat_n.get(bid, 0),
            })

        if pid not in game_pitchers:
            game_pitchers.add(pid)
            pit_records.append({
                "game_id": gid,
                "pitcher_id": pid,
                "paired_pit_effect": pit_effect.get(pid, 0.0),
                "pit_n_bf": pit_n.get(pid, 0),
            })

        # ── Update ratings from this PA ──
        b_rat = bat_rating.get(bid, league_mean)
        p_eff = pit_effect.get(pid, 0.0)

        expected = b_rat + p_eff
        residual = woba - expected

        bat_rating[bid] = b_rat + alpha_bat * residual
        pit_effect[pid] = p_eff + alpha_pit * residual

        bat_n[bid] = bat_n.get(bid, 0) + 1
        pit_n[pid] = pit_n.get(pid, 0) + 1

    return pd.DataFrame(bat_records), pd.DataFrame(pit_records)


def run_diagnostic(test_seasons: list[int] | None = None):
    print("=" * 78)
    print("Paired Bayesian Rating Diagnostic: batter/pitcher wOBA decomposition")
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
    pa["pa_woba"] = pa["result"].map(WOBA_WEIGHTS).fillna(0.0)

    # Also load pitcher game stats for sanity check B
    pgs = pd.read_parquet(config.PARSED_DIR / "player_game_stats.parquet")

    test_seasons = test_seasons or [2024, 2025]
    available = set(games["season"].unique())
    test_seasons = [s for s in test_seasons if s in available]

    starting_lineup = get_starting_lineup(pa)
    starting_pitchers = get_starting_pitchers(pa)

    # ── Compute raw EWMA wOBA baselines ──
    print("\n--- Computing raw EWMA baselines ---")
    bat_game = pa.groupby(["game_id", "batter_id", "season"]).agg(
        woba_raw=("pa_woba", "mean"),
        n_pa=("pa_woba", "count"),
    ).reset_index()
    bat_raw_ewma = ewma_smooth(bat_game, "batter_id", ["woba_raw"], game_dates, halflife=15)

    pit_game = pa.groupby(["game_id", "pitcher_id", "season"]).agg(
        woba_against_raw=("pa_woba", "mean"),
        n_bf=("pa_woba", "count"),
    ).reset_index()
    pit_raw_ewma = ewma_smooth(pit_game, "pitcher_id", ["woba_against_raw"], game_dates, halflife=10)

    # ── Compute paired ratings at multiple alpha settings ──
    alpha_configs = [
        ("conservative", 0.010, 0.015),
        ("moderate",     0.020, 0.033),
        ("aggressive",   0.035, 0.050),
        ("very_aggro",   0.050, 0.070),
    ]

    for config_name, alpha_bat, alpha_pit in alpha_configs:
        print(f"\n{'='*78}")
        print(f"Config: {config_name} (α_bat={alpha_bat}, α_pit={alpha_pit})")
        print(f"{'='*78}")

        t0 = time.time()
        bat_paired, pit_paired = compute_paired_ratings(
            pa, game_dates, alpha_bat=alpha_bat, alpha_pit=alpha_pit,
        )
        print(f"  Computed in {time.time()-t0:.0f}s  ({len(bat_paired):,} batter-games, {len(pit_paired):,} pitcher-games)")

        # ── SANITY CHECK A: Paired bat rating correlates with raw EWMA ──
        merged_a = bat_paired.merge(bat_raw_ewma, on=["game_id", "batter_id"], how="inner")
        valid_a = merged_a.dropna(subset=["paired_bat_rating", "woba_raw"])
        r_a, _ = stats.pearsonr(valid_a["paired_bat_rating"], valid_a["woba_raw"])
        print(f"\n  Sanity A: r(paired_bat, raw_ewma_woba) = {r_a:+.4f}")
        print(f"    (Should be high positive — both capture batter quality)")

        # ── SANITY CHECK B: Paired pit effect correlates with FIP/CSW ──
        # Compute per-pitcher-game FIP
        pit_stats = pgs[pgs["pitching_outs"].notna() & (pgs["pitching_outs"] > 0)].copy()
        pit_stats["ip"] = pit_stats["pitching_outs"] / 3.0
        pit_stats["fip_game"] = (
            (13 * pit_stats["p_hr"].fillna(0) + 3 * pit_stats["p_bb"].fillna(0)
             - 2 * pit_stats["p_k"].fillna(0)) / pit_stats["ip"].clip(lower=0.33) + 3.2
        )
        pit_fip_ewma = ewma_smooth(
            pit_stats.rename(columns={"player_id": "pitcher_id"})[["game_id", "pitcher_id", "fip_game"]],
            "pitcher_id", ["fip_game"], game_dates, halflife=8,
        )
        merged_b = pit_paired.merge(pit_fip_ewma, on=["game_id", "pitcher_id"], how="inner")
        valid_b = merged_b.dropna(subset=["paired_pit_effect", "fip_game"])
        r_b, _ = stats.pearsonr(valid_b["paired_pit_effect"], valid_b["fip_game"])
        print(f"  Sanity B: r(paired_pit_effect, ewma_fip) = {r_b:+.4f}")
        print(f"    (Should be negative — good pitchers have negative effect, low FIP)")

        # Also check against raw EWMA woba_against
        merged_b2 = pit_paired.merge(pit_raw_ewma, on=["game_id", "pitcher_id"], how="inner")
        valid_b2 = merged_b2.dropna(subset=["paired_pit_effect", "woba_against_raw"])
        r_b2, _ = stats.pearsonr(valid_b2["paired_pit_effect"], valid_b2["woba_against_raw"])
        print(f"  Sanity B2: r(paired_pit_effect, raw_ewma_woba_against) = {r_b2:+.4f}")

        # ── SANITY CHECK C: Variance comparison ──
        # Compare at team-game level
        bat_paired_team = aggregate_to_team_diff(
            bat_paired, "batter_id", ["paired_bat_rating"], starting_lineup, "mean"
        )
        bat_raw_team = aggregate_to_team_diff(
            bat_raw_ewma, "batter_id", ["woba_raw"], starting_lineup, "mean"
        )

        if "paired_bat_rating_diff" in bat_paired_team.columns and "woba_raw_diff" in bat_raw_team.columns:
            v_paired = bat_paired_team["paired_bat_rating_diff"].dropna().std()
            v_raw = bat_raw_team["woba_raw_diff"].dropna().std()
            print(f"\n  Sanity C: Team-diff std (paired): {v_paired:.5f}")
            print(f"            Team-diff std (raw):    {v_raw:.5f}")
            print(f"            Ratio: {v_paired/v_raw:.3f} ({'tighter' if v_paired < v_raw else 'wider'})")

        # ── Pitcher team features ──
        pit_paired_team = aggregate_to_team_diff(
            pit_paired, "pitcher_id", ["paired_pit_effect"], starting_pitchers, "first"
        )
        pit_raw_team = aggregate_to_team_diff(
            pit_raw_ewma, "pitcher_id", ["woba_against_raw"], starting_pitchers, "first"
        )

        # ── SANITY CHECK D: Correlation with run_diff per test season ──
        for test_season in test_seasons:
            print(f"\n  --- Test Season: {test_season} ---")
            test_gids = set(games[games["season"] == test_season]["game_id"])

            print(f"  {'Feature':>45s}  {'r(run_diff)':>11s}  {'r(win)':>8s}  {'Q5-Q1 RD':>9s}  {'n':>5s}")
            print(f"  {'-'*45}  {'-'*11}  {'-'*8}  {'-'*9}  {'-'*5}")

            sources = [
                ("Batter wOBA (RAW EWMA)",      bat_raw_team,    ["woba_raw_diff"]),
                ("Batter rating (PAIRED)",       bat_paired_team, ["paired_bat_rating_diff"]),
                ("SP wOBA-against (RAW EWMA)",   pit_raw_team,    ["woba_against_raw_diff"]),
                ("SP effect (PAIRED)",           pit_paired_team, ["paired_pit_effect_diff"]),
            ]

            for label, feat_df, diff_cols in sources:
                if feat_df is None or len(feat_df) == 0:
                    continue
                results = correlate_with_outcome(feat_df, games, diff_cols, test_gids, label)
                for col, r in results.items():
                    sign = -1 if "against" in col else 1
                    # For paired_pit_effect: positive = pitcher allows MORE woba = bad
                    if "paired_pit_effect" in col:
                        sign = -1
                    r_rd = r["r_run_diff"] * sign
                    r_hw = r["r_home_win"] * sign
                    sig = "*" if r["p_run_diff"] < 0.05 else " "
                    print(f"  {label:>45s}  {r_rd:+.4f}{sig}  {r_hw:+.4f}  "
                          f"{r['quintile_spread']*sign:+.3f}  {r['n_games']:5d}")

            # ── Combined batter + pitcher ──
            combined_paired = bat_paired_team[["game_id", "paired_bat_rating_diff"]].merge(
                pit_paired_team[["game_id", "paired_pit_effect_diff"]], on="game_id", how="inner"
            )
            combined_paired["combined_paired"] = (
                combined_paired["paired_bat_rating_diff"] - combined_paired["paired_pit_effect_diff"]
            )

            combined_raw = bat_raw_team[["game_id", "woba_raw_diff"]].merge(
                pit_raw_team[["game_id", "woba_against_raw_diff"]], on="game_id", how="inner"
            )
            combined_raw["combined_raw"] = (
                combined_raw["woba_raw_diff"] - combined_raw["woba_against_raw_diff"]
            )

            print()
            for label, feat_df, diff_cols in [
                ("Combined batter+SP (RAW)", combined_raw, ["combined_raw"]),
                ("Combined batter+SP (PAIRED)", combined_paired, ["combined_paired"]),
            ]:
                results = correlate_with_outcome(feat_df, games, diff_cols, test_gids, label)
                for col, r in results.items():
                    sig = "*" if r["p_run_diff"] < 0.05 else " "
                    print(f"  {label:>45s}  {r['r_run_diff']:+.4f}{sig}  {r['r_home_win']:+.4f}  "
                          f"{r['quintile_spread']:+.3f}  {r['n_games']:5d}")

    # ── Distribution of ratings for the moderate config ──
    print(f"\n{'='*78}")
    print(f"Rating distributions (moderate config)")
    print(f"{'='*78}")
    _, pit_mod = compute_paired_ratings(pa, game_dates, alpha_bat=0.020, alpha_pit=0.033)
    bat_mod, _ = compute_paired_ratings(pa, game_dates, alpha_bat=0.020, alpha_pit=0.033)

    # Show top/bottom batters by rating in 2024
    test_gids_2024 = set(games[games["season"] == 2024]["game_id"])
    bat_2024 = bat_mod[bat_mod["game_id"].isin(test_gids_2024) & (bat_mod["bat_n_pa"] >= 200)]
    if len(bat_2024) > 0:
        bat_avg = bat_2024.groupby("batter_id").agg(
            mean_rating=("paired_bat_rating", "mean"),
            n_games=("paired_bat_rating", "count"),
        ).reset_index().sort_values("mean_rating", ascending=False)

        # Load player names
        try:
            players = pd.read_parquet(config.PARSED_DIR / "players.parquet")
            name_map = dict(zip(players["player_id"], players["player_name"]))
        except Exception:
            name_map = {}

        print(f"\n  Top 15 batters by paired rating (2024, 200+ career PA):")
        for _, row in bat_avg.head(15).iterrows():
            name = name_map.get(row["batter_id"], f"ID:{int(row['batter_id'])}")
            print(f"    {name:>25s}  rating={row['mean_rating']:.4f}  ({int(row['n_games'])} games)")

        print(f"\n  Bottom 10 batters:")
        for _, row in bat_avg.tail(10).iterrows():
            name = name_map.get(row["batter_id"], f"ID:{int(row['batter_id'])}")
            print(f"    {name:>25s}  rating={row['mean_rating']:.4f}  ({int(row['n_games'])} games)")

    # Top/bottom pitchers
    pit_2024 = pit_mod[pit_mod["game_id"].isin(test_gids_2024) & (pit_mod["pit_n_bf"] >= 100)]
    if len(pit_2024) > 0:
        pit_avg = pit_2024.groupby("pitcher_id").agg(
            mean_effect=("paired_pit_effect", "mean"),
            n_games=("paired_pit_effect", "count"),
        ).reset_index().sort_values("mean_effect")

        print(f"\n  Top 15 pitchers by paired effect (2024, most negative = best):")
        for _, row in pit_avg.head(15).iterrows():
            name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
            print(f"    {name:>25s}  effect={row['mean_effect']:+.4f}  ({int(row['n_games'])} games)")

        print(f"\n  Worst 10 pitchers:")
        for _, row in pit_avg.tail(10).iterrows():
            name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
            print(f"    {name:>25s}  effect={row['mean_effect']:+.4f}  ({int(row['n_games'])} games)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-season", type=int, default=None)
    args = parser.parse_args()

    if args.test_season:
        run_diagnostic([args.test_season])
    else:
        run_diagnostic()
