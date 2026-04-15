#!/usr/bin/env python3
"""Diagnostic: per-player EWMA shift(1) values from all submodels → team correlation with run_diff.

For every player-level EWMA stat across all submodels:
  1. Compute per-player EWMA entering each game (shift-by-1)
  2. Cache per-player-per-game values to parquet
  3. Aggregate to team-game level (simple mean for batters, first for SP)
  4. Compute home-away differential
  5. Correlate with run_diff

Usage:
    cd /Users/james/mlb
    uv run scripts/diagnostic_ewma_deltas.py
    uv run scripts/diagnostic_ewma_deltas.py --test-season 2024
    uv run scripts/diagnostic_ewma_deltas.py --no-cache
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
from diagnostic_feature_quality import (
    ewma_smooth, get_starting_lineup, get_starting_pitchers,
    aggregate_to_team_diff, correlate_with_outcome,
)

CACHE_DIR = config.FEATURES_DIR / "ewma_shift1"


def run_diagnostic(test_seasons: list[int] | None = None, use_cache: bool = True):
    print("=" * 78)
    print("Player EWMA Shift(1) Diagnostic: all submodel stats vs run differential")
    print("=" * 78)

    from mlb.statcast_features import (
        compute_batter_game_metrics, compute_pitcher_game_metrics,
        BATTER_METRICS, PITCHER_METRICS, METRIC_HALFLIFE,
    )
    from mlb.pitch_command import compute_pitcher_command_metrics, COMMAND_METRICS, HALFLIFE_COMMAND
    from mlb.pitch_sequence import compute_pitcher_sequence_metrics, SEQUENCE_METRICS, HALFLIFE_SEQUENCE

    # ── Load data ──
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = games[games["season_type"] == "regular"].copy()
    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    pa_frames, pitch_frames = [], []
    for yr in config.SEASONS:
        p = config.PARSED_DIR / f"plate_appearances_{yr}.parquet"
        if p.exists():
            pa_frames.append(pd.read_parquet(p))
        p = config.PARSED_DIR / f"pitches_{yr}.parquet"
        if p.exists():
            pitch_frames.append(pd.read_parquet(p))
    pa = pd.concat(pa_frames, ignore_index=True)
    pitches = pd.concat(pitch_frames, ignore_index=True)
    pgs = pd.read_parquet(config.PARSED_DIR / "player_game_stats.parquet")

    test_seasons = test_seasons or [2024, 2025]
    available = set(games["season"].unique())
    test_seasons = [s for s in test_seasons if s in available]

    starting_lineup = get_starting_lineup(pa)
    starting_pitchers = get_starting_pitchers(pa)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # ── Helper: compute + cache ──
    def compute_and_cache(name, compute_fn):
        cache_path = CACHE_DIR / f"{name}.parquet"
        if use_cache and cache_path.exists():
            print(f"  Loading cached {name}")
            return pd.read_parquet(cache_path)
        print(f"  Computing {name}...")
        t0 = time.time()
        result = compute_fn()
        result.to_parquet(cache_path)
        print(f"    → {cache_path.name} ({time.time()-t0:.0f}s)")
        return result

    # ────────────────────────────────────────────────────────────────
    # Source 1: Statcast batter (chase, zone contact, whiff, barrel, EV, bat speed)
    # ────────────────────────────────────────────────────────────────
    def _sc_batter():
        raw = compute_batter_game_metrics(pitches)
        return ewma_smooth(raw, "batter_id", BATTER_METRICS, game_dates,
                           halflife=12, neutral_values={m: raw[m].mean() for m in BATTER_METRICS})
    sc_bat = compute_and_cache("sc_batter", _sc_batter)

    # ────────────────────────────────────────────────────────────────
    # Source 2: Statcast pitcher (CSW, FPS%, contact rate, release consistency, velo)
    # ────────────────────────────────────────────────────────────────
    def _sc_pitcher():
        raw = compute_pitcher_game_metrics(pitches)
        return ewma_smooth(raw, "pitcher_id", PITCHER_METRICS, game_dates, halflife=8)
    sc_pit = compute_and_cache("sc_pitcher", _sc_pitcher)

    # ────────────────────────────────────────────────────────────────
    # Source 3: Box score batter (wOBA simple, SLG, K rate)
    # ────────────────────────────────────────────────────────────────
    box_bat_metrics = ["woba_simple", "slg", "k_rate"]
    def _box_batter():
        bs = pgs[pgs["at_bats"].notna() & (pgs["at_bats"] > 0)][
            ["game_id", "player_id", "at_bats", "hits", "hr", "bb", "k", "total_bases"]
        ].copy()
        bs["woba_simple"] = (0.69 * bs["bb"] + 0.88 * (bs["hits"] - bs["hr"]) + 2.01 * bs["hr"]) / bs["at_bats"].clip(lower=1)
        bs["slg"] = bs["total_bases"] / bs["at_bats"].clip(lower=1)
        bs["k_rate"] = bs["k"] / bs["at_bats"].clip(lower=1)
        return ewma_smooth(bs.rename(columns={"player_id": "batter_id"}),
                           "batter_id", box_bat_metrics, game_dates, halflife=15)
    box_bat = compute_and_cache("box_batter", _box_batter)

    # ────────────────────────────────────────────────────────────────
    # Source 4: Box score pitcher (ERA, FIP)
    # ────────────────────────────────────────────────────────────────
    box_pit_metrics = ["era_game", "fip_game"]
    def _box_pitcher():
        ps = pgs[pgs["pitching_outs"].notna() & (pgs["pitching_outs"] > 0)][
            ["game_id", "player_id", "pitching_outs", "er", "p_k", "p_bb", "p_hr"]
        ].copy()
        ps["ip"] = ps["pitching_outs"] / 3.0
        ps["era_game"] = ps["er"] / ps["ip"].clip(lower=0.33) * 9
        ps["fip_game"] = (13 * ps["p_hr"] + 3 * ps["p_bb"] - 2 * ps["p_k"]) / ps["ip"].clip(lower=0.33) + 3.2
        return ewma_smooth(ps.rename(columns={"player_id": "pitcher_id"}),
                           "pitcher_id", box_pit_metrics, game_dates, halflife=5)
    box_pit = compute_and_cache("box_pitcher", _box_pitcher)

    # ────────────────────────────────────────────────────────────────
    # Source 5: PA wOBA (HB-style)
    # ────────────────────────────────────────────────────────────────
    from mlb.pitch_duel.data_prep import WOBA_WEIGHTS
    def _woba_batter():
        pw = pa.copy()
        pw["pa_woba"] = pw["result"].map(WOBA_WEIGHTS).fillna(0.0)
        bg = pw.groupby(["game_id", "batter_id", "season"]).agg(woba_mean=("pa_woba", "mean")).reset_index()
        return ewma_smooth(bg, "batter_id", ["woba_mean"], game_dates, halflife=20)
    woba_bat = compute_and_cache("woba_batter", _woba_batter)

    # ────────────────────────────────────────────────────────────────
    # Source 6: Run-value proxy ratings (batter + pitcher)
    # ────────────────────────────────────────────────────────────────
    def _rv_batter():
        bs = pgs[pgs["at_bats"].notna() & (pgs["at_bats"] > 0)][
            ["game_id", "player_id", "at_bats", "total_bases", "bb", "k"]
        ].copy()
        bs["bat_rv_rate"] = (bs["total_bases"].fillna(0) + bs["bb"].fillna(0) - bs["k"].fillna(0)) / bs["at_bats"].clip(lower=1)
        return ewma_smooth(bs.rename(columns={"player_id": "batter_id"}),
                           "batter_id", ["bat_rv_rate"], game_dates, halflife=25)
    rv_bat = compute_and_cache("rv_batter", _rv_batter)

    def _rv_pitcher():
        ps = pgs[pgs["pitching_outs"].notna() & (pgs["pitching_outs"] > 0)][
            ["game_id", "player_id", "pitching_outs", "p_k", "p_bb", "p_hr"]
        ].copy()
        ps["ip"] = ps["pitching_outs"] / 3.0
        ps["pit_rv_rate"] = (ps["p_k"].fillna(0) - ps["p_bb"].fillna(0) - ps["p_hr"].fillna(0) * 2) / ps["ip"].clip(lower=0.33)
        return ewma_smooth(ps.rename(columns={"player_id": "pitcher_id"}),
                           "pitcher_id", ["pit_rv_rate"], game_dates, halflife=8)
    rv_pit = compute_and_cache("rv_pitcher", _rv_pitcher)

    # ────────────────────────────────────────────────────────────────
    # Source 7: Pitch command
    # ────────────────────────────────────────────────────────────────
    def _command_pitcher():
        raw = compute_pitcher_command_metrics(pitches, games)
        if len(raw) == 0:
            return pd.DataFrame()
        return ewma_smooth(raw, "pitcher_id", COMMAND_METRICS, game_dates, halflife=HALFLIFE_COMMAND)
    cmd_pit = compute_and_cache("command_pitcher", _command_pitcher)

    # ────────────────────────────────────────────────────────────────
    # Source 8: Pitch sequence
    # ────────────────────────────────────────────────────────────────
    def _sequence_pitcher():
        raw = compute_pitcher_sequence_metrics(pitches)
        if len(raw) == 0:
            return pd.DataFrame()
        return ewma_smooth(raw, "pitcher_id", SEQUENCE_METRICS, game_dates, halflife=HALFLIFE_SEQUENCE)
    seq_pit = compute_and_cache("sequence_pitcher", _sequence_pitcher)

    # ────────────────────────────────────────────────────────────────
    # Source 9: SP rolling (ERA, K rate, BB rate, WHIP, FIP)
    # ────────────────────────────────────────────────────────────────
    sp_metrics = ["sp_era", "sp_k_rate", "sp_bb_rate", "sp_whip", "sp_fip"]
    def _sp_rolling():
        sp = pgs[
            (pgs["games_started"].notna()) & (pgs["games_started"] > 0) &
            (pgs["ip"].notna()) & (pgs["ip"] > 0)
        ].copy()
        if "season" in sp.columns:
            sp = sp.drop(columns=["season"])
        sp = sp.merge(game_dates, on="game_id", how="inner")
        ip = sp["ip"].clip(lower=0.1)
        bf = sp["batters_faced"].fillna(0).clip(lower=1)
        sp["sp_era"] = sp["er"].fillna(0) / ip * 9
        sp["sp_k_rate"] = sp["p_k"].fillna(0) / bf
        sp["sp_bb_rate"] = sp["p_bb"].fillna(0) / bf
        sp["sp_whip"] = (sp["p_hits"].fillna(0) + sp["p_bb"].fillna(0)) / ip
        sp["sp_fip"] = (13 * sp["p_hr"].fillna(0) + 3 * sp["p_bb"].fillna(0) - 2 * sp["p_k"].fillna(0)) / ip + 3.10
        sp = sp.rename(columns={"player_id": "pitcher_id"})
        # Drop cols that ewma_smooth will re-merge from game_dates
        sp = sp.drop(columns=[c for c in ["game_date", "season"] if c in sp.columns])
        return ewma_smooth(sp, "pitcher_id", sp_metrics, game_dates, halflife=5)
    sp_roll = compute_and_cache("sp_rolling", _sp_rolling)

    # ════════════════════════════════════════════════════════════════
    # Correlate with run_diff per test season
    # ════════════════════════════════════════════════════════════════
    for test_season in test_seasons:
        print(f"\n{'='*78}")
        print(f"Test Season: {test_season}")
        print(f"{'='*78}")

        test_gids = set(games[games["season"] == test_season]["game_id"])

        # Build (label, player_df, player_col, metrics, roster, agg) tuples
        sources = [
            ("SC batter",       sc_bat,   "batter_id",  BATTER_METRICS,   starting_lineup,    "mean"),
            ("SC pitcher",      sc_pit,   "pitcher_id", PITCHER_METRICS,  starting_pitchers,  "first"),
            ("Box batter",      box_bat,  "batter_id",  box_bat_metrics,  starting_lineup,    "mean"),
            ("Box pitcher",     box_pit,  "pitcher_id", box_pit_metrics,  starting_pitchers,  "first"),
            ("HB wOBA batter",  woba_bat, "batter_id",  ["woba_mean"],    starting_lineup,    "mean"),
            ("RV batter",       rv_bat,   "batter_id",  ["bat_rv_rate"],  starting_lineup,    "mean"),
            ("RV pitcher",      rv_pit,   "pitcher_id", ["pit_rv_rate"],  starting_pitchers,  "first"),
            ("Command SP",      cmd_pit,  "pitcher_id", COMMAND_METRICS,  starting_pitchers,  "first"),
            ("Sequence SP",     seq_pit,  "pitcher_id", SEQUENCE_METRICS, starting_pitchers,  "first"),
            ("SP rolling",      sp_roll,  "pitcher_id", sp_metrics,       starting_pitchers,  "first"),
        ]

        print(f"\n  {'Feature':>40s}  {'r(run_diff)':>11s}  {'r(win)':>8s}  {'Q5-Q1 RD':>9s}  {'n':>5s}")
        print(f"  {'-'*40}  {'-'*11}  {'-'*8}  {'-'*9}  {'-'*5}")

        summary_rows = []
        for label, pdf, pcol, metrics, roster, agg in sources:
            if pdf is None or len(pdf) == 0:
                continue
            team_df = aggregate_to_team_diff(pdf, pcol, metrics, roster, agg)
            diff_cols = [f"{m}_diff" for m in metrics]
            results = correlate_with_outcome(team_df, games, diff_cols, test_gids, label)

            for col, r in results.items():
                sign = 1
                if any(neg in col for neg in ["era", "fip", "k_rate", "bb_rate", "whip",
                                                "contact_rate", "release_consistency",
                                                "command_error", "location_entropy",
                                                "xwoba_against"]):
                    sign = -1

                r_rd = r["r_run_diff"] * sign
                r_hw = r["r_home_win"] * sign
                sig = "*" if r["p_run_diff"] < 0.05 else " "
                short_col = col.replace("_diff", "")

                print(f"  {label + ': ' + short_col:>40s}  {r_rd:+.4f}{sig}  {r_hw:+.4f}  "
                      f"{r['quintile_spread']*sign:+.3f}  {r['n_games']:5d}")

                summary_rows.append({
                    "source": label, "feature": short_col,
                    "r_run_diff": r_rd, "r_home_win": r_hw,
                    "quintile_spread": r["quintile_spread"] * sign,
                    "n_games": r["n_games"],
                    "significant": r["p_run_diff"] < 0.05,
                })

        # ── Ranked summary ──
        if summary_rows:
            sdf = pd.DataFrame(summary_rows).sort_values("r_run_diff", ascending=False)
            print(f"\n  === Ranked by r(run_diff) ===")
            print(f"  {'Rank':>4s}  {'Source: Feature':>45s}  {'r(RD)':>7s}  {'r(Win)':>7s}  {'Q spread':>8s}")
            print(f"  {'-'*4}  {'-'*45}  {'-'*7}  {'-'*7}  {'-'*8}")
            for rank, (_, row) in enumerate(sdf.iterrows(), 1):
                src_feat = f"{row['source']}: {row['feature']}"
                sig = "*" if row["significant"] else " "
                print(f"  {rank:4d}  {src_feat:>45s}  {row['r_run_diff']:+.4f}{sig} {row['r_home_win']:+.4f}  "
                      f"{row['quintile_spread']:+.3f}")

            n_sig = sum(1 for r in summary_rows if r["significant"])
            avg_r = np.mean([abs(r["r_run_diff"]) for r in summary_rows])
            print(f"\n  Total features: {len(summary_rows)}, significant: {n_sig}, mean |r|: {avg_r:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-season", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    seasons = [args.test_season] if args.test_season else None
    run_diagnostic(seasons, use_cache=not args.no_cache)
