#!/usr/bin/env python3
"""Diagnostic rig: how well do EWMA'd team-level features predict run differential?

Instead of noisy binary classification (home_win), this directly correlates
each feature set's team differential with actual run_diff. A feature that
captures team quality should have positive correlation with scoring margin.

For each feature source:
  1. Compute per-player-per-game metric
  2. EWMA smooth (shifted by 1 — no leakage)
  3. Aggregate to team-game (starting lineup mean for batters, SP for pitchers)
  4. Compute home-away differential
  5. Correlate with run_diff on test season

This reveals which features actually capture team quality vs noise.

Usage:
    cd /Users/james/mlb
    uv run scripts/diagnostic_feature_quality.py
    uv run scripts/diagnostic_feature_quality.py --test-season 2024
"""
from __future__ import annotations

import sys, argparse, warnings, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
warnings.filterwarnings("ignore")

from mlb import config


# ── EWMA smoothing (same pattern as statcast_features.py) ──

def ewma_smooth(
    player_game: pd.DataFrame,
    player_col: str,
    metric_cols: list[str],
    game_dates: pd.DataFrame,
    halflife: int = 12,
    season_regress: float = 0.6,
    neutral_values: dict[str, float] | None = None,
) -> pd.DataFrame:
    """EWMA smooth per-player metrics. Returns ratings ENTERING each game (shifted by 1)."""
    neutral_values = neutral_values or {}
    merge_cols = ["game_id", "game_date"]
    if "season" not in player_game.columns:
        merge_cols.append("season")
    df = player_game.merge(game_dates[merge_cols], on="game_id", how="left")
    df = df.sort_values([player_col, "game_date"])

    alpha = 1 - np.exp(-np.log(2) / halflife)

    league_means = {}
    for m in metric_cols:
        vals = df[m].dropna()
        league_means[m] = vals.mean() if len(vals) > 0 else neutral_values.get(m, 0.0)

    records = []
    for pid, pdf in df.groupby(player_col):
        if len(pdf) < 2:
            continue
        n = len(pdf)
        seasons = pdf["season"].values
        ewma_raw = {m: np.full(n, np.nan) for m in metric_cols}

        for m in metric_cols:
            mean = league_means[m]
            for i in range(n):
                val = pdf[m].values[i]
                if i == 0:
                    ewma_raw[m][i] = val if not np.isnan(val) else np.nan
                elif seasons[i] != seasons[i - 1]:
                    prev = ewma_raw[m][i - 1]
                    regressed = mean + (prev - mean) * season_regress if not np.isnan(prev) else mean
                    ewma_raw[m][i] = alpha * val + (1 - alpha) * regressed if not np.isnan(val) else regressed
                elif np.isnan(val):
                    ewma_raw[m][i] = ewma_raw[m][i - 1]
                elif np.isnan(ewma_raw[m][i - 1]):
                    ewma_raw[m][i] = val
                else:
                    ewma_raw[m][i] = alpha * val + (1 - alpha) * ewma_raw[m][i - 1]

        for i in range(n):
            rec = {"game_id": pdf["game_id"].values[i], player_col: pid}
            for m in metric_cols:
                rec[m] = ewma_raw[m][i - 1] if i > 0 else np.nan
            records.append(rec)

    return pd.DataFrame(records)


def get_starting_lineup(pa: pd.DataFrame) -> pd.DataFrame:
    pa_sorted = pa.sort_values(["game_id", "half_inning", "pa_number"])
    first = pa_sorted.drop_duplicates(subset=["game_id", "half_inning", "batter_id"], keep="first").copy()
    first["lineup_order"] = first.groupby(["game_id", "half_inning"]).cumcount()
    starters = first[first["lineup_order"] < 9].copy()
    starters["is_home"] = (starters["half_inning"] == "bottom").astype(int)
    return starters[["game_id", "batter_id", "is_home"]]


def get_starting_pitchers(pa: pd.DataFrame) -> pd.DataFrame:
    pa_sorted = pa.sort_values(["game_id", "half_inning", "pa_number"])
    first = pa_sorted.groupby(["game_id", "half_inning"]).first()["pitcher_id"].reset_index()
    first["is_home"] = (first["half_inning"] == "top").astype(int)
    return first[["game_id", "pitcher_id", "is_home"]]


def aggregate_to_team_diff(
    player_ewma: pd.DataFrame,
    player_col: str,
    metric_cols: list[str],
    roster: pd.DataFrame,
    agg_method: str = "mean",  # "mean" for batters, "first" for SP
) -> pd.DataFrame:
    """Aggregate player EWMA to team-level home-away differentials."""
    rename_col = "batter_id" if player_col == "batter_id" else "pitcher_id"
    if rename_col not in roster.columns:
        roster_col = "player_id" if "player_id" in roster.columns else rename_col
        roster = roster.rename(columns={roster_col: rename_col})

    rated = player_ewma.merge(roster, on=["game_id", rename_col], how="inner")

    result_parts = []
    for is_home in [0, 1]:
        side = rated[rated["is_home"] == is_home]
        if agg_method == "mean":
            agg = side.groupby("game_id")[metric_cols].mean().reset_index()
        else:
            agg = side.groupby("game_id")[metric_cols].first().reset_index()
        prefix = "home" if is_home == 1 else "away"
        rename = {c: f"{prefix}_{c}" for c in metric_cols}
        agg = agg.rename(columns=rename)
        result_parts.append(agg)

    if len(result_parts) == 2:
        result = result_parts[0].merge(result_parts[1], on="game_id", how="outer")
    else:
        return pd.DataFrame()

    # Add differentials
    for m in metric_cols:
        h, a = f"home_{m}", f"away_{m}"
        if h in result.columns and a in result.columns:
            result[f"{m}_diff"] = result[h] - result[a]

    return result


def correlate_with_outcome(
    feature_df: pd.DataFrame,
    games: pd.DataFrame,
    diff_cols: list[str],
    test_game_ids: set[int],
    label: str,
) -> dict:
    """Correlate feature differentials with run_diff on test games."""
    test = games[games["game_id"].isin(test_game_ids)][["game_id", "run_diff", "home_win"]].copy()
    merged = test.merge(feature_df, on="game_id", how="inner")

    results = {}
    for col in diff_cols:
        if col not in merged.columns:
            continue
        valid = merged[[col, "run_diff", "home_win"]].dropna()
        if len(valid) < 50:
            continue

        # Pearson r with run_diff
        r_rd, p_rd = stats.pearsonr(valid[col], valid["run_diff"])

        # Point-biserial r with home_win
        r_hw, p_hw = stats.pointbiserialr(valid["home_win"].astype(int), valid[col])

        # Top/bottom quintile run differential
        q20 = valid[col].quantile(0.20)
        q80 = valid[col].quantile(0.80)
        bot_rd = valid[valid[col] <= q20]["run_diff"].mean()
        top_rd = valid[valid[col] >= q80]["run_diff"].mean()

        results[col] = {
            "r_run_diff": r_rd,
            "p_run_diff": p_rd,
            "r_home_win": r_hw,
            "p_home_win": p_hw,
            "n_games": len(valid),
            "top_quintile_rd": top_rd,
            "bot_quintile_rd": bot_rd,
            "quintile_spread": top_rd - bot_rd,
        }

    return results


def run_diagnostic(test_seasons: list[int] | None = None):
    print("=" * 74)
    print("Feature Quality Diagnostic: EWMA'd team features vs run differential")
    print("=" * 74)

    # Load data
    from mlb.pitch_duel.data_prep import load_plate_appearances, load_games
    from mlb.pitch_duel import PitchDuelPipeline
    from mlb.statcast_features import (
        compute_batter_game_metrics, compute_pitcher_game_metrics,
        BATTER_METRICS, PITCHER_METRICS,
    )

    games = load_games()
    games["game_date"] = pd.to_datetime(games["game_date"])
    pa_frames = []
    for yr in config.SEASONS:
        p = config.PARSED_DIR / f"plate_appearances_{yr}.parquet"
        if p.exists():
            pa_frames.append(pd.read_parquet(p))
    pa = pd.concat(pa_frames, ignore_index=True)

    pitches_frames = []
    for yr in config.SEASONS:
        p = config.PARSED_DIR / f"pitches_{yr}.parquet"
        if p.exists():
            pitches_frames.append(pd.read_parquet(p))
    pitches = pd.concat(pitches_frames, ignore_index=True)

    games = games[games["season_type"] == "regular"].copy()
    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    test_seasons = test_seasons or [2024, 2025]
    available = set(games["season"].unique())
    test_seasons = [s for s in test_seasons if s in available]

    starting_lineup = get_starting_lineup(pa)
    starting_pitchers = get_starting_pitchers(pa)

    # ────────────────────────────────────────────────
    # Source 1: Statcast raw metrics (existing)
    # ────────────────────────────────────────────────
    print("\n--- Computing Statcast raw metrics ---")
    sc_batter = compute_batter_game_metrics(pitches)
    sc_pitcher = compute_pitcher_game_metrics(pitches)

    sc_bat_ewma = ewma_smooth(
        sc_batter, "batter_id", BATTER_METRICS, game_dates, halflife=12,
    )
    sc_pit_ewma = ewma_smooth(
        sc_pitcher, "pitcher_id", PITCHER_METRICS, game_dates, halflife=8,
    )

    sc_bat_team = aggregate_to_team_diff(
        sc_bat_ewma, "batter_id", BATTER_METRICS, starting_lineup, "mean"
    )
    sc_pit_team = aggregate_to_team_diff(
        sc_pit_ewma, "pitcher_id", PITCHER_METRICS, starting_pitchers, "first"
    )

    # ────────────────────────────────────────────────
    # Source 2: Run expectancy player ratings (existing)
    # ────────────────────────────────────────────────
    print("\n--- Computing RE player ratings ---")
    pgs = pd.read_parquet(config.PARSED_DIR / "player_game_stats.parquet")

    # Batter run production: runs + rbi as proxy (simple, no model needed)
    bat_stats = pgs[pgs["at_bats"].notna() & (pgs["at_bats"] > 0)][
        ["game_id", "player_id", "season", "at_bats", "hits", "hr", "bb", "k", "total_bases"]
    ].copy()
    bat_stats["woba_simple"] = (
        0.69 * bat_stats["bb"] + 0.88 * (bat_stats["hits"] - bat_stats["hr"])
        + 2.01 * bat_stats["hr"]
    ) / bat_stats["at_bats"].clip(lower=1)
    bat_stats["slg"] = bat_stats["total_bases"] / bat_stats["at_bats"].clip(lower=1)
    bat_stats["k_rate"] = bat_stats["k"] / bat_stats["at_bats"].clip(lower=1)

    bat_metrics = ["woba_simple", "slg", "k_rate"]
    bat_ewma = ewma_smooth(
        bat_stats.rename(columns={"player_id": "batter_id"}),
        "batter_id", bat_metrics, game_dates, halflife=15,
    )
    re_bat_team = aggregate_to_team_diff(
        bat_ewma, "batter_id", bat_metrics, starting_lineup, "mean"
    )

    # Pitcher: ERA, FIP proxy
    pit_stats = pgs[pgs["pitching_outs"].notna() & (pgs["pitching_outs"] > 0)][
        ["game_id", "player_id", "season", "pitching_outs", "er", "p_k", "p_bb", "p_hr"]
    ].copy()
    pit_stats["ip"] = pit_stats["pitching_outs"] / 3.0
    pit_stats["era_game"] = pit_stats["er"] / pit_stats["ip"].clip(lower=0.33) * 9
    pit_stats["fip_game"] = (
        (13 * pit_stats["p_hr"] + 3 * pit_stats["p_bb"] - 2 * pit_stats["p_k"])
        / pit_stats["ip"].clip(lower=0.33) + 3.2
    )

    pit_metrics = ["era_game", "fip_game"]
    pit_ewma = ewma_smooth(
        pit_stats.rename(columns={"player_id": "pitcher_id"}),
        "pitcher_id", pit_metrics, game_dates, halflife=5,
    )
    re_pit_team = aggregate_to_team_diff(
        pit_ewma, "pitcher_id", pit_metrics, starting_pitchers, "first"
    )

    # ────────────────────────────────────────────────
    # Source 3: Stuff+ model (existing)
    # ────────────────────────────────────────────────
    print("\n--- Computing Stuff+ ---")
    from mlb.stuff_model import train_stuff_model, score_stuff_plus

    # ────────────────────────────────────────────────
    # Source 4: Hierarchical Bayes shrunk ratings
    # ────────────────────────────────────────────────
    print("\n--- Computing HB shrunk ratings ---")
    # Simple version: compute wOBA per batter per game, Ridge-shrink
    from mlb.pitch_duel.random_effects import _fit_ridge_weighted
    from mlb.pitch_duel.data_prep import WOBA_WEIGHTS

    pa_with_woba = pa.copy()
    pa_with_woba["pa_woba"] = pa_with_woba["result"].map(WOBA_WEIGHTS).fillna(0.0)
    pa_with_woba = pa_with_woba.merge(game_dates[["game_id", "game_date"]], on="game_id", how="left")

    bat_woba_game = pa_with_woba.groupby(["game_id", "batter_id", "season"]).agg(
        woba_mean=("pa_woba", "mean"),
        n_pa=("pa_woba", "count"),
    ).reset_index()

    bat_woba_ewma = ewma_smooth(
        bat_woba_game, "batter_id", ["woba_mean"], game_dates, halflife=20,
    )
    hb_bat_team = aggregate_to_team_diff(
        bat_woba_ewma, "batter_id", ["woba_mean"], starting_lineup, "mean"
    )

    # ────────────────────────────────────────────────
    # Per test season: Pitch Duel + Stuff+ (need per-fold training)
    # ────────────────────────────────────────────────
    for test_season in test_seasons:
        print(f"\n{'='*74}")
        print(f"Test Season: {test_season}")
        print(f"{'='*74}")

        test_gids = set(games[games["season"] == test_season]["game_id"])
        train_gids = set(games[games["season"] < test_season]["game_id"])

        # ── Pitch Duel ──
        print(f"\n  Running Pitch Duel pipeline (train < {test_season})...")
        t0 = time.time()
        pipeline = PitchDuelPipeline(test_season=test_season, verbose=False)
        pipeline.load_data().train().score().compute_metrics()
        print(f"  Pitch Duel completed in {time.time()-t0:.0f}s")

        # EWMA batter metrics
        pd_bat = pipeline.batter_metrics.copy()
        pd_bat_metrics = ["decision_plus_avg", "contact_plus_avg"]
        if "damage_plus_avg" in pd_bat.columns:
            pd_bat_metrics.append("damage_plus_avg")
        pd_bat_ewma = ewma_smooth(pd_bat, "batter_id", pd_bat_metrics, game_dates, halflife=12)
        pd_bat_team = aggregate_to_team_diff(
            pd_bat_ewma, "batter_id", pd_bat_metrics, starting_lineup, "mean"
        )

        # EWMA pitcher metrics
        pd_pit = pipeline.pitcher_metrics.copy()
        pd_pit_metrics = ["stuff_plus_avg", "command_plus_avg"]
        pd_pit_ewma = ewma_smooth(
            pd_pit, "pitcher_id", pd_pit_metrics, game_dates, halflife=8,
            neutral_values={"stuff_plus_avg": 100, "command_plus_avg": 100},
        )
        pd_pit_team = aggregate_to_team_diff(
            pd_pit_ewma, "pitcher_id", pd_pit_metrics, starting_pitchers, "first"
        )

        # Arsenal+
        pd_ars = pipeline.arsenal_plus[["pitcher_id", "game_id", "arsenal_plus"]].copy()
        pd_ars_ewma = ewma_smooth(
            pd_ars, "pitcher_id", ["arsenal_plus"], game_dates, halflife=8,
            neutral_values={"arsenal_plus": 100},
        )
        pd_ars_team = aggregate_to_team_diff(
            pd_ars_ewma, "pitcher_id", ["arsenal_plus"], starting_pitchers, "first"
        )

        # ── Stuff+ model ──
        print(f"  Training Stuff+ model (train < {test_season})...")
        stuff_model = train_stuff_model(pitches, pa, train_gids)
        if stuff_model is not None:
            stuff_scored = score_stuff_plus(pitches, stuff_model)
            stuff_pit = stuff_scored.groupby(["game_id", "pitcher_id"]).agg(
                stuff_plus_mean=("stuff_plus", "mean"),
            ).reset_index()
            stuff_ewma = ewma_smooth(
                stuff_pit, "pitcher_id", ["stuff_plus_mean"], game_dates, halflife=8,
                neutral_values={"stuff_plus_mean": 100},
            )
            stuff_team = aggregate_to_team_diff(
                stuff_ewma, "pitcher_id", ["stuff_plus_mean"], starting_pitchers, "first"
            )
        else:
            stuff_team = pd.DataFrame()

        # ────────────────────────────────────────────────
        # Correlate everything with run_diff
        # ────────────────────────────────────────────────
        print(f"\n  {'Feature':>35s}  {'r(run_diff)':>11s}  {'r(win)':>8s}  {'Q5-Q1 RD':>9s}  {'n':>5s}")
        print(f"  {'-'*35}  {'-'*11}  {'-'*8}  {'-'*9}  {'-'*5}")

        all_sources = [
            # (label, dataframe, diff_columns)
            ("Statcast: batter", sc_bat_team,
             [f"{m}_diff" for m in BATTER_METRICS]),
            ("Statcast: SP", sc_pit_team,
             [f"{m}_diff" for m in PITCHER_METRICS]),
            ("Box score: batter", re_bat_team,
             [f"{m}_diff" for m in bat_metrics]),
            ("Box score: SP", re_pit_team,
             [f"{m}_diff" for m in pit_metrics]),
            ("HB: batter wOBA", hb_bat_team,
             ["woba_mean_diff"]),
            ("Stuff+ model", stuff_team,
             ["stuff_plus_mean_diff"]),
            ("PitchDuel: batter", pd_bat_team,
             [f"{m}_diff" for m in pd_bat_metrics]),
            ("PitchDuel: SP", pd_pit_team,
             [f"{m}_diff" for m in pd_pit_metrics]),
            ("PitchDuel: Arsenal+", pd_ars_team,
             ["arsenal_plus_diff"]),
        ]

        summary_rows = []

        for label, feat_df, diff_cols in all_sources:
            if feat_df is None or len(feat_df) == 0:
                continue
            results = correlate_with_outcome(feat_df, games, diff_cols, test_gids, label)
            for col, r in results.items():
                # Flip sign for pitcher metrics where lower = better
                sign = 1
                if any(neg in col for neg in ["era_", "fip_", "k_rate", "contact_rate", "release_consistency"]):
                    sign = -1

                r_rd = r["r_run_diff"] * sign
                r_hw = r["r_home_win"] * sign
                sig = "*" if r["p_run_diff"] < 0.05 else " "
                short_col = col.replace("_diff", "")

                print(f"  {label + ': ' + short_col:>35s}  {r_rd:+.4f}{sig}  {r_hw:+.4f}  "
                      f"{r['quintile_spread']*sign:+.3f}  {r['n_games']:5d}")

                summary_rows.append({
                    "source": label,
                    "feature": short_col,
                    "r_run_diff": r_rd,
                    "r_home_win": r_hw,
                    "quintile_spread": r["quintile_spread"] * sign,
                    "n_games": r["n_games"],
                    "significant": r["p_run_diff"] < 0.05,
                })

        # ── Summary ranking ──
        if summary_rows:
            sdf = pd.DataFrame(summary_rows).sort_values("r_run_diff", ascending=False)
            print(f"\n  === Ranked by |r(run_diff)| ===")
            print(f"  {'Rank':>4s}  {'Source: Feature':>40s}  {'r(RD)':>7s}  {'r(Win)':>7s}  {'Q spread':>8s}")
            print(f"  {'-'*4}  {'-'*40}  {'-'*7}  {'-'*7}  {'-'*8}")
            for rank, (_, row) in enumerate(sdf.iterrows(), 1):
                src_feat = f"{row['source']}: {row['feature']}"
                sig = "*" if row["significant"] else " "
                print(f"  {rank:4d}  {src_feat:>40s}  {row['r_run_diff']:+.4f}{sig} {row['r_home_win']:+.4f}  "
                      f"{row['quintile_spread']:+.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-season", type=int, default=None)
    args = parser.parse_args()

    if args.test_season:
        run_diagnostic([args.test_season])
    else:
        run_diagnostic()
