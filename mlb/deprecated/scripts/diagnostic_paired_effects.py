#!/usr/bin/env python3
"""Systematic investigation: adding effects to the paired Bayesian rating model.

Tests each effect independently against the baseline paired model:
  1. Park factors (adjust wOBA by venue run environment)
  2. Platoon splits (LHB vs LHP/RHP matchup effect)
  3. Home advantage (batters/pitchers perform differently at home)
  4. Adaptive alpha (higher K-factor for uncertain players)

Each effect is tested by adding one term to:
    expected = bat_rating + pit_effect [+ effect_term]

Usage:
    cd /Users/james/mlb
    uv run scripts/diagnostic_paired_effects.py
    uv run scripts/diagnostic_paired_effects.py --test-season 2024
"""
from __future__ import annotations

import sys, warnings, time, argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from mlb import config
from mlb.pitch_duel.data_prep import WOBA_WEIGHTS
from mlb.game_predict import compute_park_factors
from diagnostic_feature_quality import (
    get_starting_lineup, get_starting_pitchers,
    aggregate_to_team_diff, correlate_with_outcome,
)

ALPHA_BAT = 0.0005
ALPHA_PIT = 0.0008
SEASON_REGRESS = 0.6


def prepare_pa_data(pa, games, game_dates):
    """Prepare PA data with all context columns needed for effect tests."""
    df = pa[["game_id", "batter_id", "pitcher_id", "season",
             "batter_side", "pitcher_hand", "pa_woba"]].copy()
    df = df.dropna(subset=["pa_woba"])

    # Add game context
    game_ctx = games[["game_id", "game_date", "venue", "home_team_id"]].drop_duplicates()
    df = df.merge(game_ctx, on="game_id", how="left")

    # Add park factor (walk-forward safe)
    if "park_factor" in games.columns:
        df = df.merge(games[["game_id", "park_factor"]].drop_duplicates(), on="game_id", how="left")
    else:
        games_pf = compute_park_factors(games.copy())
        df = df.merge(games_pf[["game_id", "park_factor"]].drop_duplicates(), on="game_id", how="left")
    df["park_factor"] = df["park_factor"].fillna(1.0)

    # Determine if batter is home (bottom = home batting)
    # We need half_inning info — get it from PA
    pa_home = pa[["game_id", "batter_id", "half_inning"]].drop_duplicates(subset=["game_id", "batter_id"])
    pa_home["bat_is_home"] = (pa_home["half_inning"] == "bottom").astype(int)
    df = df.merge(pa_home[["game_id", "batter_id", "bat_is_home"]], on=["game_id", "batter_id"], how="left")

    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    return df


def compute_paired_with_effects(
    df: pd.DataFrame,
    use_park: bool = False,
    use_platoon: bool = False,
    use_home: bool = False,
    use_adaptive: bool = False,
    alpha_bat: float = ALPHA_BAT,
    alpha_pit: float = ALPHA_PIT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired ratings with optional additional effects."""

    league_mean = df["pa_woba"].mean()

    bat_rating = {}
    pit_effect = {}
    bat_n = {}
    pit_n = {}

    # Learnable effects
    # Platoon: 4 combos (L/R batter × L/R pitcher)
    platoon_effect = {"LL": 0.0, "LR": 0.0, "RL": 0.0, "RR": 0.0}
    alpha_platoon = 0.0001  # slow — platoon splits are stable

    # Home advantage
    home_effect = 0.0  # positive = home batters do better
    alpha_home = 0.00005  # very slow — stable effect

    # Park effects per venue
    park_effect = {}
    alpha_park = 0.0002  # slow — parks are stable

    bat_records = []
    pit_records = []

    current_game = None
    current_season = None
    game_batters = set()
    game_pitchers = set()

    for _, row in df.iterrows():
        gid = row["game_id"]
        bid = row["batter_id"]
        pid = row["pitcher_id"]
        szn = row["season"]
        woba = row["pa_woba"]

        if gid != current_game:
            if current_season is not None and szn != current_season:
                for k in bat_rating:
                    bat_rating[k] = league_mean + (bat_rating[k] - league_mean) * SEASON_REGRESS
                for k in pit_effect:
                    pit_effect[k] *= SEASON_REGRESS
                for k in park_effect:
                    park_effect[k] *= SEASON_REGRESS
                # Don't regress platoon/home — these are structural constants

            current_game = gid
            current_season = szn
            game_batters = set()
            game_pitchers = set()

        # Snapshot entering ratings
        if bid not in game_batters:
            game_batters.add(bid)
            bat_records.append({
                "game_id": gid, "batter_id": bid,
                "paired_bat_rating": bat_rating.get(bid, league_mean),
                "bat_n_pa": bat_n.get(bid, 0),
            })

        if pid not in game_pitchers:
            game_pitchers.add(pid)
            pit_records.append({
                "game_id": gid, "pitcher_id": pid,
                "paired_pit_effect": pit_effect.get(pid, 0.0),
                "pit_n_bf": pit_n.get(pid, 0),
            })

        # Compute expected
        b_rat = bat_rating.get(bid, league_mean)
        p_eff = pit_effect.get(pid, 0.0)
        expected = b_rat + p_eff

        if use_platoon:
            key = f"{row['batter_side']}{row['pitcher_hand']}"
            expected += platoon_effect.get(key, 0.0)

        if use_home:
            if row.get("bat_is_home") == 1:
                expected += home_effect
            else:
                expected -= home_effect

        if use_park:
            venue = row.get("venue")
            if pd.notna(venue):
                expected += park_effect.get(venue, 0.0)

        residual = woba - expected

        # Update ratings
        if use_adaptive:
            n_b = bat_n.get(bid, 0)
            n_p = pit_n.get(pid, 0)
            # Higher alpha when fewer observations (K-factor decay)
            a_bat = alpha_bat * max(1.0, 50.0 / max(n_b, 1))
            a_pit = alpha_pit * max(1.0, 30.0 / max(n_p, 1))
            # Cap at 10x base alpha
            a_bat = min(a_bat, alpha_bat * 10)
            a_pit = min(a_pit, alpha_pit * 10)
        else:
            a_bat = alpha_bat
            a_pit = alpha_pit

        bat_rating[bid] = b_rat + a_bat * residual
        pit_effect[pid] = p_eff + a_pit * residual

        if use_platoon:
            key = f"{row['batter_side']}{row['pitcher_hand']}"
            platoon_effect[key] += alpha_platoon * residual

        if use_home:
            if row.get("bat_is_home") == 1:
                home_effect += alpha_home * residual
            else:
                home_effect -= alpha_home * residual

        if use_park:
            venue = row.get("venue")
            if pd.notna(venue):
                park_effect[venue] = park_effect.get(venue, 0.0) + alpha_park * residual

        bat_n[bid] = bat_n.get(bid, 0) + 1
        pit_n[pid] = pit_n.get(pid, 0) + 1

    # Print learned effects for diagnostics
    if use_platoon:
        print(f"    Learned platoon effects: {', '.join(f'{k}={v:+.4f}' for k, v in sorted(platoon_effect.items()))}")
    if use_home:
        print(f"    Learned home effect: {home_effect:+.4f}")
    if use_park:
        sorted_parks = sorted(park_effect.items(), key=lambda x: x[1], reverse=True)
        print(f"    Top 5 hitter parks: {', '.join(f'{k}={v:+.4f}' for k, v in sorted_parks[:5])}")
        print(f"    Top 5 pitcher parks: {', '.join(f'{k}={v:+.4f}' for k, v in sorted_parks[-5:])}")

    return pd.DataFrame(bat_records), pd.DataFrame(pit_records)


def evaluate(bat_df, pit_df, games, starting_lineup, starting_pitchers, test_seasons, label):
    """Evaluate a paired rating config across test seasons. Returns mean r values."""
    bat_team = aggregate_to_team_diff(bat_df, "batter_id", ["paired_bat_rating"], starting_lineup, "mean")
    pit_team = aggregate_to_team_diff(pit_df, "pitcher_id", ["paired_pit_effect"], starting_pitchers, "first")

    bat_rs, pit_rs = [], []
    for season in test_seasons:
        gids = set(games[games["season"] == season]["game_id"])
        rb = correlate_with_outcome(bat_team, games, ["paired_bat_rating_diff"], gids, "")
        rp = correlate_with_outcome(pit_team, games, ["paired_pit_effect_diff"], gids, "")
        bat_rs.append(rb.get("paired_bat_rating_diff", {}).get("r_run_diff", 0))
        pit_rs.append(-rp.get("paired_pit_effect_diff", {}).get("r_run_diff", 0))

    return bat_rs, pit_rs


def run_diagnostic(test_seasons: list[int] | None = None):
    print("=" * 78)
    print("Paired Rating Effects Investigation")
    print("=" * 78)

    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = games[games["season_type"] == "regular"].copy()
    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    # Compute park factors on games
    games = compute_park_factors(games)

    pa_frames = [pd.read_parquet(config.PARSED_DIR / f"plate_appearances_{yr}.parquet")
                 for yr in config.SEASONS if (config.PARSED_DIR / f"plate_appearances_{yr}.parquet").exists()]
    pa = pd.concat(pa_frames, ignore_index=True)
    pa["pa_woba"] = pa["result"].map(WOBA_WEIGHTS).fillna(0.0)

    test_seasons = test_seasons or [2021, 2022, 2023, 2024]
    available = set(games["season"].unique())
    test_seasons = [s for s in test_seasons if s in available]

    starting_lineup = get_starting_lineup(pa)
    starting_pitchers = get_starting_pitchers(pa)

    print("\nPreparing PA data with context columns...")
    df = prepare_pa_data(pa, games, game_dates)
    print(f"  {len(df):,} PAs prepared")

    header = f"  {'Config':>30s}"
    for s in test_seasons:
        header += f"  {s}B"
    header += "  avg_B"
    for s in test_seasons:
        header += f"  {s}P"
    header += "  avg_P"
    print(f"\n{header}")
    print(f"  {'-'*30}  " + "  ".join(["------"] * (len(test_seasons) * 2 + 2)))

    def run_and_print(label, **kwargs):
        t0 = time.time()
        print(f"\n  Computing: {label}...")
        bat, pit = compute_paired_with_effects(df, **kwargs)
        bat_rs, pit_rs = evaluate(bat, pit, games, starting_lineup, starting_pitchers, test_seasons, label)
        elapsed = time.time() - t0

        row = f"  {label:>30s}"
        for r in bat_rs:
            row += f"  {r:+.4f}"
        row += f"  {np.mean(bat_rs):+.4f}"
        for r in pit_rs:
            row += f"  {r:+.4f}"
        row += f"  {np.mean(pit_rs):+.4f}"
        row += f"  ({elapsed:.0f}s)"
        print(row)
        return np.mean(bat_rs), np.mean(pit_rs)

    # ── Baseline ──
    base_b, base_p = run_and_print("Baseline (no effects)")

    # ── Effect 1: Park factors ──
    park_b, park_p = run_and_print("+ Park factors", use_park=True)

    # ── Effect 2: Platoon splits ──
    plat_b, plat_p = run_and_print("+ Platoon splits", use_platoon=True)

    # ── Effect 3: Home advantage ──
    home_b, home_p = run_and_print("+ Home advantage", use_home=True)

    # ── Effect 4: Adaptive alpha ──
    adap_b, adap_p = run_and_print("+ Adaptive alpha", use_adaptive=True)

    # ── Combinations of winners ──
    print(f"\n  === Summary ===")
    effects = [
        ("Baseline", base_b, base_p),
        ("+ Park", park_b, park_p),
        ("+ Platoon", plat_b, plat_p),
        ("+ Home", home_b, home_p),
        ("+ Adaptive α", adap_b, adap_p),
    ]
    print(f"  {'Effect':>20s}  {'avg_B':>7s}  {'ΔB':>7s}  {'avg_P':>7s}  {'ΔP':>7s}")
    for name, b, p in effects:
        print(f"  {name:>20s}  {b:+.4f}  {b-base_b:+.4f}  {p:+.4f}  {p-base_p:+.4f}")

    # ── Test combinations of effects that helped ──
    winners = []
    if park_b > base_b + 0.001 or park_p > base_p + 0.001:
        winners.append(("park", True))
    if plat_b > base_b + 0.001 or plat_p > base_p + 0.001:
        winners.append(("platoon", True))
    if home_b > base_b + 0.001 or home_p > base_p + 0.001:
        winners.append(("home", True))
    if adap_b > base_b + 0.001 or adap_p > base_p + 0.001:
        winners.append(("adaptive", True))

    if len(winners) >= 2:
        print(f"\n  === Combining winning effects: {[w[0] for w in winners]} ===")
        kwargs = {}
        for name, _ in winners:
            if name == "park": kwargs["use_park"] = True
            if name == "platoon": kwargs["use_platoon"] = True
            if name == "home": kwargs["use_home"] = True
            if name == "adaptive": kwargs["use_adaptive"] = True
        combo_label = " + ".join(w[0] for w in winners)
        combo_b, combo_p = run_and_print(combo_label, **kwargs)
        print(f"\n  Combined vs baseline:  ΔB={combo_b-base_b:+.4f}  ΔP={combo_p-base_p:+.4f}")

    # Also test all effects together regardless
    print(f"\n  === All effects combined ===")
    all_b, all_p = run_and_print("All effects",
                                  use_park=True, use_platoon=True,
                                  use_home=True, use_adaptive=True)
    print(f"\n  All vs baseline:  ΔB={all_b-base_b:+.4f}  ΔP={all_p-base_p:+.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-season", type=int, default=None)
    args = parser.parse_args()

    if args.test_season:
        run_diagnostic([args.test_season])
    else:
        run_diagnostic()
