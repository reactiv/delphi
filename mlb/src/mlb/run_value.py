"""Run value computation and player credit assignment.

MLB analogue of vaep/action_value.py. Computes the run value of each
plate appearance and assigns credit to batter and pitcher.

RV(PA) = runs_scored_on_PA + RE(state_after) - RE(state_before)

Credit is simpler than NBA because each PA has exactly 2 primary actors:
the batter and the pitcher.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb import config


def compute_run_values(pa: pd.DataFrame) -> pd.DataFrame:
    """Compute run value for each plate appearance.

    pa must have: re_before, re_after, runs_on_pa (or score columns),
    game_id, inning, half_inning.

    RV = runs_scored_on_PA + RE(after) - RE(before)

    At half-inning boundaries, RE(after) is 0 (half-inning ended).
    Across half-innings, we negate RE(after) because the opponent batting
    means our defensive cost (same logic as NBA possession boundaries).
    """
    result = pa.copy()

    # Compute runs scored on this PA if not already present
    if "runs_on_pa" not in result.columns:
        hi_key = result["game_id"].astype(str) + "_" + result["inning"].astype(str) + "_" + result["half_inning"]
        is_top = result["half_inning"].str.lower() == "top"

        if "home_score" in result.columns and "away_score" in result.columns:
            batting_score = np.where(is_top, result["away_score"], result["home_score"])
            result["runs_on_pa"] = pd.Series(batting_score).groupby(hi_key.values).diff().fillna(0).values
        else:
            result["runs_on_pa"] = 0

    # Detect half-inning boundaries
    hi_key = result["game_id"].astype(str) + "_" + result["inning"].astype(str) + "_" + result["half_inning"]
    next_hi = hi_key.shift(-1)
    result["hi_changes_after"] = (next_hi != hi_key).fillna(True).astype(int)

    # At half-inning boundaries, re_after should be 0 (already set in scoring)
    # But we also need to handle the sign flip for the opposing team's half
    # Since we score within half-innings, re_after is already 0 at boundaries.

    # Run Value = runs scored + change in run expectancy
    result["run_value"] = result["runs_on_pa"] + result["re_after"] - result["re_before"]

    return result


def assign_credit(pa: pd.DataFrame) -> pd.DataFrame:
    """Assign run value credit to batter and pitcher.

    For each PA, the batter gets the offensive run value and the pitcher
    gets the inverse (defensive run value). This is simpler than NBA
    where 5 players interact simultaneously.

    Returns DataFrame with columns:
    game_id, pa_number, player_id, role (batter/pitcher), credited_rv, season
    """
    credits = []

    # Batter credit: positive RV = good at-bat
    batter_credit = pa[["game_id", "pa_number", "batter_id", "run_value", "season"]].copy()
    batter_credit = batter_credit.rename(columns={"batter_id": "player_id", "run_value": "credited_rv"})
    batter_credit["role"] = "batter"
    batter_credit = batter_credit[batter_credit["player_id"] > 0]
    credits.append(batter_credit)

    # Pitcher credit: negative RV from batter's perspective = good for pitcher
    pitcher_credit = pa[["game_id", "pa_number", "pitcher_id", "run_value", "season"]].copy()
    pitcher_credit = pitcher_credit.rename(columns={"pitcher_id": "player_id", "run_value": "credited_rv"})
    pitcher_credit["credited_rv"] = -pitcher_credit["credited_rv"]  # flip sign
    pitcher_credit["role"] = "pitcher"
    pitcher_credit = pitcher_credit[pitcher_credit["player_id"] > 0]
    credits.append(pitcher_credit)

    return pd.concat(credits, ignore_index=True)


def aggregate_player_game(credits: pd.DataFrame) -> pd.DataFrame:
    """Aggregate credited run values to player-game level.

    Returns one row per (game_id, player_id) with:
    - total_rv: total run value (batter + pitcher combined if player does both)
    - batting_rv: run value from batting PAs
    - pitching_rv: run value from pitching (sign-flipped: positive = good pitching)
    - batting_pa: number of PAs as batter
    - batters_faced: number of PAs as pitcher
    """
    # Total by role
    role_agg = credits.groupby(["game_id", "player_id", "season", "role"]).agg(
        rv=("credited_rv", "sum"),
        count=("credited_rv", "count"),
    ).reset_index()

    # Pivot roles
    batting = role_agg[role_agg["role"] == "batter"][
        ["game_id", "player_id", "season", "rv", "count"]
    ].rename(columns={"rv": "batting_rv", "count": "batting_pa"})

    pitching = role_agg[role_agg["role"] == "pitcher"][
        ["game_id", "player_id", "season", "rv", "count"]
    ].rename(columns={"rv": "pitching_rv", "count": "batters_faced"})

    # Merge (a player might both bat and pitch, e.g. Ohtani)
    result = pd.merge(batting, pitching, on=["game_id", "player_id", "season"],
                       how="outer")

    result["batting_rv"] = result["batting_rv"].fillna(0)
    result["pitching_rv"] = result["pitching_rv"].fillna(0)
    result["batting_pa"] = result["batting_pa"].fillna(0).astype(int)
    result["batters_faced"] = result["batters_faced"].fillna(0).astype(int)

    result["total_rv"] = result["batting_rv"] + result["pitching_rv"]
    result["is_pitcher"] = (result["batters_faced"] > 0).astype(int)
    result["is_batter"] = (result["batting_pa"] > 0).astype(int)

    # Per-PA and per-BF rates
    result["batting_rv_per_pa"] = result["batting_rv"] / result["batting_pa"].clip(lower=1)
    result["pitching_rv_per_bf"] = result["pitching_rv"] / result["batters_faced"].clip(lower=1)

    return result


def compute_team_defensive_credit(pa: pd.DataFrame,
                                    train_game_ids: set) -> pd.DataFrame:
    """Compute team-level defensive credit per half-inning.

    Analogous to NBA's defensive suppression credit. Splits the residual
    between expected and actual runs among the fielding team.

    Unlike NBA (5 defenders), we assign to pitcher + team-level residual.
    The pitcher already gets direct credit; this captures fielding value.
    """
    # Compute league average runs per half-inning from training data
    train_pa = pa[pa["game_id"].isin(train_game_ids)]

    hi_key = train_pa["game_id"].astype(str) + "_" + train_pa["inning"].astype(str) + "_" + train_pa["half_inning"]
    hi_runs = train_pa.groupby(hi_key)["runs_on_pa"].sum()
    league_avg_runs_per_hi = hi_runs.mean()

    # Compute for all half-innings
    all_hi_key = pa["game_id"].astype(str) + "_" + pa["inning"].astype(str) + "_" + pa["half_inning"]
    all_hi_runs = pa.groupby(all_hi_key)["runs_on_pa"].sum()

    # Defensive value = league_avg - actual (positive = good defense)
    def_value = league_avg_runs_per_hi - all_hi_runs

    return pd.DataFrame({
        "hi_key": def_value.index,
        "def_value": def_value.values,
        "league_avg": league_avg_runs_per_hi,
    })
