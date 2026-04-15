"""Count-skill ratings via expected wOBA at each count state.

Each pitch changes the count, changing the expected PA outcome.
V(count) = E[wOBA | PA reaches this count]
pitch_value = V(count_after) - V(count_before)

This captures count-management skill:
- Pitchers who get ahead (strikes) generate negative wOBA deltas
- Batters who work counts (balls, fouls to stay alive) generate positive wOBA deltas

Unlike the previous attempt that used E[runs remaining] (which barely varies
with count), E[wOBA] varies dramatically: 0-2 ≈ 0.15, 3-0 ≈ 0.55.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb.hierarchical_bayes import WOBA_WEIGHTS


def _pa_woba(result: str) -> float:
    """Convert PA result to wOBA value."""
    return WOBA_WEIGHTS.get(result.strip().lower().replace(" ", "_"), 0.0)


def compute_count_woba_matrix(
    pitches: pd.DataFrame,
    pa: pd.DataFrame,
    train_game_ids: set,
) -> dict[tuple[int, int], float]:
    """Compute E[wOBA | count] from training data.

    Returns dict mapping (balls, strikes) → expected wOBA of the completed PA.
    """
    # Get training PAs with wOBA
    train_pa = pa[pa["game_id"].isin(train_game_ids)].copy()
    train_pa["woba"] = train_pa["result"].apply(_pa_woba)

    # Get training pitches, merge PA wOBA
    train_pitches = pitches[pitches["game_id"].isin(train_game_ids)].copy()
    pa_woba = train_pa[["game_id", "pa_number", "woba"]].drop_duplicates()
    merged = train_pitches.merge(pa_woba, on=["game_id", "pa_number"], how="inner")

    merged["balls"] = merged["balls"].fillna(0).astype(int).clip(0, 3)
    merged["strikes"] = merged["strikes"].fillna(0).astype(int).clip(0, 2)

    # E[wOBA | count] — for each pitch, what's the expected wOBA of the PA it belongs to?
    count_woba = merged.groupby(["balls", "strikes"])["woba"].agg(["mean", "count"]).reset_index()

    lookup = {}
    for _, row in count_woba.iterrows():
        if row["count"] >= 100:
            lookup[(int(row["balls"]), int(row["strikes"]))] = row["mean"]

    return lookup


def compute_count_skill_per_game(
    pitches: pd.DataFrame,
    pa: pd.DataFrame,
    count_woba: dict[tuple[int, int], float],
) -> pd.DataFrame:
    """Compute per-game count-management skill for each player.

    For each non-terminal pitch:
      pitch_value = V(count_after) - V(count_before)
    where V(count) = E[wOBA | count]

    Aggregated per player per game:
      batter: mean pitch_value (positive = good at working counts)
      pitcher: mean -pitch_value (positive = good at getting ahead)
    """
    df = pitches[["game_id", "season", "pa_number", "batter_id", "pitcher_id",
                   "pitch_number", "balls", "strikes", "pitch_call"]].copy()

    df["balls"] = df["balls"].fillna(0).astype(int).clip(0, 3)
    df["strikes"] = df["strikes"].fillna(0).astype(int).clip(0, 2)

    # Vectorized lookup V(count_before) for each pitch
    keys_before = list(zip(df["balls"].values, df["strikes"].values))
    df["v_before"] = pd.array([count_woba.get(k, np.nan) for k in keys_before])

    # Compute count after pitch (for non-terminal pitches)
    call = df["pitch_call"].fillna("").str.upper()
    is_ball = call == "B"
    is_strike_or_foul = call.isin({"S", "C", "T", "W", "F"})

    balls_after = (df["balls"] + is_ball.astype(int)).clip(upper=3)
    strikes_after = (df["strikes"] + is_strike_or_foul.astype(int)).clip(upper=2)

    # Detect terminal pitches (last pitch of PA)
    pa_key = df["game_id"].astype(str) + "_" + df["pa_number"].astype(str)
    is_terminal = ~pa_key.duplicated(keep="last")

    # Vectorized V(count_after) for non-terminal pitches
    keys_after = list(zip(balls_after.values, strikes_after.values))
    v_after_vals = pd.array([count_woba.get(k, np.nan) for k in keys_after])
    v_after_vals[is_terminal.values] = np.nan
    df["v_after"] = v_after_vals

    # Pitch value = V(after) - V(before), only for non-terminal pitches
    df["pitch_value"] = df["v_after"] - df["v_before"]

    # Drop terminal pitches and NaN values
    valid = df["pitch_value"].notna()
    df = df[valid]

    if len(df) == 0:
        return pd.DataFrame()

    # Aggregate to batter per game
    bat_agg = df.groupby(["game_id", "season", "batter_id"]).agg(
        count_skill_bat=("pitch_value", "mean"),
        n_pitches_bat=("pitch_value", "count"),
    ).reset_index().rename(columns={"batter_id": "player_id"})

    # Aggregate to pitcher per game (flip sign: negative wOBA delta = good for pitcher)
    pit_agg = df.groupby(["game_id", "season", "pitcher_id"]).agg(
        count_skill_pitch=("pitch_value", lambda x: -x.mean()),
        n_pitches_pitch=("pitch_value", "count"),
    ).reset_index().rename(columns={"pitcher_id": "player_id"})

    # Merge
    result = pd.merge(bat_agg, pit_agg, on=["game_id", "season", "player_id"], how="outer")
    for col in ["count_skill_bat", "count_skill_pitch", "n_pitches_bat", "n_pitches_pitch"]:
        result[col] = result[col].fillna(0)

    return result


def compute_count_ratings(
    count_skill: pd.DataFrame,
    game_dates: pd.DataFrame,
    halflife: int = 30,
) -> pd.DataFrame:
    """EWMA of count-management skill → player ratings entering each game."""
    if len(count_skill) == 0:
        return pd.DataFrame()

    df = count_skill.merge(game_dates[["game_id", "game_date"]].drop_duplicates(), on="game_id")
    df = df.sort_values(["player_id", "game_date"])

    alpha = 1 - np.exp(-np.log(2) / halflife)
    SEASON_REGRESS = 0.6

    records = []
    for pid, pdf in df.groupby("player_id"):
        if len(pdf) < 3:
            continue

        gids = pdf["game_id"].values
        seasons = pdf["season"].values
        bat_skill = pdf["count_skill_bat"].values
        pitch_skill = pdf["count_skill_pitch"].values
        n_bat = pdf["n_pitches_bat"].values
        n_pitch = pdf["n_pitches_pitch"].values

        ewma_bat = np.zeros(len(pdf))
        ewma_pitch = np.zeros(len(pdf))

        for i in range(1, len(pdf)):
            prior_b = ewma_bat[i - 1]
            prior_p = ewma_pitch[i - 1]
            if seasons[i] != seasons[i - 1]:
                prior_b *= SEASON_REGRESS
                prior_p *= SEASON_REGRESS

            if n_bat[i - 1] > 0:
                w = min(n_bat[i - 1] / 12.0, 1.0)
                a = alpha * w
                ewma_bat[i] = a * bat_skill[i - 1] + (1 - a) * prior_b
            else:
                ewma_bat[i] = prior_b

            if n_pitch[i - 1] > 0:
                w = min(n_pitch[i - 1] / 40.0, 1.0)
                a = alpha * w
                ewma_pitch[i] = a * pitch_skill[i - 1] + (1 - a) * prior_p
            else:
                ewma_pitch[i] = prior_p

        for i in range(len(pdf)):
            records.append({
                "game_id": gids[i],
                "player_id": pid,
                "count_bat_rating": ewma_bat[i],
                "count_pitch_rating": ewma_pitch[i],
            })

    return pd.DataFrame(records)
