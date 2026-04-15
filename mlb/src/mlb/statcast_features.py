"""Pitch-level Statcast features: plate discipline, contact quality, command metrics.

Computes per-player-per-game metrics from raw pitch data, EWMA smooths them,
and aggregates to team-level features for game prediction.

Phase 1-2 implementation from STATCAST_VALUATION_REPORT.md:
  Batter: chase rate, zone contact rate, whiff rate, barrel rate, avg EV, bat speed
  Pitcher: CSW rate, first-pitch strike %, contact rate allowed, release point consistency
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb import config


# ── Strike zone helpers ──

# Statcast zone numbers: 1-9 = in zone (3x3 grid), 11-14 = out of zone
IN_ZONE_CODES = {1, 2, 3, 4, 5, 6, 7, 8, 9}


def _is_in_zone(strike_zone: pd.Series) -> pd.Series:
    """True if pitch is in the strike zone (zones 1-9)."""
    return strike_zone.isin(IN_ZONE_CODES)


def _is_swing(bat_speed: pd.Series) -> pd.Series:
    """True if batter swung (bat_speed is tracked)."""
    return bat_speed.notna()


def _is_contact(pitch_call: pd.Series) -> pd.Series:
    """True if ball was put in play."""
    return pitch_call == "X"


def _is_called_strike(pitch_call: pd.Series, bat_speed: pd.Series) -> pd.Series:
    """True if called strike (strike with no swing)."""
    return (pitch_call == "S") & bat_speed.isna()


def _is_swinging_strike(pitch_call: pd.Series, bat_speed: pd.Series) -> pd.Series:
    """True if swinging strike or foul (strike with swing, no BIP)."""
    return (pitch_call == "S") & bat_speed.notna()


# ── Per-game aggregation ──

def compute_batter_game_metrics(pitches: pd.DataFrame) -> pd.DataFrame:
    """Compute per-batter-per-game Statcast metrics from pitch data.

    Returns one row per (game_id, batter_id) with:
      - chase_rate: swing rate on pitches outside the zone
      - zone_contact_rate: contact rate on swings in the zone
      - whiff_rate: swinging strikes / total swings
      - barrel_rate: barrels / batted balls
      - avg_exit_velo: mean exit velocity on BIP
      - avg_bat_speed: mean bat speed on swings
      - total_pitches_seen: total pitches faced
    """
    df = pitches.copy()
    in_zone = _is_in_zone(df["strike_zone"])
    is_swing = _is_swing(df["bat_speed"])
    is_bip = _is_contact(df["pitch_call"])
    is_ss = _is_swinging_strike(df["pitch_call"], df["bat_speed"])

    # Tag columns for aggregation
    df["in_zone"] = in_zone.astype(np.int8)
    df["is_swing"] = is_swing.astype(np.int8)
    df["is_bip"] = is_bip.astype(np.int8)
    df["is_whiff"] = is_ss.astype(np.int8)  # swing-and-miss + fouls (best proxy)
    df["out_of_zone"] = (~in_zone & df["strike_zone"].notna()).astype(np.int8)
    df["chase"] = (df["out_of_zone"] & is_swing).astype(np.int8)
    df["zone_swing"] = (in_zone & is_swing).astype(np.int8)
    df["zone_contact"] = (in_zone & is_bip).astype(np.int8)

    agg = df.groupby(["game_id", "batter_id"]).agg(
        total_pitches=("pitch_call", "count"),
        out_of_zone_pitches=("out_of_zone", "sum"),
        chases=("chase", "sum"),
        zone_swings=("zone_swing", "sum"),
        zone_contacts=("zone_contact", "sum"),
        total_swings=("is_swing", "sum"),
        total_whiffs=("is_whiff", "sum"),
        total_bip=("is_bip", "sum"),
    ).reset_index()

    # Batted ball metrics (only on BIP)
    bip = df[df["exit_velocity"].notna()].groupby(["game_id", "batter_id"]).agg(
        avg_exit_velo=("exit_velocity", "mean"),
        barrel_count=("is_barrel", "sum"),
        batted_balls=("exit_velocity", "count"),
    ).reset_index()

    # Bat speed (on all swings)
    swings = df[df["bat_speed"].notna()].groupby(["game_id", "batter_id"]).agg(
        avg_bat_speed=("bat_speed", "mean"),
    ).reset_index()

    agg = agg.merge(bip, on=["game_id", "batter_id"], how="left")
    agg = agg.merge(swings, on=["game_id", "batter_id"], how="left")

    # Compute rates
    agg["chase_rate"] = agg["chases"] / agg["out_of_zone_pitches"].clip(lower=1)
    agg["zone_contact_rate"] = agg["zone_contacts"] / agg["zone_swings"].clip(lower=1)
    agg["whiff_rate"] = agg["total_whiffs"] / agg["total_swings"].clip(lower=1)
    agg["barrel_rate"] = agg["barrel_count"].fillna(0) / agg["batted_balls"].clip(lower=1).fillna(1)

    return agg[["game_id", "batter_id", "total_pitches",
                "chase_rate", "zone_contact_rate", "whiff_rate",
                "barrel_rate", "avg_exit_velo", "avg_bat_speed"]]


def compute_pitcher_game_metrics(pitches: pd.DataFrame) -> pd.DataFrame:
    """Compute per-pitcher-per-game Statcast metrics from pitch data.

    Returns one row per (game_id, pitcher_id) with:
      - csw_rate: (called strikes + swinging strikes) / total pitches
      - first_pitch_strike_pct: % of PAs where first pitch is a strike/BIP
      - contact_rate_allowed: BIP / total swings against
      - release_consistency: release point std dev (lower = better command)
      - avg_velo: mean release speed
      - total_pitches: total pitches thrown
    """
    df = pitches.copy()
    is_cs = _is_called_strike(df["pitch_call"], df["bat_speed"])
    is_ss = _is_swinging_strike(df["pitch_call"], df["bat_speed"])
    is_swing = _is_swing(df["bat_speed"])
    is_bip = _is_contact(df["pitch_call"])

    df["is_csw"] = (is_cs | is_ss).astype(np.int8)
    df["is_swing"] = is_swing.astype(np.int8)
    df["is_bip"] = is_bip.astype(np.int8)

    agg = df.groupby(["game_id", "pitcher_id"]).agg(
        total_pitches=("pitch_call", "count"),
        csw_count=("is_csw", "sum"),
        total_swings_against=("is_swing", "sum"),
        total_bip_against=("is_bip", "sum"),
        avg_velo=("release_speed", "mean"),
        avg_spin=("spin_rate", "mean"),
    ).reset_index()

    agg["csw_rate"] = agg["csw_count"] / agg["total_pitches"].clip(lower=1)
    agg["contact_rate_allowed"] = (
        agg["total_bip_against"] / agg["total_swings_against"].clip(lower=1)
    ).clip(upper=1.0)  # Can exceed 1 when BIP tracked but bat_speed missing

    # First-pitch strike percentage
    first_pitches = df[df["pitch_number"] == 1].copy()
    first_pitches["is_strike"] = (first_pitches["pitch_call"].isin(["S", "X"])).astype(np.int8)
    fps = first_pitches.groupby(["game_id", "pitcher_id"]).agg(
        first_pitches_total=("is_strike", "count"),
        first_pitches_strikes=("is_strike", "sum"),
    ).reset_index()
    fps["first_pitch_strike_pct"] = fps["first_pitches_strikes"] / fps["first_pitches_total"].clip(lower=1)
    agg = agg.merge(fps[["game_id", "pitcher_id", "first_pitch_strike_pct"]],
                     on=["game_id", "pitcher_id"], how="left")

    # Release point consistency (lower std = better command)
    # Compute std WITHIN each pitch type, then average across types
    # (avoids penalizing pitchers with diverse arsenals)
    rp_by_type = df.groupby(["game_id", "pitcher_id", "pitch_type_code"]).agg(
        rp_x_std=("release_pos_x", "std"),
        rp_z_std=("release_pos_z", "std"),
    ).reset_index()
    rp_by_type["type_consistency"] = np.sqrt(
        rp_by_type["rp_x_std"].fillna(0)**2 + rp_by_type["rp_z_std"].fillna(0)**2
    )
    rp_std = rp_by_type.groupby(["game_id", "pitcher_id"]).agg(
        release_consistency=("type_consistency", "mean"),
    ).reset_index()
    agg = agg.merge(rp_std[["game_id", "pitcher_id", "release_consistency"]],
                     on=["game_id", "pitcher_id"], how="left")

    return agg[["game_id", "pitcher_id", "total_pitches",
                "csw_rate", "first_pitch_strike_pct", "contact_rate_allowed",
                "release_consistency", "avg_velo", "avg_spin"]]


# ── EWMA smoothing ──

BATTER_METRICS = ["chase_rate", "zone_contact_rate", "whiff_rate",
                  "barrel_rate", "avg_exit_velo", "avg_bat_speed"]

PITCHER_METRICS = ["csw_rate", "first_pitch_strike_pct", "contact_rate_allowed",
                   "release_consistency", "avg_velo"]

# Process metrics get longer halflife (more stable signal)
# Outcome metrics get shorter halflife (recency matters)
HALFLIFE_PROCESS = 15   # games — for EV, barrel rate, bat speed, velo, release consistency
HALFLIFE_DISCIPLINE = 12  # games — for chase rate, whiff rate, zone contact
HALFLIFE_PITCHER = 8    # games — for CSW, FPS%, contact rate

METRIC_HALFLIFE = {
    # Batter
    "chase_rate": HALFLIFE_DISCIPLINE,
    "zone_contact_rate": HALFLIFE_DISCIPLINE,
    "whiff_rate": HALFLIFE_DISCIPLINE,
    "barrel_rate": HALFLIFE_PROCESS,
    "avg_exit_velo": HALFLIFE_PROCESS,
    "avg_bat_speed": HALFLIFE_PROCESS,
    # Pitcher
    "csw_rate": HALFLIFE_PITCHER,
    "first_pitch_strike_pct": HALFLIFE_PITCHER,
    "contact_rate_allowed": HALFLIFE_PITCHER,
    "release_consistency": HALFLIFE_PROCESS,
    "avg_velo": HALFLIFE_PROCESS,
}

SEASON_REGRESS = 0.6  # regress 40% toward mean at season boundary


def _ewma_smooth(player_game_stats: pd.DataFrame,
                 player_col: str,
                 metrics: list[str],
                 game_dates: pd.DataFrame) -> pd.DataFrame:
    """EWMA smooth per-player metrics. Returns ratings ENTERING each game (shifted by 1).

    Standard EWMA: first value is the first observation, no artificial initialization.
    The rating for game i is ewma(metrics from games 0..i-1), shifted by 1.
    Game 0 gets NaN (no prior data).
    """
    df = player_game_stats.merge(game_dates[["game_id", "game_date", "season"]],
                                  on="game_id", how="left")
    df = df.sort_values([player_col, "game_date"])

    # League means for season-boundary regression targets
    league_means = {}
    for m in metrics:
        vals = df[m].dropna()
        league_means[m] = vals.mean() if len(vals) > 0 else 0.0

    records = []
    for pid, pdf in df.groupby(player_col):
        if len(pdf) < 2:
            continue

        gids = pdf["game_id"].values
        seasons = pdf["season"].values
        n = len(pdf)

        # Standard EWMA: compute ewma over observed values, then shift by 1
        # ewma[i] = EWMA of metrics from games 0..i (inclusive)
        # entering[i] = ewma[i-1] = EWMA of games 0..i-1 (no leakage)
        ewma_raw = {m: np.full(n, np.nan) for m in metrics}

        for m in metrics:
            alpha = 1 - np.exp(-np.log(2) / METRIC_HALFLIFE[m])
            mean = league_means[m]

            for i in range(n):
                val = pdf[m].values[i]

                if i == 0:
                    # First observation: EWMA starts here
                    ewma_raw[m][i] = val if not np.isnan(val) else np.nan
                elif seasons[i] != seasons[i - 1]:
                    # Season boundary: regress prior EWMA toward league mean,
                    # then update with current observation
                    prev = ewma_raw[m][i - 1]
                    regressed = mean + (prev - mean) * SEASON_REGRESS if not np.isnan(prev) else mean
                    if not np.isnan(val):
                        ewma_raw[m][i] = alpha * val + (1 - alpha) * regressed
                    else:
                        ewma_raw[m][i] = regressed
                else:
                    if np.isnan(val):
                        ewma_raw[m][i] = ewma_raw[m][i - 1]
                    elif np.isnan(ewma_raw[m][i - 1]):
                        ewma_raw[m][i] = val
                    else:
                        ewma_raw[m][i] = alpha * val + (1 - alpha) * ewma_raw[m][i - 1]

        # Shift by 1: entering[i] = ewma[i-1]
        for i in range(n):
            rec = {"game_id": gids[i], player_col: pid}
            for m in metrics:
                rec[f"sc_{m}"] = ewma_raw[m][i - 1] if i > 0 else np.nan
            records.append(rec)

    return pd.DataFrame(records)


# ── Team aggregation (leakage-free) ──

def _get_starting_lineup(pa_data: pd.DataFrame) -> pd.DataFrame:
    """Extract the starting 9 batters per team per game (pre-game knowledge only).

    Uses pa_number ordering: the first 9 distinct batters on each side are
    the starting lineup (known pre-game from lineup cards).
    """
    # Sort and drop duplicate (game, half, batter) keeping first appearance
    pa_sorted = pa_data.sort_values(["game_id", "half_inning", "pa_number"])
    first_appearances = pa_sorted.drop_duplicates(
        subset=["game_id", "half_inning", "batter_id"], keep="first"
    )

    # Rank each batter's first appearance within their team-game
    first_appearances = first_appearances.copy()
    first_appearances["lineup_order"] = first_appearances.groupby(
        ["game_id", "half_inning"]
    ).cumcount()

    # Keep only the first 9 (starting lineup)
    starters = first_appearances[first_appearances["lineup_order"] < 9].copy()
    starters["is_home"] = (starters["half_inning"] == "bottom").astype(int)

    return starters[["game_id", "batter_id", "is_home"]]


def _get_starting_pitchers(pa_data: pd.DataFrame,
                            player_stats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Extract the starting pitcher per team per game (pre-game knowledge only).

    Uses the first pitcher to appear on each side of the game.
    """
    pa_sorted = pa_data.sort_values(["game_id", "half_inning", "pa_number"])

    # First pitcher per (game_id, half_inning)
    first_pitcher = pa_sorted.groupby(["game_id", "half_inning"]).first()[
        ["pitcher_id"]
    ].reset_index()
    # top = away batting → pitcher is HOME; bottom = home batting → pitcher is AWAY
    first_pitcher["is_home"] = (first_pitcher["half_inning"] == "top").astype(int)

    return first_pitcher[["game_id", "pitcher_id", "is_home"]]


def _aggregate_batters_to_team(batter_ratings: pd.DataFrame,
                                starting_lineup: pd.DataFrame,
                                metrics: list[str],
                                prefix: str) -> pd.DataFrame:
    """Aggregate starting-lineup batter EWMA ratings to team features.

    Only uses the starting 9 batters (known pre-game) to avoid leakage
    from pinch-hitter selection which is outcome-dependent.
    """
    rated = batter_ratings.merge(starting_lineup, on=["game_id", "batter_id"], how="inner")
    sc_cols = [f"sc_{m}" for m in metrics]

    team_feats = []
    for is_home in [0, 1]:
        side = rated[rated["is_home"] == is_home]
        agg = side.groupby("game_id")[sc_cols].mean().reset_index()
        side_name = "home" if is_home == 1 else "away"
        rename = {c: f"{side_name}_{prefix}_{c[3:]}" for c in sc_cols}
        agg = agg.rename(columns=rename)
        team_feats.append(agg)

    if len(team_feats) == 2:
        result = team_feats[0].merge(team_feats[1], on="game_id", how="outer")
    else:
        result = team_feats[0] if team_feats else pd.DataFrame()

    for m in metrics:
        home_col = f"home_{prefix}_{m}"
        away_col = f"away_{prefix}_{m}"
        if home_col in result.columns and away_col in result.columns:
            result[f"{prefix}_{m}_diff"] = result[home_col] - result[away_col]

    return result


def _aggregate_sp_to_team(pitcher_ratings: pd.DataFrame,
                           starting_pitchers: pd.DataFrame,
                           metrics: list[str],
                           prefix: str) -> pd.DataFrame:
    """Get starting pitcher EWMA ratings as team features.

    Only uses the starting pitcher (known pre-game) to avoid leakage
    from reliever selection which is heavily outcome-dependent.
    """
    rated = pitcher_ratings.merge(starting_pitchers, on=["game_id", "pitcher_id"], how="inner")
    sc_cols = [f"sc_{m}" for m in metrics]

    team_feats = []
    for is_home in [0, 1]:
        side = rated[rated["is_home"] == is_home]
        # Just take the SP's rating directly (no mean needed, one pitcher per side)
        agg = side.groupby("game_id")[sc_cols].first().reset_index()
        side_name = "home" if is_home == 1 else "away"
        rename = {c: f"{side_name}_{prefix}_{c[3:]}" for c in sc_cols}
        agg = agg.rename(columns=rename)
        team_feats.append(agg)

    if len(team_feats) == 2:
        result = team_feats[0].merge(team_feats[1], on="game_id", how="outer")
    else:
        result = team_feats[0] if team_feats else pd.DataFrame()

    for m in metrics:
        home_col = f"home_{prefix}_{m}"
        away_col = f"away_{prefix}_{m}"
        if home_col in result.columns and away_col in result.columns:
            result[f"{prefix}_{m}_diff"] = result[home_col] - result[away_col]

    return result


# ── Public API ──

def compute_statcast_features(games: pd.DataFrame,
                               pitches: pd.DataFrame,
                               pa: pd.DataFrame,
                               player_stats: pd.DataFrame | None = None,
                               roster_assignments: pd.DataFrame | None = None,
                               ) -> tuple[pd.DataFrame, list[str]]:
    """Compute all Statcast features and merge onto games.

    Leakage-free: uses projected rosters (not actual PA data) for
    team assignment when player_stats is provided.

    Returns (games_with_features, list_of_new_column_names).
    """
    if pitches is None or len(pitches) == 0:
        return games, []

    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    print("    Computing batter Statcast metrics...")
    batter_game = compute_batter_game_metrics(pitches)

    print("    Computing pitcher Statcast metrics...")
    pitcher_game = compute_pitcher_game_metrics(pitches)

    print("    EWMA smoothing batter metrics...")
    batter_ewma = _ewma_smooth(batter_game, "batter_id", BATTER_METRICS, game_dates)

    print("    EWMA smoothing pitcher metrics...")
    pitcher_ewma = _ewma_smooth(pitcher_game, "pitcher_id", PITCHER_METRICS, game_dates)

    print("    Building rosters for Statcast aggregation...")
    if roster_assignments is not None and len(roster_assignments) > 0:
        # Use pre-built assignments (actual or projected)
        starting_lineup = roster_assignments[roster_assignments["is_sp"] == 0][
            ["game_id", "player_id", "is_home"]].rename(columns={"player_id": "batter_id"})
        starting_pitchers = roster_assignments[roster_assignments["is_sp"] == 1][
            ["game_id", "player_id", "is_home"]].rename(columns={"player_id": "pitcher_id"})
    elif player_stats is not None and len(player_stats) > 0:
        from mlb.roster_projection import build_projected_team_assignments
        proj = build_projected_team_assignments(player_stats, games)
        starting_lineup = proj[proj["is_sp"] == 0][["game_id", "player_id", "is_home"]].rename(
            columns={"player_id": "batter_id"}
        )
        starting_pitchers = proj[proj["is_sp"] == 1][["game_id", "player_id", "is_home"]].rename(
            columns={"player_id": "pitcher_id"}
        )
    else:
        starting_lineup = _get_starting_lineup(pa)
        starting_pitchers = _get_starting_pitchers(pa)

    print("    Aggregating to team level (leakage-free)...")
    bat_team = _aggregate_batters_to_team(batter_ewma, starting_lineup,
                                           BATTER_METRICS, "bat_sc")
    pitch_team = _aggregate_sp_to_team(pitcher_ewma, starting_pitchers,
                                        PITCHER_METRICS, "pit_sc")

    # Merge onto games
    result = games.copy()
    new_cols = []

    if len(bat_team) > 0:
        for col in bat_team.columns:
            if col != "game_id":
                new_cols.append(col)
        result = result.merge(bat_team, on="game_id", how="left")

    if len(pitch_team) > 0:
        for col in pitch_team.columns:
            if col != "game_id":
                new_cols.append(col)
        result = result.merge(pitch_team, on="game_id", how="left")

    print(f"    Added {len(new_cols)} Statcast feature columns")
    return result, new_cols


def get_statcast_feature_columns(games: pd.DataFrame) -> list[str]:
    """Return list of Statcast feature columns present in the games DataFrame."""
    prefixes = ("home_bat_sc_", "away_bat_sc_", "bat_sc_",
                "home_pit_sc_", "away_pit_sc_", "pit_sc_")
    return [c for c in games.columns if any(c.startswith(p) for p in prefixes)]
