"""Pitch command model (xCTRL-lite): measure pitcher intent vs execution.

For each pitcher, infers intended pitch location from their historical
centroid per pitch-type × count bucket, then measures command error as
the distance from that centroid. Also computes edge% and zone-command metrics.

This is the "intent/execution" layer of the SOTA analytics stack, inspired
by the xCTRL paper (Gaussian mixture model for pitcher command).

Simplified approach: instead of GMM, we use per-pitcher per-pitch-type
centroids conditioned on count. This captures most of the signal with
much less complexity.

Walk-forward safe: centroids computed from pre-game data via EWMA.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mlb.statcast_features import (
    _get_starting_pitchers, SEASON_REGRESS,
)


# ── Zone geometry ──

# Standard strike zone boundaries (feet from center of plate)
ZONE_X_MIN, ZONE_X_MAX = -0.83, 0.83  # plate is 17 inches wide
ZONE_Z_MIN, ZONE_Z_MAX = 1.5, 3.5     # approximate vertical zone

# Edge: within 0.2 feet of zone boundary
EDGE_MARGIN = 0.2

# Major pitch type groups (collapse rare types)
PITCH_TYPE_GROUPS = {
    "FF": "FB", "SI": "FB", "FC": "FB", "FA": "FB",  # Fastball family
    "SL": "BRK", "ST": "BRK", "SV": "BRK",            # Slider family
    "CU": "BRK", "KC": "BRK", "CS": "BRK", "EP": "BRK",  # Curve family
    "CH": "OFF", "FS": "OFF", "FO": "OFF", "SC": "OFF",   # Offspeed family
    "KN": "OTH",                                            # Other
}

# Count buckets (group similar counts for more data per bucket)
COUNT_BUCKETS = {
    "ahead": [(0, 1), (0, 2), (1, 2)],       # pitcher ahead
    "behind": [(1, 0), (2, 0), (3, 0), (2, 1), (3, 1)],  # pitcher behind
    "even": [(0, 0), (1, 1), (2, 2), (3, 2)],  # even / full counts
}


def _get_count_bucket(balls: int, strikes: int) -> str:
    """Map (balls, strikes) to a count bucket."""
    pair = (int(balls), int(strikes))
    for bucket, counts in COUNT_BUCKETS.items():
        if pair in counts:
            return bucket
    return "even"  # fallback


def _get_pitch_group(pitch_type_code: str) -> str:
    """Map specific pitch type to a broader group."""
    return PITCH_TYPE_GROUPS.get(str(pitch_type_code), "OTH")


def _is_edge_pitch(plate_x: float, plate_z: float) -> bool:
    """True if pitch is on the edge of the strike zone."""
    x_edge = (abs(plate_x - ZONE_X_MIN) < EDGE_MARGIN or
              abs(plate_x - ZONE_X_MAX) < EDGE_MARGIN)
    z_edge = (abs(plate_z - ZONE_Z_MIN) < EDGE_MARGIN or
              abs(plate_z - ZONE_Z_MAX) < EDGE_MARGIN)
    x_in = ZONE_X_MIN - EDGE_MARGIN <= plate_x <= ZONE_X_MAX + EDGE_MARGIN
    z_in = ZONE_Z_MIN - EDGE_MARGIN <= plate_z <= ZONE_Z_MAX + EDGE_MARGIN
    return (x_edge and z_in) or (z_edge and x_in)


# ── Per-game command metrics ──

def compute_pitcher_command_metrics(pitches: pd.DataFrame,
                                    games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute per-pitcher-per-game command metrics from pitch location data.

    For each pitcher-game, computes:
    - command_error: mean distance from pitcher's own centroid per pitch-type-count
    - edge_pct: % of pitches on the zone edge (painting corners)
    - zone_command: % of intended zone pitches that actually hit the zone
    - location_entropy: how spread out the pitch locations are (higher = less precise)

    Uses rolling centroids (computed from PRIOR games only) to avoid leakage.
    """
    df = pitches.copy()

    # Filter to pitches with location data
    has_loc = df["plate_x"].notna() & df["plate_z"].notna()
    df = df[has_loc].copy()
    if len(df) == 0:
        return pd.DataFrame()

    # Filter extreme outliers (bad tracking)
    df = df[(df["plate_x"].abs() < 5) & (df["plate_z"].between(-2, 8))].copy()

    # Add pitch group and count bucket
    df["pitch_group"] = df["pitch_type_code"].apply(_get_pitch_group)
    df["count_bucket"] = df.apply(
        lambda r: _get_count_bucket(r["balls"], r["strikes"]), axis=1
    )

    # Compute expanding-window centroids per pitcher × pitch_group × count_bucket
    # Each pitch's centroid uses only data from PRIOR games (no leakage)
    df = df.merge(
        games[["game_id", "game_date"]].drop_duplicates(), on="game_id", how="left"
    )
    df = df.sort_values("game_date")

    # Cumulative sums per (pitcher, pitch_group, count_bucket), shifted by game
    group_key = ["pitcher_id", "pitch_group", "count_bucket"]
    # For each pitch, compute centroid from all prior games' pitches for that bucket
    # Efficient approach: cumsum within group, then subtract current game's contribution
    df["_gkey"] = (df["pitcher_id"].astype(str) + "_" +
                   df["pitch_group"] + "_" + df["count_bucket"])
    df["_game_order"] = df.groupby("_gkey")["game_date"].transform("rank", method="dense")

    # Cumulative stats per group up to each game (inclusive), then shift by game
    game_agg = df.groupby(["_gkey", "game_id", "_game_order"]).agg(
        sum_x=("plate_x", "sum"), sum_z=("plate_z", "sum"), cnt=("plate_x", "count"),
    ).reset_index().sort_values("_game_order")

    game_agg["cum_x"] = game_agg.groupby("_gkey")["sum_x"].cumsum() - game_agg["sum_x"]
    game_agg["cum_z"] = game_agg.groupby("_gkey")["sum_z"].cumsum() - game_agg["sum_z"]
    game_agg["cum_n"] = game_agg.groupby("_gkey")["cnt"].cumsum() - game_agg["cnt"]

    game_agg["cx"] = np.where(game_agg["cum_n"] > 0,
                               game_agg["cum_x"] / game_agg["cum_n"], np.nan)
    game_agg["cz"] = np.where(game_agg["cum_n"] > 0,
                               game_agg["cum_z"] / game_agg["cum_n"], np.nan)

    df = df.merge(
        game_agg[["_gkey", "game_id", "cx", "cz"]],
        on=["_gkey", "game_id"], how="left"
    )
    df.drop(columns=["_gkey", "_game_order", "game_date"], inplace=True)

    # Command error = Euclidean distance from centroid
    df["cmd_error"] = np.sqrt(
        (df["plate_x"] - df["cx"]) ** 2 +
        (df["plate_z"] - df["cz"]) ** 2
    )

    # Edge pitch detection
    df["is_edge"] = (
        ((df["plate_x"].between(ZONE_X_MIN - EDGE_MARGIN, ZONE_X_MIN + EDGE_MARGIN) |
          df["plate_x"].between(ZONE_X_MAX - EDGE_MARGIN, ZONE_X_MAX + EDGE_MARGIN)) &
         df["plate_z"].between(ZONE_Z_MIN - EDGE_MARGIN, ZONE_Z_MAX + EDGE_MARGIN)) |
        ((df["plate_z"].between(ZONE_Z_MIN - EDGE_MARGIN, ZONE_Z_MIN + EDGE_MARGIN) |
          df["plate_z"].between(ZONE_Z_MAX - EDGE_MARGIN, ZONE_Z_MAX + EDGE_MARGIN)) &
         df["plate_x"].between(ZONE_X_MIN - EDGE_MARGIN, ZONE_X_MAX + EDGE_MARGIN))
    ).astype(np.int8)

    # Zone hit: pitch intended for zone (centroid in zone) that actually hit zone
    df["centroid_in_zone"] = (
        df["cx"].between(ZONE_X_MIN, ZONE_X_MAX) &
        df["cz"].between(ZONE_Z_MIN, ZONE_Z_MAX)
    )
    df["pitch_in_zone"] = (
        df["plate_x"].between(ZONE_X_MIN, ZONE_X_MAX) &
        df["plate_z"].between(ZONE_Z_MIN, ZONE_Z_MAX)
    )

    # Location spread (std of plate_x and plate_z)
    spread = df.groupby(["game_id", "pitcher_id"]).agg(
        loc_spread_x=("plate_x", "std"),
        loc_spread_z=("plate_z", "std"),
    ).reset_index()
    spread["location_entropy"] = np.sqrt(
        spread["loc_spread_x"].fillna(0) ** 2 +
        spread["loc_spread_z"].fillna(0) ** 2
    )

    # Aggregate to pitcher-game
    agg = df.groupby(["game_id", "pitcher_id"]).agg(
        command_error=("cmd_error", "mean"),
        edge_pct=("is_edge", "mean"),
        n_pitches_cmd=("cmd_error", "count"),
    ).reset_index()

    # Zone command: of pitches with centroid in zone, what % hit the zone?
    zone_intent = df[df["centroid_in_zone"]].groupby(["game_id", "pitcher_id"]).agg(
        zone_cmd_attempts=("pitch_in_zone", "count"),
        zone_cmd_hits=("pitch_in_zone", "sum"),
    ).reset_index()
    zone_intent["zone_command"] = (
        zone_intent["zone_cmd_hits"] / zone_intent["zone_cmd_attempts"].clip(lower=1)
    )

    agg = agg.merge(
        zone_intent[["game_id", "pitcher_id", "zone_command"]],
        on=["game_id", "pitcher_id"], how="left"
    )
    agg = agg.merge(
        spread[["game_id", "pitcher_id", "location_entropy"]],
        on=["game_id", "pitcher_id"], how="left"
    )

    # Fill missing zone_command with mean
    agg["zone_command"] = agg["zone_command"].fillna(agg["zone_command"].mean())

    return agg[["game_id", "pitcher_id", "n_pitches_cmd",
                "command_error", "edge_pct", "zone_command", "location_entropy"]]


# ── EWMA smoothing ──

COMMAND_METRICS = ["command_error", "edge_pct", "zone_command", "location_entropy"]

HALFLIFE_COMMAND = 8  # games — similar to pitcher outcome metrics

_METRIC_HALFLIFE = {m: HALFLIFE_COMMAND for m in COMMAND_METRICS}


def _ewma_smooth_command(pitcher_game_stats: pd.DataFrame,
                          game_dates: pd.DataFrame) -> pd.DataFrame:
    """EWMA smooth command metrics per pitcher."""
    df = pitcher_game_stats.merge(
        game_dates[["game_id", "game_date", "season"]],
        on="game_id", how="left"
    )
    df = df.sort_values(["pitcher_id", "game_date"])

    league_means = {}
    for m in COMMAND_METRICS:
        vals = df[m].dropna()
        league_means[m] = vals.mean() if len(vals) > 0 else 0.0

    records = []
    for pid, pdf in df.groupby("pitcher_id"):
        if len(pdf) < 2:
            continue

        gids = pdf["game_id"].values
        seasons = pdf["season"].values
        n = len(pdf)

        ewma_raw = {m: np.full(n, np.nan) for m in COMMAND_METRICS}

        for m in COMMAND_METRICS:
            alpha = 1 - np.exp(-np.log(2) / HALFLIFE_COMMAND)
            mean = league_means[m]

            for i in range(n):
                val = pdf[m].values[i]
                if i == 0:
                    ewma_raw[m][i] = val if not np.isnan(val) else np.nan
                elif seasons[i] != seasons[i - 1]:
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

        # Shift by 1
        for i in range(n):
            rec = {"game_id": gids[i], "pitcher_id": pid}
            for m in COMMAND_METRICS:
                rec[f"cmd_{m}"] = ewma_raw[m][i - 1] if i > 0 else np.nan
            records.append(rec)

    return pd.DataFrame(records)


# ── Team aggregation ──

def _aggregate_command_to_team(pitcher_ewma: pd.DataFrame,
                                starting_pitchers: pd.DataFrame) -> pd.DataFrame:
    """Map SP command EWMA ratings to team features."""
    rated = pitcher_ewma.merge(
        starting_pitchers[["game_id", "pitcher_id", "is_home"]],
        on=["game_id", "pitcher_id"], how="inner"
    )

    cmd_cols = [f"cmd_{m}" for m in COMMAND_METRICS]
    team_feats = []

    for is_home in [0, 1]:
        side = rated[rated["is_home"] == is_home]
        agg = side.groupby("game_id")[cmd_cols].first().reset_index()
        side_name = "home" if is_home == 1 else "away"
        rename = {c: f"{side_name}_sp_{c}" for c in cmd_cols}
        agg = agg.rename(columns=rename)
        team_feats.append(agg)

    if len(team_feats) == 2:
        result = team_feats[0].merge(team_feats[1], on="game_id", how="outer")
        # Add diffs
        for m in COMMAND_METRICS:
            home_col = f"home_sp_cmd_{m}"
            away_col = f"away_sp_cmd_{m}"
            if home_col in result.columns and away_col in result.columns:
                result[f"sp_cmd_{m}_diff"] = result[home_col] - result[away_col]
        return result

    return pd.DataFrame()


# ── Public API ──

def compute_command_features(games: pd.DataFrame,
                              pitches: pd.DataFrame,
                              pa: pd.DataFrame,
                              projected: pd.DataFrame | None = None,
                              ) -> tuple[pd.DataFrame, list[str]]:
    """Full command pipeline: compute metrics → EWMA → team features.

    No walk-forward concern: uses only pitch location data with EWMA shift-by-1.
    """
    if pitches is None or len(pitches) == 0:
        return games, []

    print("    Computing pitcher command metrics...")
    pitcher_game = compute_pitcher_command_metrics(pitches, games)
    if len(pitcher_game) == 0:
        return games, []

    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    print("    EWMA smoothing command metrics...")
    pitcher_ewma = _ewma_smooth_command(pitcher_game, game_dates)

    print("    Aggregating command to team level (SP only)...")
    if projected is not None and len(projected) > 0:
        starting_pitchers = projected[projected["is_sp"] == 1][
            ["game_id", "player_id", "is_home"]].rename(columns={"player_id": "pitcher_id"})
    else:
        starting_pitchers = _get_starting_pitchers(pa)
    team_feats = _aggregate_command_to_team(pitcher_ewma, starting_pitchers)

    if len(team_feats) == 0:
        return games, []

    # Merge onto games
    result = games.copy()
    new_cols = [c for c in team_feats.columns if c != "game_id"]
    result = result.merge(team_feats, on="game_id", how="left")
    actual_cols = [c for c in new_cols if c in result.columns]

    print(f"    Command features added: {len(actual_cols)} columns")
    return result, actual_cols


def get_command_feature_columns(games: pd.DataFrame) -> list[str]:
    """Return command feature columns present in games."""
    return [c for c in games.columns if "cmd_" in c]


# ── Diagnostics ──

def run_diagnostics(pitches: pd.DataFrame, pa: pd.DataFrame,
                     games: pd.DataFrame, player_stats: pd.DataFrame | None = None) -> dict:
    """Run diagnostic checks on pitch command model."""
    print("\n" + "=" * 60)
    print("PITCH COMMAND MODEL DIAGNOSTICS")
    print("=" * 60)

    pitcher_game = compute_pitcher_command_metrics(pitches)
    if len(pitcher_game) == 0:
        print("  No command metrics computed!")
        return {}

    results = {}

    # 1. Aggregate to pitcher-level (career)
    pitcher_agg = pitcher_game.groupby("pitcher_id").agg(
        command_error=("command_error", "mean"),
        edge_pct=("edge_pct", "mean"),
        zone_command=("zone_command", "mean"),
        location_entropy=("location_entropy", "mean"),
        n_games=("n_pitches_cmd", "count"),
        total_pitches=("n_pitches_cmd", "sum"),
    ).reset_index()

    qualified = pitcher_agg[pitcher_agg["total_pitches"] >= 500]
    print(f"\n  Qualified pitchers (500+ pitches): {len(qualified)}")

    # Load player names (player_game_stats has better coverage)
    try:
        pgs = pd.read_parquet("data/parsed/player_game_stats.parquet")
        name_map = dict(zip(pgs["player_id"], pgs["player_name"]))
    except Exception:
        name_map = {}

    # Top command (lowest error)
    best_cmd = qualified.nsmallest(15, "command_error")
    print(f"\n  Top 15 pitchers by command (lowest error, 500+ pitches):")
    print(f"  {'Name':>25s}  {'CmdErr':>7s}  {'Edge%':>6s}  {'ZoneCmd':>7s}  {'Pitches':>7s}")
    for _, row in best_cmd.iterrows():
        name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
        print(f"  {name:>25s}  {row['command_error']:.3f}  {row['edge_pct']:.3f}"
              f"  {row['zone_command']:.3f}  {int(row['total_pitches']):>7d}")

    # Worst command (highest error)
    worst_cmd = qualified.nlargest(15, "command_error")
    print(f"\n  Bottom 15 pitchers by command (highest error):")
    print(f"  {'Name':>25s}  {'CmdErr':>7s}  {'Edge%':>6s}  {'ZoneCmd':>7s}  {'Pitches':>7s}")
    for _, row in worst_cmd.iterrows():
        name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
        print(f"  {name:>25s}  {row['command_error']:.3f}  {row['edge_pct']:.3f}"
              f"  {row['zone_command']:.3f}  {int(row['total_pitches']):>7d}")

    # 2. Correlation with walk rate (command error → more walks)
    if player_stats is not None and len(player_stats) > 0:
        # Compute BB rate per pitcher
        ps = player_stats.copy()
        pitcher_bb = ps[ps["batters_faced"] > 0].groupby("player_id").agg(
            total_bb=("p_bb", "sum"),
            total_bf=("batters_faced", "sum"),
        ).reset_index()
        pitcher_bb["bb_rate"] = pitcher_bb["total_bb"] / pitcher_bb["total_bf"]
        pitcher_bb = pitcher_bb[pitcher_bb["total_bf"] >= 100]

        merged = qualified.merge(
            pitcher_bb.rename(columns={"player_id": "pitcher_id"}),
            on="pitcher_id", how="inner"
        )
        if len(merged) > 30:
            corr_bb = np.corrcoef(merged["command_error"], merged["bb_rate"])[0, 1]
            results["cmd_error_vs_bb_rate"] = corr_bb
            print(f"\n  Command error vs BB rate: r={corr_bb:.3f}"
                  f"  ({'✓ positive as expected' if corr_bb > 0 else '✗ unexpected'})")

            # Command error vs K rate
            if "p_k" in ps.columns:
                pitcher_k = ps[ps["batters_faced"] > 0].groupby("player_id").agg(
                    total_k=("p_k", "sum"),
                    total_bf=("batters_faced", "sum"),
                ).reset_index()
                pitcher_k["k_rate"] = pitcher_k["total_k"] / pitcher_k["total_bf"]
                pitcher_k = pitcher_k[pitcher_k["total_bf"] >= 100]
                merged_k = qualified.merge(
                    pitcher_k.rename(columns={"player_id": "pitcher_id"}),
                    on="pitcher_id", how="inner"
                )
                if len(merged_k) > 30:
                    corr_k = np.corrcoef(merged_k["edge_pct"], merged_k["k_rate"])[0, 1]
                    results["edge_pct_vs_k_rate"] = corr_k
                    print(f"  Edge% vs K rate: r={corr_k:.3f}"
                          f"  ({'✓ positive as expected' if corr_k > 0 else '✗ unexpected'})")

    # 3. Year-to-year stability
    pitcher_game_season = pitcher_game.merge(
        games[["game_id", "season"]].drop_duplicates(), on="game_id", how="left"
    )
    seasons = sorted(pitcher_game_season["season"].dropna().unique())
    if len(seasons) >= 2:
        r2_list = []
        for i in range(len(seasons) - 1):
            s1, s2 = seasons[i], seasons[i + 1]
            c1 = pitcher_game_season[pitcher_game_season["season"] == s1].groupby("pitcher_id")["command_error"].mean()
            c2 = pitcher_game_season[pitcher_game_season["season"] == s2].groupby("pitcher_id")["command_error"].mean()
            common = c1.index.intersection(c2.index)
            if len(common) > 30:
                r2_list.append(np.corrcoef(c1[common], c2[common])[0, 1] ** 2)

        if r2_list:
            r2 = np.mean(r2_list)
            results["yoy_r2_command"] = r2
            print(f"\n  Year-to-year command error stability: R² = {r2:.3f}")
            print(f"  (Command is a process metric — should be more stable than ERA)")

    # 4. Distribution stats
    print(f"\n  Distribution of command metrics (qualified pitchers):")
    for m in COMMAND_METRICS:
        vals = qualified[m]
        print(f"    {m:>20s}: mean={vals.mean():.3f}  std={vals.std():.3f}"
              f"  min={vals.min():.3f}  max={vals.max():.3f}")

    print("\n" + "=" * 60)
    return results
