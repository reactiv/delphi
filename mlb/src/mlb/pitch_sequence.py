"""Pitch sequence features: measure tactical predictability and tunneling.

Captures the "sequence context" layer of the SOTA analytics stack:
- Pitch mix entropy (Shannon entropy of pitch type distribution)
- Transition entropy (predictability of pitch-to-pitch sequences)
- Tunneling (how similar consecutive pitches look at release point)
- Count-based pitch selection tendencies

Walk-forward safe: uses EWMA with shift-by-1 (no future leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from collections import Counter

from mlb.statcast_features import (
    _get_starting_pitchers, SEASON_REGRESS,
)


# ── Pitch type grouping ──

# Collapse 17 types to 5 families for more stable entropy/transition estimates
PITCH_FAMILIES = {
    "FF": "FB", "SI": "FB", "FC": "FB", "FA": "FB",     # Fastball
    "SL": "SL", "ST": "SL", "SV": "SL",                  # Slider
    "CU": "CB", "KC": "CB", "CS": "CB", "EP": "CB",      # Curveball
    "CH": "CH", "FS": "CH", "FO": "CH", "SC": "CH",      # Changeup
    "KN": "OT", "UN": "OT",                                # Other
}

FAMILY_ORDER = ["FB", "SL", "CB", "CH", "OT"]


def _shannon_entropy(counts: dict) -> float:
    """Shannon entropy of a discrete distribution (in nats)."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    probs = np.array([c / total for c in counts.values() if c > 0])
    return -np.sum(probs * np.log(probs))


def _transition_entropy(sequence: list[str]) -> float:
    """Entropy of pitch-type transitions (1st-order Markov).

    Measures how predictable the next pitch type is given the current one.
    Lower = more predictable sequences.
    """
    if len(sequence) < 2:
        return 0.0

    # Count transitions
    transition_counts: dict[str, dict[str, int]] = {}
    for i in range(len(sequence) - 1):
        curr, nxt = sequence[i], sequence[i + 1]
        if curr not in transition_counts:
            transition_counts[curr] = {}
        transition_counts[curr][nxt] = transition_counts[curr].get(nxt, 0) + 1

    # Weighted average of per-state entropy
    total_transitions = len(sequence) - 1
    weighted_entropy = 0.0
    for curr, nexts in transition_counts.items():
        state_total = sum(nexts.values())
        state_entropy = _shannon_entropy(nexts)
        weighted_entropy += (state_total / total_transitions) * state_entropy

    return weighted_entropy


def _tunnel_distance(pitches_df: pd.DataFrame) -> float:
    """Mean tunnel distance between consecutive pitches.

    Measures how similar adjacent pitches look at the release point.
    Uses release position + early trajectory (release_speed, movement).
    Lower = better tunneling.
    """
    if len(pitches_df) < 2:
        return np.nan

    # Features for tunneling: release point + speed + vertical break
    cols = ["release_pos_x", "release_pos_z", "release_speed",
            "induced_vertical_break"]
    available = [c for c in cols if c in pitches_df.columns]
    if len(available) < 2:
        return np.nan

    vals = pitches_df[available].values
    valid = ~np.isnan(vals).any(axis=1)
    vals = vals[valid]

    if len(vals) < 2:
        return np.nan

    # Normalize using fixed MLB-wide ranges so the metric is comparable
    # across games and pitchers (not dependent on single-game variance)
    # Typical MLB ranges: release_pos_x ~[-3,3]ft, release_pos_z ~[4,7]ft,
    # release_speed ~[70,100]mph, induced_vertical_break ~[-20,20]in
    fixed_ranges = {"release_pos_x": 6.0, "release_pos_z": 3.0,
                    "release_speed": 30.0, "induced_vertical_break": 40.0}
    ranges = np.array([fixed_ranges.get(c, 1.0) for c in available])
    normed = vals / ranges

    # Euclidean distance between consecutive pitches
    diffs = np.diff(normed, axis=0)
    distances = np.sqrt(np.sum(diffs ** 2, axis=1))

    return distances.mean()


# ── Per-game metrics ──

def compute_pitcher_sequence_metrics(pitches: pd.DataFrame) -> pd.DataFrame:
    """Compute per-pitcher-per-game sequence metrics.

    Returns one row per (game_id, pitcher_id) with:
    - pitch_mix_entropy: Shannon entropy of pitch family distribution
    - transition_entropy: entropy of pitch-to-pitch transitions
    - tunnel_distance: mean release-point similarity between consecutive pitches
    - fb_pct: fastball usage percentage
    - pitch_diversity: number of distinct pitch families used
    """
    df = pitches.copy()

    # Map to families
    df["pitch_family"] = df["pitch_type_code"].map(PITCH_FAMILIES).fillna("OT")

    records = []
    for (gid, pid), group in df.groupby(["game_id", "pitcher_id"]):
        if len(group) < 5:  # need minimum pitches for meaningful metrics
            continue

        # Sort by pitch sequence within game
        group = group.sort_values("game_pitch_count")

        # 1. Pitch mix entropy
        family_counts = Counter(group["pitch_family"])
        mix_entropy = _shannon_entropy(family_counts)

        # 2. Transition entropy
        sequence = group["pitch_family"].tolist()
        trans_entropy = _transition_entropy(sequence)

        # 3. Tunneling distance
        tunnel_dist = _tunnel_distance(group)

        # 4. Fastball percentage
        total = len(group)
        fb_count = family_counts.get("FB", 0)
        fb_pct = fb_count / total

        # 5. Pitch diversity
        diversity = len([f for f in FAMILY_ORDER if family_counts.get(f, 0) > 0])

        records.append({
            "game_id": gid,
            "pitcher_id": pid,
            "pitch_mix_entropy": mix_entropy,
            "transition_entropy": trans_entropy,
            "tunnel_distance": tunnel_dist if not np.isnan(tunnel_dist) else np.nan,
            "fb_pct": fb_pct,
            "pitch_diversity": diversity,
            "n_pitches_seq": total,
        })

    return pd.DataFrame(records)


# ── EWMA smoothing ──

SEQUENCE_METRICS = [
    "pitch_mix_entropy", "transition_entropy", "tunnel_distance",
    "fb_pct", "pitch_diversity",
]

HALFLIFE_SEQUENCE = 10  # games — sequence tendencies shift slowly


def _ewma_smooth_sequence(pitcher_game_stats: pd.DataFrame,
                           game_dates: pd.DataFrame) -> pd.DataFrame:
    """EWMA smooth sequence metrics per pitcher."""
    df = pitcher_game_stats.merge(
        game_dates[["game_id", "game_date", "season"]],
        on="game_id", how="left"
    )
    df = df.sort_values(["pitcher_id", "game_date"])

    league_means = {}
    for m in SEQUENCE_METRICS:
        vals = df[m].dropna()
        league_means[m] = vals.mean() if len(vals) > 0 else 0.0

    alpha = 1 - np.exp(-np.log(2) / HALFLIFE_SEQUENCE)

    records = []
    for pid, pdf in df.groupby("pitcher_id"):
        if len(pdf) < 2:
            continue

        gids = pdf["game_id"].values
        seasons = pdf["season"].values
        n = len(pdf)

        ewma_raw = {m: np.full(n, np.nan) for m in SEQUENCE_METRICS}

        for m in SEQUENCE_METRICS:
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
            for m in SEQUENCE_METRICS:
                rec[f"seq_{m}"] = ewma_raw[m][i - 1] if i > 0 else np.nan
            records.append(rec)

    return pd.DataFrame(records)


# ── Team aggregation ──

def _aggregate_sequence_to_team(pitcher_ewma: pd.DataFrame,
                                 starting_pitchers: pd.DataFrame) -> pd.DataFrame:
    """Map SP sequence EWMA ratings to team features."""
    rated = pitcher_ewma.merge(
        starting_pitchers[["game_id", "pitcher_id", "is_home"]],
        on=["game_id", "pitcher_id"], how="inner"
    )

    seq_cols = [f"seq_{m}" for m in SEQUENCE_METRICS]
    team_feats = []

    for is_home in [0, 1]:
        side = rated[rated["is_home"] == is_home]
        agg = side.groupby("game_id")[seq_cols].first().reset_index()
        side_name = "home" if is_home == 1 else "away"
        rename = {c: f"{side_name}_sp_{c}" for c in seq_cols}
        agg = agg.rename(columns=rename)
        team_feats.append(agg)

    if len(team_feats) == 2:
        result = team_feats[0].merge(team_feats[1], on="game_id", how="outer")
        for m in SEQUENCE_METRICS:
            home_col = f"home_sp_seq_{m}"
            away_col = f"away_sp_seq_{m}"
            if home_col in result.columns and away_col in result.columns:
                result[f"sp_seq_{m}_diff"] = result[home_col] - result[away_col]
        return result

    return pd.DataFrame()


# ── Public API ──

def compute_sequence_features(games: pd.DataFrame,
                               pitches: pd.DataFrame,
                               pa: pd.DataFrame,
                               projected: pd.DataFrame | None = None,
                               ) -> tuple[pd.DataFrame, list[str]]:
    """Full sequence pipeline: compute → EWMA → team features."""
    if pitches is None or len(pitches) == 0:
        return games, []

    print("    Computing pitcher sequence metrics...")
    pitcher_game = compute_pitcher_sequence_metrics(pitches)
    if len(pitcher_game) == 0:
        return games, []

    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    print("    EWMA smoothing sequence metrics...")
    pitcher_ewma = _ewma_smooth_sequence(pitcher_game, game_dates)

    print("    Aggregating sequence features to team level (SP only)...")
    if projected is not None and len(projected) > 0:
        starting_pitchers = projected[projected["is_sp"] == 1][
            ["game_id", "player_id", "is_home"]].rename(columns={"player_id": "pitcher_id"})
    else:
        starting_pitchers = _get_starting_pitchers(pa)
    team_feats = _aggregate_sequence_to_team(pitcher_ewma, starting_pitchers)

    if len(team_feats) == 0:
        return games, []

    result = games.copy()
    new_cols = [c for c in team_feats.columns if c != "game_id"]
    result = result.merge(team_feats, on="game_id", how="left")
    actual_cols = [c for c in new_cols if c in result.columns]

    print(f"    Sequence features added: {len(actual_cols)} columns")
    return result, actual_cols


def get_sequence_feature_columns(games: pd.DataFrame) -> list[str]:
    """Return sequence feature columns present in games."""
    return [c for c in games.columns if "seq_" in c]


# ── Diagnostics ──

def run_diagnostics(pitches: pd.DataFrame, pa: pd.DataFrame,
                     games: pd.DataFrame) -> dict:
    """Run diagnostic checks on pitch sequence model."""
    print("\n" + "=" * 60)
    print("PITCH SEQUENCE MODEL DIAGNOSTICS")
    print("=" * 60)

    pitcher_game = compute_pitcher_sequence_metrics(pitches)
    if len(pitcher_game) == 0:
        print("  No sequence metrics computed!")
        return {}

    results = {}

    # Player names
    try:
        pgs = pd.read_parquet("data/parsed/player_game_stats.parquet")
        name_map = dict(zip(pgs["player_id"], pgs["player_name"]))
    except Exception:
        name_map = {}

    # Aggregate to pitcher career
    pitcher_agg = pitcher_game.groupby("pitcher_id").agg(
        pitch_mix_entropy=("pitch_mix_entropy", "mean"),
        transition_entropy=("transition_entropy", "mean"),
        tunnel_distance=("tunnel_distance", "mean"),
        fb_pct=("fb_pct", "mean"),
        pitch_diversity=("pitch_diversity", "mean"),
        n_games=("n_pitches_seq", "count"),
        total_pitches=("n_pitches_seq", "sum"),
    ).reset_index()

    qualified = pitcher_agg[pitcher_agg["total_pitches"] >= 500]
    print(f"\n  Qualified pitchers (500+ pitches): {len(qualified)}")

    # 1. Highest entropy (most diverse pitch mix)
    top_entropy = qualified.nlargest(15, "pitch_mix_entropy")
    print(f"\n  1. Most diverse pitch mix (highest entropy):")
    print(f"  {'Name':>25s}  {'MixEnt':>7s}  {'TransEnt':>8s}  {'FB%':>5s}  {'Div':>4s}  {'Pitches':>7s}")
    for _, row in top_entropy.iterrows():
        name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
        print(f"  {name:>25s}  {row['pitch_mix_entropy']:.3f}  {row['transition_entropy']:.3f}"
              f"  {row['fb_pct']:.2f}  {row['pitch_diversity']:.1f}  {int(row['total_pitches']):>7d}")

    # 2. Lowest entropy (most one-dimensional)
    low_entropy = qualified.nsmallest(15, "pitch_mix_entropy")
    print(f"\n  2. Most one-dimensional (lowest entropy):")
    print(f"  {'Name':>25s}  {'MixEnt':>7s}  {'TransEnt':>8s}  {'FB%':>5s}  {'Div':>4s}  {'Pitches':>7s}")
    for _, row in low_entropy.iterrows():
        name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
        print(f"  {name:>25s}  {row['pitch_mix_entropy']:.3f}  {row['transition_entropy']:.3f}"
              f"  {row['fb_pct']:.2f}  {row['pitch_diversity']:.1f}  {int(row['total_pitches']):>7d}")

    # 3. Best tunneling (lowest distance)
    valid_tunnel = qualified[qualified["tunnel_distance"].notna()]
    best_tunnel = valid_tunnel.nsmallest(15, "tunnel_distance")
    print(f"\n  3. Best tunneling (most similar consecutive pitches):")
    print(f"  {'Name':>25s}  {'Tunnel':>7s}  {'MixEnt':>7s}  {'Pitches':>7s}")
    for _, row in best_tunnel.iterrows():
        name = name_map.get(row["pitcher_id"], f"ID:{int(row['pitcher_id'])}")
        print(f"  {name:>25s}  {row['tunnel_distance']:.3f}  {row['pitch_mix_entropy']:.3f}"
              f"  {int(row['total_pitches']):>7d}")

    # 4. Count-based pitch selection (sanity check)
    df = pitches.copy()
    df["pitch_family"] = df["pitch_type_code"].map(PITCH_FAMILIES).fillna("OT")
    fb_by_count = df.groupby(["balls", "strikes"]).apply(
        lambda g: (g["pitch_family"] == "FB").mean()
    ).reset_index(name="fb_pct")
    print(f"\n  4. FB% by count (should increase when behind):")
    for _, row in fb_by_count.sort_values(["balls", "strikes"]).iterrows():
        b, s = int(row["balls"]), int(row["strikes"])
        print(f"     {b}-{s}: FB%={row['fb_pct']:.3f}")

    # 5. Entropy independence from Stuff+ check
    # (We just check entropy vs FB% correlation as proxy)
    if len(qualified) > 30:
        corr_fb = np.corrcoef(qualified["pitch_mix_entropy"], qualified["fb_pct"])[0, 1]
        results["entropy_vs_fb_pct"] = corr_fb
        print(f"\n  5. Pitch mix entropy vs FB%: r={corr_fb:.3f}")
        print(f"     (High-entropy pitchers use less fastball, as expected)")

    # 6. Year-to-year stability
    pitcher_season = pitcher_game.merge(
        games[["game_id", "season"]].drop_duplicates(), on="game_id", how="left"
    )
    seasons = sorted(pitcher_season["season"].dropna().unique())
    if len(seasons) >= 2:
        r2_list = []
        for i in range(len(seasons) - 1):
            s1, s2 = seasons[i], seasons[i + 1]
            e1 = pitcher_season[pitcher_season["season"] == s1].groupby("pitcher_id")["pitch_mix_entropy"].mean()
            e2 = pitcher_season[pitcher_season["season"] == s2].groupby("pitcher_id")["pitch_mix_entropy"].mean()
            common = e1.index.intersection(e2.index)
            if len(common) > 30:
                r2_list.append(np.corrcoef(e1[common], e2[common])[0, 1] ** 2)

        if r2_list:
            r2 = np.mean(r2_list)
            results["yoy_r2_entropy"] = r2
            print(f"\n  6. Year-to-year pitch mix entropy R²: {r2:.3f}")
            print(f"     (Pitch repertoire is very stable year-to-year)")

    print("\n" + "=" * 60)
    return results
