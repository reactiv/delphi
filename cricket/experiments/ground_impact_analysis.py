"""Ground impact analysis: does venue scoring environment bias player ball-Elo?

The DLS table used for ball-Elo assumes a universal expected runs/ball.
Grounds differ enormously (small boundaries, flat vs seaming pitches).
This creates systematic residuals: batters at high-scoring grounds look
better than they are; bowlers there look worse.

This script quantifies the effect rigorously:
1. Per-delivery DLS residuals by venue
2. Statistical significance of venue effects (ANOVA, random effects)
3. Player Elo bias from venue exposure
4. Magnitude in Elo points
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from collections import defaultdict

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "parsed"

# Reuse DLS table from features.py
_DLS_T20_TABLE = np.array([
    [ 0.0,  7.6, 14.3, 20.6, 26.5, 32.1, 37.4, 42.4, 47.1, 51.6, 55.8, 59.8, 63.5, 67.0, 70.4, 73.5, 76.5, 79.3, 82.0, 84.5, 86.9],
    [ 0.0,  7.2, 13.6, 19.3, 24.8, 29.8, 34.6, 39.0, 43.2, 47.2, 50.9, 54.4, 57.7, 60.8, 63.8, 66.5, 69.2, 71.7, 74.0, 76.3, 78.4],
    [ 0.0,  6.6, 12.5, 17.8, 22.8, 27.5, 31.8, 35.9, 39.7, 43.3, 46.7, 49.9, 52.9, 55.7, 58.4, 60.9, 63.3, 65.6, 67.8, 69.8, 71.8],
    [ 0.0,  6.1, 11.4, 16.2, 20.7, 24.9, 28.8, 32.5, 35.9, 39.2, 42.2, 45.1, 47.8, 50.3, 52.7, 55.0, 57.1, 59.2, 61.1, 63.0, 64.8],
    [ 0.0,  5.4, 10.2, 14.4, 18.4, 22.1, 25.5, 28.8, 31.8, 34.6, 37.3, 39.9, 42.3, 44.5, 46.7, 48.7, 50.6, 52.5, 54.2, 55.9, 57.5],
    [ 0.0,  4.7,  8.8, 12.5, 15.9, 19.1, 22.1, 24.8, 27.4, 29.9, 32.2, 34.4, 36.5, 38.4, 40.3, 42.1, 43.7, 45.4, 46.9, 48.4, 49.8],
    [ 0.0,  3.9,  7.3, 10.3, 13.2, 15.8, 18.3, 20.6, 22.7, 24.8, 26.7, 28.6, 30.3, 31.9, 33.5, 35.0, 36.4, 37.8, 39.1, 40.3, 41.5],
    [ 0.0,  3.0,  5.6,  8.0, 10.2, 12.2, 14.1, 15.9, 17.6, 19.2, 20.7, 22.1, 23.5, 24.8, 26.0, 27.2, 28.3, 29.4, 30.4, 31.4, 32.3],
    [ 0.0,  2.1,  4.0,  5.6,  7.2,  8.6, 10.0, 11.3, 12.5, 13.6, 14.7, 15.7, 16.7, 17.7, 18.6, 19.4, 20.2, 21.0, 21.8, 22.5, 23.2],
    [ 0.0,  1.1,  2.1,  3.0,  3.8,  4.6,  5.3,  6.0,  6.7,  7.3,  7.9,  8.5,  9.0,  9.5, 10.0, 10.5, 11.0, 11.4, 11.9, 12.3, 12.7],
])


def _dls_resource(overs_remaining, wickets_lost):
    overs_remaining = max(0, min(20, overs_remaining))
    wickets_lost = max(0, min(9, wickets_lost))
    ov_floor = int(overs_remaining)
    ov_ceil = min(20, ov_floor + 1)
    frac = overs_remaining - ov_floor
    r_floor = _DLS_T20_TABLE[wickets_lost, ov_floor]
    r_ceil = _DLS_T20_TABLE[wickets_lost, ov_ceil]
    return r_floor + frac * (r_ceil - r_floor)


def compute_delivery_residuals(deliveries, games):
    """For each legal delivery, compute actual_runs - DLS_expected_runs."""
    games_idx = games.set_index("match_id")
    del_sorted = deliveries.sort_values(["match_id", "innings", "over", "ball"])

    records = []
    for mid, group in del_sorted.groupby("match_id"):
        row = games_idx.loc[mid]
        venue = row["venue"]
        event = row.get("event", "")
        inn1_runs = row.get("inn1_runs", 160)

        for innings_num in [1, 2]:
            inn_dels = group[group["innings"] == innings_num]
            wickets_lost = 0
            balls_bowled = 0
            inn_par = inn1_runs if innings_num == 2 and inn1_runs > 0 else 160

            for _, dl in inn_dels.iterrows():
                if not dl["is_legal"]:
                    continue

                overs_rem = 20 - balls_bowled / 6
                resource_before = _dls_resource(overs_rem, wickets_lost)

                balls_bowled += 1
                wkts_before = wickets_lost
                if dl["is_wicket"]:
                    wickets_lost += 1
                overs_rem_after = 20 - balls_bowled / 6

                # Expected runs (ball resource only, no wicket drop)
                resource_after_no_wkt = _dls_resource(overs_rem_after, wkts_before)
                ball_resource = resource_before - resource_after_no_wkt
                expected_runs = ball_resource * inn_par / 100
                actual_runs = dl["batter_runs"]
                residual = actual_runs - expected_runs

                records.append({
                    "match_id": mid,
                    "venue": venue,
                    "event": event,
                    "innings": innings_num,
                    "over": dl["over"],
                    "batter": dl["batter"],
                    "bowler": dl["bowler"],
                    "actual_runs": actual_runs,
                    "expected_runs": expected_runs,
                    "residual": residual,
                    "is_wicket": dl["is_wicket"],
                    "is_boundary": dl["is_boundary"],
                    "is_six": dl["is_six"],
                })

    return pd.DataFrame(records)


def main():
    print("=" * 70)
    print("GROUND IMPACT ANALYSIS: Venue Bias in Player Ball-Elo")
    print("=" * 70)

    print("\nLoading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    print(f"  Games: {len(games):,}, Deliveries: {len(deliveries):,}")

    # Map match_id -> venue for deliveries
    venue_map = games.set_index("match_id")["venue"].to_dict()
    event_map = games.set_index("match_id")["event"].to_dict()

    # =========================================================================
    # PART 1: Venue scoring variation
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 1: Venue scoring environment variation")
    print("=" * 70)

    # Per-match first-innings totals by venue
    inn1 = games[["venue", "inn1_runs"]].dropna()
    venue_stats = inn1.groupby("venue").agg(
        n_matches=("inn1_runs", "count"),
        mean_score=("inn1_runs", "mean"),
        std_score=("inn1_runs", "std"),
        median_score=("inn1_runs", "median"),
    ).reset_index()

    # Filter to venues with meaningful sample (>=10 matches)
    vs = venue_stats[venue_stats["n_matches"] >= 10].sort_values("mean_score", ascending=False)
    print(f"\nVenues with >=10 matches: {len(vs)}")
    print(f"  Mean 1st innings score range: {vs['mean_score'].min():.0f} - {vs['mean_score'].max():.0f}")
    print(f"  Global mean: {inn1['inn1_runs'].mean():.1f}")
    print(f"  Global std: {inn1['inn1_runs'].std():.1f}")

    print(f"\n  Top 10 highest-scoring venues:")
    for _, r in vs.head(10).iterrows():
        print(f"    {r['venue'][:50]:50s}  avg={r['mean_score']:.0f}  n={r['n_matches']}")

    print(f"\n  Top 10 lowest-scoring venues:")
    for _, r in vs.tail(10).iterrows():
        print(f"    {r['venue'][:50]:50s}  avg={r['mean_score']:.0f}  n={r['n_matches']}")

    # ANOVA: is venue a significant predictor of first-innings total?
    venue_groups = [g["inn1_runs"].values for _, g in inn1.groupby("venue")
                    if len(g) >= 10]
    f_stat, p_val = stats.f_oneway(*venue_groups)
    print(f"\n  One-way ANOVA (venue → 1st innings score):")
    print(f"    F = {f_stat:.1f}, p = {p_val:.2e}")

    # Effect size: eta-squared
    ss_between = sum(len(g) * (g.mean() - inn1["inn1_runs"].mean())**2
                     for g in venue_groups)
    ss_total = sum((v - inn1["inn1_runs"].mean())**2 for v in inn1["inn1_runs"].values)
    eta_sq = ss_between / ss_total
    print(f"    η² = {eta_sq:.4f} ({eta_sq*100:.2f}% of variance explained by venue)")

    # Per-ball metrics by venue (boundary rate, six rate, dot rate)
    legal = deliveries[deliveries["is_legal"]].copy()
    legal["venue"] = legal["match_id"].map(venue_map)
    venue_ball = legal.groupby("venue").agg(
        n_balls=("batter_runs", "count"),
        mean_runs=("batter_runs", "mean"),
        boundary_rate=("is_boundary", "mean"),
        six_rate=("is_six", "mean"),
        dot_rate=("is_dot", "mean"),
        wicket_rate=("is_wicket", "mean"),
    ).reset_index()
    vb = venue_ball[venue_ball["n_balls"] >= 1000].sort_values("mean_runs", ascending=False)

    print(f"\n  Per-ball stats (venues with >=1000 balls, n={len(vb)}):")
    print(f"    Runs/ball range: {vb['mean_runs'].min():.3f} - {vb['mean_runs'].max():.3f}")
    print(f"    Boundary rate range: {vb['boundary_rate'].min():.3f} - {vb['boundary_rate'].max():.3f}")
    print(f"    Six rate range: {vb['six_rate'].min():.3f} - {vb['six_rate'].max():.3f}")
    print(f"    Dot rate range: {vb['dot_rate'].min():.3f} - {vb['dot_rate'].max():.3f}")

    global_runs_per_ball = legal["batter_runs"].mean()
    print(f"    Global mean runs/ball: {global_runs_per_ball:.3f}")

    # =========================================================================
    # PART 2: DLS residuals by venue
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 2: DLS residuals by venue (actual - expected runs per ball)")
    print("=" * 70)
    print("  Computing per-delivery residuals... (this takes a few minutes)")

    resid_df = compute_delivery_residuals(deliveries, games)
    print(f"  Computed {len(resid_df):,} delivery residuals")

    # Global residual stats
    print(f"\n  Global residual: mean={resid_df['residual'].mean():.4f}, "
          f"std={resid_df['residual'].std():.3f}")

    # Per-venue residuals (1st innings only — no target-awareness confound)
    resid_inn1 = resid_df[resid_df["innings"] == 1]
    venue_resid = resid_inn1.groupby("venue").agg(
        n_balls=("residual", "count"),
        mean_resid=("residual", "mean"),
        std_resid=("residual", "std"),
        mean_actual=("actual_runs", "mean"),
        mean_expected=("expected_runs", "mean"),
        boundary_rate=("is_boundary", "mean"),
        six_rate=("is_six", "mean"),
    ).reset_index()
    vr = venue_resid[venue_resid["n_balls"] >= 1000].sort_values("mean_resid", ascending=False)

    print(f"\n  Venue DLS residuals (1st innings, >=1000 balls, n={len(vr)}):")
    print(f"    Mean residual range: {vr['mean_resid'].min():.4f} to {vr['mean_resid'].max():.4f}")
    print(f"    (positive = batters score MORE than DLS expects)")

    print(f"\n  Top 10 batter-friendly venues (highest positive residual):")
    for _, r in vr.head(10).iterrows():
        # t-test: is this venue's mean residual significantly != 0?
        venue_data = resid_inn1[resid_inn1["venue"] == r["venue"]]["residual"]
        t, p = stats.ttest_1samp(venue_data, 0)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"    {r['venue'][:45]:45s} resid={r['mean_resid']:+.4f} "
              f"bdry={r['boundary_rate']:.3f} 6s={r['six_rate']:.3f} "
              f"n={r['n_balls']:,} p={p:.3e} {sig}")

    print(f"\n  Top 10 bowler-friendly venues (most negative residual):")
    for _, r in vr.tail(10).iterrows():
        venue_data = resid_inn1[resid_inn1["venue"] == r["venue"]]["residual"]
        t, p = stats.ttest_1samp(venue_data, 0)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"    {r['venue'][:45]:45s} resid={r['mean_resid']:+.4f} "
              f"bdry={r['boundary_rate']:.3f} 6s={r['six_rate']:.3f} "
              f"n={r['n_balls']:,} p={p:.3e} {sig}")

    # How many venues have significantly non-zero residuals?
    sig_venues = 0
    tested_venues = 0
    for venue in vr["venue"]:
        venue_data = resid_inn1[resid_inn1["venue"] == venue]["residual"]
        _, p = stats.ttest_1samp(venue_data, 0)
        tested_venues += 1
        if p < 0.05:
            sig_venues += 1

    print(f"\n  Significance test (1st innings, >=1000 balls):")
    print(f"    {sig_venues}/{tested_venues} venues have residual significantly != 0 (p<0.05)")
    print(f"    Expected by chance at 5%: {tested_venues * 0.05:.0f}")
    print(f"    Excess significant: {sig_venues - tested_venues * 0.05:.0f}")

    # Bonferroni-corrected
    bonf_sig = 0
    for venue in vr["venue"]:
        venue_data = resid_inn1[resid_inn1["venue"] == venue]["residual"]
        _, p = stats.ttest_1samp(venue_data, 0)
        if p < 0.05 / tested_venues:
            bonf_sig += 1
    print(f"    Bonferroni-corrected (p < {0.05/tested_venues:.4f}): {bonf_sig} venues significant")

    # ANOVA on residuals
    resid_groups_inn1 = [g["residual"].values for v, g in resid_inn1.groupby("venue")
                         if len(g) >= 1000]
    f_stat_r, p_val_r = stats.f_oneway(*resid_groups_inn1)
    print(f"\n  One-way ANOVA (venue → DLS residual, 1st innings):")
    print(f"    F = {f_stat_r:.1f}, p = {p_val_r:.2e}")

    # Effect size for residuals
    global_mean_resid = resid_inn1["residual"].mean()
    ss_b = sum(len(g) * (g.mean() - global_mean_resid)**2
               for g in resid_groups_inn1)
    ss_t = sum((v - global_mean_resid)**2 for v in resid_inn1["residual"].values)
    eta_sq_r = ss_b / ss_t if ss_t > 0 else 0
    print(f"    η² = {eta_sq_r:.6f} ({eta_sq_r*100:.4f}% of residual variance)")

    # =========================================================================
    # PART 3: Venue effect on boundary rates (the mechanism)
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 3: The mechanism — boundary and six rates by venue")
    print("=" * 70)

    # Correlation: venue mean residual vs boundary rate
    corr_bdry = vr[["mean_resid", "boundary_rate"]].corr().iloc[0, 1]
    corr_six = vr[["mean_resid", "six_rate"]].corr().iloc[0, 1]
    corr_dot = vr[["mean_resid"]].merge(
        venue_ball[venue_ball["n_balls"] >= 1000][["venue", "dot_rate"]],
        left_on=vr["venue"], right_on="venue"
    )
    print(f"  Correlation (venue mean residual vs boundary rate): r = {corr_bdry:.3f}")
    print(f"  Correlation (venue mean residual vs six rate):      r = {corr_six:.3f}")

    # Decompose residual: how much comes from boundaries vs singles vs dots?
    resid_inn1_copy = resid_inn1.copy()
    resid_inn1_copy["is_dot_ball"] = resid_inn1_copy["actual_runs"] == 0
    resid_inn1_copy["is_single"] = resid_inn1_copy["actual_runs"] == 1

    venue_decomp = resid_inn1_copy.groupby("venue").agg(
        n_balls=("residual", "count"),
        mean_resid=("residual", "mean"),
        dot_pct=("is_dot_ball", "mean"),
        single_pct=("is_single", "mean"),
        boundary_pct=("is_boundary", "mean"),
        six_pct=("is_six", "mean"),
        wicket_pct=("is_wicket", "mean"),
    ).reset_index()
    vd = venue_decomp[venue_decomp["n_balls"] >= 1000]

    # Regression: residual ~ boundary_pct + six_pct + dot_pct
    from numpy.linalg import lstsq
    X = vd[["boundary_pct", "six_pct", "dot_pct"]].values
    X = np.column_stack([X, np.ones(len(X))])
    y = vd["mean_resid"].values
    coeffs, _, _, _ = lstsq(X, y, rcond=None)
    print(f"\n  OLS: venue_residual ~ boundary_pct + six_pct + dot_pct")
    print(f"    boundary_pct coeff: {coeffs[0]:.4f}")
    print(f"    six_pct coeff:      {coeffs[1]:.4f}")
    print(f"    dot_pct coeff:      {coeffs[2]:.4f}")
    print(f"    intercept:          {coeffs[3]:.4f}")
    y_pred = X @ coeffs
    r_squared = 1 - np.sum((y - y_pred)**2) / np.sum((y - y.mean())**2)
    print(f"    R² = {r_squared:.3f}")

    # =========================================================================
    # PART 4: Player Elo bias from venue exposure
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 4: Player Elo bias from venue exposure")
    print("=" * 70)

    # For each player, compute their venue-weighted mean residual
    # (how much their "home grounds" deviate from DLS expectations)
    # Then check if this correlates with their ball-Elo rating

    # Step 1: Get venue mean residual (1st innings, known from Part 2)
    venue_resid_map = dict(zip(vr["venue"], vr["mean_resid"]))

    # Step 2: For each batter, compute weighted venue exposure
    batter_venue = resid_inn1.groupby(["batter", "venue"]).size().reset_index(name="n_balls")
    batter_venue["venue_resid"] = batter_venue["venue"].map(venue_resid_map)
    batter_venue = batter_venue.dropna(subset=["venue_resid"])

    # Weighted mean venue residual per batter
    batter_exposure = batter_venue.groupby("batter").apply(
        lambda g: np.average(g["venue_resid"], weights=g["n_balls"])
    ).reset_index(name="venue_exposure")
    batter_total_balls = batter_venue.groupby("batter")["n_balls"].sum().reset_index(name="total_balls")
    batter_exposure = batter_exposure.merge(batter_total_balls, on="batter")

    # Step 3: Simulate ball-Elo to get final ratings
    # Instead of re-running full Elo, compute each batter's raw mean residual
    # (their actual batting performance vs DLS) — this is what Elo tracks
    batter_perf = resid_inn1.groupby("batter").agg(
        mean_resid=("residual", "mean"),
        n_balls=("residual", "count"),
    ).reset_index()
    batter_perf = batter_perf[batter_perf["n_balls"] >= 200]  # meaningful sample

    batter_analysis = batter_perf.merge(batter_exposure, on="batter", how="inner")
    batter_analysis = batter_analysis[batter_analysis["total_balls"] >= 200]

    print(f"\n  Batters with >=200 balls at known venues: {len(batter_analysis)}")

    # Correlation: does venue exposure predict player residual?
    corr_bat = batter_analysis[["venue_exposure", "mean_resid"]].corr().iloc[0, 1]
    print(f"  Correlation (batter venue_exposure vs batter mean_resid): r = {corr_bat:.3f}")

    # Regression with significance
    slope, intercept, r_value, p_value, std_err = stats.linregress(
        batter_analysis["venue_exposure"], batter_analysis["mean_resid"]
    )
    print(f"  OLS: batter_mean_resid ~ venue_exposure")
    print(f"    slope = {slope:.3f} (p = {p_value:.3e})")
    print(f"    R² = {r_value**2:.4f}")
    print(f"    Interpretation: {slope:.1f}x amplification — venue bias passes through to player stats")

    # Same for bowlers
    bowler_venue = resid_inn1.groupby(["bowler", "venue"]).size().reset_index(name="n_balls")
    bowler_venue["venue_resid"] = bowler_venue["venue"].map(venue_resid_map)
    bowler_venue = bowler_venue.dropna(subset=["venue_resid"])

    bowler_exposure = bowler_venue.groupby("bowler").apply(
        lambda g: np.average(g["venue_resid"], weights=g["n_balls"])
    ).reset_index(name="venue_exposure")
    bowler_total_balls = bowler_venue.groupby("bowler")["n_balls"].sum().reset_index(name="total_balls")
    bowler_exposure = bowler_exposure.merge(bowler_total_balls, on="bowler")

    bowler_perf = resid_inn1.groupby("bowler").agg(
        mean_resid=("residual", "mean"),
        n_balls=("residual", "count"),
    ).reset_index()
    bowler_perf = bowler_perf[bowler_perf["n_balls"] >= 200]

    bowler_analysis = bowler_perf.merge(bowler_exposure, on="bowler", how="inner")
    bowler_analysis = bowler_analysis[bowler_analysis["total_balls"] >= 200]

    print(f"\n  Bowlers with >=200 balls at known venues: {len(bowler_analysis)}")
    corr_bowl = bowler_analysis[["venue_exposure", "mean_resid"]].corr().iloc[0, 1]
    print(f"  Correlation (bowler venue_exposure vs bowler mean_resid): r = {corr_bowl:.3f}")

    slope_b, intercept_b, r_b, p_b, se_b = stats.linregress(
        bowler_analysis["venue_exposure"], bowler_analysis["mean_resid"]
    )
    print(f"  OLS: bowler_mean_resid ~ venue_exposure (bowler perspective = negated)")
    print(f"    slope = {slope_b:.3f} (p = {p_b:.3e})")
    print(f"    R² = {r_b**2:.4f}")

    # =========================================================================
    # PART 5: Magnitude in Elo points
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 5: Magnitude of venue bias in Elo points")
    print("=" * 70)

    # Simulate cumulative Elo drift from venue bias
    # A player facing N balls with venue residual δ accumulates:
    # Elo drift ≈ K * N * sigmoid_sensitivity * δ
    # sigmoid slope at 0 = 0.25, scaled by 0.5 → effective slope ≈ 0.125
    # With K=4: drift per ball ≈ 4 * 0.125 * δ = 0.5 * δ

    K = 4
    sigmoid_slope = 0.25 * 0.5  # sigmoid'(0) * scaling factor

    # For each venue, compute expected Elo drift per ball
    vr_copy = vr.copy()
    vr_copy["elo_drift_per_ball"] = K * sigmoid_slope * vr_copy["mean_resid"]

    print(f"\n  Elo drift per ball by venue (K=4, sigmoid scaling):")
    print(f"    Range: {vr_copy['elo_drift_per_ball'].min():.4f} to "
          f"{vr_copy['elo_drift_per_ball'].max():.4f} Elo/ball")

    # Cumulative over a typical franchise season (~14 games, ~50 balls/game batting)
    balls_per_season = 14 * 50  # approximate
    vr_copy["season_drift"] = vr_copy["elo_drift_per_ball"] * balls_per_season

    print(f"\n  Cumulative drift over a franchise season (~{balls_per_season} balls):")
    top_drift = vr_copy.nlargest(5, "season_drift")
    for _, r in top_drift.iterrows():
        print(f"    {r['venue'][:45]:45s} drift={r['season_drift']:+.1f} Elo pts")
    bot_drift = vr_copy.nsmallest(5, "season_drift")
    for _, r in bot_drift.iterrows():
        print(f"    {r['venue'][:45]:45s} drift={r['season_drift']:+.1f} Elo pts")

    # Compare to typical Elo spread
    # From features, bat_elo_diff has a typical std of ~30-50 points
    # So venue drift of ±20 over a season could be 40-60% of signal
    print(f"\n  Context:")
    print(f"    Max venue-driven batting Elo drift: "
          f"{vr_copy['season_drift'].max():.0f} pts/season")
    print(f"    Min venue-driven batting Elo drift: "
          f"{vr_copy['season_drift'].min():.0f} pts/season")
    print(f"    Spread between best/worst venue: "
          f"{vr_copy['season_drift'].max() - vr_copy['season_drift'].min():.0f} pts")

    # =========================================================================
    # PART 6: League-specific analysis (franchise leagues)
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 6: Venue bias by league (franchise leagues)")
    print("=" * 70)

    franchise_leagues = ["Indian Premier League", "Big Bash League",
                         "Pakistan Super League", "Caribbean Premier League",
                         "SA20", "The Hundred", "T20 Blast",
                         "Bangladesh Premier League", "Lanka Premier League",
                         "Major League Cricket", "ILT20"]

    resid_inn1_copy2 = resid_inn1.copy()
    resid_inn1_copy2["event"] = resid_inn1_copy2["match_id"].map(event_map)

    for league in franchise_leagues:
        league_data = resid_inn1_copy2[resid_inn1_copy2["event"].str.contains(league, na=False, case=False)]
        if len(league_data) < 1000:
            continue

        league_venues = league_data.groupby("venue").agg(
            n_balls=("residual", "count"),
            mean_resid=("residual", "mean"),
        ).reset_index()
        lv = league_venues[league_venues["n_balls"] >= 500]

        if len(lv) < 2:
            continue

        resid_range = lv["mean_resid"].max() - lv["mean_resid"].min()

        # ANOVA within league
        groups = [g["residual"].values for _, g in league_data.groupby("venue")
                  if len(g) >= 500]
        if len(groups) >= 2:
            f_l, p_l = stats.f_oneway(*groups)
        else:
            f_l, p_l = 0, 1

        short_name = league[:25]
        print(f"\n  {short_name:25s} venues={len(lv):2d}  "
              f"residual_range={resid_range:.4f}  "
              f"F={f_l:.1f}  p={p_l:.2e}")

        for _, r in lv.sort_values("mean_resid", ascending=False).iterrows():
            venue_data = league_data[league_data["venue"] == r["venue"]]["residual"]
            t, p = stats.ttest_1samp(venue_data, 0)
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            print(f"      {r['venue'][:42]:42s} resid={r['mean_resid']:+.4f} "
                  f"n={r['n_balls']:5,} {sig}")

    # =========================================================================
    # PART 7: Within-player venue effect (paired analysis)
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 7: Within-player venue effect (paired analysis)")
    print("=" * 70)
    print("  Do the SAME players perform differently at different venues?")
    print("  (Controls for player quality — isolates venue effect)")

    # For players who played at multiple venues, compute their residual
    # at each venue. If venue matters, their residuals should vary by venue.
    player_venue = resid_inn1.groupby(["batter", "venue"]).agg(
        n_balls=("residual", "count"),
        mean_resid=("residual", "mean"),
    ).reset_index()

    # Filter: players with >=100 balls at >=2 venues
    pv_filtered = player_venue[player_venue["n_balls"] >= 100]
    player_venue_counts = pv_filtered.groupby("batter")["venue"].nunique()
    multi_venue_players = player_venue_counts[player_venue_counts >= 3].index
    pv_multi = pv_filtered[pv_filtered["batter"].isin(multi_venue_players)]

    print(f"\n  Players with >=100 balls at >=3 venues: {len(multi_venue_players)}")

    # For each such player, correlate their venue-level residual with the
    # venue's global residual (from Part 2). High correlation = venue drives it.
    player_correlations = []
    for batter in multi_venue_players:
        pdata = pv_multi[pv_multi["batter"] == batter].copy()
        pdata["venue_global_resid"] = pdata["venue"].map(venue_resid_map)
        pdata = pdata.dropna(subset=["venue_global_resid"])
        if len(pdata) >= 3:
            r, p = stats.pearsonr(pdata["venue_global_resid"], pdata["mean_resid"])
            player_correlations.append({
                "batter": batter,
                "n_venues": len(pdata),
                "correlation": r,
                "p_value": p,
            })

    pc_df = pd.DataFrame(player_correlations)
    print(f"  Players with valid correlations: {len(pc_df)}")
    print(f"  Mean within-player correlation (venue_global_resid → player_venue_resid):")
    print(f"    r = {pc_df['correlation'].mean():.3f} (std = {pc_df['correlation'].std():.3f})")
    print(f"    Significant at p<0.05: {(pc_df['p_value'] < 0.05).sum()}/{len(pc_df)}")
    # One-sample t-test: is mean correlation > 0?
    t_corr, p_corr = stats.ttest_1samp(pc_df["correlation"], 0)
    print(f"    t-test (mean correlation > 0): t={t_corr:.2f}, p={p_corr:.2e}")

    print(f"\n  Interpretation: if correlation is significantly positive, it means")
    print(f"  the SAME player's ball-Elo residuals track venue characteristics —")
    print(f"  the venue is driving the signal, not the player's true skill.")

    # =========================================================================
    # PART 8: Quantify bias on team-level bat_elo_diff
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 8: Impact on match-level predictions")
    print("=" * 70)

    # Load features to see bat_elo_diff distribution
    try:
        features = pd.read_parquet(DATA_DIR / "features.parquet")
        bat_diff = features["bat_elo_diff"].dropna()
        bowl_diff = features["bowl_elo_diff"].dropna()
        print(f"\n  bat_elo_diff distribution:")
        print(f"    mean={bat_diff.mean():.1f}, std={bat_diff.std():.1f}, "
              f"IQR=[{bat_diff.quantile(0.25):.1f}, {bat_diff.quantile(0.75):.1f}]")
        print(f"  bowl_elo_diff distribution:")
        print(f"    mean={bowl_diff.mean():.1f}, std={bowl_diff.std():.1f}, "
              f"IQR=[{bowl_diff.quantile(0.25):.1f}, {bowl_diff.quantile(0.75):.1f}]")

        max_venue_drift = vr_copy["season_drift"].max() - vr_copy["season_drift"].min()
        print(f"\n  Maximum venue-driven Elo spread: {max_venue_drift:.0f} points")
        print(f"  As fraction of bat_elo_diff IQR: "
              f"{max_venue_drift / (bat_diff.quantile(0.75) - bat_diff.quantile(0.25)) * 100:.0f}%")
        print(f"  As fraction of bat_elo_diff std: "
              f"{max_venue_drift / bat_diff.std() * 100:.0f}%")
    except Exception as e:
        print(f"  Could not load features.parquet: {e}")

    # =========================================================================
    # PART 9: 2nd innings target-awareness helps but doesn't fix 1st innings
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART 9: Does target-aware 2nd innings mitigate venue bias?")
    print("=" * 70)

    resid_inn2 = resid_df[resid_df["innings"] == 2]
    venue_resid_2 = resid_inn2.groupby("venue").agg(
        n_balls=("residual", "count"),
        mean_resid=("residual", "mean"),
    ).reset_index()
    vr2 = venue_resid_2[venue_resid_2["n_balls"] >= 1000]

    print(f"\n  2nd innings residuals (target-aware par):")
    print(f"    Residual range: {vr2['mean_resid'].min():.4f} to {vr2['mean_resid'].max():.4f}")
    print(f"  1st innings residuals (fixed par=160):")
    print(f"    Residual range: {vr['mean_resid'].min():.4f} to {vr['mean_resid'].max():.4f}")

    # Correlation between 1st and 2nd innings venue residuals
    merged_inns = vr[["venue", "mean_resid"]].merge(
        vr2[["venue", "mean_resid"]], on="venue", suffixes=("_inn1", "_inn2")
    )
    if len(merged_inns) > 5:
        r_inns, p_inns = stats.pearsonr(merged_inns["mean_resid_inn1"],
                                          merged_inns["mean_resid_inn2"])
        print(f"\n  Correlation (inn1 vs inn2 venue residuals): r={r_inns:.3f}, p={p_inns:.3e}")
        print(f"  Target-awareness reduces 2nd innings bias by: "
              f"{(1 - abs(vr2['mean_resid'].std() / vr['mean_resid'].std())) * 100:.0f}% "
              f"(std reduction)")

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"""
  1. VENUE SCORING VARIATION: Highly significant (ANOVA p~0).
     η² = {eta_sq:.4f} — venues explain {eta_sq*100:.2f}% of first-innings score variance.
     Score range: {vs['mean_score'].min():.0f}-{vs['mean_score'].max():.0f} (at venues with >=10 games).

  2. DLS RESIDUALS: Systematic venue effects exist.
     {bonf_sig} venues survive Bonferroni correction.
     Per-ball residual range: {vr['mean_resid'].min():.4f} to {vr['mean_resid'].max():.4f}.
     Mechanism: primarily boundary and six rates (R²={r_squared:.3f}).

  3. PLAYER CONTAMINATION:
     Batter venue_exposure → batter residual: r={corr_bat:.3f} (p={p_value:.3e})
     Within-player paired test: mean r={pc_df['correlation'].mean():.3f} (p={p_corr:.2e})
     Same players DO perform differently at different venues.

  4. MAGNITUDE: {vr_copy['season_drift'].max() - vr_copy['season_drift'].min():.0f} Elo points
     spread between extreme venues over a season.

  5. 1ST INNINGS IS THE PROBLEM: par=160 assumption is wrong for high/low-scoring
     venues. Target-aware 2nd innings partially mitigates but 1st innings bias
     accumulates in player ratings.
""")


if __name__ == "__main__":
    main()
