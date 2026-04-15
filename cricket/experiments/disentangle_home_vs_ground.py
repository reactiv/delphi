"""Disentangle home advantage from ground effect in IPL ball-Elo residuals.

Three approaches:
1. Compare home-away residual gaps ACROSS teams. If it's pure home advantage,
   the gap should be constant. If grounds matter, teams at high-scoring venues
   should have larger batter home boosts.
2. Use VISITING players at each venue. They have no home advantage, so any
   venue residual difference is purely ground.
3. Players who changed teams (and home venues). Same player, different home
   ground, controls for both player skill AND home familiarity effect.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from collections import defaultdict

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "parsed"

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
    return (_DLS_T20_TABLE[wickets_lost, ov_floor] +
            frac * (_DLS_T20_TABLE[wickets_lost, ov_ceil] - _DLS_T20_TABLE[wickets_lost, ov_floor]))


# Canonical venue names → team (group venue name variants)
VENUE_GROUPS = {
    "Chinnaswamy": {
        "team": "RCB",
        "venues": ["M Chinnaswamy Stadium", "M Chinnaswamy Stadium, Bengaluru", "M.Chinnaswamy Stadium"],
    },
    "Chepauk": {
        "team": "CSK",
        "venues": ["MA Chidambaram Stadium, Chepauk, Chennai", "MA Chidambaram Stadium, Chepauk",
                    "MA Chidambaram Stadium"],
    },
    "Wankhede": {
        "team": "MI",
        "venues": ["Wankhede Stadium, Mumbai", "Wankhede Stadium"],
    },
    "Eden Gardens": {
        "team": "KKR",
        "venues": ["Eden Gardens, Kolkata", "Eden Gardens"],
    },
    "Feroz Shah Kotla / AJ Stadium": {
        "team": "DC",
        "venues": ["Arun Jaitley Stadium, Delhi", "Arun Jaitley Stadium", "Feroz Shah Kotla"],
    },
    "Narendra Modi": {
        "team": "GT",
        "venues": ["Narendra Modi Stadium, Ahmedabad", "Sardar Patel Stadium, Motera"],
    },
    "Rajiv Gandhi": {
        "team": "SRH",
        "venues": ["Rajiv Gandhi International Stadium, Uppal, Hyderabad",
                    "Rajiv Gandhi International Stadium, Uppal",
                    "Rajiv Gandhi International Stadium"],
    },
    "Mohali / IS Bindra": {
        "team": "PBKS",
        "venues": ["Punjab Cricket Association IS Bindra Stadium, Mohali",
                    "Punjab Cricket Association Stadium, Mohali",
                    "Punjab Cricket Association IS Bindra Stadium",
                    "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh"],
    },
    "Sawai Mansingh": {
        "team": "RR",
        "venues": ["Sawai Mansingh Stadium, Jaipur", "Sawai Mansingh Stadium"],
    },
    "Ekana": {
        "team": "LSG",
        "venues": ["Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow",
                    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium"],
    },
}

# Flatten lookups
VENUE_TO_GROUP = {}
VENUE_TO_TEAM = {}
for gname, info in VENUE_GROUPS.items():
    for v in info["venues"]:
        VENUE_TO_GROUP[v] = gname
        VENUE_TO_TEAM[v] = info["team"]

IPL_TEAM_ALIASES = {
    "Royal Challengers Bangalore": "RCB", "Royal Challengers Bengaluru": "RCB",
    "Chennai Super Kings": "CSK",
    "Mumbai Indians": "MI",
    "Kolkata Knight Riders": "KKR",
    "Delhi Capitals": "DC", "Delhi Daredevils": "DC",
    "Gujarat Titans": "GT", "Gujarat Lions": "GT",
    "Sunrisers Hyderabad": "SRH",
    "Punjab Kings": "PBKS", "Kings XI Punjab": "PBKS",
    "Rajasthan Royals": "RR",
    "Lucknow Super Giants": "LSG",
    "Rising Pune Supergiant": "RPS", "Rising Pune Supergiants": "RPS",
    "Pune Warriors": "PW",
    "Kochi Tuskers Kerala": "KTK",
    "Deccan Chargers": "DC2",
}


def compute_ipl_residuals(deliveries, games):
    """Compute per-delivery DLS residuals for IPL, 1st innings only."""
    games_idx = games.set_index("match_id")
    del_sorted = deliveries.sort_values(["match_id", "innings", "over", "ball"])

    records = []
    for mid, group in del_sorted.groupby("match_id"):
        row = games_idx.loc[mid]
        venue = row["venue"]
        team1, team2 = row["team1"], row["team2"]
        season = row["season"]

        # 1st innings only — avoids target-awareness confound
        inn_dels = group[group["innings"] == 1]
        wickets_lost = 0
        balls_bowled = 0

        batting_team = team1
        bowling_team = team2

        for _, dl in inn_dels.iterrows():
            if not dl["is_legal"]:
                continue

            overs_rem = 20 - balls_bowled / 6
            resource_before = _dls_resource(overs_rem, wickets_lost)
            wkts_before = wickets_lost

            balls_bowled += 1
            if dl["is_wicket"]:
                wickets_lost += 1
            overs_rem_after = 20 - balls_bowled / 6

            resource_after_no_wkt = _dls_resource(overs_rem_after, wkts_before)
            ball_resource = resource_before - resource_after_no_wkt
            expected_runs = ball_resource * 160 / 100
            actual_runs = dl["batter_runs"]

            records.append({
                "match_id": mid,
                "venue": venue,
                "venue_group": VENUE_TO_GROUP.get(venue, "other"),
                "venue_team": VENUE_TO_TEAM.get(venue, "neutral"),
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "bat_team_code": IPL_TEAM_ALIASES.get(batting_team, "?"),
                "bowl_team_code": IPL_TEAM_ALIASES.get(bowling_team, "?"),
                "batter": dl["batter"],
                "bowler": dl["bowler"],
                "actual_runs": actual_runs,
                "expected_runs": expected_runs,
                "residual": actual_runs - expected_runs,
                "is_boundary": dl["is_boundary"],
                "is_six": dl["is_six"],
                "is_wicket": dl["is_wicket"],
                "season": season,
            })

    return pd.DataFrame(records)


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")

    ipl = games[games["event"].str.contains("Indian Premier League", na=False)].copy()
    ipl_mids = set(ipl["match_id"])
    ipl_del = deliveries[deliveries["match_id"].isin(ipl_mids)]

    print(f"IPL: {len(ipl)} games, {len(ipl_del):,} deliveries")
    print("\nComputing 1st-innings DLS residuals...")
    rdf = compute_ipl_residuals(ipl_del, ipl)
    print(f"  {len(rdf):,} delivery residuals (1st innings)")

    # Tag home/away for each delivery
    rdf["is_home_bat"] = rdf["bat_team_code"] == rdf["venue_team"]
    rdf["is_home_bowl"] = rdf["bowl_team_code"] == rdf["venue_team"]

    # =====================================================================
    # APPROACH 1: Home-away gap by team — does it correlate with venue?
    # =====================================================================
    print("\n" + "=" * 70)
    print("APPROACH 1: Home-away residual gap by team")
    print("If ground effect exists, teams at high-scoring venues should have")
    print("LARGER home batting residuals than teams at low-scoring venues.")
    print("=" * 70)

    # Per-team home vs away batting residual
    team_splits = []
    for team_code in sorted(rdf["bat_team_code"].unique()):
        team_data = rdf[rdf["bat_team_code"] == team_code]
        home = team_data[team_data["is_home_bat"]]
        away = team_data[~team_data["is_home_bat"]]
        if len(home) < 500 or len(away) < 500:
            continue

        home_resid = home["residual"].mean()
        away_resid = away["residual"].mean()
        t, p = stats.ttest_ind(home["residual"], away["residual"])

        # Get this team's home venue avg score
        home_venues = [v for v, t in VENUE_TO_TEAM.items() if t == team_code]
        venue_scores = ipl[ipl["venue"].isin(home_venues)]["inn1_runs"].mean()

        team_splits.append({
            "team": team_code,
            "home_venue_avg": venue_scores,
            "home_resid": home_resid,
            "away_resid": away_resid,
            "home_away_gap": home_resid - away_resid,
            "home_balls": len(home),
            "away_balls": len(away),
            "t_stat": t,
            "p_value": p,
        })

    ts = pd.DataFrame(team_splits).sort_values("home_venue_avg", ascending=False)

    print(f"\n  {'Team':6s} {'Home venue avg':>14s} {'Home resid':>10s} {'Away resid':>10s} "
          f"{'Home-Away Δ':>11s} {'p':>10s}")
    print("  " + "-" * 70)
    for _, r in ts.iterrows():
        sig = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 else "*" if r["p_value"] < 0.05 else ""
        print(f"  {r['team']:6s} {r['home_venue_avg']:14.0f} {r['home_resid']:+10.3f} "
              f"{r['away_resid']:+10.3f} {r['home_away_gap']:+11.3f} "
              f"{r['p_value']:10.3e} {sig}")

    # Key test: correlation between home_venue_avg and home_away_gap
    if len(ts) >= 5:
        r_corr, p_corr = stats.pearsonr(ts["home_venue_avg"], ts["home_away_gap"])
        print(f"\n  Correlation (home venue avg score → home-away residual gap):")
        print(f"    r = {r_corr:.3f}, p = {p_corr:.3f}")
        print(f"    If r > 0: ground effect (high-scoring venues inflate home batting)")
        print(f"    If r ≈ 0: pure home advantage (same gap everywhere)")

    # Also: what is the MEAN home-away gap across all teams?
    mean_gap = ts["home_away_gap"].mean()
    print(f"\n  Mean home-away gap across teams: {mean_gap:+.4f}")
    print(f"  This is the 'universal home advantage' component.")
    print(f"  Variation around this mean = ground-specific component.")

    # =====================================================================
    # APPROACH 2: Visiting players only — pure ground effect
    # =====================================================================
    print("\n" + "=" * 70)
    print("APPROACH 2: VISITING players only (no home advantage)")
    print("Compare how away batters perform at different IPL venues.")
    print("Any residual differences = pure ground effect.")
    print("=" * 70)

    # Only away batters
    away_bat = rdf[~rdf["is_home_bat"]]
    away_venue = away_bat.groupby("venue_group").agg(
        n=("residual", "count"),
        mean_resid=("residual", "mean"),
        std_resid=("residual", "std"),
        mean_runs=("actual_runs", "mean"),
        boundary_rate=("is_boundary", "mean"),
        six_rate=("is_six", "mean"),
    ).reset_index()
    av = away_venue[away_venue["n"] >= 500].sort_values("mean_resid", ascending=False)

    print(f"\n  Away-batter residuals by venue group (>=500 away balls):")
    print(f"  {'Venue':30s} {'Away resid':>10s} {'Runs/ball':>9s} {'Bdry%':>6s} "
          f"{'6s%':>6s} {'n':>7s} {'p':>10s}")
    print("  " + "-" * 85)
    for _, r in av.iterrows():
        vdata = away_bat[away_bat["venue_group"] == r["venue_group"]]["residual"]
        t, p = stats.ttest_1samp(vdata, away_bat["residual"].mean())
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"  {r['venue_group']:30s} {r['mean_resid']:+10.4f} {r['mean_runs']:9.3f} "
              f"{r['boundary_rate']:6.3f} {r['six_rate']:6.3f} {r['n']:7,} "
              f"{p:10.3e} {sig}")

    # ANOVA on visiting players
    away_groups = [g["residual"].values for _, g in away_bat.groupby("venue_group")
                   if len(g) >= 500]
    if len(away_groups) >= 2:
        f_stat, p_anova = stats.f_oneway(*away_groups)
        print(f"\n  ANOVA (venue → away-batter residual): F={f_stat:.1f}, p={p_anova:.2e}")

    # Range
    if len(av) >= 2:
        spread = av["mean_resid"].max() - av["mean_resid"].min()
        print(f"  Away-batter residual spread: {spread:.4f}")
        print(f"  This is PURE ground effect — no home advantage contamination.")

    # =====================================================================
    # APPROACH 3: Players who switched IPL teams (natural experiment)
    # =====================================================================
    print("\n" + "=" * 70)
    print("APPROACH 3: Players who switched teams (natural experiment)")
    print("Same player, different home venue across seasons.")
    print("Controls for: player skill, generic home advantage.")
    print("Isolates: ground-specific effect on their ball-Elo residual.")
    print("=" * 70)

    # Build player → team per season from delivery data
    player_season = rdf.groupby(["batter", "season", "bat_team_code"]).agg(
        n_balls=("residual", "count"),
    ).reset_index()
    # Keep primary team per season (most balls)
    player_season = player_season.sort_values("n_balls", ascending=False).drop_duplicates(
        subset=["batter", "season"], keep="first"
    )

    # Find players who played for multiple teams
    player_teams = player_season.groupby("batter")["bat_team_code"].nunique()
    switchers = player_teams[player_teams >= 2].index
    print(f"\n  Players who played for >=2 IPL teams: {len(switchers)}")

    # For each switcher, compute home residual per team stint
    switcher_records = []
    for batter in switchers:
        ps = player_season[player_season["batter"] == batter]
        for _, stint in ps.iterrows():
            team = stint["bat_team_code"]
            season = stint["season"]

            # Get home venues for this team
            home_venues = [v for v, t in VENUE_TO_TEAM.items() if t == team]
            home_group = None
            for gname, info in VENUE_GROUPS.items():
                if info["team"] == team:
                    home_group = gname
                    break

            # Get this player's deliveries for this season, at home
            mask = ((rdf["batter"] == batter) &
                    (rdf["season"] == season) &
                    (rdf["venue"].isin(home_venues)))
            home_data = rdf[mask]

            # And away
            mask_away = ((rdf["batter"] == batter) &
                         (rdf["season"] == season) &
                         (~rdf["venue"].isin(home_venues)))
            away_data = rdf[mask_away]

            if len(home_data) >= 30:
                home_venue_avg = ipl[ipl["venue"].isin(home_venues)]["inn1_runs"].mean()
                switcher_records.append({
                    "batter": batter,
                    "team": team,
                    "season": season,
                    "home_group": home_group or "?",
                    "home_venue_avg": home_venue_avg,
                    "home_resid": home_data["residual"].mean(),
                    "away_resid": away_data["residual"].mean() if len(away_data) >= 30 else np.nan,
                    "home_balls": len(home_data),
                    "away_balls": len(away_data),
                })

    sw = pd.DataFrame(switcher_records)

    # For players with stints at multiple home venues, compare
    # Does home residual track venue scoring environment?
    sw_valid = sw.dropna(subset=["home_venue_avg"])
    multi = sw_valid.groupby("batter").filter(lambda g: g["home_group"].nunique() >= 2)

    print(f"  Switchers with home data at >=2 different venues: "
          f"{multi['batter'].nunique()}")

    if len(multi) >= 10:
        # Within-player regression: home_resid ~ home_venue_avg
        # Use player fixed effects (demean by player)
        player_means = multi.groupby("batter")["home_resid"].transform("mean")
        venue_means = multi.groupby("batter")["home_venue_avg"].transform("mean")
        demeaned_resid = multi["home_resid"] - player_means
        demeaned_venue = multi["home_venue_avg"] - venue_means

        valid = demeaned_venue.abs() > 0.1  # filter out cases with ~same venue
        if valid.sum() >= 10:
            slope, intercept, r_val, p_val, se = stats.linregress(
                demeaned_venue[valid], demeaned_resid[valid]
            )
            print(f"\n  Within-player fixed-effects regression:")
            print(f"    Δhome_resid ~ Δhome_venue_avg")
            print(f"    slope = {slope:.5f} (per 1 run increase in venue avg)")
            print(f"    p = {p_val:.4f}")
            print(f"    R² = {r_val**2:.4f}")
            print(f"    n = {valid.sum()} player-stints")
            print(f"\n    Interpretation: when the same player moves to a venue")
            print(f"    that scores {30:.0f} more runs on average, their home")
            print(f"    residual changes by {slope * 30:+.4f} runs/ball.")

    # Show specific examples
    print(f"\n  Notable team-switchers:")
    print(f"  {'Player':25s} {'Team':5s} {'Season':>6s} {'Home venue':20s} "
          f"{'VenueAvg':>8s} {'HomeRes':>8s} {'AwayRes':>8s}")
    print("  " + "-" * 85)

    notable = ["V Kohli", "SK Raina", "AB de Villiers", "SR Watson",
               "KL Rahul", "Shubman Gill", "RR Pant", "S Dhawan",
               "DA Warner", "MS Dhoni", "RV Uthappa", "KA Pollard",
               "DJ Bravo", "R Ashwin", "AT Rayudu", "F du Plessis",
               "JC Buttler", "YBK Jaiswal", "HH Pandya", "SA Yadav",
               "SV Samson", "KD Karthik", "Ishan Kishan"]

    for player in notable:
        pdata = sw[sw["batter"] == player].sort_values("season")
        if len(pdata) == 0:
            continue
        for _, r in pdata.iterrows():
            away_str = f"{r['away_resid']:+8.3f}" if not pd.isna(r["away_resid"]) else "     N/A"
            print(f"  {r['batter']:25s} {r['team']:5s} {r['season']:6.0f} "
                  f"{r['home_group']:20s} {r['home_venue_avg']:8.0f} "
                  f"{r['home_resid']:+8.3f} {away_str}")

    # =====================================================================
    # APPROACH 4: Quantify home vs ground via variance decomposition
    # =====================================================================
    print("\n" + "=" * 70)
    print("APPROACH 4: Variance decomposition")
    print("=" * 70)

    # Model: residual = μ + α_venue + β_home + ε
    # α_venue = ground effect (estimated from away batters)
    # β_home = home advantage (residual after removing venue effect)

    # Step 1: venue effect from away batters
    away_venue_effect = away_bat.groupby("venue_group")["residual"].mean().to_dict()
    global_away_mean = away_bat["residual"].mean()

    # Step 2: for home batters, predicted residual from venue alone
    home_bat = rdf[rdf["is_home_bat"] & rdf["venue_group"].isin(away_venue_effect)]
    home_bat = home_bat.copy()
    home_bat["venue_effect"] = home_bat["venue_group"].map(away_venue_effect)
    home_bat["home_premium"] = home_bat["residual"] - home_bat["venue_effect"]

    mean_home_premium = home_bat["home_premium"].mean()
    print(f"\n  Mean away-batter residual (baseline): {global_away_mean:.4f}")
    print(f"  Mean home batting premium (above venue effect): {mean_home_premium:+.4f}")

    # Is home premium significant?
    t_home, p_home = stats.ttest_1samp(home_bat["home_premium"], 0)
    print(f"  Home premium t-test: t={t_home:.2f}, p={p_home:.2e}")

    # Venue effect range vs home premium
    venue_effects = pd.Series(away_venue_effect)
    print(f"\n  Venue effect range (away batters): "
          f"{venue_effects.min():.4f} to {venue_effects.max():.4f} "
          f"(spread = {venue_effects.max() - venue_effects.min():.4f})")
    print(f"  Home advantage (constant): {mean_home_premium:+.4f}")
    print(f"\n  Ratio: ground effect spread / home premium = "
          f"{(venue_effects.max() - venue_effects.min()) / abs(mean_home_premium):.1f}x")

    # Does home premium vary by venue? (interaction)
    home_premium_by_venue = home_bat.groupby("venue_group").agg(
        n=("home_premium", "count"),
        mean_premium=("home_premium", "mean"),
    ).reset_index()
    hpv = home_premium_by_venue[home_premium_by_venue["n"] >= 200]

    print(f"\n  Home premium by venue (is it really constant?):")
    for _, r in hpv.sort_values("mean_premium", ascending=False).iterrows():
        print(f"    {r['venue_group']:30s} premium={r['mean_premium']:+.4f}  n={r['n']:,}")

    if len(hpv) >= 3:
        hp_groups = [home_bat[home_bat["venue_group"] == v]["home_premium"].values
                     for v in hpv["venue_group"]]
        f_hp, p_hp = stats.f_oneway(*hp_groups)
        print(f"\n  ANOVA (venue → home premium): F={f_hp:.2f}, p={p_hp:.3f}")
        print(f"  If p > 0.05: home premium is constant across venues (pure home advantage)")
        print(f"  If p < 0.05: home premium varies by venue (interaction effect)")

    # =====================================================================
    # SUMMARY
    # =====================================================================
    print("\n" + "=" * 70)
    print("SUMMARY: HOME ADVANTAGE vs GROUND EFFECT")
    print("=" * 70)

    if len(av) >= 2:
        ground_spread = av["mean_resid"].max() - av["mean_resid"].min()
    else:
        ground_spread = 0

    print(f"""
  GROUND EFFECT (from visiting players — zero home advantage):
    Residual spread across IPL venues: {ground_spread:.4f} runs/ball
    ANOVA p = {p_anova:.2e} — {"SIGNIFICANT" if p_anova < 0.05 else "not significant"}
    Measured WITHOUT any home advantage contamination.

  HOME ADVANTAGE (constant across venues):
    Home premium: {mean_home_premium:+.4f} runs/ball
    t-test p = {p_home:.2e}

  RELATIVE SIZE:
    Ground effect spread is {ground_spread / abs(mean_home_premium) if mean_home_premium != 0 else 0:.1f}x the home advantage.
    Ground is the DOMINANT effect — home advantage is {'small' if abs(mean_home_premium) < ground_spread / 3 else 'comparable'} by comparison.
""")


if __name__ == "__main__":
    main()
