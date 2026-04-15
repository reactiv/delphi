"""Find IPL players most advantaged/disadvantaged by their home ground.

The smoking gun: two comparable players where one looks better in ball-Elo
purely because they play half their games at a high-scoring venue.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from collections import defaultdict

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "parsed"

# DLS table from features.py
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


# Known IPL team → home venue(s) mapping (covers name variants in data)
IPL_HOME = {
    "Royal Challengers Bangalore": ["M Chinnaswamy Stadium", "M Chinnaswamy Stadium, Bengaluru"],
    "Royal Challengers Bengaluru": ["M Chinnaswamy Stadium", "M Chinnaswamy Stadium, Bengaluru"],
    "Chennai Super Kings": ["MA Chidambaram Stadium, Chepauk, Chennai", "MA Chidambaram Stadium, Chepauk", "MA Chidambaram Stadium"],
    "Mumbai Indians": ["Wankhede Stadium, Mumbai", "Wankhede Stadium"],
    "Kolkata Knight Riders": ["Eden Gardens, Kolkata", "Eden Gardens"],
    "Delhi Capitals": ["Arun Jaitley Stadium, Delhi", "Arun Jaitley Stadium", "Feroz Shah Kotla"],
    "Delhi Daredevils": ["Arun Jaitley Stadium, Delhi", "Arun Jaitley Stadium", "Feroz Shah Kotla"],
    "Sunrisers Hyderabad": ["Rajiv Gandhi International Stadium, Uppal, Hyderabad", "Rajiv Gandhi International Stadium, Uppal", "Rajiv Gandhi International Stadium"],
    "Punjab Kings": ["Punjab Cricket Association IS Bindra Stadium, Mohali", "Punjab Cricket Association Stadium, Mohali", "Punjab Cricket Association IS Bindra Stadium"],
    "Kings XI Punjab": ["Punjab Cricket Association IS Bindra Stadium, Mohali", "Punjab Cricket Association Stadium, Mohali", "Punjab Cricket Association IS Bindra Stadium"],
    "Rajasthan Royals": ["Sawai Mansingh Stadium, Jaipur", "Sawai Mansingh Stadium"],
    "Gujarat Titans": ["Narendra Modi Stadium, Ahmedabad"],
    "Lucknow Super Giants": ["Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow",
                              "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium"],
}

# Flatten: venue -> team
VENUE_TO_TEAM = {}
for team, venues in IPL_HOME.items():
    for v in venues:
        VENUE_TO_TEAM[v] = team


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")

    # Filter to IPL
    ipl_events = games["event"].str.contains("Indian Premier League", na=False)
    ipl_games = games[ipl_events].copy()
    ipl_mids = set(ipl_games["match_id"])
    ipl_del = deliveries[deliveries["match_id"].isin(ipl_mids)].copy()

    print(f"IPL: {len(ipl_games)} games, {len(ipl_del):,} deliveries")

    # Venue avg scores in IPL
    venue_avg = ipl_games.groupby("venue")["inn1_runs"].agg(["mean", "count"]).reset_index()
    venue_avg.columns = ["venue", "avg_1st_inn", "n_matches"]
    venue_avg = venue_avg[venue_avg["n_matches"] >= 5].sort_values("avg_1st_inn", ascending=False)

    print("\n" + "=" * 70)
    print("IPL VENUE FIRST-INNINGS AVERAGES")
    print("=" * 70)
    for _, r in venue_avg.head(20).iterrows():
        team = VENUE_TO_TEAM.get(r["venue"], "?")
        print(f"  {r['venue'][:50]:50s} avg={r['avg_1st_inn']:5.0f}  n={r['n_matches']:3.0f}  ({team})")

    # ─── Compute per-delivery residuals in IPL ────────────────────────────
    print("\n\nComputing per-delivery DLS residuals for IPL...")
    games_idx = ipl_games.set_index("match_id")
    del_sorted = ipl_del.sort_values(["match_id", "innings", "over", "ball"])

    records = []
    for mid, group in del_sorted.groupby("match_id"):
        row = games_idx.loc[mid]
        venue = row["venue"]
        team1, team2 = row["team1"], row["team2"]
        inn1_runs = row.get("inn1_runs", 160)

        for innings_num in [1, 2]:
            inn_dels = group[group["innings"] == innings_num]
            wickets_lost = 0
            balls_bowled = 0
            inn_par = inn1_runs if innings_num == 2 and inn1_runs > 0 else 160

            batting_team = team1 if innings_num == 1 else team2
            bowling_team = team2 if innings_num == 1 else team1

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
                expected_runs = ball_resource * inn_par / 100
                actual_runs = dl["batter_runs"]

                records.append({
                    "match_id": mid,
                    "venue": venue,
                    "innings": innings_num,
                    "batter": dl["batter"],
                    "bowler": dl["bowler"],
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "actual_runs": actual_runs,
                    "expected_runs": expected_runs,
                    "residual": actual_runs - expected_runs,
                    "is_boundary": dl["is_boundary"],
                    "is_six": dl["is_six"],
                    "is_wicket": dl["is_wicket"],
                    "over": dl["over"],
                    "season": row["season"],
                })

    rdf = pd.DataFrame(records)
    print(f"  {len(rdf):,} IPL delivery residuals")

    # ─── Venue residuals (1st innings only, avoids target confound) ───────
    rdf1 = rdf[rdf["innings"] == 1]

    venue_resid = rdf1.groupby("venue").agg(
        n=("residual", "count"),
        mean_resid=("residual", "mean"),
        boundary_rate=("is_boundary", "mean"),
        six_rate=("is_six", "mean"),
    ).reset_index()
    vr = venue_resid[venue_resid["n"] >= 500].sort_values("mean_resid", ascending=False)

    print("\n" + "=" * 70)
    print("IPL VENUE DLS RESIDUALS (1st innings, >=500 balls)")
    print("=" * 70)
    for _, r in vr.iterrows():
        team = VENUE_TO_TEAM.get(r["venue"], "?")
        t, p = stats.ttest_1samp(rdf1[rdf1["venue"] == r["venue"]]["residual"], 0)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"  {r['venue'][:45]:45s} resid={r['mean_resid']:+.3f} "
              f"6s={r['six_rate']:.3f} bdry={r['boundary_rate']:.3f} "
              f"n={r['n']:5,} {sig:3s} ({team})")

    # ─── Player home/away residual split ──────────────────────────────────
    print("\n" + "=" * 70)
    print("PLAYER HOME vs AWAY RESIDUALS")
    print("=" * 70)
    print("(Same player, different grounds — isolates venue from skill)\n")

    # For each player, determine which IPL team(s) they played for
    # Use batting_team from deliveries
    player_teams = rdf.groupby(["batter", "batting_team", "season"]).size().reset_index(name="balls")

    # For each player-season, find their team
    player_season_team = player_teams.sort_values("balls", ascending=False).drop_duplicates(
        subset=["batter", "season"], keep="first"
    )[["batter", "season", "batting_team"]]
    pst_map = {(r["batter"], r["season"]): r["batting_team"]
               for _, r in player_season_team.iterrows()}

    # Tag each delivery as home or away
    rdf["player_team"] = rdf.apply(lambda r: pst_map.get((r["batter"], r["season"]), ""), axis=1)

    def is_home(row):
        team = row["player_team"]
        venue = row["venue"]
        homes = IPL_HOME.get(team, [])
        return venue in homes

    rdf["is_home"] = rdf.apply(is_home, axis=1)

    # Only 1st innings for clean analysis
    rdf1_tagged = rdf[rdf["innings"] == 1].copy()

    # Player home vs away (min 200 balls each)
    batter_splits = []
    for batter, grp in rdf1_tagged.groupby("batter"):
        home = grp[grp["is_home"]]
        away = grp[~grp["is_home"]]
        if len(home) >= 150 and len(away) >= 150:
            home_resid = home["residual"].mean()
            away_resid = away["residual"].mean()
            home_sr = home["actual_runs"].mean() * 100 / 1  # runs per ball * 100 = SR proxy
            away_sr = away["actual_runs"].mean() * 100
            home_bdry = home["is_boundary"].mean()
            away_bdry = away["is_boundary"].mean()
            home_six = home["is_six"].mean()
            away_six = away["is_six"].mean()

            # What's the home venue residual?
            team = pst_map.get((batter, grp["season"].max()), "")
            home_venues = IPL_HOME.get(team, [])
            home_venue_resid = vr[vr["venue"].isin(home_venues)]["mean_resid"].mean()

            # t-test: is home residual significantly different from away?
            t, p = stats.ttest_ind(home["residual"], away["residual"])

            batter_splits.append({
                "batter": batter,
                "team": team,
                "home_balls": len(home),
                "away_balls": len(away),
                "home_resid": home_resid,
                "away_resid": away_resid,
                "home_away_diff": home_resid - away_resid,
                "home_sr": home_sr,
                "away_sr": away_sr,
                "home_bdry": home_bdry,
                "away_bdry": away_bdry,
                "home_six": home_six,
                "away_six": away_six,
                "home_venue_resid": home_venue_resid,
                "t_stat": t,
                "p_value": p,
            })

    splits = pd.DataFrame(batter_splits).sort_values("home_away_diff", ascending=False)

    print(f"Batters with >=150 home balls AND >=150 away balls: {len(splits)}\n")

    print("TOP 10: Most INFLATED at home (home residual >> away residual)")
    print("-" * 110)
    print(f"  {'Player':25s} {'Team':20s} {'Home resid':>10s} {'Away resid':>10s} {'Δ':>8s} "
          f"{'Home SR':>7s} {'Away SR':>7s} {'p':>10s}")
    print("-" * 110)
    for _, r in splits.head(10).iterrows():
        sig = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 else "*" if r["p_value"] < 0.05 else ""
        print(f"  {r['batter']:25s} {r['team']:20s} {r['home_resid']:+10.3f} {r['away_resid']:+10.3f} "
              f"{r['home_away_diff']:+8.3f} {r['home_sr']:7.1f} {r['away_sr']:7.1f} "
              f"{r['p_value']:10.3e} {sig}")

    print(f"\nBOTTOM 10: Most DEFLATED at home (home residual << away residual)")
    print("-" * 110)
    print(f"  {'Player':25s} {'Team':20s} {'Home resid':>10s} {'Away resid':>10s} {'Δ':>8s} "
          f"{'Home SR':>7s} {'Away SR':>7s} {'p':>10s}")
    print("-" * 110)
    for _, r in splits.tail(10).iterrows():
        sig = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 else "*" if r["p_value"] < 0.05 else ""
        print(f"  {r['batter']:25s} {r['team']:20s} {r['home_resid']:+10.3f} {r['away_resid']:+10.3f} "
              f"{r['home_away_diff']:+8.3f} {r['home_sr']:7.1f} {r['away_sr']:7.1f} "
              f"{r['p_value']:10.3e} {sig}")

    # ─── THE SMOKING GUN: Same-role players, different home venues ────────
    print("\n" + "=" * 70)
    print("THE SMOKING GUN: Chinnaswamy vs Chepauk players")
    print("=" * 70)
    print("RCB play at M Chinnaswamy (smallest IPL ground, avg ~186)")
    print("CSK play at MA Chidambaram (low & slow, avg ~155)")
    print("Same league, same opponents, same seasons — just different home grounds.\n")

    # Get RCB and CSK batters
    rcb_names = ["Royal Challengers Bangalore", "Royal Challengers Bengaluru"]
    csk_names = ["Chennai Super Kings"]

    rcb_batters = splits[splits["team"].isin(rcb_names)].sort_values("home_balls", ascending=False)
    csk_batters = splits[splits["team"].isin(csk_names)].sort_values("home_balls", ascending=False)

    print(f"RCB batters (Chinnaswamy — high scoring, short boundaries):")
    print(f"  {'Player':25s} {'Home res':>8s} {'Away res':>8s} {'Δ':>8s} {'Home SR':>7s} {'Away SR':>7s} {'Home 6s%':>8s} {'Away 6s%':>8s} {'p':>10s}")
    for _, r in rcb_batters.iterrows():
        sig = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 else "*" if r["p_value"] < 0.05 else ""
        print(f"  {r['batter']:25s} {r['home_resid']:+8.3f} {r['away_resid']:+8.3f} "
              f"{r['home_away_diff']:+8.3f} {r['home_sr']:7.1f} {r['away_sr']:7.1f} "
              f"{r['home_six']:8.3f} {r['away_six']:8.3f} {r['p_value']:10.3e} {sig}")

    print(f"\nCSK batters (Chepauk — low & slow, spin-friendly):")
    print(f"  {'Player':25s} {'Home res':>8s} {'Away res':>8s} {'Δ':>8s} {'Home SR':>7s} {'Away SR':>7s} {'Home 6s%':>8s} {'Away 6s%':>8s} {'p':>10s}")
    for _, r in csk_batters.iterrows():
        sig = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 else "*" if r["p_value"] < 0.05 else ""
        print(f"  {r['batter']:25s} {r['home_resid']:+8.3f} {r['away_resid']:+8.3f} "
              f"{r['home_away_diff']:+8.3f} {r['home_sr']:7.1f} {r['away_sr']:7.1f} "
              f"{r['home_six']:8.3f} {r['away_six']:8.3f} {r['p_value']:10.3e} {sig}")

    # ─── Now do the same for bowlers ──────────────────────────────────────
    print("\n" + "=" * 70)
    print("BOWLER PERSPECTIVE: Chinnaswamy vs Chepauk")
    print("=" * 70)
    print("Bowlers at Chinnaswamy get punished; bowlers at Chepauk get rewarded.\n")

    rdf_bowl = rdf[rdf["innings"] == 1].copy()
    rdf_bowl["bowler_team"] = rdf_bowl.apply(
        lambda r: pst_map.get((r["bowler"], r["season"]), r["bowling_team"]), axis=1
    )
    # Actually use bowling_team directly
    rdf_bowl["bowler_team"] = rdf_bowl["bowling_team"]

    def is_home_bowl(row):
        team = row["bowler_team"]
        venue = row["venue"]
        homes = IPL_HOME.get(team, [])
        return venue in homes

    rdf_bowl["is_home"] = rdf_bowl.apply(is_home_bowl, axis=1)

    bowler_splits = []
    for bowler, grp in rdf_bowl.groupby("bowler"):
        home = grp[grp["is_home"]]
        away = grp[~grp["is_home"]]
        if len(home) >= 100 and len(away) >= 100:
            team = grp["bowler_team"].mode().iloc[0] if len(grp["bowler_team"].mode()) > 0 else ""
            home_resid = home["residual"].mean()
            away_resid = away["residual"].mean()
            t, p = stats.ttest_ind(home["residual"], away["residual"])

            bowler_splits.append({
                "bowler": bowler,
                "team": team,
                "home_balls": len(home),
                "away_balls": len(away),
                "home_resid": home_resid,
                "away_resid": away_resid,
                "diff": home_resid - away_resid,
                "home_econ": home["actual_runs"].mean() * 6,
                "away_econ": away["actual_runs"].mean() * 6,
                "home_bdry": home["is_boundary"].mean(),
                "away_bdry": away["is_boundary"].mean(),
                "p_value": p,
            })

    bsplits = pd.DataFrame(bowler_splits)
    rcb_bowlers = bsplits[bsplits["team"].isin(rcb_names)].sort_values("home_balls", ascending=False)
    csk_bowlers = bsplits[bsplits["team"].isin(csk_names)].sort_values("home_balls", ascending=False)

    print(f"RCB bowlers (bowling at Chinnaswamy — small ground, batters feast):")
    print(f"  {'Bowler':25s} {'Home res':>8s} {'Away res':>8s} {'Δ':>8s} {'Home Econ':>9s} {'Away Econ':>9s} {'p':>10s}")
    for _, r in rcb_bowlers.iterrows():
        sig = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 else "*" if r["p_value"] < 0.05 else ""
        # For bowlers, positive residual = batter scored more = bad for bowler
        print(f"  {r['bowler']:25s} {r['home_resid']:+8.3f} {r['away_resid']:+8.3f} "
              f"{r['diff']:+8.3f} {r['home_econ']:9.1f} {r['away_econ']:9.1f} "
              f"{r['p_value']:10.3e} {sig}")

    print(f"\nCSK bowlers (bowling at Chepauk — slow surface, bowlers thrive):")
    print(f"  {'Bowler':25s} {'Home res':>8s} {'Away res':>8s} {'Δ':>8s} {'Home Econ':>9s} {'Away Econ':>9s} {'p':>10s}")
    for _, r in csk_bowlers.iterrows():
        sig = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 else "*" if r["p_value"] < 0.05 else ""
        print(f"  {r['bowler']:25s} {r['home_resid']:+8.3f} {r['away_resid']:+8.3f} "
              f"{r['diff']:+8.3f} {r['home_econ']:9.1f} {r['away_econ']:9.1f} "
              f"{r['p_value']:10.3e} {sig}")

    # ─── Elo accumulation simulation ──────────────────────────────────────
    print("\n" + "=" * 70)
    print("ELO ACCUMULATION: How much do venues distort ratings?")
    print("=" * 70)

    # For key RCB vs CSK batters, sum their actual Elo updates home vs away
    K = 4
    print("\nBatting Elo drift from venue bias (actual sigmoid-weighted updates):")
    print(f"  {'Player':25s} {'Team':10s} {'Home Elo/ball':>13s} {'Away Elo/ball':>13s} "
          f"{'Δ/ball':>10s} {'Home balls':>10s} {'Total drift':>11s}")

    for _, r in pd.concat([rcb_batters.head(5), csk_batters.head(5)]).iterrows():
        batter = r["batter"]
        team_short = "RCB" if r["team"] in rcb_names else "CSK"

        player_data = rdf1_tagged[rdf1_tagged["batter"] == batter]
        home = player_data[player_data["is_home"]]
        away = player_data[~player_data["is_home"]]

        if len(home) < 50 or len(away) < 50:
            continue

        # Compute actual sigmoid Elo updates
        def elo_update(residuals):
            outcomes = 1.0 / (1.0 + np.exp(-(residuals * 0.5)))
            # Against average opponent (expected = 0.5)
            return K * (outcomes - 0.5)

        home_updates = elo_update(home["residual"].values)
        away_updates = elo_update(away["residual"].values)

        home_drift_per_ball = home_updates.mean()
        away_drift_per_ball = away_updates.mean()
        delta = home_drift_per_ball - away_drift_per_ball

        # Over a season (~350 home balls)
        total_home_drift = delta * len(home)

        print(f"  {batter:25s} {team_short:10s} {home_drift_per_ball:+13.4f} "
              f"{away_drift_per_ball:+13.4f} {delta:+10.4f} {len(home):10d} "
              f"{total_home_drift:+11.1f}")

    # ─── Head-to-head: find the best pair ─────────────────────────────────
    print("\n" + "=" * 70)
    print("HEAD-TO-HEAD PAIR COMPARISON")
    print("=" * 70)

    # Find an RCB batter and CSK batter with similar away residuals
    # but very different home residuals
    print("\nLooking for pairs with similar AWAY stats but divergent HOME stats...")
    print("(This isolates the venue effect — same true skill, different home ground)\n")

    pairs = []
    for _, rcb in rcb_batters.iterrows():
        for _, csk in csk_batters.iterrows():
            # Similar away performance (within 0.05 residual)
            away_gap = abs(rcb["away_resid"] - csk["away_resid"])
            if away_gap < 0.10:
                home_gap = rcb["home_resid"] - csk["home_resid"]
                pairs.append({
                    "rcb_player": rcb["batter"],
                    "csk_player": csk["batter"],
                    "rcb_away_resid": rcb["away_resid"],
                    "csk_away_resid": csk["away_resid"],
                    "away_gap": away_gap,
                    "rcb_home_resid": rcb["home_resid"],
                    "csk_home_resid": csk["home_resid"],
                    "home_gap": home_gap,
                    "rcb_overall": (rcb["home_resid"] * rcb["home_balls"] + rcb["away_resid"] * rcb["away_balls"]) / (rcb["home_balls"] + rcb["away_balls"]),
                    "csk_overall": (csk["home_resid"] * csk["home_balls"] + csk["away_resid"] * csk["away_balls"]) / (csk["home_balls"] + csk["away_balls"]),
                    "rcb_home_balls": rcb["home_balls"],
                    "csk_home_balls": csk["home_balls"],
                    "rcb_away_sr": rcb["away_sr"],
                    "csk_away_sr": csk["away_sr"],
                    "rcb_home_sr": rcb["home_sr"],
                    "csk_home_sr": csk["home_sr"],
                })

    pairs_df = pd.DataFrame(pairs)
    if len(pairs_df) > 0:
        pairs_df = pairs_df.sort_values("home_gap", ascending=False)
        print(f"Found {len(pairs_df)} pairs with similar away residuals (<0.10)\n")
        for _, p in pairs_df.head(5).iterrows():
            print(f"  {p['rcb_player']} (RCB/Chinnaswamy) vs {p['csk_player']} (CSK/Chepauk)")
            print(f"    Away residuals:  RCB={p['rcb_away_resid']:+.3f}  CSK={p['csk_away_resid']:+.3f}  (gap={p['away_gap']:.3f})")
            print(f"    Home residuals:  RCB={p['rcb_home_resid']:+.3f}  CSK={p['csk_home_resid']:+.3f}  (gap={p['home_gap']:+.3f})")
            print(f"    Overall residual: RCB={p['rcb_overall']:+.3f}  CSK={p['csk_overall']:+.3f}")
            print(f"    Away SR: RCB={p['rcb_away_sr']:.0f}  CSK={p['csk_away_sr']:.0f}")
            print(f"    Home SR: RCB={p['rcb_home_sr']:.0f}  CSK={p['csk_home_sr']:.0f}")
            print(f"    → Chinnaswamy inflates RCB player's overall residual by ~{p['home_gap'] * p['rcb_home_balls'] / (p['rcb_home_balls'] + 300) :.3f} vs CSK equivalent")
            print()


if __name__ == "__main__":
    main()
