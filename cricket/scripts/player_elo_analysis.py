"""Extract and analyze individual player ball-by-ball Elo ratings.

Runs the same computation as features.py but captures final player state.
Focuses on core T20 leagues: IPL, BBL, T20 Blast, CPL.
"""
import pandas as pd
import numpy as np
from collections import defaultdict
import sys
sys.path.insert(0, ".")
from src.cricket.features import _dls_resource

CORE_LEAGUES = [
    "Indian Premier League",
    "Big Bash League",
    "Caribbean Premier League",
    "NatWest T20 Blast",
    "Vitality Blast",
    "Vitality Blast Men",
]

def run_ball_elo(deliveries_df, games_df, k_per_ball=4, default=1500, par_score=160):
    """Replicates compute_player_ball_elo but returns player-level state."""
    match_id_order = games_df["match_id"].tolist()
    games_indexed = games_df.set_index("match_id")

    del_sorted = deliveries_df.sort_values(["match_id", "innings", "over", "ball"])
    deliveries_by_match = {mid: group for mid, group in del_sorted.groupby("match_id")}

    bat_elo = {}
    bowl_elo = {}
    bat_balls = {}
    bowl_balls = {}

    # Track per-league stats for each player
    player_leagues = defaultdict(set)      # player -> set of leagues
    player_last_match = {}                 # player -> (date, match_id)
    player_teams = defaultdict(set)        # player -> set of teams
    # Track rating history for trajectory analysis
    player_bat_history = defaultdict(list)  # player -> [(match_id, date, rating)]
    player_bowl_history = defaultdict(list)

    for i, mid in enumerate(match_id_order):
        if i % 2000 == 0:
            print(f"  Processing match {i}/{len(match_id_order)}...")
        row = games_indexed.loc[mid]
        event = row.get("event", "")
        date = row.get("date", "")
        t1 = row.get("team1", "")
        t2 = row.get("team2", "")
        t1_players = row["team1_players"]
        t2_players = row["team2_players"]

        # Ensure lists (not numpy arrays)
        t1_players = list(t1_players)
        t2_players = list(t2_players)

        # Track metadata
        for p in t1_players:
            player_leagues[p].add(event)
            player_teams[p].add(t1)
            player_last_match[p] = (date, mid)
        for p in t2_players:
            player_leagues[p].add(event)
            player_teams[p].add(t2)
            player_last_match[p] = (date, mid)

        # Snapshot ratings for core league players
        is_core = event in CORE_LEAGUES
        if is_core:
            for p in t1_players + t2_players:
                if p in bat_elo:
                    player_bat_history[p].append((mid, str(date), bat_elo[p]))
                if p in bowl_elo:
                    player_bowl_history[p].append((mid, str(date), bowl_elo[p]))

        # Process deliveries
        match_dels = deliveries_by_match.get(mid)
        if match_dels is None:
            continue

        inn1_runs = row.get("inn1_runs", par_score)

        for innings_num in [1, 2]:
            inn_dels = match_dels[match_dels["innings"] == innings_num]
            wickets_lost = 0
            balls_bowled_legal = 0
            inn_par = inn1_runs if innings_num == 2 and inn1_runs > 0 else par_score

            for _, dl in inn_dels.iterrows():
                if not dl["is_legal"]:
                    continue

                overs_remaining = 20 - balls_bowled_legal / 6
                resource_before = _dls_resource(overs_remaining, wickets_lost)

                balls_bowled_legal += 1
                if dl["is_wicket"]:
                    wickets_lost += 1
                overs_remaining_after = 20 - balls_bowled_legal / 6
                resource_after = _dls_resource(overs_remaining_after, wickets_lost)

                resource_consumed = resource_before - resource_after
                expected_runs = resource_consumed * inn_par / 100
                actual_runs = dl["batter_runs"]

                diff = (actual_runs - expected_runs) * 0.5
                outcome = 1.0 / (1.0 + np.exp(-diff))

                batter = dl["batter"]
                bowler = dl["bowler"]

                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)

                expected_elo = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                bat_elo[batter] = br + k_per_ball * (outcome - expected_elo)
                bowl_elo[bowler] = bwr + k_per_ball * (expected_elo - outcome)

                bat_balls[batter] = bat_balls.get(batter, 0) + 1
                bowl_balls[bowler] = bowl_balls.get(bowler, 0) + 1

    return bat_elo, bowl_elo, bat_balls, bowl_balls, player_leagues, player_last_match, player_teams, player_bat_history, player_bowl_history


def main():
    print("Loading data...")
    games = pd.read_parquet("data/parsed/games.parquet")
    deliveries = pd.read_parquet("data/parsed/deliveries.parquet")

    print(f"Running ball-by-ball Elo on {len(games)} matches, {len(deliveries)} deliveries...")
    (bat_elo, bowl_elo, bat_balls, bowl_balls, player_leagues,
     player_last_match, player_teams, bat_history, bowl_history) = run_ball_elo(deliveries, games)

    # Filter to players active in core leagues
    core_players = {p for p, leagues in player_leagues.items()
                    if any(l in CORE_LEAGUES for l in leagues)}
    print(f"\nTotal players: {len(bat_elo)}")
    print(f"Players active in core leagues: {len(core_players)}")

    # Build DataFrames
    bat_records = []
    for p in core_players:
        if p in bat_elo:
            leagues = [l for l in player_leagues[p] if l in CORE_LEAGUES]
            teams = player_teams[p]
            last_date, last_mid = player_last_match.get(p, ("", ""))
            bat_records.append({
                "player": p,
                "bat_elo": bat_elo[p],
                "balls_faced": bat_balls.get(p, 0),
                "leagues": ", ".join(sorted(leagues)),
                "teams": ", ".join(sorted(teams)),
                "last_match": str(last_date),
            })

    bowl_records = []
    for p in core_players:
        if p in bowl_elo:
            leagues = [l for l in player_leagues[p] if l in CORE_LEAGUES]
            teams = player_teams[p]
            last_date, last_mid = player_last_match.get(p, ("", ""))
            bowl_records.append({
                "player": p,
                "bowl_elo": bowl_elo[p],
                "balls_bowled": bowl_balls.get(p, 0),
                "leagues": ", ".join(sorted(leagues)),
                "teams": ", ".join(sorted(teams)),
                "last_match": str(last_date),
            })

    bat_df = pd.DataFrame(bat_records).sort_values("bat_elo", ascending=False)
    bowl_df = pd.DataFrame(bowl_records).sort_values("bowl_elo", ascending=False)

    # ── BATTING ELO RANKINGS ──
    print("\n" + "="*80)
    print("TOP 50 BATTERS BY BALL-ELO (core league players)")
    print("="*80)
    top_bat = bat_df.head(50)
    for i, (_, r) in enumerate(top_bat.iterrows(), 1):
        print(f"{i:3d}. {r['player']:30s}  Elo={r['bat_elo']:7.1f}  balls={r['balls_faced']:5d}  last={r['last_match'][:10]}  leagues={r['leagues'][:50]}")

    print("\n" + "="*80)
    print("BOTTOM 50 BATTERS BY BALL-ELO (min 200 balls, core league players)")
    print("="*80)
    bottom_bat = bat_df[bat_df["balls_faced"] >= 200].tail(50).sort_values("bat_elo")
    for i, (_, r) in enumerate(bottom_bat.iterrows(), 1):
        print(f"{i:3d}. {r['player']:30s}  Elo={r['bat_elo']:7.1f}  balls={r['balls_faced']:5d}  last={r['last_match'][:10]}  leagues={r['leagues'][:50]}")

    # ── BOWLING ELO RANKINGS ──
    print("\n" + "="*80)
    print("TOP 50 BOWLERS BY BALL-ELO (core league players)")
    print("="*80)
    # Lower bowling Elo = better bowler (they give up runs)
    # Wait - check: bowler gains when batter underperforms, so HIGH bowl_elo = good bowler
    # bowl_elo[bowler] = bwr + k * (expected - outcome)
    # If batter underperforms (outcome < expected), bowler gains
    # So HIGH bowling Elo = good bowler
    top_bowl = bowl_df.head(50)
    for i, (_, r) in enumerate(top_bowl.iterrows(), 1):
        print(f"{i:3d}. {r['player']:30s}  Elo={r['bowl_elo']:7.1f}  balls={r['balls_bowled']:5d}  last={r['last_match'][:10]}  leagues={r['leagues'][:50]}")

    print("\n" + "="*80)
    print("BOTTOM 50 BOWLERS BY BALL-ELO (min 200 balls, core league players)")
    print("="*80)
    bottom_bowl = bowl_df[bowl_df["balls_bowled"] >= 200].tail(50).sort_values("bowl_elo")
    for i, (_, r) in enumerate(bottom_bowl.iterrows(), 1):
        print(f"{i:3d}. {r['player']:30s}  Elo={r['bowl_elo']:7.1f}  balls={r['balls_bowled']:5d}  last={r['last_match'][:10]}  leagues={r['leagues'][:50]}")

    # ── SANITY CHECKS ──
    print("\n" + "="*80)
    print("SANITY CHECKS")
    print("="*80)

    # 1. Rating distribution
    core_bat = bat_df["bat_elo"]
    core_bowl = bowl_df["bowl_elo"]
    print(f"\nBatting Elo:  mean={core_bat.mean():.1f}  std={core_bat.std():.1f}  min={core_bat.min():.1f}  max={core_bat.max():.1f}")
    print(f"Bowling Elo:  mean={core_bowl.mean():.1f}  std={core_bowl.std():.1f}  min={core_bowl.min():.1f}  max={core_bowl.max():.1f}")

    # 2. Known elite batters - do they rank high?
    elite_batters = ["V Kohli", "AB de Villiers", "DA Warner", "CH Gayle", "SK Raina",
                     "RG Sharma", "JC Buttler", "BA Stokes", "KL Rahul", "MS Dhoni",
                     "SPD Smith", "S Hetmyer", "MEK Hussey", "KS Williamson",
                     "Babar Azam", "SA Yadav", "HH Pandya"]
    print("\n── Elite batter check ──")
    for p in elite_batters:
        if p in bat_elo:
            rank = int((bat_df["bat_elo"] > bat_elo[p]).sum()) + 1
            balls = bat_balls.get(p, 0)
            print(f"  {p:25s}  Elo={bat_elo[p]:7.1f}  rank={rank:4d}/{len(bat_df)}  balls={balls}")
        else:
            print(f"  {p:25s}  NOT FOUND")

    # 3. Known elite bowlers
    elite_bowlers = ["SL Malinga", "DJ Bravo", "Rashid Khan", "SP Narine",
                     "B Kumar", "RA Jadeja", "JJ Bumrah", "Imran Tahir",
                     "A Zampa", "Shaheen Shah Afridi", "YS Chahal",
                     "TA Boult", "KA Pollard", "DW Steyn"]
    print("\n── Elite bowler check ──")
    for p in elite_bowlers:
        if p in bowl_elo:
            rank = int((bowl_df["bowl_elo"] > bowl_elo[p]).sum()) + 1
            balls = bowl_balls.get(p, 0)
            print(f"  {p:25s}  Elo={bowl_elo[p]:7.1f}  rank={rank:4d}/{len(bowl_df)}  balls={balls}")
        else:
            print(f"  {p:25s}  NOT FOUND")

    # 4. Obvious anomalies: high Elo but few balls (lucky small sample)
    print("\n── Suspicious: high bat Elo but < 100 balls ──")
    sus_bat = bat_df[(bat_df["bat_elo"] > 1550) & (bat_df["balls_faced"] < 100)].head(20)
    for _, r in sus_bat.iterrows():
        print(f"  {r['player']:30s}  Elo={r['bat_elo']:7.1f}  balls={r['balls_faced']:4d}")

    print("\n── Suspicious: high bowl Elo but < 100 balls ──")
    sus_bowl = bowl_df[(bowl_df["bowl_elo"] > 1550) & (bowl_df["balls_bowled"] < 100)].head(20)
    for _, r in sus_bowl.iterrows():
        print(f"  {r['player']:30s}  Elo={r['bowl_elo']:7.1f}  balls={r['balls_bowled']:4d}")

    # 5. All-rounders: both bat and bowl Elo
    print("\n── Top all-rounders (bat_elo + bowl_elo, min 500 bat + 300 bowl balls) ──")
    ar_records = []
    for p in core_players:
        if p in bat_elo and p in bowl_elo:
            bb = bat_balls.get(p, 0)
            bwb = bowl_balls.get(p, 0)
            if bb >= 500 and bwb >= 300:
                ar_records.append({
                    "player": p,
                    "bat_elo": bat_elo[p],
                    "bowl_elo": bowl_elo[p],
                    "combined": bat_elo[p] + bowl_elo[p],
                    "bat_balls": bb,
                    "bowl_balls": bwb,
                })
    ar_df = pd.DataFrame(ar_records).sort_values("combined", ascending=False)
    for i, (_, r) in enumerate(ar_df.head(30).iterrows(), 1):
        print(f"  {i:2d}. {r['player']:25s}  bat={r['bat_elo']:7.1f}  bowl={r['bowl_elo']:7.1f}  combined={r['combined']:7.1f}  balls={r['bat_balls']:.0f}/{r['bowl_balls']:.0f}")

    # 6. IPL-specific: current squads
    print("\n── IPL-specific: top batters (IPL league only, min 200 balls) ──")
    ipl_bat = bat_df[bat_df["leagues"].str.contains("Indian Premier") & (bat_df["balls_faced"] >= 200)]
    for i, (_, r) in enumerate(ipl_bat.head(30).iterrows(), 1):
        print(f"  {i:2d}. {r['player']:30s}  Elo={r['bat_elo']:7.1f}  balls={r['balls_faced']:5d}  last={r['last_match'][:10]}")

    print("\n── IPL-specific: top bowlers (IPL league only, min 200 balls) ──")
    ipl_bowl = bowl_df[bowl_df["leagues"].str.contains("Indian Premier") & (bowl_df["balls_bowled"] >= 200)]
    for i, (_, r) in enumerate(ipl_bowl.head(30).iterrows(), 1):
        print(f"  {i:2d}. {r['player']:30s}  Elo={r['bowl_elo']:7.1f}  balls={r['balls_bowled']:5d}  last={r['last_match'][:10]}")


if __name__ == "__main__":
    main()
