"""Cross-league player Elo diagnostic.

Replays production ball-Elo (fitted resource table, asymmetric K, wicket channel,
venue par) and tracks per-player per-league metadata to diagnose:

1. League strength distributions — are some league pools inflated/deflated?
2. Cross-league transfer performance — do weak-league players underperform Elo?
3. T20I bridge effectiveness — does international cricket anchor league pools?
4. Isolated player pools — how connected are leagues through shared players?
5. Per-league rating drift over time
"""
import sys
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from collections import defaultdict
from src.cricket.features import (
    _fitted_resource, compute_venue_par
)
from src.cricket.model import _get_league


# ─────────────────────────────────────────────────────────────────────────────
# Replay ball-Elo with full cross-league tracking
# ─────────────────────────────────────────────────────────────────────────────
def replay_ball_elo_with_tracking(deliveries_df, games_df, venue_par_map,
                                   k_bat=4, k_bowl=2.5, default=1500,
                                   wkt_k=3.0, wkt_normalizer=10.0):
    """Exact production ball-Elo, plus per-player per-league tracking."""
    match_id_order = games_df["match_id"].tolist()
    games_indexed = games_df.set_index("match_id")

    del_sorted = deliveries_df.sort_values(["match_id", "innings", "over", "ball"])
    deliveries_by_match = {mid: group for mid, group in del_sorted.groupby("match_id")}

    bat_elo = {}
    bowl_elo = {}
    bat_balls = {}
    bowl_balls = {}

    # ── Tracking structures ──
    player_leagues = defaultdict(set)       # player -> set of league names
    player_league_balls = defaultdict(lambda: defaultdict(int))  # player -> league -> balls
    player_last_league = {}                 # player -> last league played

    # Per-player per-league: snapshot rating when entering and leaving a league stint
    # Each entry: (league, entry_rating, exit_rating, balls_in_stint, date_start, date_end)
    player_stints = defaultdict(list)       # player -> list of stint records
    player_current_stint = {}               # player -> {league, entry_bat, entry_bowl, balls, date_start}

    # Per-match snapshots for teams (for residual analysis)
    match_snapshots = []

    # Per-league per-season: average pre-match rating of players
    league_season_ratings = defaultdict(list)  # (league, season) -> [ratings]

    for i, mid in enumerate(match_id_order):
        if i % 2000 == 0:
            print(f"  Processing match {i}/{len(match_id_order)}...")
        row = games_indexed.loc[mid]
        event = row.get("event", "")
        league = _get_league(event)
        season = row.get("season", 0)
        date = str(row.get("date", ""))
        team_type = row.get("team_type", "")
        t1 = row.get("team1", "")
        t2 = row.get("team2", "")
        team1_won = row.get("team1_won", np.nan)
        t1_players = list(row["team1_players"])
        t2_players = list(row["team2_players"])

        all_players = t1_players + t2_players

        # ── Pre-match snapshots ──
        t1_bat = [bat_elo.get(p, default) for p in t1_players]
        t2_bat = [bat_elo.get(p, default) for p in t2_players]
        t1_bowl = [bowl_elo.get(p, default) for p in t1_players]
        t2_bowl = [bowl_elo.get(p, default) for p in t2_players]

        # Track league-level average ratings
        for p in t1_players:
            league_season_ratings[(league, season)].append(bat_elo.get(p, default))
        for p in t2_players:
            league_season_ratings[(league, season)].append(bat_elo.get(p, default))

        # Compute per-player "foreign" flag: player's primary league != this match's league
        def primary_league(p):
            """Most-balls league for this player so far."""
            lb = player_league_balls[p]
            if not lb:
                return None
            return max(lb, key=lb.get)

        t1_foreign_count = 0
        t1_foreign_bat_elos = []
        t1_domestic_bat_elos = []
        for p in t1_players:
            pl = primary_league(p)
            be = bat_elo.get(p, default)
            if pl is not None and pl != league and league != "Other":
                t1_foreign_count += 1
                t1_foreign_bat_elos.append(be)
            else:
                t1_domestic_bat_elos.append(be)

        t2_foreign_count = 0
        t2_foreign_bat_elos = []
        t2_domestic_bat_elos = []
        for p in t2_players:
            pl = primary_league(p)
            be = bat_elo.get(p, default)
            if pl is not None and pl != league and league != "Other":
                t2_foreign_count += 1
                t2_foreign_bat_elos.append(be)
            else:
                t2_domestic_bat_elos.append(be)

        match_snapshots.append({
            "match_id": mid,
            "league": league,
            "season": season,
            "date": date,
            "team_type": team_type,
            "team1": t1,
            "team2": t2,
            "team1_won": team1_won,
            "team1_bat_elo_mean": np.mean(t1_bat),
            "team2_bat_elo_mean": np.mean(t2_bat),
            "team1_bowl_elo_mean": np.mean(t1_bowl),
            "team2_bowl_elo_mean": np.mean(t2_bowl),
            "bat_elo_diff": np.mean(t1_bat) - np.mean(t2_bat),
            "bowl_elo_diff": np.mean(t1_bowl) - np.mean(t2_bowl),
            "t1_foreign_count": t1_foreign_count,
            "t2_foreign_count": t2_foreign_count,
            "t1_foreign_bat_mean": np.mean(t1_foreign_bat_elos) if t1_foreign_bat_elos else np.nan,
            "t2_foreign_bat_mean": np.mean(t2_foreign_bat_elos) if t2_foreign_bat_elos else np.nan,
            "t1_domestic_bat_mean": np.mean(t1_domestic_bat_elos) if t1_domestic_bat_elos else np.nan,
            "t2_domestic_bat_mean": np.mean(t2_domestic_bat_elos) if t2_domestic_bat_elos else np.nan,
        })

        # ── Track stint transitions ──
        for p in all_players:
            player_leagues[p].add(league)
            prev = player_last_league.get(p)
            if prev != league:
                # Close previous stint
                if p in player_current_stint:
                    s = player_current_stint[p]
                    player_stints[p].append({
                        "league": s["league"],
                        "entry_bat": s["entry_bat"],
                        "entry_bowl": s["entry_bowl"],
                        "exit_bat": bat_elo.get(p, default),
                        "exit_bowl": bowl_elo.get(p, default),
                        "balls": s["balls"],
                        "date_start": s["date_start"],
                        "date_end": date,
                    })
                # Open new stint
                player_current_stint[p] = {
                    "league": league,
                    "entry_bat": bat_elo.get(p, default),
                    "entry_bowl": bowl_elo.get(p, default),
                    "balls": 0,
                    "date_start": date,
                }
            player_last_league[p] = league

        # ── Process deliveries (exact production logic) ──
        match_dels = deliveries_by_match.get(mid)
        if match_dels is None:
            continue

        inn1_runs = row.get("inn1_runs", 160)

        if venue_par_map is not None:
            venue_par, global_par = venue_par_map.get(mid, (160, 160))
        else:
            venue_par, global_par = 160, 160

        for innings_num in [1, 2]:
            inn_dels = match_dels[match_dels["innings"] == innings_num]
            wickets_lost = 0
            balls_bowled_legal = 0

            if innings_num == 2 and inn1_runs > 0:
                run_par = inn1_runs
                wkt_par = inn1_runs
            else:
                run_par = venue_par
                wkt_par = global_par

            for _, dl in inn_dels.iterrows():
                if not dl["is_legal"]:
                    continue

                overs_remaining = 20 - balls_bowled_legal / 6
                resource_before = _fitted_resource(overs_remaining, wickets_lost)
                wickets_before = wickets_lost

                balls_bowled_legal += 1
                is_wicket = dl["is_wicket"]
                if is_wicket:
                    wickets_lost += 1
                overs_remaining_after = 20 - balls_bowled_legal / 6
                resource_after = _fitted_resource(overs_remaining_after, wickets_lost)

                resource_after_no_wkt = _fitted_resource(overs_remaining_after, wickets_before)
                ball_resource = resource_before - resource_after_no_wkt
                expected_runs = ball_resource * run_par / 100

                actual_runs = dl["batter_runs"]

                diff = (actual_runs - expected_runs) * 0.5
                outcome = 1.0 / (1.0 + np.exp(-diff))

                batter = dl["batter"]
                bowler = dl["bowler"]

                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)

                expected_elo = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                bat_elo[batter] = br + k_bat * (outcome - expected_elo)
                bowl_elo[bowler] = bwr + k_bowl * (expected_elo - outcome)

                if is_wicket and wkt_k > 0:
                    wkt_resource = resource_after_no_wkt - resource_after
                    wkt_value = wkt_resource * wkt_par / 100
                    wkt_bonus = wkt_k * wkt_value / wkt_normalizer
                    bowl_elo[bowler] += wkt_bonus
                    bat_elo[batter] -= wkt_bonus

                bat_balls[batter] = bat_balls.get(batter, 0) + 1
                bowl_balls[bowler] = bowl_balls.get(bowler, 0) + 1

                # Track balls per league
                player_league_balls[batter][league] += 1
                player_league_balls[bowler][league] += 1

                # Update stint ball counts
                if batter in player_current_stint:
                    player_current_stint[batter]["balls"] += 1
                if bowler in player_current_stint:
                    player_current_stint[bowler]["balls"] += 1

    # Close any open stints
    for p, s in player_current_stint.items():
        player_stints[p].append({
            "league": s["league"],
            "entry_bat": s["entry_bat"],
            "entry_bowl": s["entry_bowl"],
            "exit_bat": bat_elo.get(p, default),
            "exit_bowl": bowl_elo.get(p, default),
            "balls": s["balls"],
            "date_start": s["date_start"],
            "date_end": "end",
        })

    return {
        "bat_elo": bat_elo,
        "bowl_elo": bowl_elo,
        "bat_balls": bat_balls,
        "bowl_balls": bowl_balls,
        "player_leagues": dict(player_leagues),
        "player_league_balls": {p: dict(lb) for p, lb in player_league_balls.items()},
        "player_stints": dict(player_stints),
        "match_snapshots": pd.DataFrame(match_snapshots),
        "league_season_ratings": dict(league_season_ratings),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostic analyses
# ─────────────────────────────────────────────────────────────────────────────

TIER_MAP = {
    "IPL": "tier1",
    "BBL": "tier1",
    "T20 Blast": "tier1",
    "CPL": "tier2",
    "PSL": "tier2",
    "SA20": "tier2",
    "The Hundred": "tier2",
    "BPL": "tier3",
    "LPL": "tier3",
    "Super Smash": "tier3",
    "Syed Mushtaq Ali": "domestic",
    "MLC": "tier2",
    "ILT20": "tier2",
    "Other": "other",
}

FRANCHISE_LEAGUES = {"IPL", "BBL", "T20 Blast", "CPL", "PSL", "SA20",
                     "The Hundred", "BPL", "LPL", "Super Smash",
                     "Syed Mushtaq Ali", "MLC", "ILT20"}


def analyze_league_strength(result):
    """1. Per-league average player Elo — are some pools inflated?"""
    print("\n" + "="*80)
    print("1. LEAGUE STRENGTH DISTRIBUTIONS (ball-weighted average player Elo)")
    print("="*80)

    bat_elo = result["bat_elo"]
    bowl_elo = result["bowl_elo"]
    player_league_balls = result["player_league_balls"]

    # Per-league: weighted average rating of players, weighted by balls in that league
    league_bat_ratings = defaultdict(list)  # league -> [(rating, balls)]
    league_bowl_ratings = defaultdict(list)

    for p, lb in player_league_balls.items():
        for league, balls in lb.items():
            if balls >= 20:  # min threshold
                if p in bat_elo:
                    league_bat_ratings[league].append((bat_elo[p], balls))
                if p in bowl_elo:
                    league_bowl_ratings[league].append((bowl_elo[p], balls))

    print(f"\n{'League':<20s} {'n_bat':>6s} {'Bat Elo':>8s} {'Bat SD':>7s} "
          f"{'n_bowl':>6s} {'Bowl Elo':>9s} {'Bowl SD':>7s} {'Tier':<8s}")
    print("-" * 85)

    league_order = sorted(league_bat_ratings.keys(),
                         key=lambda l: np.average(
                             [r for r, b in league_bat_ratings[l]],
                             weights=[b for r, b in league_bat_ratings[l]]
                         ) if league_bat_ratings[l] else 0,
                         reverse=True)

    league_avg_bat = {}
    for league in league_order:
        bat_data = league_bat_ratings[league]
        bowl_data = league_bowl_ratings.get(league, [])
        if not bat_data:
            continue

        bat_ratings = [r for r, b in bat_data]
        bat_weights = [b for r, b in bat_data]
        bat_avg = np.average(bat_ratings, weights=bat_weights)
        bat_sd = np.sqrt(np.average((np.array(bat_ratings) - bat_avg)**2, weights=bat_weights))
        league_avg_bat[league] = bat_avg

        bowl_avg = bowl_sd = 0
        if bowl_data:
            bowl_ratings = [r for r, b in bowl_data]
            bowl_weights = [b for r, b in bowl_data]
            bowl_avg = np.average(bowl_ratings, weights=bowl_weights)
            bowl_sd = np.sqrt(np.average((np.array(bowl_ratings) - bowl_avg)**2, weights=bowl_weights))

        tier = TIER_MAP.get(league, "?")
        print(f"{league:<20s} {len(bat_data):>6d} {bat_avg:>8.1f} {bat_sd:>7.1f} "
              f"{len(bowl_data):>6d} {bowl_avg:>9.1f} {bowl_sd:>7.1f} {tier:<8s}")

    # Theoretical Elo: zero-sum within league, but cross-league players import/export points
    print("\n  Key insight: If leagues were isolated, avg Elo = 1500 (zero-sum).")
    print("  Deviation from 1500 = net Elo imported via cross-league players & T20I.")
    for league in league_order:
        if league in league_avg_bat:
            delta = league_avg_bat[league] - 1500
            direction = "imported" if delta > 0 else "exported"
            print(f"    {league:<20s}: {delta:+.1f} Elo points {direction}")

    return league_avg_bat


def analyze_league_connectivity(result):
    """2. How connected are leagues through shared players?"""
    print("\n" + "="*80)
    print("2. LEAGUE CONNECTIVITY (shared players as bridges)")
    print("="*80)

    player_league_balls = result["player_league_balls"]

    # Build league adjacency: how many players bridge league A and league B?
    from itertools import combinations
    bridge_counts = defaultdict(int)   # (leagueA, leagueB) -> count
    bridge_balls = defaultdict(int)    # same but weighted by min balls

    for p, lb in player_league_balls.items():
        leagues_played = [l for l, b in lb.items() if b >= 50]
        for l1, l2 in combinations(sorted(leagues_played), 2):
            bridge_counts[(l1, l2)] += 1
            bridge_balls[(l1, l2)] += min(lb[l1], lb[l2])

    # Focus on franchise leagues
    focus = FRANCHISE_LEAGUES | {"Other"}  # Other includes T20I
    print(f"\n  Players bridging franchise leagues (min 50 balls in each):\n")
    print(f"  {'League A':<20s} {'League B':<20s} {'Players':>8s} {'Min Balls':>10s}")
    print("  " + "-" * 62)
    for (l1, l2), count in sorted(bridge_counts.items(), key=lambda x: -x[1]):
        if l1 in focus or l2 in focus:
            if count >= 5:
                print(f"  {l1:<20s} {l2:<20s} {count:>8d} {bridge_balls[(l1,l2)]:>10d}")

    # T20I-specific: how many franchise players also play T20I?
    print(f"\n  T20I as bridge:")
    t20i_bridge = defaultdict(int)
    for p, lb in player_league_balls.items():
        if lb.get("Other", 0) >= 50:  # Other = T20I mostly
            for l, b in lb.items():
                if l != "Other" and b >= 50:
                    t20i_bridge[l] += 1

    for league in sorted(t20i_bridge, key=t20i_bridge.get, reverse=True):
        print(f"    {league:<20s}: {t20i_bridge[league]} players also active in T20I (50+ balls)")


def analyze_transfer_performance(result):
    """3. Do players from weak leagues underperform their Elo in strong leagues?

    For each player stint in a new league, compare their entry Elo to their
    actual performance (Elo change during stint). If weak-league players are
    overrated, they should systematically LOSE Elo when entering strong leagues.
    """
    print("\n" + "="*80)
    print("3. CROSS-LEAGUE TRANSFER PERFORMANCE")
    print("   (Elo change during first stint in a new league)")
    print("="*80)

    stints = result["player_stints"]

    # For each player, find their FIRST stint in each league
    # Compare entry_bat to exit_bat: negative = lost Elo = overrated
    transfer_records = []
    for p, stint_list in stints.items():
        seen_leagues = set()
        for s in stint_list:
            lg = s["league"]
            if lg in seen_leagues or s["balls"] < 30:
                continue
            seen_leagues.add(lg)

            # What was their primary league before entering this one?
            prev_stints = [ps for ps in stint_list
                          if ps["date_start"] < s["date_start"]
                          and ps["balls"] >= 30]
            if not prev_stints:
                continue  # First ever stint, skip

            prev_league = prev_stints[-1]["league"]
            if prev_league == lg:
                continue

            bat_change = s["exit_bat"] - s["entry_bat"]
            bowl_change = s["exit_bowl"] - s["entry_bowl"]

            transfer_records.append({
                "player": p,
                "from_league": prev_league,
                "to_league": lg,
                "entry_bat_elo": s["entry_bat"],
                "bat_elo_change": bat_change,
                "entry_bowl_elo": s["entry_bowl"],
                "bowl_elo_change": bowl_change,
                "balls": s["balls"],
                "date": s["date_start"],
            })

    if not transfer_records:
        print("  No transfer records found.")
        return

    tr_df = pd.DataFrame(transfer_records)

    # Aggregate: from_league -> to_league average Elo change
    print(f"\n  Total transfers tracked: {len(tr_df)}")
    print(f"\n  Average BAT Elo change on transfer (negative = player was overrated):")
    print(f"  {'From':<20s} {'To':<20s} {'n':>5s} {'Avg ΔBat':>9s} {'Avg ΔBowl':>10s} {'Entry Bat':>10s}")
    print("  " + "-" * 78)

    # Group by (from, to) pairs with enough data
    for (fr, to), grp in tr_df.groupby(["from_league", "to_league"]):
        if len(grp) >= 5:
            avg_bat = grp["bat_elo_change"].mean()
            avg_bowl = grp["bowl_elo_change"].mean()
            avg_entry = grp["entry_bat_elo"].mean()
            print(f"  {fr:<20s} {to:<20s} {len(grp):>5d} {avg_bat:>+9.1f} {avg_bowl:>+10.1f} {avg_entry:>10.1f}")

    # Summary by tier transfer direction
    print(f"\n  Summary by tier direction:")
    tr_df["from_tier"] = tr_df["from_league"].map(TIER_MAP).fillna("other")
    tr_df["to_tier"] = tr_df["to_league"].map(TIER_MAP).fillna("other")

    for direction in [("tier3", "tier1"), ("tier3", "tier2"), ("tier2", "tier1"),
                      ("tier1", "tier2"), ("tier1", "tier3"), ("domestic", "tier1"),
                      ("other", "tier1"), ("other", "tier2")]:
        subset = tr_df[(tr_df["from_tier"] == direction[0]) & (tr_df["to_tier"] == direction[1])]
        if len(subset) >= 5:
            avg_bat = subset["bat_elo_change"].mean()
            avg_bowl = subset["bowl_elo_change"].mean()
            print(f"    {direction[0]:>10s} → {direction[1]:<10s}: n={len(subset):>4d}  "
                  f"ΔBat={avg_bat:>+6.1f}  ΔBowl={avg_bowl:>+6.1f}")


def analyze_prediction_residuals(result):
    """4. Do teams with many foreign players have biased predictions?

    If cross-league Elo is miscalibrated, teams with players from weaker leagues
    should be overpredicted (model says they'll win, but they don't).
    """
    print("\n" + "="*80)
    print("4. PREDICTION RESIDUALS BY FOREIGN PLAYER COMPOSITION")
    print("="*80)

    snaps = result["match_snapshots"]
    snaps = snaps[snaps["team_type"] == "club"].copy()  # franchise only
    snaps = snaps[snaps["team1_won"].notna()].copy()

    # Simple Elo-based prediction
    elo_diff = snaps["bat_elo_diff"] + snaps["bowl_elo_diff"]
    snaps["pred_prob"] = 1.0 / (1.0 + 10 ** (-elo_diff / 400))
    snaps["residual"] = snaps["team1_won"] - snaps["pred_prob"]

    # Total foreign players in match
    snaps["total_foreign"] = snaps["t1_foreign_count"] + snaps["t2_foreign_count"]
    snaps["foreign_imbalance"] = snaps["t1_foreign_count"] - snaps["t2_foreign_count"]

    # Bin by foreign player count
    print(f"\n  Residual by total foreign players in match (franchise only):")
    print(f"  {'Foreign Count':>14s} {'n':>6s} {'Mean Residual':>14s} {'Std':>8s}")
    print("  " + "-" * 46)

    for fc in sorted(snaps["total_foreign"].unique()):
        subset = snaps[snaps["total_foreign"] == fc]
        if len(subset) >= 20:
            print(f"  {fc:>14d} {len(subset):>6d} {subset['residual'].mean():>+14.4f} "
                  f"{subset['residual'].std():>8.3f}")

    # More interesting: does team with MORE foreign players win less than expected?
    print(f"\n  Does team1 win less than predicted when it has more foreign players?")
    print(f"  {'Foreign Imbalance':>18s} {'n':>6s} {'Mean Pred':>10s} {'Actual Win%':>12s} {'Gap':>8s}")
    print("  " + "-" * 58)
    for fi in sorted(snaps["foreign_imbalance"].unique()):
        subset = snaps[snaps["foreign_imbalance"] == fi]
        if len(subset) >= 20:
            pred = subset["pred_prob"].mean()
            actual = subset["team1_won"].mean()
            gap = actual - pred
            print(f"  {fi:>18d} {len(subset):>6d} {pred:>10.3f} {actual:>12.3f} {gap:>+8.3f}")

    # Per-league residual analysis
    print(f"\n  Per-league prediction bias (ball-Elo only, franchise):")
    print(f"  {'League':<20s} {'n':>6s} {'Mean Pred':>10s} {'Actual Win%':>12s} {'Bias':>8s} {'AUC':>6s}")
    print("  " + "-" * 66)
    from sklearn.metrics import roc_auc_score
    for league, grp in snaps.groupby("league"):
        if len(grp) >= 30 and league in FRANCHISE_LEAGUES:
            pred = grp["pred_prob"].mean()
            actual = grp["team1_won"].mean()
            bias = actual - pred
            try:
                auc = roc_auc_score(grp["team1_won"], grp["pred_prob"])
            except ValueError:
                auc = np.nan
            print(f"  {league:<20s} {len(grp):>6d} {pred:>10.3f} {actual:>12.3f} "
                  f"{bias:>+8.3f} {auc:>6.3f}")


def analyze_rating_trajectories(result):
    """5. Case studies: notable cross-league players."""
    print("\n" + "="*80)
    print("5. CROSS-LEAGUE PLAYER CASE STUDIES")
    print("="*80)

    stints = result["player_stints"]
    bat_elo = result["bat_elo"]
    bat_balls = result["bat_balls"]
    bowl_elo = result["bowl_elo"]
    bowl_balls = result["bowl_balls"]

    # Find players with most league diversity (3+ leagues, 100+ balls each)
    multi_league = []
    for p, stint_list in stints.items():
        leagues_with_balls = set()
        for s in stint_list:
            if s["balls"] >= 100 and s["league"] in FRANCHISE_LEAGUES:
                leagues_with_balls.add(s["league"])
        if len(leagues_with_balls) >= 3:
            total_balls = bat_balls.get(p, 0) + bowl_balls.get(p, 0)
            multi_league.append((p, len(leagues_with_balls), total_balls))

    multi_league.sort(key=lambda x: (-x[1], -x[2]))

    print(f"\n  Players active in 3+ franchise leagues (100+ balls each):")
    print(f"  Top 30 by league count:\n")

    for p, n_leagues, total_balls in multi_league[:30]:
        bat = bat_elo.get(p, 1500)
        bowl = bowl_elo.get(p, 1500)

        # Show their stint history
        franchise_stints = [s for s in stints[p] if s["league"] in FRANCHISE_LEAGUES and s["balls"] >= 30]
        stint_str = " → ".join(
            f"{s['league'][:3]}({s['entry_bat']:.0f}→{s['exit_bat']:.0f}, {s['balls']}b)"
            for s in franchise_stints[-5:]  # last 5 stints
        )
        print(f"  {p:<25s} leagues={n_leagues} bat={bat:.0f} bowl={bowl:.0f}  {stint_str}")

    # Specific case: players from BPL/LPL who entered IPL
    print(f"\n  ── BPL/LPL players entering IPL ──")
    for p, stint_list in stints.items():
        # Find if they played BPL/LPL then IPL
        played_weak = False
        ipl_entry = None
        for s in stint_list:
            if s["league"] in ("BPL", "LPL") and s["balls"] >= 50:
                played_weak = True
            if played_weak and s["league"] == "IPL" and s["balls"] >= 30:
                ipl_entry = s
                break
        if ipl_entry is not None:
            bat_delta = ipl_entry["exit_bat"] - ipl_entry["entry_bat"]
            print(f"  {p:<25s}  IPL entry bat={ipl_entry['entry_bat']:.0f}  "
                  f"Δ={bat_delta:+.1f}  balls={ipl_entry['balls']}  "
                  f"date={ipl_entry['date_start'][:10]}")

    # T20I-only players entering franchise leagues
    print(f"\n  ── T20I-primary players entering franchise leagues ──")
    player_league_balls = result["player_league_balls"]
    for p, stint_list in stints.items():
        lb = player_league_balls.get(p, {})
        other_balls = lb.get("Other", 0)
        franchise_balls = sum(b for l, b in lb.items() if l in FRANCHISE_LEAGUES)
        if other_balls >= 200 and franchise_balls < other_balls * 0.3:
            # T20I-primary player
            franchise_stints = [s for s in stint_list if s["league"] in FRANCHISE_LEAGUES and s["balls"] >= 30]
            if franchise_stints:
                for s in franchise_stints[:3]:
                    bat_delta = s["exit_bat"] - s["entry_bat"]
                    print(f"  {p:<25s}  {s['league']:<15s}  entry={s['entry_bat']:.0f}  "
                          f"Δ={bat_delta:+.1f}  balls={s['balls']}  "
                          f"T20I_balls={other_balls}")


def analyze_league_drift(result):
    """6. Do league pools drift over time?"""
    print("\n" + "="*80)
    print("6. LEAGUE RATING DRIFT OVER TIME")
    print("   (Average player bat Elo entering matches, by league and season)")
    print("="*80)

    lsr = result["league_season_ratings"]

    # Focus leagues
    focus = ["IPL", "BBL", "T20 Blast", "CPL", "PSL", "BPL", "Other"]
    seasons = sorted(set(s for (l, s) in lsr.keys() if s >= 2015))

    print(f"\n  {'Season':<8s}", end="")
    for lg in focus:
        print(f" {lg:>10s}", end="")
    print()
    print("  " + "-" * (8 + 11 * len(focus)))

    for season in seasons:
        print(f"  {season:<8d}", end="")
        for lg in focus:
            ratings = lsr.get((lg, season), [])
            if ratings:
                avg = np.mean(ratings)
                print(f" {avg:>10.1f}", end="")
            else:
                print(f" {'':>10s}", end="")
        print()


def analyze_isolated_pools(result):
    """7. Find players who are isolated in a single league — rating never tested."""
    print("\n" + "="*80)
    print("7. ISOLATED PLAYER POOLS")
    print("   (Players rated in one league only — never cross-tested)")
    print("="*80)

    player_league_balls = result["player_league_balls"]
    bat_elo = result["bat_elo"]
    bat_balls = result["bat_balls"]

    # Per league: fraction of players who ONLY play in that league
    league_isolation = defaultdict(lambda: {"total": 0, "isolated": 0, "isolated_elos": []})

    for p, lb in player_league_balls.items():
        significant_leagues = [l for l, b in lb.items() if b >= 50]
        if not significant_leagues:
            continue
        for lg in significant_leagues:
            league_isolation[lg]["total"] += 1
            if len(significant_leagues) == 1:
                league_isolation[lg]["isolated"] += 1
                if p in bat_elo:
                    league_isolation[lg]["isolated_elos"].append(bat_elo[p])

    print(f"\n  {'League':<20s} {'Total':>6s} {'Isolated':>9s} {'% Isolated':>11s} "
          f"{'Iso Bat Elo':>12s} {'Iso SD':>8s}")
    print("  " + "-" * 70)

    for league in sorted(league_isolation.keys(),
                        key=lambda l: league_isolation[l]["total"], reverse=True):
        info = league_isolation[league]
        if info["total"] < 10:
            continue
        pct = info["isolated"] / info["total"] * 100
        elos = info["isolated_elos"]
        avg_elo = np.mean(elos) if elos else 0
        sd_elo = np.std(elos) if len(elos) > 1 else 0
        print(f"  {league:<20s} {info['total']:>6d} {info['isolated']:>9d} {pct:>10.1f}% "
              f"{avg_elo:>12.1f} {sd_elo:>8.1f}")

    # Isolated players with extreme ratings — these are untested
    print(f"\n  Top isolated players with extreme bat Elo (never cross-tested, 100+ balls):")
    extreme_iso = []
    for p, lb in player_league_balls.items():
        significant_leagues = [l for l, b in lb.items() if b >= 50]
        if len(significant_leagues) == 1 and bat_balls.get(p, 0) >= 100:
            if p in bat_elo:
                extreme_iso.append((p, bat_elo[p], bat_balls[p], significant_leagues[0]))

    extreme_iso.sort(key=lambda x: -x[1])
    print(f"\n  HIGH (possibly overrated):")
    for p, elo, balls, lg in extreme_iso[:15]:
        print(f"    {p:<30s}  Elo={elo:7.1f}  balls={balls:5d}  league={lg}")
    print(f"\n  LOW (possibly underrated):")
    for p, elo, balls, lg in sorted(extreme_iso, key=lambda x: x[1])[:15]:
        print(f"    {p:<30s}  Elo={elo:7.1f}  balls={balls:5d}  league={lg}")


def analyze_t20i_inflation(result):
    """8. T20I mismatch inflation — do players from strong nations get inflated
    Elo by playing against weak T20I teams?"""
    print("\n" + "="*80)
    print("8. T20I MISMATCH INFLATION ANALYSIS")
    print("="*80)

    snaps = result["match_snapshots"]
    t20i = snaps[snaps["team_type"] == "international"].copy()

    if len(t20i) == 0:
        # team_type might be empty for "Other" league
        t20i = snaps[snaps["league"] == "Other"].copy()

    if len(t20i) == 0:
        print("  No T20I matches found.")
        return

    # Elo spread: how lopsided are T20I matches?
    t20i["elo_spread"] = abs(t20i["bat_elo_diff"])
    franchise = snaps[snaps["league"].isin(FRANCHISE_LEAGUES)].copy()
    franchise["elo_spread"] = abs(franchise["bat_elo_diff"])

    print(f"\n  Elo spread comparison (abs bat_elo_diff):")
    print(f"    T20I matches:     mean={t20i['elo_spread'].mean():.1f}  "
          f"median={t20i['elo_spread'].median():.1f}  "
          f"p90={t20i['elo_spread'].quantile(0.9):.1f}  n={len(t20i)}")
    if len(franchise) > 0:
        print(f"    Franchise matches: mean={franchise['elo_spread'].mean():.1f}  "
              f"median={franchise['elo_spread'].median():.1f}  "
              f"p90={franchise['elo_spread'].quantile(0.9):.1f}  n={len(franchise)}")

    # Mismatch games: large Elo spread
    mismatch = t20i[t20i["elo_spread"] > 50]
    print(f"\n  T20I matches with bat Elo spread > 50: {len(mismatch)} ({len(mismatch)/len(t20i)*100:.0f}%)")
    if len(franchise) > 0:
        franchise_mismatch = franchise[franchise["elo_spread"] > 50]
        print(f"  Franchise matches with bat Elo spread > 50: {len(franchise_mismatch)} ({len(franchise_mismatch)/len(franchise)*100:.0f}%)")

    # Are T20I batters systematically higher rated?
    bat_elo = result["bat_elo"]
    bat_balls = result["bat_balls"]
    player_league_balls = result["player_league_balls"]

    t20i_primary = []
    franchise_primary = []
    for p, lb in player_league_balls.items():
        if p not in bat_elo or bat_balls.get(p, 0) < 200:
            continue
        other = lb.get("Other", 0)
        fran = sum(b for l, b in lb.items() if l in FRANCHISE_LEAGUES)
        if other > fran and other >= 100:
            t20i_primary.append(bat_elo[p])
        elif fran > other and fran >= 100:
            franchise_primary.append(bat_elo[p])

    print(f"\n  Average bat Elo by player primary format (200+ total balls):")
    if t20i_primary:
        print(f"    T20I-primary players: mean={np.mean(t20i_primary):.1f}  "
              f"std={np.std(t20i_primary):.1f}  n={len(t20i_primary)}")
    if franchise_primary:
        print(f"    Franchise-primary:    mean={np.mean(franchise_primary):.1f}  "
              f"std={np.std(franchise_primary):.1f}  n={len(franchise_primary)}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("Loading data...")
    games = pd.read_parquet("data/parsed/games.parquet")
    deliveries = pd.read_parquet("data/parsed/deliveries.parquet")
    print(f"Games: {len(games)}, Deliveries: {len(deliveries):,}")

    print("\nComputing venue par scores...")
    venue_par_map = compute_venue_par(games)

    print("Replaying ball-Elo with cross-league tracking...")
    result = replay_ball_elo_with_tracking(deliveries, games, venue_par_map)

    print("\n" + "#"*80)
    print("# CROSS-LEAGUE DIAGNOSTIC REPORT")
    print("#"*80)

    league_avg = analyze_league_strength(result)
    analyze_league_connectivity(result)
    analyze_transfer_performance(result)
    analyze_prediction_residuals(result)
    analyze_rating_trajectories(result)
    analyze_league_drift(result)
    analyze_isolated_pools(result)
    analyze_t20i_inflation(result)

    print("\n" + "#"*80)
    print("# END OF DIAGNOSTIC")
    print("#"*80)


if __name__ == "__main__":
    main()
