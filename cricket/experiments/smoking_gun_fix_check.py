"""Check if learned DLS / venue-par fixes the smoking gun player biases.

Run ball-Elo under each config and compare player ratings + home/away splits
for Kohli (RCB/Chinnaswamy) and Ashwin (CSK/Chepauk).
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cricket.features import _dls_resource
from src.cricket.venue_normalise import normalise_venue

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "parsed"

# Fitted Model B table (from venue_par_ball_elo.py)
_FITTED_PARAMS_B = [5.893059, 0.262321, 0.005489, -3.097951, 0.288546, 0.852728]
_FITTED_B_TABLE = np.zeros((10, 21))
_z0_full = np.exp(_FITTED_PARAMS_B[0])
_b_full = np.exp(_FITTED_PARAMS_B[3])
_par_val = _z0_full * (1 - np.exp(-_b_full * 20.0**_FITTED_PARAMS_B[5]))
for _w in range(10):
    for _ov in range(21):
        p0, p1, p2, q0, q1, c = _FITTED_PARAMS_B
        z0 = np.exp(p0 - p1 * _w - p2 * _w**2)
        b = np.exp(q0 + q1 * _w)
        val = z0 * (1 - np.exp(-b * float(_ov)**c))
        _FITTED_B_TABLE[_w, _ov] = val / _par_val * 100

def _fitted_b_lookup(overs_remaining, wickets_lost):
    overs_remaining = max(0.0, min(20.0, float(overs_remaining)))
    wickets_lost = max(0, min(9, int(wickets_lost)))
    ov_floor = int(overs_remaining)
    ov_ceil = min(20, ov_floor + 1)
    frac = overs_remaining - ov_floor
    return (_FITTED_B_TABLE[wickets_lost, ov_floor] +
            frac * (_FITTED_B_TABLE[wickets_lost, ov_ceil] - _FITTED_B_TABLE[wickets_lost, ov_floor]))


def build_venue_avg(games_df, shrinkage_k=10, use_normalised=False):
    venue_scores = {}
    global_scores = []
    venue_avg_map = {}
    for _, row in games_df.iterrows():
        v = normalise_venue(row["venue"]) if use_normalised else row["venue"]
        prior = venue_scores.get(v, [])
        n = len(prior)
        global_mean = np.mean(global_scores) if global_scores else 160
        if n >= 1:
            venue_mean = np.mean(prior)
            weight = n / (n + shrinkage_k)
            venue_avg_map[row["match_id"]] = global_mean + weight * (venue_mean - global_mean)
        else:
            venue_avg_map[row["match_id"]] = global_mean
        inn1 = row.get("inn1_runs")
        if pd.notna(inn1) and inn1 > 0:
            venue_scores.setdefault(v, []).append(inn1)
            global_scores.append(inn1)
    return venue_avg_map


IPL_HOME = {
    "Royal Challengers Bangalore": ["M Chinnaswamy Stadium", "M Chinnaswamy Stadium, Bengaluru", "M.Chinnaswamy Stadium"],
    "Royal Challengers Bengaluru": ["M Chinnaswamy Stadium", "M Chinnaswamy Stadium, Bengaluru", "M.Chinnaswamy Stadium"],
    "Chennai Super Kings": ["MA Chidambaram Stadium, Chepauk, Chennai", "MA Chidambaram Stadium, Chepauk", "MA Chidambaram Stadium"],
    "Mumbai Indians": ["Wankhede Stadium, Mumbai", "Wankhede Stadium"],
    "Kolkata Knight Riders": ["Eden Gardens, Kolkata", "Eden Gardens"],
    "Delhi Capitals": ["Arun Jaitley Stadium, Delhi", "Arun Jaitley Stadium", "Feroz Shah Kotla"],
    "Delhi Daredevils": ["Arun Jaitley Stadium, Delhi", "Arun Jaitley Stadium", "Feroz Shah Kotla"],
    "Sunrisers Hyderabad": ["Rajiv Gandhi International Stadium, Uppal, Hyderabad",
                             "Rajiv Gandhi International Stadium, Uppal",
                             "Rajiv Gandhi International Stadium"],
    "Gujarat Titans": ["Narendra Modi Stadium, Ahmedabad"],
    "Lucknow Super Giants": ["Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow",
                              "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium"],
}

FOCUS_BATTERS = ["V Kohli", "AB de Villiers", "MS Dhoni", "SK Raina",
                 "DA Warner", "RR Pant", "Shubman Gill", "F du Plessis",
                 "KL Rahul", "S Dhawan", "SR Watson"]
FOCUS_BOWLERS = ["R Ashwin", "YS Chahal", "JJ Bumrah", "SL Malinga",
                 "DJ Bravo", "SP Narine", "Rashid Khan", "B Kumar",
                 "Mohammed Siraj", "HV Patel"]


def run_ball_elo_with_tracking(deliveries, games, resource_fn, venue_avg_map,
                                use_venue_par=False, k_per_ball=4, wkt_k=3.0,
                                wkt_normalizer=10.0):
    """Ball-Elo that also tracks per-delivery updates for focus players."""
    match_ids = games["match_id"].tolist()
    gi = games.set_index("match_id")
    ds = deliveries.sort_values(["match_id", "innings", "over", "ball"])
    dg = {m: g for m, g in ds.groupby("match_id")}

    venue_map = games.set_index("match_id")["venue"].to_dict()
    event_map = games.set_index("match_id")["event"].to_dict()

    bat_elo, bowl_elo = {}, {}
    delivery_records = []  # per-delivery tracking for focus players

    focus_set = set(FOCUS_BATTERS + FOCUS_BOWLERS)

    for mid in match_ids:
        row = gi.loc[mid]
        venue = row["venue"]
        event = row.get("event", "")

        # Determine home teams
        team1, team2 = row["team1"], row["team2"]

        md = dg.get(mid)
        if md is None:
            continue

        inn1_runs = row.get("inn1_runs", 160)
        if use_venue_par:
            inn1_par = venue_avg_map.get(mid, 160)
        else:
            inn1_par = 160

        for inn in [1, 2]:
            idl = md[md["innings"] == inn]
            wkts, legal = 0, 0
            inn_par = inn1_runs if (inn == 2 and inn1_runs > 0) else inn1_par

            batting_team = team1 if inn == 1 else team2

            for _, dl in idl.iterrows():
                if not dl["is_legal"]:
                    continue

                ov_rem = (120 - legal) / 6
                rb = resource_fn(ov_rem, wkts)
                wb = wkts
                legal += 1
                iw = dl["is_wicket"]
                if iw:
                    wkts += 1
                ov_a = (120 - legal) / 6
                rnw = resource_fn(ov_a, wb)
                ra = resource_fn(ov_a, wkts)

                exp_ball = (rb - rnw) * inn_par / 100
                actual = dl["batter_runs"]
                residual = actual - exp_ball

                diff = residual * 0.5
                outcome = 1.0 / (1.0 + np.exp(-diff))

                batter, bowler = dl["batter"], dl["bowler"]
                br = bat_elo.get(batter, 1500)
                bwr = bowl_elo.get(bowler, 1500)
                ee = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                bat_update = k_per_ball * (outcome - ee)
                bowl_update = k_per_ball * (ee - outcome)

                bat_elo[batter] = br + bat_update
                bowl_elo[bowler] = bwr + bowl_update

                wkt_bonus = 0
                if iw and wkt_k > 0:
                    wr = rnw - ra
                    wv = max(wr * inn_par / 100, 0)
                    wkt_bonus = wkt_k * wv / wkt_normalizer
                    bowl_elo[bowler] += wkt_bonus
                    bat_elo[batter] -= wkt_bonus

                if batter in focus_set or bowler in focus_set:
                    # Check if batter is home
                    home_venues = IPL_HOME.get(batting_team, [])
                    is_home = venue in home_venues

                    delivery_records.append({
                        "batter": batter,
                        "bowler": bowler,
                        "venue": venue,
                        "event": event,
                        "innings": inn,
                        "inn_par": inn_par,
                        "expected_runs": exp_ball,
                        "actual_runs": actual,
                        "residual": residual,
                        "bat_update": bat_update - (wkt_bonus if iw else 0),
                        "bowl_update": bowl_update + (wkt_bonus if iw else 0),
                        "is_home_bat": is_home,
                        "batting_team": batting_team,
                    })

    return bat_elo, bowl_elo, pd.DataFrame(delivery_records)


def analyze_player(ddf, player, role="batter", ipl_only=True):
    """Analyze home/away splits for a player."""
    if role == "batter":
        pdf = ddf[ddf["batter"] == player]
        resid_col = "residual"
        update_col = "bat_update"
    else:
        pdf = ddf[ddf["bowler"] == player]
        resid_col = "residual"
        update_col = "bowl_update"

    if ipl_only:
        pdf = pdf[pdf["event"].str.contains("Indian Premier League", na=False)]

    # For bowlers, home is based on bowling team (not batting team)
    if role == "bowler":
        # Infer bowler's team — they bowl when the other team bats
        # We need to check if the venue is their team's home
        # This is approximate — use the bowling team's home venues
        pdf = pdf.copy()
        # We'll use the negative of is_home_bat as a proxy
        # (if batting team is home, bowling team is away, and vice versa)
        pdf["is_home"] = ~pdf["is_home_bat"]
    else:
        pdf = pdf.copy()
        pdf["is_home"] = pdf["is_home_bat"]

    # 1st innings only for clean comparison
    pdf1 = pdf[pdf["innings"] == 1]
    home = pdf1[pdf1["is_home"]]
    away = pdf1[~pdf1["is_home"]]

    if len(home) < 30 or len(away) < 30:
        return None

    home_resid = home[resid_col].mean()
    away_resid = away[resid_col].mean()
    home_update = home[update_col].mean()
    away_update = away[update_col].mean()
    t, p = stats.ttest_ind(home[resid_col], away[resid_col])

    return {
        "player": player,
        "role": role,
        "home_balls": len(home),
        "away_balls": len(away),
        "home_resid": home_resid,
        "away_resid": away_resid,
        "resid_gap": home_resid - away_resid,
        "home_update": home_update,
        "away_update": away_update,
        "update_gap": home_update - away_update,
        "home_par": home["inn_par"].mean(),
        "away_par": away["inn_par"].mean(),
        "p_value": p,
    }


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    venue_avg_raw = build_venue_avg(games, shrinkage_k=10, use_normalised=False)
    venue_avg_norm = build_venue_avg(games, shrinkage_k=10, use_normalised=True)

    # Show improvement from normalisation for key venues
    print("\nVenue par comparison (raw vs normalised) for recent IPL games:")
    games_idx = games.set_index("match_id")
    for venue_frag in ["Chinnaswamy", "Chidambaram", "Jaitley", "Eden Gardens"]:
        recent = games[(games["venue"].str.contains(venue_frag, na=False)) &
                       (games["season"] >= 2023) &
                       (games["event"].str.contains("Indian Premier League", na=False))]
        if len(recent) > 0:
            mid = recent.iloc[-1]["match_id"]
            raw_par = venue_avg_raw.get(mid, 160)
            norm_par = venue_avg_norm.get(mid, 160)
            actual = recent["inn1_runs"].mean()
            print(f"  {venue_frag:20s} raw_par={raw_par:.0f}  norm_par={norm_par:.0f}  actual_avg={actual:.0f}")

    configs = [
        ("Production (DLS, par=160)",
         _dls_resource, False, {}),
        ("Model B + venue-par raw (k=10)",
         _fitted_b_lookup, True, venue_avg_raw),
        ("Model B + venue-par NORM (k=10)",
         _fitted_b_lookup, True, venue_avg_norm),
    ]

    all_results = {}
    for label, resource_fn, use_venue_par, vmap in configs:
        print(f"\nRunning: {label}...")
        t0 = time.time()
        bat_elo, bowl_elo, ddf = run_ball_elo_with_tracking(
            deliveries, games, resource_fn, vmap if vmap else venue_avg_raw,
            use_venue_par=use_venue_par,
        )
        elapsed = time.time() - t0
        print(f"  Done ({elapsed:.0f}s), {len(ddf):,} tracked deliveries")
        all_results[label] = {
            "bat_elo": bat_elo, "bowl_elo": bowl_elo, "ddf": ddf,
        }

    # =====================================================================
    # Compare smoking gun players across configs
    # =====================================================================
    print("\n" + "=" * 80)
    print("SMOKING GUN BATTERS: Home vs Away DLS residuals")
    print("=" * 80)

    for player in FOCUS_BATTERS:
        rows = []
        for label in [c[0] for c in configs]:
            r = analyze_player(all_results[label]["ddf"], player, "batter")
            if r is not None:
                r["config"] = label
                r["final_elo"] = all_results[label]["bat_elo"].get(player, 1500)
                rows.append(r)

        if not rows:
            continue

        print(f"\n  {player}")
        print(f"  {'Config':40s} {'HomeRes':>8s} {'AwayRes':>8s} {'Gap':>8s} "
              f"{'HomePar':>7s} {'AwayPar':>7s} {'Elo':>6s} {'p':>10s}")
        print("  " + "-" * 100)
        for r in rows:
            sig = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 else "*" if r["p_value"] < 0.05 else ""
            print(f"  {r['config']:40s} {r['home_resid']:+8.3f} {r['away_resid']:+8.3f} "
                  f"{r['resid_gap']:+8.3f} {r['home_par']:7.0f} {r['away_par']:7.0f} "
                  f"{r['final_elo']:6.0f} {r['p_value']:10.3e} {sig}")

    print("\n" + "=" * 80)
    print("SMOKING GUN BOWLERS: Home vs Away DLS residuals")
    print("(Positive residual = batter scored more = bad for bowler)")
    print("=" * 80)

    for player in FOCUS_BOWLERS:
        rows = []
        for label in [c[0] for c in configs]:
            r = analyze_player(all_results[label]["ddf"], player, "bowler")
            if r is not None:
                r["config"] = label
                r["final_elo"] = all_results[label]["bowl_elo"].get(player, 1500)
                rows.append(r)

        if not rows:
            continue

        print(f"\n  {player}")
        print(f"  {'Config':40s} {'HomeRes':>8s} {'AwayRes':>8s} {'Gap':>8s} "
              f"{'HomePar':>7s} {'AwayPar':>7s} {'Elo':>6s} {'p':>10s}")
        print("  " + "-" * 100)
        for r in rows:
            sig = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 else "*" if r["p_value"] < 0.05 else ""
            print(f"  {r['config']:40s} {r['home_resid']:+8.3f} {r['away_resid']:+8.3f} "
                  f"{r['resid_gap']:+8.3f} {r['home_par']:7.0f} {r['away_par']:7.0f} "
                  f"{r['final_elo']:6.0f} {r['p_value']:10.3e} {sig}")

    # =====================================================================
    # Summary: did the gap shrink?
    # =====================================================================
    print("\n" + "=" * 80)
    print("SUMMARY: Home-Away residual gap reduction")
    print("=" * 80)

    config_names = [c[0] for c in configs]
    print(f"\n  {'Player':20s} {'Role':7s}", end="")
    for cn in config_names:
        short = cn[:15]
        print(f" {short:>15s}", end="")
    print()
    print("  " + "-" * (30 + 16 * len(config_names)))

    for player in FOCUS_BATTERS:
        gaps = []
        for label in config_names:
            r = analyze_player(all_results[label]["ddf"], player, "batter")
            gaps.append(r["resid_gap"] if r else None)
        if gaps[0] is None:
            continue
        print(f"  {player:20s} {'bat':7s}", end="")
        for g in gaps:
            if g is not None:
                print(f" {g:+15.3f}", end="")
            else:
                print(f" {'N/A':>15s}", end="")
        print()

    for player in FOCUS_BOWLERS:
        gaps = []
        for label in config_names:
            r = analyze_player(all_results[label]["ddf"], player, "bowler")
            gaps.append(r["resid_gap"] if r else None)
        if gaps[0] is None:
            continue
        print(f"  {player:20s} {'bowl':7s}", end="")
        for g in gaps:
            if g is not None:
                print(f" {g:+15.3f}", end="")
            else:
                print(f" {'N/A':>15s}", end="")
        print()


if __name__ == "__main__":
    main()
