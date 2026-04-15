"""Do high-scoring and low-scoring venues have different resource curve shapes?

If yes, then venue-par adjustment (same shape, different total) is wrong.
The resource distribution itself — how scoring is allocated across overs
and wickets — changes with the ground.

Test: split venues into terciles by average score, build separate empirical
resource tables for each, and compare:
1. Per-ball resource consumed by over (powerplay vs middle vs death)
2. Wicket cost by phase
3. Boundary contribution to death-over acceleration
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cricket.features import _dls_resource, _DLS_T20_TABLE

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "parsed"


def build_empirical_table(deliveries_inn1, games_idx, match_ids):
    """Build empirical remaining-runs table from 1st innings data.

    Returns: sums[overs_remaining][wickets_lost], counts[...],
             and per-ball scoring rate by over.
    """
    sums = np.zeros((21, 10))
    counts = np.zeros((21, 10))

    # Also track per-ball stats by over
    over_runs = {ov: [] for ov in range(20)}
    over_boundaries = {ov: [] for ov in range(20)}
    over_sixes = {ov: [] for ov in range(20)}
    over_wickets = {ov: [] for ov in range(20)}

    for mid in match_ids:
        if mid not in games_idx.index:
            continue
        g = games_idx.loc[mid]
        final = g["inn1_runs"]
        if pd.isna(final) or final <= 0:
            continue

        grp = deliveries_inn1.get(mid)
        if grp is None:
            continue

        legal, wkts, runs = 0, 0, 0
        for _, dl in grp.iterrows():
            if dl["is_legal"]:
                remaining = final - runs
                ov = min(int((120 - legal) / 6), 20)
                w = min(wkts, 9)
                sums[ov][w] += remaining
                counts[ov][w] += 1

                over_num = dl["over"]
                if 0 <= over_num < 20:
                    over_runs[over_num].append(dl["batter_runs"])
                    over_boundaries[over_num].append(int(dl["is_boundary"]))
                    over_sixes[over_num].append(int(dl["is_six"]))
                    over_wickets[over_num].append(int(dl["is_wicket"]))

                legal += 1
                runs += dl["total_runs"]
                if dl["is_wicket"]:
                    wkts += 1
            else:
                runs += dl["total_runs"]

    return sums, counts, over_runs, over_boundaries, over_sixes, over_wickets


def table_to_pct(sums, counts):
    """Convert empirical remaining runs to % resource table."""
    table = np.zeros((21, 10))
    for ov in range(21):
        for w in range(10):
            if counts[ov][w] > 10:
                table[ov][w] = sums[ov][w] / counts[ov][w]
            else:
                table[ov][w] = np.nan

    # Normalize: 20 overs, 0 wickets = 100%
    par = table[20][0] if not np.isnan(table[20][0]) else 160
    pct = table / par * 100
    return pct, par


def per_ball_resource(pct_table, par):
    """Compute per-ball resource consumed at each over (0 wickets lost)."""
    rpb = np.zeros(20)
    for ov in range(20):
        ov_rem_before = 20 - ov  # overs remaining before this over
        ov_rem_after = 20 - ov - 1  # after this over (6 balls)
        if not np.isnan(pct_table[ov_rem_before][0]) and not np.isnan(pct_table[ov_rem_after][0]):
            resource_consumed = pct_table[ov_rem_before][0] - pct_table[ov_rem_after][0]
            rpb[ov] = resource_consumed * par / 100 / 6  # per ball
    return rpb


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")

    # Pre-filter and group
    games_idx = games.set_index("match_id")
    inn1 = deliveries[deliveries["innings"] == 1].sort_values(["match_id", "over", "ball"])
    inn1_by_match = {mid: grp for mid, grp in inn1.groupby("match_id")}

    # Compute venue averages (all data, for splitting)
    venue_avg = games.groupby("venue").agg(
        n=("inn1_runs", "count"),
        mean_score=("inn1_runs", "mean"),
    ).reset_index()
    venue_avg = venue_avg[venue_avg["n"] >= 5]

    # Split into terciles
    tercile_bounds = venue_avg["mean_score"].quantile([1/3, 2/3]).values
    low_venues = set(venue_avg[venue_avg["mean_score"] <= tercile_bounds[0]]["venue"])
    mid_venues = set(venue_avg[(venue_avg["mean_score"] > tercile_bounds[0]) &
                               (venue_avg["mean_score"] <= tercile_bounds[1])]["venue"])
    high_venues = set(venue_avg[venue_avg["mean_score"] > tercile_bounds[1]]["venue"])

    low_matches = games[games["venue"].isin(low_venues)]["match_id"].tolist()
    mid_matches = games[games["venue"].isin(mid_venues)]["match_id"].tolist()
    high_matches = games[games["venue"].isin(high_venues)]["match_id"].tolist()

    print(f"\nVenue terciles (venues with >=5 matches):")
    print(f"  Low scoring:  {len(low_venues)} venues, {len(low_matches)} matches, "
          f"avg <= {tercile_bounds[0]:.0f}")
    print(f"  Mid scoring:  {len(mid_venues)} venues, {len(mid_matches)} matches, "
          f"avg {tercile_bounds[0]:.0f}-{tercile_bounds[1]:.0f}")
    print(f"  High scoring: {len(high_venues)} venues, {len(high_matches)} matches, "
          f"avg > {tercile_bounds[1]:.0f}")

    # Build empirical tables for each tercile
    print("\nBuilding empirical resource tables...")
    results = {}
    for label, match_ids in [("LOW", low_matches), ("MID", mid_matches), ("HIGH", high_matches)]:
        sums, counts, ov_runs, ov_bdry, ov_six, ov_wkt = build_empirical_table(
            inn1_by_match, games_idx, match_ids
        )
        pct, par = table_to_pct(sums, counts)
        rpb = per_ball_resource(pct, par)
        results[label] = {
            "sums": sums, "counts": counts, "pct": pct, "par": par, "rpb": rpb,
            "over_runs": ov_runs, "over_bdry": ov_bdry,
            "over_six": ov_six, "over_wkt": ov_wkt,
        }
        print(f"  {label}: par={par:.1f} runs")

    # =====================================================================
    # PART 1: Per-ball resource consumption by over (0 wickets)
    # =====================================================================
    print("\n" + "=" * 70)
    print("PART 1: Per-ball expected runs by over (0 wickets lost)")
    print("How resources are distributed across the innings")
    print("=" * 70)

    # Also compute DLS for reference
    dls_rpb = np.zeros(20)
    for ov in range(20):
        ov_rem_before = 20 - ov
        ov_rem_after = 20 - ov - 1
        dls_rpb[ov] = (_dls_resource(ov_rem_before, 0) - _dls_resource(ov_rem_after, 0)) * 160 / 100 / 6

    print(f"\n  {'Over':>4s}  {'LOW rpb':>8s} {'MID rpb':>8s} {'HIGH rpb':>8s} {'DLS rpb':>8s}  "
          f"{'LOW/MID':>8s} {'HIGH/MID':>8s}")
    print("  " + "-" * 65)
    for ov in range(20):
        low_rpb = results["LOW"]["rpb"][ov]
        mid_rpb = results["MID"]["rpb"][ov]
        high_rpb = results["HIGH"]["rpb"][ov]
        ratio_low = low_rpb / mid_rpb if mid_rpb > 0 else 0
        ratio_high = high_rpb / mid_rpb if mid_rpb > 0 else 0
        print(f"  {ov:4d}  {low_rpb:8.3f} {mid_rpb:8.3f} {high_rpb:8.3f} {dls_rpb[ov]:8.3f}  "
              f"{ratio_low:8.3f} {ratio_high:8.3f}")

    # Phase-level summary
    print(f"\n  Phase summary (runs per ball):")
    print(f"  {'Phase':12s} {'LOW':>8s} {'MID':>8s} {'HIGH':>8s} {'HIGH/LOW':>9s} {'DLS':>8s}")
    print("  " + "-" * 55)
    for phase_name, phase_overs in [("Powerplay", range(0, 6)),
                                      ("Middle", range(6, 15)),
                                      ("Death", range(15, 20))]:
        for label in ["LOW", "MID", "HIGH"]:
            r = results[label]
        low_phase = np.mean([results["LOW"]["rpb"][o] for o in phase_overs])
        mid_phase = np.mean([results["MID"]["rpb"][o] for o in phase_overs])
        high_phase = np.mean([results["HIGH"]["rpb"][o] for o in phase_overs])
        dls_phase = np.mean([dls_rpb[o] for o in phase_overs])
        ratio = high_phase / low_phase if low_phase > 0 else 0
        print(f"  {phase_name:12s} {low_phase:8.3f} {mid_phase:8.3f} {high_phase:8.3f} "
              f"{ratio:9.2f}x {dls_phase:8.3f}")

    # =====================================================================
    # PART 2: Normalized resource curves (shape comparison)
    # =====================================================================
    print("\n" + "=" * 70)
    print("PART 2: NORMALIZED resource curves (same total = 100%)")
    print("If shapes are identical, all three columns should match.")
    print("Differences = the resource DISTRIBUTION changes with venue.")
    print("=" * 70)

    # Normalize each to percentage of total resources
    print(f"\n  {'Over':>4s}  {'LOW %':>8s} {'MID %':>8s} {'HIGH %':>8s} {'DLS %':>8s}  "
          f"{'HIGH-LOW':>9s}")
    print("  " + "-" * 55)

    low_total = sum(results["LOW"]["rpb"])
    mid_total = sum(results["MID"]["rpb"])
    high_total = sum(results["HIGH"]["rpb"])
    dls_total = sum(dls_rpb)

    shape_diffs = []
    for ov in range(20):
        low_pct = results["LOW"]["rpb"][ov] / low_total * 100 if low_total > 0 else 0
        mid_pct = results["MID"]["rpb"][ov] / mid_total * 100 if mid_total > 0 else 0
        high_pct = results["HIGH"]["rpb"][ov] / high_total * 100 if high_total > 0 else 0
        dls_pct = dls_rpb[ov] / dls_total * 100 if dls_total > 0 else 0
        diff = high_pct - low_pct
        shape_diffs.append(diff)
        print(f"  {ov:4d}  {low_pct:8.2f} {mid_pct:8.2f} {high_pct:8.2f} {dls_pct:8.2f}  "
              f"{diff:+9.3f}")

    # Phase-normalized
    print(f"\n  Normalized phase share (% of innings resources):")
    print(f"  {'Phase':12s} {'LOW %':>8s} {'MID %':>8s} {'HIGH %':>8s} {'HIGH-LOW':>9s}")
    print("  " + "-" * 45)
    for phase_name, phase_overs in [("Powerplay", range(0, 6)),
                                      ("Middle", range(6, 15)),
                                      ("Death", range(15, 20))]:
        low_share = sum(results["LOW"]["rpb"][o] for o in phase_overs) / low_total * 100
        mid_share = sum(results["MID"]["rpb"][o] for o in phase_overs) / mid_total * 100
        high_share = sum(results["HIGH"]["rpb"][o] for o in phase_overs) / high_total * 100
        diff = high_share - low_share
        print(f"  {phase_name:12s} {low_share:8.1f} {mid_share:8.1f} {high_share:8.1f} "
              f"{diff:+9.2f}pp")

    # =====================================================================
    # PART 3: The mechanism — boundary rates by phase and venue type
    # =====================================================================
    print("\n" + "=" * 70)
    print("PART 3: WHY shapes differ — boundary/six rates by phase")
    print("=" * 70)

    print(f"\n  Actual runs per ball by phase and venue type:")
    print(f"  {'Phase':12s} {'':6s} {'LOW':>8s} {'MID':>8s} {'HIGH':>8s} {'H/L ratio':>9s}")
    print("  " + "-" * 50)

    for phase_name, phase_overs in [("Powerplay", range(0, 6)),
                                      ("Middle", range(6, 15)),
                                      ("Death", range(15, 20))]:
        for stat_name, stat_dict_key in [("Runs/ball", "over_runs"),
                                           ("Bdry rate", "over_bdry"),
                                           ("Six rate", "over_six"),
                                           ("Wkt rate", "over_wkt")]:
            vals = {}
            for label in ["LOW", "MID", "HIGH"]:
                phase_vals = []
                for ov in phase_overs:
                    phase_vals.extend(results[label][stat_dict_key][ov])
                vals[label] = np.mean(phase_vals) if phase_vals else 0

            ratio = vals["HIGH"] / vals["LOW"] if vals["LOW"] > 0 else 0
            print(f"  {phase_name:12s} {stat_name:6s} {vals['LOW']:8.3f} "
                  f"{vals['MID']:8.3f} {vals['HIGH']:8.3f} {ratio:9.2f}x")
        print()

    # =====================================================================
    # PART 4: Wicket values by venue type
    # =====================================================================
    print("=" * 70)
    print("PART 4: Wicket values by venue type and phase")
    print("Resource cost of losing a wicket (in runs)")
    print("=" * 70)

    print(f"\n  Wicket value (0→1 wkt) by overs remaining:")
    print(f"  {'Overs rem':>9s}  {'LOW':>8s} {'MID':>8s} {'HIGH':>8s} {'DLS':>8s}  {'H/L':>6s}")
    print("  " + "-" * 50)
    for ov_rem in [20, 15, 10, 5, 3, 1]:
        vals = {}
        for label in ["LOW", "MID", "HIGH"]:
            pct = results[label]["pct"]
            par = results[label]["par"]
            if not np.isnan(pct[ov_rem][0]) and not np.isnan(pct[ov_rem][1]):
                wv = (pct[ov_rem][0] - pct[ov_rem][1]) * par / 100
            else:
                wv = np.nan
            vals[label] = wv
        dls_wv = (_dls_resource(ov_rem, 0) - _dls_resource(ov_rem, 1)) * 160 / 100
        ratio = vals["HIGH"] / vals["LOW"] if vals["LOW"] > 0 else 0
        print(f"  {ov_rem:9d}  {vals['LOW']:8.1f} {vals['MID']:8.1f} "
              f"{vals['HIGH']:8.1f} {dls_wv:8.1f}  {ratio:6.2f}x")

    # Normalized wicket values (as % of par)
    print(f"\n  Wicket value as % of par (normalized — shape only):")
    print(f"  {'Overs rem':>9s}  {'LOW %':>8s} {'MID %':>8s} {'HIGH %':>8s} {'H-L':>8s}")
    print("  " + "-" * 45)
    for ov_rem in [20, 15, 10, 5, 3, 1]:
        vals = {}
        for label in ["LOW", "MID", "HIGH"]:
            pct = results[label]["pct"]
            if not np.isnan(pct[ov_rem][0]) and not np.isnan(pct[ov_rem][1]):
                vals[label] = pct[ov_rem][0] - pct[ov_rem][1]
            else:
                vals[label] = np.nan
        diff = vals.get("HIGH", 0) - vals.get("LOW", 0)
        print(f"  {ov_rem:9d}  {vals.get('LOW', np.nan):8.2f} {vals.get('MID', np.nan):8.2f} "
              f"{vals.get('HIGH', np.nan):8.2f} {diff:+8.2f}")

    # =====================================================================
    # PART 5: Statistical test — are the shapes significantly different?
    # =====================================================================
    print("\n" + "=" * 70)
    print("PART 5: Statistical test — are shapes significantly different?")
    print("=" * 70)

    # Per-delivery: compute DLS residual, split by phase and venue type
    # Then test: is the phase×venue interaction significant?
    legal = deliveries[(deliveries["innings"] == 1) & (deliveries["is_legal"])].copy()
    legal["venue"] = legal["match_id"].map(games.set_index("match_id")["venue"])

    # Tag venue type
    def venue_type(v):
        if v in high_venues:
            return "HIGH"
        elif v in low_venues:
            return "LOW"
        elif v in mid_venues:
            return "MID"
        return None

    legal["venue_type"] = legal["venue"].map(venue_type)
    legal = legal.dropna(subset=["venue_type"])

    # Tag phase
    legal["phase"] = pd.cut(legal["over"], bins=[-1, 5, 14, 19],
                             labels=["powerplay", "middle", "death"])

    # Compute runs per ball by phase × venue type
    phase_venue = legal.groupby(["phase", "venue_type"]).agg(
        mean_runs=("batter_runs", "mean"),
        n=("batter_runs", "count"),
        boundary_rate=("is_boundary", "mean"),
        six_rate=("is_six", "mean"),
    ).reset_index()

    print(f"\n  Runs per ball by phase × venue type:")
    pv = phase_venue.pivot(index="phase", columns="venue_type", values="mean_runs")
    print(pv.to_string())

    # The key ratio: death/powerplay scoring by venue type
    print(f"\n  Death/Powerplay scoring ratio (higher = more back-loaded):")
    for vt in ["LOW", "MID", "HIGH"]:
        pp = phase_venue[(phase_venue["phase"] == "powerplay") &
                          (phase_venue["venue_type"] == vt)]["mean_runs"].values[0]
        death = phase_venue[(phase_venue["phase"] == "death") &
                             (phase_venue["venue_type"] == vt)]["mean_runs"].values[0]
        ratio = death / pp if pp > 0 else 0
        print(f"    {vt:5s}: death/pp = {ratio:.3f}  (pp={pp:.3f}, death={death:.3f})")

    # Two-way ANOVA approximation: is the interaction significant?
    # Test: does the death-vs-powerplay gap differ between HIGH and LOW venues?
    pp_high = legal[(legal["phase"] == "powerplay") & (legal["venue_type"] == "HIGH")]["batter_runs"]
    pp_low = legal[(legal["phase"] == "powerplay") & (legal["venue_type"] == "LOW")]["batter_runs"]
    death_high = legal[(legal["phase"] == "death") & (legal["venue_type"] == "HIGH")]["batter_runs"]
    death_low = legal[(legal["phase"] == "death") & (legal["venue_type"] == "LOW")]["batter_runs"]

    # Interaction test: (death_high - pp_high) vs (death_low - pp_low)
    # Use bootstrap for the difference-in-differences
    high_gap = death_high.mean() - pp_high.mean()
    low_gap = death_low.mean() - pp_low.mean()
    interaction = high_gap - low_gap

    print(f"\n  Death-powerplay gap:")
    print(f"    HIGH venues: {high_gap:+.4f} runs/ball")
    print(f"    LOW venues:  {low_gap:+.4f} runs/ball")
    print(f"    Interaction (HIGH gap - LOW gap): {interaction:+.4f}")

    # Bootstrap CI for interaction
    np.random.seed(42)
    n_boot = 5000
    boot_interactions = []
    for _ in range(n_boot):
        dh = death_high.sample(len(death_high), replace=True).mean()
        ph = pp_high.sample(len(pp_high), replace=True).mean()
        dl = death_low.sample(len(death_low), replace=True).mean()
        pl = pp_low.sample(len(pp_low), replace=True).mean()
        boot_interactions.append((dh - ph) - (dl - pl))

    boot_arr = np.array(boot_interactions)
    ci_lo, ci_hi = np.percentile(boot_arr, [2.5, 97.5])
    p_boot = np.mean(boot_arr <= 0)  # one-sided: is interaction > 0?

    print(f"    Bootstrap 95% CI: [{ci_lo:+.4f}, {ci_hi:+.4f}]")
    print(f"    p(interaction <= 0) = {p_boot:.4f}")
    if ci_lo > 0:
        print(f"    SIGNIFICANT: high-scoring venues have steeper death-over acceleration")
    else:
        print(f"    Not significant at 95% level")

    # Same for boundary rates
    print(f"\n  Boundary rate interaction (death - powerplay, HIGH vs LOW):")
    bdry_pp_high = legal[(legal["phase"] == "powerplay") & (legal["venue_type"] == "HIGH")]["is_boundary"]
    bdry_pp_low = legal[(legal["phase"] == "powerplay") & (legal["venue_type"] == "LOW")]["is_boundary"]
    bdry_death_high = legal[(legal["phase"] == "death") & (legal["venue_type"] == "HIGH")]["is_boundary"]
    bdry_death_low = legal[(legal["phase"] == "death") & (legal["venue_type"] == "LOW")]["is_boundary"]

    bdry_high_gap = bdry_death_high.mean() - bdry_pp_high.mean()
    bdry_low_gap = bdry_death_low.mean() - bdry_pp_low.mean()
    bdry_interaction = bdry_high_gap - bdry_low_gap
    print(f"    HIGH venues boundary gap: {bdry_high_gap:+.4f}")
    print(f"    LOW venues boundary gap:  {bdry_low_gap:+.4f}")
    print(f"    Interaction: {bdry_interaction:+.4f}")

    # =====================================================================
    # SUMMARY
    # =====================================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    pp_share_low = sum(results["LOW"]["rpb"][o] for o in range(6)) / low_total * 100
    pp_share_high = sum(results["HIGH"]["rpb"][o] for o in range(6)) / high_total * 100
    death_share_low = sum(results["LOW"]["rpb"][o] for o in range(15, 20)) / low_total * 100
    death_share_high = sum(results["HIGH"]["rpb"][o] for o in range(15, 20)) / high_total * 100

    print(f"""
  Resource curve shapes ARE {'different' if ci_lo > 0 else 'similar'} between high and low scoring venues.

  Powerplay share:  LOW={pp_share_low:.1f}%  HIGH={pp_share_high:.1f}%  (diff={pp_share_high - pp_share_low:+.1f}pp)
  Death share:      LOW={death_share_low:.1f}%  HIGH={death_share_high:.1f}%  (diff={death_share_high - death_share_low:+.1f}pp)

  Death/PP ratio:   LOW={low_gap:+.4f}  HIGH={high_gap:+.4f}  interaction={interaction:+.4f}

  Implication: {'Venue-par (scaling same curve) is INSUFFICIENT. Need venue-specific resource shapes.' if ci_lo > 0 else 'Venue-par (scaling same curve) is a reasonable approximation.'}
""")


if __name__ == "__main__":
    main()
