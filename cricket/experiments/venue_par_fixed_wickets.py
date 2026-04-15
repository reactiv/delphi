"""Fix the wicket channel asymmetry in venue-par ball-Elo.

Bug: when par is venue-adjusted, the wicket bonus also scales with par.
At Chinnaswamy (par=180), bowlers get 12.5% more Elo per wicket than at
par=160. This ADDS venue bias instead of removing it.

Fix: use venue par for the run channel (expected runs), but fixed/global
par for the wicket channel (wicket bonus should be venue-independent).

Also tests: dropping venue_avg_score from the LR (the opus review's Test B).
If debiased Elo substitutes for the venue feature, this reveals it.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, log_loss
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cricket.features import _dls_resource
from src.cricket.venue_normalise import normalise_venue

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "parsed"

LEAGUE_GROUPS = {
    "IPL": {"Indian Premier League"},
    "BBL": {"Big Bash League"},
    "Blast": {"NatWest T20 Blast", "Vitality Blast", "Vitality Blast Men"},
    "CPL": {"Caribbean Premier League"},
    "PSL": {"Pakistan Super League"},
    "SA20": {"SA20", "Betway SA20"},
    "Hundred": {"The Hundred", "The Hundred Men"},
}

# Fitted Model B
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


def build_par_venue_ewma(games_df, global_halflife=300, venue_halflife=30,
                          shrinkage_n=10):
    """EWMA at both global and venue level."""
    g_alpha = 1 - np.exp(-np.log(2) / global_halflife)
    v_alpha = 1 - np.exp(-np.log(2) / venue_halflife)
    global_ewma = 160.0
    venue_ewma = {}
    venue_n = {}
    par_map = {}
    global_par_map = {}  # also track global EWMA per match (for fixed wicket par)

    for _, row in games_df.iterrows():
        venue = normalise_venue(row["venue"])
        base = global_ewma
        global_par_map[row["match_id"]] = base

        n = venue_n.get(venue, 0)
        if n >= 1:
            v_ewma = venue_ewma[venue]
            deviation = v_ewma - base
            n_eff = min(n, 2 * venue_halflife)
            weight = n_eff / (n_eff + shrinkage_n)
            par = base + weight * deviation
        else:
            par = base
        par_map[row["match_id"]] = par

        inn1 = row.get("inn1_runs")
        if pd.notna(inn1) and inn1 > 0:
            global_ewma = g_alpha * inn1 + (1 - g_alpha) * global_ewma
            prev = venue_ewma.get(venue)
            if prev is None:
                venue_ewma[venue] = float(inn1)
            else:
                venue_ewma[venue] = v_alpha * inn1 + (1 - v_alpha) * prev
            venue_n[venue] = venue_n.get(venue, 0) + 1

    return par_map, global_par_map


def build_par_expanding(games_df, shrinkage_k=10):
    """Expanding-window with shrinkage."""
    venue_scores = {}
    global_scores = []
    par_map = {}
    global_par_map = {}
    for _, row in games_df.iterrows():
        venue = normalise_venue(row["venue"])
        prior = venue_scores.get(venue, [])
        n = len(prior)
        global_mean = np.mean(global_scores) if global_scores else 160
        global_par_map[row["match_id"]] = global_mean
        if n >= 1:
            venue_mean = np.mean(prior)
            weight = n / (n + shrinkage_k)
            par_map[row["match_id"]] = global_mean + weight * (venue_mean - global_mean)
        else:
            par_map[row["match_id"]] = global_mean
        inn1 = row.get("inn1_runs")
        if pd.notna(inn1) and inn1 > 0:
            venue_scores.setdefault(venue, []).append(inn1)
            global_scores.append(inn1)
    return par_map, global_par_map


def run_ball_elo(deliveries, games, resource_fn, par_map, global_par_map=None,
                 k_per_ball=4, default=1500, wkt_k=3.0, wkt_normalizer=10.0,
                 fixed_wkt_par=False):
    """Ball-Elo with optional split par: venue par for runs, fixed for wickets.

    If fixed_wkt_par=True: wicket bonus uses global_par_map (or 160 fallback)
    instead of the venue-adjusted par. This prevents venue scaling in the
    wicket channel.
    """
    match_ids = games["match_id"].tolist()
    gi = games.set_index("match_id")
    ds = deliveries.sort_values(["match_id", "innings", "over", "ball"])
    dg = {m: g for m, g in ds.groupby("match_id")}

    bat_elo, bowl_elo = {}, {}
    records = []

    for mid in match_ids:
        row = gi.loc[mid]
        t1p, t2p = list(row["team1_players"]), list(row["team2_players"])
        records.append({
            "match_id": mid,
            "team1_bat_elo": np.mean([bat_elo.get(p, default) for p in t1p]),
            "team2_bat_elo": np.mean([bat_elo.get(p, default) for p in t2p]),
            "team1_bowl_elo": np.mean([bowl_elo.get(p, default) for p in t1p]),
            "team2_bowl_elo": np.mean([bowl_elo.get(p, default) for p in t2p]),
        })

        md = dg.get(mid)
        if md is None:
            continue

        inn1_runs = row.get("inn1_runs", 160)
        inn1_par = par_map.get(mid, 160)
        # Par for wicket channel
        if fixed_wkt_par and global_par_map:
            wkt_par_1st = global_par_map.get(mid, 160)
        else:
            wkt_par_1st = inn1_par

        for inn in [1, 2]:
            idl = md[md["innings"] == inn]
            wkts, legal = 0, 0
            # Run channel par
            run_par = inn1_runs if (inn == 2 and inn1_runs > 0) else inn1_par
            # Wicket channel par
            if fixed_wkt_par:
                wkt_par = inn1_runs if (inn == 2 and inn1_runs > 0) else wkt_par_1st
            else:
                wkt_par = run_par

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

                # Run channel: venue-adjusted par
                exp_ball = (rb - rnw) * run_par / 100
                actual = dl["batter_runs"]
                diff = (actual - exp_ball) * 0.5
                outcome = 1.0 / (1.0 + np.exp(-diff))

                batter, bowler = dl["batter"], dl["bowler"]
                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)
                ee = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                bat_elo[batter] = br + k_per_ball * (outcome - ee)
                bowl_elo[bowler] = bwr + k_per_ball * (ee - outcome)

                # Wicket channel: fixed or venue par
                if iw and wkt_k > 0:
                    wr = rnw - ra
                    wv = max(wr * wkt_par / 100, 0)
                    bonus = wkt_k * wv / wkt_normalizer
                    bowl_elo[bowler] += bonus
                    bat_elo[batter] -= bonus

    return pd.DataFrame(records), bat_elo, bowl_elo


def evaluate(ball_df, feat_base, features_list):
    """Walk-forward evaluation with configurable feature set."""
    feat = feat_base.drop(
        columns=[c for c in feat_base.columns
                 if c.startswith(("team1_bat_elo", "team2_bat_elo",
                                  "team1_bowl_elo", "team2_bowl_elo"))
                 or c in ("bat_elo_diff", "bowl_elo_diff", "bat_elo_wt_diff",
                           "bowl_elo_wt_diff", "death_bowl_elo_diff", "pp_bat_elo_diff")],
        errors="ignore",
    )
    feat = feat.merge(ball_df, on="match_id", how="left")
    feat["bat_elo_diff"] = feat["team1_bat_elo"] - feat["team2_bat_elo"]
    feat["bowl_elo_diff"] = feat["team1_bowl_elo"] - feat["team2_bowl_elo"]
    if "win_pct_diff_10" not in feat.columns:
        feat["win_pct_diff_10"] = feat.get("team1_win_pct_10", 0) - feat.get("team2_win_pct_10", 0)
    if "nrr_diff_10" not in feat.columns:
        feat["nrr_diff_10"] = feat.get("team1_nrr_10", 0) - feat.get("team2_nrr_10", 0)

    TARGET = "team1_won"
    preds = []
    for season in sorted(feat[feat["season"] >= 2018]["season"].unique()):
        tr = feat[(feat["season"] >= 2012) & (feat["season"] < season)].dropna(subset=[TARGET])
        te = feat[(feat["season"] == season) & (feat["team_type"] == "club")].dropna(subset=[TARGET])
        if len(te) == 0:
            continue
        pipe = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()),
                         ("lr", LogisticRegression(C=1, penalty="l1", solver="saga",
                                                    max_iter=5000, random_state=42))])
        pipe.fit(tr[features_list], tr[TARGET].astype(int))
        pdf = te[["match_id", "event", TARGET]].copy()
        pdf["prob"] = pipe.predict_proba(te[features_list])[:, 1]
        preds.append(pdf)

    preds = pd.concat(preds)
    y = preds[TARGET].astype(int)
    auc = roc_auc_score(y, preds["prob"])
    ll = log_loss(y, preds["prob"])

    la = {}
    for nm, evts in LEAGUE_GROUPS.items():
        lp = preds[preds["event"].isin(evts)]
        if len(lp) >= 30 and lp[TARGET].astype(int).nunique() == 2:
            la[nm] = roc_auc_score(lp[TARGET].astype(int), lp["prob"])
    return auc, ll, la


FEATURES_9 = ["elo_prob", "venue_avg_score", "venue_bat_first_pct",
              "toss_venue_advantage", "team1_home",
              "bat_elo_diff", "bowl_elo_diff", "win_pct_diff_10", "nrr_diff_10"]

# Test B: drop venue_avg_score
FEATURES_NO_VENUE = ["elo_prob", "venue_bat_first_pct",
                      "toss_venue_advantage", "team1_home",
                      "bat_elo_diff", "bowl_elo_diff", "win_pct_diff_10", "nrr_diff_10"]

ELITE_BOWLERS = ["JJ Bumrah", "SL Malinga", "DW Steyn", "SP Narine", "Rashid Khan"]


def print_result(label, auc, ll, la, elapsed, bowl_elo, base_auc):
    d = f"  ΔAUC={auc - base_auc:+.4f}"
    print(f"\n  {label}")
    print(f"    AUC={auc:.4f}  LL={ll:.4f}{d}  ({elapsed:.0f}s)")
    ipl = la.get("IPL", 0)
    bbl = la.get("BBL", 0)
    blast = la.get("Blast", 0)
    psl = la.get("PSL", 0)
    print(f"    IPL={ipl:.3f}  BBL={bbl:.3f}  Blast={blast:.3f}  PSL={psl:.3f}")
    bowl_sorted = sorted(bowl_elo.items(), key=lambda x: x[1], reverse=True)
    nb = len(bowl_sorted)
    for p in ELITE_BOWLERS:
        if p in bowl_elo:
            rank = sum(1 for _, v in bowl_sorted if v > bowl_elo[p]) + 1
            print(f"    {p:25s} rank {rank:5d}/{nb}")


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    feat_base = pd.read_parquet(DATA_DIR / "features.parquet")

    # Build par maps
    expanding_par, expanding_global = build_par_expanding(games, shrinkage_k=10)
    fixed_par = {row["match_id"]: 160 for _, row in games.iterrows()}
    fixed_global = fixed_par.copy()

    ewma_configs = []
    for vhl in [15, 20, 30]:
        for sk in [5, 10, 20]:
            pm, gm = build_par_venue_ewma(games, 300, vhl, sk)
            ewma_configs.append((f"ewma_v{vhl}_k{sk}", pm, gm))

    # =====================================================================
    # Part 1: Test wicket channel fix with 9-feature LR
    # =====================================================================
    print("\n" + "=" * 70)
    print("PART 1: Wicket channel fix (9-feature LR)")
    print("wkt_scaled = wicket bonus scales with venue par (current behavior)")
    print("wkt_fixed = wicket bonus uses global par (the fix)")
    print("=" * 70)

    base_auc = None
    results = []

    configs = [
        ("fixed_160", fixed_par, fixed_global, False),
        ("expanding_k10 wkt_scaled", expanding_par, expanding_global, False),
        ("expanding_k10 wkt_fixed", expanding_par, expanding_global, True),
    ]
    for name, pm, gm in ewma_configs:
        configs.append((f"{name} wkt_scaled", pm, gm, False))
        configs.append((f"{name} wkt_fixed", pm, gm, True))

    for label, pm, gm, fwp in configs:
        t0 = time.time()
        bdf, be, boe = run_ball_elo(deliveries, games, _fitted_b_lookup, pm,
                                     global_par_map=gm, fixed_wkt_par=fwp)
        auc, ll, la = evaluate(bdf, feat_base, FEATURES_9)
        elapsed = time.time() - t0
        if base_auc is None:
            base_auc = auc
        print_result(label, auc, ll, la, elapsed, boe, base_auc)
        results.append({"label": label, "auc": auc, "ll": ll, "la": la})

    # =====================================================================
    # Part 2: Test B — drop venue_avg_score from LR
    # =====================================================================
    print("\n" + "=" * 70)
    print("PART 2: Test B — LR without venue_avg_score (8 features)")
    print("If debiased Elo substitutes for venue feature, ΔAUC should improve")
    print("=" * 70)

    base_auc_nv = None
    results_nv = []

    configs_nv = [
        ("fixed_160", fixed_par, fixed_global, False),
        ("expanding_k10 wkt_fixed", expanding_par, expanding_global, True),
    ]
    for name, pm, gm in ewma_configs:
        if "k10" in name:  # only test shrinkage=10
            configs_nv.append((f"{name} wkt_fixed", pm, gm, True))

    for label, pm, gm, fwp in configs_nv:
        t0 = time.time()
        bdf, be, boe = run_ball_elo(deliveries, games, _fitted_b_lookup, pm,
                                     global_par_map=gm, fixed_wkt_par=fwp)
        auc, ll, la = evaluate(bdf, feat_base, FEATURES_NO_VENUE)
        elapsed = time.time() - t0
        if base_auc_nv is None:
            base_auc_nv = auc
        print_result(f"[no venue_avg] {label}", auc, ll, la, elapsed, boe, base_auc_nv)
        results_nv.append({"label": label, "auc": auc, "ll": ll, "la": la})

    # =====================================================================
    # Summary
    # =====================================================================
    print("\n" + "=" * 70)
    print("SUMMARY — Part 1: 9-feature LR (with venue_avg_score)")
    print("=" * 70)
    print(f"\n  {'Config':35s} {'AUC':>7s} {'ΔAUC':>7s} {'LL':>7s} {'IPL':>6s} {'BBL':>6s} {'Blast':>6s}")
    print("  " + "-" * 80)
    for r in results:
        d = r["auc"] - results[0]["auc"]
        print(f"  {r['label']:35s} {r['auc']:.4f} {d:+7.4f} {r['ll']:.4f} "
              f"{r['la'].get('IPL', 0):.3f} {r['la'].get('BBL', 0):.3f} {r['la'].get('Blast', 0):.3f}")

    print(f"\n  SUMMARY — Part 2: 8-feature LR (without venue_avg_score)")
    print("  " + "-" * 80)
    for r in results_nv:
        d = r["auc"] - results_nv[0]["auc"]
        print(f"  {r['label']:35s} {r['auc']:.4f} {d:+7.4f} {r['ll']:.4f} "
              f"{r['la'].get('IPL', 0):.3f} {r['la'].get('BBL', 0):.3f} {r['la'].get('Blast', 0):.3f}")


if __name__ == "__main__":
    main()
