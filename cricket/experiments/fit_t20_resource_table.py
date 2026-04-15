#!/usr/bin/env python3
"""Fit the DLS parametric formula to actual T20 data.

DLS resource formula: Z(u, w) = Z0(w) * (1 - exp(-b(w) * u))
  u = overs remaining, w = wickets lost
  Z0(w) = asymptotic remaining runs at wicket state w
  b(w) = decay rate at wicket state w

20 parameters total. Fit from first-innings T20 data. Produces a smooth
table that drops into the existing Elo system as a DLS replacement.
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, log_loss
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cricket.features import _DLS_T20_TABLE, _dls_resource

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "parsed"

LEAGUE_GROUPS = {
    "IPL": {"Indian Premier League"},
    "BBL": {"Big Bash League"},
    "Blast": {"NatWest T20 Blast", "Vitality Blast", "Vitality Blast Men"},
    "CPL": {"Caribbean Premier League"},
}


def dls_formula(u, z0, b):
    """DLS resource formula: Z(u) = z0 * (1 - exp(-b * u))."""
    return z0 * (1.0 - np.exp(-b * u))


def build_empirical_remaining(deliveries, games, max_season=None):
    """Compute average remaining runs at each (overs_remaining, wickets_lost).

    Returns DataFrame with columns: overs_remaining, wickets_lost, remaining_runs, n.
    """
    games_idx = games.set_index("match_id")
    del_sorted = deliveries.sort_values(["match_id", "innings", "over", "ball"])
    del_inn1 = del_sorted[del_sorted["innings"] == 1]

    # Accumulate per (overs_remaining_int, wickets) bucket
    sums = np.zeros((21, 11))
    counts = np.zeros((21, 11))

    for mid, grp in del_inn1.groupby("match_id"):
        if mid not in games_idx.index:
            continue
        game = games_idx.loc[mid]
        if max_season and game["season"] >= max_season:
            continue
        final = game["inn1_runs"]
        if pd.isna(final) or final <= 0:
            continue

        legal = 0
        wkts = 0
        runs = 0
        for _, dl in grp.iterrows():
            if dl["is_legal"]:
                remaining = final - runs
                ov_rem = min(int((120 - legal) / 6), 20)
                w = min(wkts, 10)
                sums[ov_rem][w] += remaining
                counts[ov_rem][w] += 1
                legal += 1
                runs += dl["total_runs"]
                if dl["is_wicket"]:
                    wkts += 1
            else:
                runs += dl["total_runs"]

    rows = []
    for ov in range(21):
        for w in range(11):
            if counts[ov][w] > 0:
                rows.append({
                    "overs_remaining": ov,
                    "wickets_lost": w,
                    "remaining_runs": sums[ov][w] / counts[ov][w],
                    "n": int(counts[ov][w]),
                })
    return pd.DataFrame(rows)


def fit_resource_parameters(empirical_df):
    """Fit Z0(w) and b(w) for each wicket state.

    Returns arrays z0[0..10] and b[0..10].
    """
    z0_arr = np.zeros(11)
    b_arr = np.zeros(11)

    for w in range(11):
        data = empirical_df[empirical_df["wickets_lost"] == w].copy()
        if len(data) < 3:
            # Fallback: extrapolate from adjacent
            z0_arr[w] = z0_arr[max(w - 1, 0)] * 0.8
            b_arr[w] = b_arr[max(w - 1, 0)]
            continue

        u = data["overs_remaining"].values.astype(float)
        y = data["remaining_runs"].values

        # Filter out u=0 (remaining=0 by definition, not informative)
        mask = u > 0
        u = u[mask]
        y = y[mask]

        if len(u) < 2:
            z0_arr[w] = y.max() if len(y) > 0 else 50
            b_arr[w] = 0.1
            continue

        # Initial guesses from data
        z0_init = y.max() * 1.2  # asymptote above max observed
        b_init = 0.1

        try:
            popt, _ = curve_fit(
                dls_formula, u, y,
                p0=[z0_init, b_init],
                bounds=([10, 0.01], [500, 1.0]),
                maxfev=5000,
            )
            z0_arr[w] = popt[0]
            b_arr[w] = popt[1]
        except (RuntimeError, ValueError):
            z0_arr[w] = z0_init
            b_arr[w] = b_init

    return z0_arr, b_arr


def generate_resource_table(z0, b, par=None):
    """Generate resource percentage table from fitted parameters.

    Returns ndarray [10][21] in the same format as _DLS_T20_TABLE.
    Rows: wickets 0-9, Columns: overs remaining 0-20.
    Values: percentage of resources remaining (0-100).
    """
    if par is None:
        par = dls_formula(20, z0[0], b[0])  # normalize to 0-wicket, 20-over value

    table = np.zeros((10, 21))
    for w in range(10):
        for ov in range(21):
            remaining = dls_formula(ov, z0[w], b[w])
            table[w, ov] = remaining / par * 100

    return table, par


def resource_lookup(table, overs_remaining, wickets_lost):
    """Look up resource % from fitted table (same interface as _dls_resource)."""
    overs_remaining = max(0, min(20, overs_remaining))
    wickets_lost = max(0, min(9, wickets_lost))
    ov_floor = int(overs_remaining)
    ov_ceil = min(20, ov_floor + 1)
    frac = overs_remaining - ov_floor
    r_floor = table[wickets_lost, ov_floor]
    r_ceil = table[wickets_lost, ov_ceil]
    return r_floor + frac * (r_ceil - r_floor)


def run_ball_elo(deliveries, games, table_func, config):
    """Ball-by-ball Elo using either DLS or fitted table."""
    K = config.get("k_per_ball", 4)
    default = 1500
    wkt_k = config.get("wkt_k", 0)
    wkt_norm = config.get("wkt_normalizer", 10.0)

    match_ids = games["match_id"].tolist()
    games_idx = games.set_index("match_id")
    del_sorted = deliveries.sort_values(["match_id", "innings", "over", "ball"])
    del_by_match = {m: g for m, g in del_sorted.groupby("match_id")}

    bat_elo, bowl_elo = {}, {}
    records = []

    for mid in match_ids:
        row = games_idx.loc[mid]
        t1p, t2p = list(row["team1_players"]), list(row["team2_players"])
        records.append({
            "match_id": mid,
            "team1_bat_elo": np.mean([bat_elo.get(p, default) for p in t1p]),
            "team2_bat_elo": np.mean([bat_elo.get(p, default) for p in t2p]),
            "team1_bowl_elo": np.mean([bowl_elo.get(p, default) for p in t1p]),
            "team2_bowl_elo": np.mean([bowl_elo.get(p, default) for p in t2p]),
        })

        match_dels = del_by_match.get(mid)
        if match_dels is None:
            continue

        inn1_runs = row.get("inn1_runs", 160)
        for inn in [1, 2]:
            inn_dels = match_dels[match_dels["innings"] == inn]
            wkts, legal = 0, 0
            inn_par = inn1_runs if (inn == 2 and inn1_runs > 0) else 160

            for _, dl in inn_dels.iterrows():
                if not dl["is_legal"]:
                    continue

                ov_rem = (120 - legal) / 6
                res_before = table_func(ov_rem, wkts)
                wkts_before = wkts

                legal += 1
                is_wkt = dl["is_wicket"]
                if is_wkt:
                    wkts += 1
                ov_rem_after = (120 - legal) / 6

                res_no_wkt = table_func(ov_rem_after, wkts_before)
                res_after = table_func(ov_rem_after, wkts)

                exp_ball = (res_before - res_no_wkt) * inn_par / 100
                actual = dl["batter_runs"]

                diff = (actual - exp_ball) * 0.5
                outcome = 1.0 / (1.0 + np.exp(-diff))

                batter, bowler = dl["batter"], dl["bowler"]
                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)
                elo_exp = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                bat_elo[batter] = br + K * (outcome - elo_exp)
                bowl_elo[bowler] = bwr + K * (elo_exp - outcome)

                if is_wkt and wkt_k > 0:
                    wkt_res = res_no_wkt - res_after
                    wkt_val = wkt_res * inn_par / 100
                    bonus = wkt_k * wkt_val / wkt_norm
                    bowl_elo[bowler] += bonus
                    bat_elo[batter] -= bonus

    return pd.DataFrame(records), bat_elo, bowl_elo


def evaluate(ball_df, feat_base):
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
    feat["win_pct_diff_10"] = feat["team1_win_pct_10"] - feat["team2_win_pct_10"]
    feat["nrr_diff_10"] = feat["team1_nrr_10"] - feat["team2_nrr_10"]

    FEATURES = [
        "elo_prob", "venue_avg_score", "venue_bat_first_pct",
        "toss_venue_advantage", "team1_home",
        "bat_elo_diff", "bowl_elo_diff",
        "win_pct_diff_10", "nrr_diff_10",
    ]
    TARGET = "team1_won"
    preds = []
    for season in sorted(feat[feat["season"] >= 2018]["season"].unique()):
        tr = feat[(feat["season"] >= 2012) & (feat["season"] < season)].dropna(subset=[TARGET])
        te = feat[(feat["season"] == season) & (feat["team_type"] == "club")].dropna(subset=[TARGET])
        if len(te) == 0:
            continue
        pipe = Pipeline([
            ("i", SimpleImputer(strategy="median")),
            ("s", StandardScaler()),
            ("lr", LogisticRegression(C=1, penalty="l1", solver="saga",
                                      max_iter=5000, random_state=42)),
        ])
        pipe.fit(tr[FEATURES], tr[TARGET].astype(int))
        pdf = te[["match_id", "event", TARGET]].copy()
        pdf["prob"] = pipe.predict_proba(te[FEATURES])[:, 1]
        preds.append(pdf)

    preds = pd.concat(preds)
    y = preds[TARGET].astype(int)
    auc = roc_auc_score(y, preds["prob"])
    ll = log_loss(y, preds["prob"])

    league_aucs = {}
    for name, events in LEAGUE_GROUPS.items():
        lp = preds[preds["event"].isin(events)]
        if len(lp) >= 30 and lp[TARGET].astype(int).nunique() == 2:
            league_aucs[name] = roc_auc_score(lp[TARGET].astype(int), lp["prob"])
    return auc, ll, league_aucs


ELITE_PACERS = ["JJ Bumrah", "SL Malinga", "TA Boult", "DW Steyn", "DJ Bravo", "B Kumar"]
ELITE_SPINNERS = ["SP Narine", "Rashid Khan", "YS Chahal", "Imran Tahir", "A Zampa"]


def print_result(label, auc, ll, la, elapsed, bowl_elo, base_auc=None):
    d = f"  ΔAUC={auc - base_auc:+.4f}" if base_auc else ""
    leagues = "  ".join(f"{n}={a:.3f}" for n, a in sorted(la.items()))
    print(f"  {label:<50s}  AUC={auc:.4f}  LL={ll:.4f}{d}  ({elapsed:.0f}s)")
    print(f"    {leagues}")

    bowl_sorted = sorted(bowl_elo.items(), key=lambda x: x[1], reverse=True)
    n = len(bowl_sorted)
    for p in ELITE_PACERS[:4] + ELITE_SPINNERS[:2]:
        if p in bowl_elo:
            rank = sum(1 for _, v in bowl_sorted if v > bowl_elo[p]) + 1
            print(f"    {p:25s} rank {rank:5d}/{n}")


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    feat_base = pd.read_parquet(DATA_DIR / "features.parquet")

    # ── Compute empirical remaining runs ──────────────────────────────────
    print("\nComputing empirical remaining runs (pre-2018 for fitting)...")
    emp = build_empirical_remaining(deliveries, games, max_season=2018)
    print(f"  {len(emp)} (overs, wickets) cells with data")

    # ── Fit parametric DLS formula ────────────────────────────────────────
    print("\nFitting Z(u,w) = Z0(w) * (1 - exp(-b(w) * u))...")
    z0, b = fit_resource_parameters(emp)

    print("\n  Fitted parameters:")
    print(f"  {'Wickets':>8s}  {'Z0':>8s}  {'b':>8s}  {'Z(20)':>8s}")
    print(f"  {'─' * 40}")
    for w in range(10):
        z20 = dls_formula(20, z0[w], b[w])
        print(f"  {w:>8d}  {z0[w]:>8.1f}  {b[w]:>8.4f}  {z20:>8.1f}")

    # Generate table
    fitted_table, par = generate_resource_table(z0, b)

    # ── Compare fitted vs DLS table ──────────────────────────────────────
    print(f"\n  Fitted table (par={par:.1f}) vs DLS (par=160):")
    print(f"  {'Overs rem':>10s}  {'Wkts':>5s}  {'Fitted %':>9s}  {'DLS %':>6s}  {'Δ':>6s}  "
          f"{'Fitted RPB':>10s}  {'DLS RPB':>8s}  {'Fit wkt':>8s}  {'DLS wkt':>8s}")
    print(f"  {'─' * 95}")

    for ov, w in [(20, 0), (15, 1), (15, 3), (10, 2), (10, 4),
                   (5, 3), (5, 5), (3, 3), (2, 4), (1, 3), (1, 6)]:
        fit_r = resource_lookup(fitted_table, ov, w)
        dls_r = _dls_resource(ov, w)
        delta = fit_r - dls_r

        # RPB (resource per ball)
        fit_rpb = (resource_lookup(fitted_table, ov, w) - resource_lookup(fitted_table, ov - 1/6, w)) * par / 100
        dls_rpb = (_dls_resource(ov, w) - _dls_resource(ov - 1/6, w)) * 160 / 100

        # Wicket value
        fit_wkt = (resource_lookup(fitted_table, ov - 1/6, w) - resource_lookup(fitted_table, ov - 1/6, min(w + 1, 9))) * par / 100
        dls_wkt = (_dls_resource(ov - 1/6, w) - _dls_resource(ov - 1/6, min(w + 1, 9))) * 160 / 100

        print(f"  {ov:>10d}  {w:>5d}  {fit_r:>9.1f}  {dls_r:>6.1f}  {delta:>+6.1f}  "
              f"{fit_rpb:>10.3f}  {dls_rpb:>8.3f}  {fit_wkt:>8.2f}  {dls_wkt:>8.2f}")

    # Also compute on recent data to check era shift
    print("\nFitting on pre-2024 data (more recent)...")
    emp_recent = build_empirical_remaining(deliveries, games, max_season=2024)
    z0r, br = fit_resource_parameters(emp_recent)
    fitted_recent, par_recent = generate_resource_table(z0r, br)

    print(f"  Death-over RPB comparison (5 overs remaining, 3 wickets):")
    for label, tbl, p in [("DLS", None, 160), ("Fitted pre-2018", fitted_table, par),
                           ("Fitted pre-2024", fitted_recent, par_recent)]:
        if tbl is None:
            rpb = (_dls_resource(5, 3) - _dls_resource(5 - 1/6, 3)) * p / 100
        else:
            rpb = (resource_lookup(tbl, 5, 3) - resource_lookup(tbl, 5 - 1/6, 3)) * p / 100
        print(f"    {label:20s}: RPB = {rpb:.3f}")

    # ── Test in Elo system ────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("ELO EVALUATION: Fitted T20 table vs DLS")
    print("=" * 70)

    # Production baseline
    t0 = time.time()
    bdf, be, boe = run_ball_elo(deliveries, games, _dls_resource, {
        "k_per_ball": 4, "wkt_k": 3.0, "wkt_normalizer": 10.0,
    })
    auc, ll, la = evaluate(bdf, feat_base)
    print_result("production (DLS + sigmoid + wkt)", auc, ll, la, time.time() - t0, boe)
    BASE = auc

    # DLS sigmoid only
    t0 = time.time()
    bdf, be, boe = run_ball_elo(deliveries, games, _dls_resource, {"k_per_ball": 4})
    auc, ll, la = evaluate(bdf, feat_base)
    print_result("DLS sigmoid (no wkt bonus)", auc, ll, la, time.time() - t0, boe, BASE)

    # Fitted table (pre-2018) — tests generalization
    fit_func_2018 = lambda ov, w: resource_lookup(fitted_table, ov, w)
    for wk in [0, 2.0, 3.0, 4.0]:
        t0 = time.time()
        bdf, be, boe = run_ball_elo(deliveries, games, fit_func_2018, {
            "k_per_ball": 4, "wkt_k": wk, "wkt_normalizer": 10.0,
        })
        auc, ll, la = evaluate(bdf, feat_base)
        lbl = f"fitted(pre-2018) sigmoid wk={wk}"
        print_result(lbl, auc, ll, la, time.time() - t0, boe, BASE)

    # Fitted table (pre-2024) — uses more data
    fit_func_2024 = lambda ov, w: resource_lookup(fitted_recent, ov, w)
    for wk in [0, 3.0, 4.0]:
        t0 = time.time()
        bdf, be, boe = run_ball_elo(deliveries, games, fit_func_2024, {
            "k_per_ball": 4, "wkt_k": wk, "wkt_normalizer": 10.0,
        })
        auc, ll, la = evaluate(bdf, feat_base)
        lbl = f"fitted(pre-2024) sigmoid wk={wk}"
        print_result(lbl, auc, ll, la, time.time() - t0, boe, BASE)

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
