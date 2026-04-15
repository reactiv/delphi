#!/usr/bin/env python3
"""Fit a smooth, monotone T20 resource table from data.

The DLS formula Z(u,w) = Z0(w) * (1 - exp(-b(w) * u)) has 20 free parameters
when fit per-wicket independently. This causes curve crossings (negative
wicket values) because adjacent wicket states aren't coupled.

This script fits all parameters jointly using smooth functions of w:
  Z0(w) = exp(p0 - p1*w - p2*w^2)   # decreasing asymptote
  b(w)  = exp(q0 + q1*w)             # increasing decay rate

5 parameters total. Curve crossings (negative wicket values) can occur
when Z0(w)*b(w) increases with w (i.e., q1 > p1). The fitted T20 model
has q1 slightly > p1, reflecting that losing 1-2 early wickets barely
reduces T20 scoring potential. Negative values are clamped to zero.

Also tests a modified formula with a power term:
  Z(u,w) = Z0(w) * (1 - exp(-b(w) * u^c))
where c < 1 flattens the curve, giving more realistic early-over per-ball
values (DLS exponential underestimates powerplay scoring rate by ~45%).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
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

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "parsed"

LEAGUE_GROUPS = {
    "IPL": {"Indian Premier League"},
    "BBL": {"Big Bash League"},
    "Blast": {"NatWest T20 Blast", "Vitality Blast", "Vitality Blast Men"},
    "CPL": {"Caribbean Premier League"},
}


def build_empirical(deliveries, games, max_season=None):
    """Compute average remaining runs at each (overs_remaining, wickets_lost)."""
    games_idx = games.set_index("match_id")
    del_inn1 = deliveries[deliveries["innings"] == 1].sort_values(
        ["match_id", "over", "ball"]
    )
    sums = np.zeros((21, 10))
    counts = np.zeros((21, 10))

    for mid, grp in del_inn1.groupby("match_id"):
        if mid not in games_idx.index:
            continue
        g = games_idx.loc[mid]
        if max_season and g["season"] >= max_season:
            continue
        final = g["inn1_runs"]
        if pd.isna(final) or final <= 0:
            continue
        legal, wkts, runs = 0, 0, 0
        for _, dl in grp.iterrows():
            if dl["is_legal"]:
                remaining = final - runs
                ov = min(int((120 - legal) / 6), 20)
                w = min(wkts, 9)
                sums[ov][w] += remaining
                counts[ov][w] += 1
                legal += 1
                runs += dl["total_runs"]
                if dl["is_wicket"]:
                    wkts += 1
            else:
                runs += dl["total_runs"]

    return sums, counts


# ── Model A: Standard DLS (joint fit, 5 params) ─────────────────────────

def model_a_predict(params, u_arr, w_arr):
    """Z(u,w) = Z0(w) * (1 - exp(-b(w) * u))
    Z0(w) = exp(p0 - p1*w - p2*w^2), b(w) = exp(q0 + q1*w)
    """
    p0, p1, p2, q0, q1 = params
    z0 = np.exp(p0 - p1 * w_arr - p2 * w_arr ** 2)
    b = np.exp(q0 + q1 * w_arr)
    return z0 * (1 - np.exp(-b * u_arr))


# ── Model B: Power-modified DLS (6 params) ───────────────────────────────

def model_b_predict(params, u_arr, w_arr):
    """Z(u,w) = Z0(w) * (1 - exp(-b(w) * u^c))
    Extra parameter c stretches/compresses the time axis.
    c < 1: flatter early, steeper late (better for T20 death-over acceleration)
    """
    p0, p1, p2, q0, q1, c = params
    z0 = np.exp(p0 - p1 * w_arr - p2 * w_arr ** 2)
    b = np.exp(q0 + q1 * w_arr)
    return z0 * (1 - np.exp(-b * np.power(np.maximum(u_arr, 0), c)))


# ── Model C: Sum of two exponentials (7 params) ─────────────────────────

def model_c_predict(params, u_arr, w_arr):
    """Z(u,w) = Z0(w) * (α*(1-exp(-b1(w)*u)) + (1-α)*(1-exp(-b2*u)))
    Two exponentials: b1 varies by wicket (captures wicket-dependent dynamics),
    b2 is global (captures common T20 scoring rhythm).
    α controls the mix.
    """
    p0, p1, p2, q0, q1, b2_log, alpha_logit = params
    z0 = np.exp(p0 - p1 * w_arr - p2 * w_arr ** 2)
    b1 = np.exp(q0 + q1 * w_arr)
    b2 = np.exp(b2_log)
    alpha = 1.0 / (1.0 + np.exp(-alpha_logit))  # sigmoid -> (0,1)
    term1 = alpha * (1 - np.exp(-b1 * u_arr))
    term2 = (1 - alpha) * (1 - np.exp(-b2 * u_arr))
    return z0 * (term1 + term2)


def fit_model(predict_fn, sums, counts, n_params, p0, bounds, name=""):
    """Fit model to empirical data by minimizing weighted SSE."""
    # Build data arrays
    u_list, w_list, y_list, wt_list = [], [], [], []
    for ov in range(21):
        for w in range(10):
            if counts[ov][w] > 10:  # need minimum data
                u_list.append(float(ov))
                w_list.append(float(w))
                y_list.append(sums[ov][w] / counts[ov][w])
                wt_list.append(counts[ov][w])

    u_arr = np.array(u_list)
    w_arr = np.array(w_list)
    y_arr = np.array(y_list)
    wt_arr = np.array(wt_list)
    wt_arr = wt_arr / wt_arr.sum()  # normalize

    def loss(params):
        pred = predict_fn(params, u_arr, w_arr)
        residuals = (pred - y_arr) ** 2
        return np.sum(wt_arr * residuals)

    result = minimize(loss, p0, bounds=bounds, method="L-BFGS-B", options={"maxiter": 5000})
    if not result.success:
        result = minimize(loss, p0, bounds=bounds, method="SLSQP", options={"maxiter": 10000})

    rmse = np.sqrt(loss(result.x) / np.sum(wt_arr))
    print(f"  {name}: RMSE={rmse:.2f}, params={np.round(result.x, 4)}")
    return result.x


def generate_table(predict_fn, params, n_overs=20):
    """Generate resource % table from fitted model."""
    par = predict_fn(params, np.array([20.0]), np.array([0.0]))[0]

    table = np.zeros((10, 21))
    for w in range(10):
        for ov in range(21):
            val = predict_fn(params, np.array([float(ov)]), np.array([float(w)]))[0]
            table[w, ov] = val / par * 100

    return table, par


def check_monotonicity(table, par):
    """Check for negative ball values or wicket values."""
    issues = 0
    for w in range(10):
        for ov in range(1, 21):
            rpb = (table[w, ov] - table[w, ov - 1]) * par / 100
            if rpb < 0:
                issues += 1
    for ov in range(21):
        for w in range(9):
            wkt_val = (table[w, ov] - table[w + 1, ov]) * par / 100
            if wkt_val < 0:
                issues += 1
                if ov >= 1:
                    print(f"    NEGATIVE wkt value at {ov}ov, {w}→{w+1}w: {wkt_val:.2f}")
    return issues


def resource_lookup(table, ov_rem, wkts):
    ov_rem = max(0, min(20, ov_rem))
    wkts = max(0, min(9, wkts))
    of = int(ov_rem)
    oc = min(20, of + 1)
    frac = ov_rem - of
    return table[wkts, of] + frac * (table[wkts, oc] - table[wkts, of])


def print_table_comparison(tables_dict, pars_dict):
    """Compare multiple tables at key states."""
    states = [(20, 0), (15, 1), (15, 3), (10, 2), (10, 4),
              (5, 3), (5, 5), (3, 3), (2, 4), (1, 3)]

    print(f"\n  {'State':>12s}", end="")
    for name in tables_dict:
        print(f"  {'RPB':>6s} {'wkt':>5s}", end="")
    print(f"  {'DLS RPB':>8s} {'DLS wkt':>8s}")
    print(f"  {'─' * (12 + 11 * len(tables_dict) + 18)}")

    for ov, w in states:
        label = f"{20 - ov}.0ov {w}w"
        print(f"  {label:>12s}", end="")

        for name, tbl in tables_dict.items():
            p = pars_dict[name]
            rpb = (resource_lookup(tbl, ov, w) - resource_lookup(tbl, ov - 1 / 6, w)) * p / 100
            wv = (resource_lookup(tbl, ov - 1 / 6, w) - resource_lookup(tbl, ov - 1 / 6, min(w + 1, 9))) * p / 100
            print(f"  {rpb:6.3f} {wv:5.1f}", end="")

        # DLS reference
        dls_rpb = (_dls_resource(ov, w) - _dls_resource(ov - 1 / 6, w)) * 160 / 100
        dls_wv = (_dls_resource(ov - 1 / 6, w) - _dls_resource(ov - 1 / 6, min(w + 1, 9))) * 160 / 100
        print(f"  {dls_rpb:8.3f} {dls_wv:8.1f}")


def run_ball_elo(deliveries, games, table_func, config):
    K = config.get("k_per_ball", 4)
    default = 1500
    wkt_k = config.get("wkt_k", 0)
    wkt_norm = config.get("wkt_normalizer", 10.0)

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
        inn1 = row.get("inn1_runs", 160)
        for inn in [1, 2]:
            idl = md[md["innings"] == inn]
            wkts, legal = 0, 0
            ip = inn1 if (inn == 2 and inn1 > 0) else 160
            for _, dl in idl.iterrows():
                if not dl["is_legal"]:
                    continue
                ov_rem = (120 - legal) / 6
                rb = table_func(ov_rem, wkts)
                wb = wkts
                legal += 1
                iw = dl["is_wicket"]
                if iw:
                    wkts += 1
                ov_a = (120 - legal) / 6
                rnw = table_func(ov_a, wb)
                ra = table_func(ov_a, wkts)
                exp_ball = (rb - rnw) * ip / 100
                actual = dl["batter_runs"]
                diff = (actual - exp_ball) * 0.5
                outcome = 1.0 / (1.0 + np.exp(-diff))
                batter, bowler = dl["batter"], dl["bowler"]
                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)
                ee = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))
                bat_elo[batter] = br + K * (outcome - ee)
                bowl_elo[bowler] = bwr + K * (ee - outcome)
                if iw and wkt_k > 0:
                    wr = rnw - ra
                    wv = max(wr * ip / 100, 0)  # clamp: wicket can't help batter
                    bonus = wkt_k * wv / wkt_norm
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
    FEATURES = ["elo_prob", "venue_avg_score", "venue_bat_first_pct",
                "toss_venue_advantage", "team1_home",
                "bat_elo_diff", "bowl_elo_diff", "win_pct_diff_10", "nrr_diff_10"]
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
        pipe.fit(tr[FEATURES], tr[TARGET].astype(int))
        pdf = te[["match_id", "event", TARGET]].copy()
        pdf["prob"] = pipe.predict_proba(te[FEATURES])[:, 1]
        preds.append(pdf)
    preds = pd.concat(preds)
    y = preds[TARGET].astype(int)
    auc = roc_auc_score(y, preds["prob"])
    ll = log_loss(y, preds["prob"])
    la = {}
    for nm, ev in LEAGUE_GROUPS.items():
        lp = preds[preds["event"].isin(ev)]
        if len(lp) >= 30 and lp[TARGET].astype(int).nunique() == 2:
            la[nm] = roc_auc_score(lp[TARGET].astype(int), lp["prob"])
    return auc, ll, la


ELITE_PACERS = ["JJ Bumrah", "SL Malinga", "TA Boult", "DW Steyn", "DJ Bravo", "B Kumar"]
ELITE_SPINNERS = ["SP Narine", "Rashid Khan", "YS Chahal", "Imran Tahir", "A Zampa"]


def print_result(label, auc, ll, la, elapsed, bowl_elo, base_auc=None):
    d = f"  ΔAUC={auc - base_auc:+.4f}" if base_auc is not None else ""
    leagues = "  ".join(f"{n}={a:.3f}" for n, a in sorted(la.items()))
    print(f"  {label:<50s}  AUC={auc:.4f}  LL={ll:.4f}{d}  ({elapsed:.0f}s)")
    print(f"    {leagues}")
    bowl_sorted = sorted(bowl_elo.items(), key=lambda x: x[1], reverse=True)
    n = len(bowl_sorted)
    for p in ["JJ Bumrah", "SL Malinga", "DW Steyn", "SP Narine", "Rashid Khan"]:
        if p in bowl_elo:
            rank = sum(1 for _, v in bowl_sorted if v > bowl_elo[p]) + 1
            print(f"    {p:25s} rank {rank:5d}/{n}")


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    feat_base = pd.read_parquet(DATA_DIR / "features.parquet")

    print("\nBuilding empirical remaining runs (pre-2018)...")
    sums, counts = build_empirical(deliveries, games, max_season=2018)

    # ── Fit models ────────────────────────────────────────────────────────
    print("\nFitting models...")

    # Model A: Standard DLS joint fit (5 params)
    params_a = fit_model(
        model_a_predict, sums, counts, 5,
        p0=[5.4, 0.30, 0.01, -2.8, 0.30],
        bounds=[(4, 7), (0.1, 1.0), (0.0, 0.1), (-5, 0), (0.01, 0.5)],
        name="Model A (DLS joint)",
    )

    # Model B: Power-modified DLS (6 params)
    params_b = fit_model(
        model_b_predict, sums, counts, 6,
        p0=[5.4, 0.30, 0.01, -2.8, 0.30, 0.85],
        bounds=[(4, 7), (0.1, 1.0), (0.0, 0.1), (-5, 0), (0.01, 0.5), (0.5, 1.5)],
        name="Model B (power DLS)",
    )

    # Model C: Two exponentials (7 params)
    params_c = fit_model(
        model_c_predict, sums, counts, 7,
        p0=[5.4, 0.30, 0.01, -2.8, 0.30, -1.5, 0.0],
        bounds=[(4, 7), (0.1, 1.0), (0.0, 0.1), (-5, 0), (0.01, 0.5), (-4, 0), (-3, 3)],
        name="Model C (two exponentials)",
    )

    # Generate tables
    tables, pars = {}, {}
    for name, fn, params in [("A_joint", model_a_predict, params_a),
                              ("B_power", model_b_predict, params_b),
                              ("C_2exp", model_c_predict, params_c)]:
        tbl, par = generate_table(fn, params)
        tables[name] = tbl
        pars[name] = par
        issues = check_monotonicity(tbl, par)
        print(f"  {name}: par={par:.1f}, monotonicity issues={issues}")

    # Compare tables
    print_table_comparison(tables, pars)

    # ── Elo evaluation ────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("ELO EVALUATION")
    print("=" * 70)

    # Production baseline
    t0 = time.time()
    bdf, be, boe = run_ball_elo(deliveries, games, _dls_resource, {
        "k_per_ball": 4, "wkt_k": 3.0, "wkt_normalizer": 10.0,
    })
    auc, ll, la = evaluate(bdf, feat_base)
    print_result("production (DLS + wkt)", auc, ll, la, time.time() - t0, boe)
    BASE = auc

    # Test each fitted model
    for name, tbl in tables.items():
        p = pars[name]
        tf = lambda ov, w, t=tbl: resource_lookup(t, ov, w)
        for wk in [0, 3.0, 4.0]:
            t0 = time.time()
            bdf, be, boe = run_ball_elo(deliveries, games, tf, {
                "k_per_ball": 4, "wkt_k": wk, "wkt_normalizer": 10.0,
            })
            auc, ll, la = evaluate(bdf, feat_base)
            lbl = f"{name} (par={p:.0f}) wk={wk}"
            print_result(lbl, auc, ll, la, time.time() - t0, boe, BASE)

    print("\n" + "=" * 70)
    print("DONE")


if __name__ == "__main__":
    main()
