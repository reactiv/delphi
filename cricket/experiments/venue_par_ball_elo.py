"""Test venue-adjusted par score + learned resource table for ball-Elo.

Four configurations:
1. Production baseline: standard DLS, par=160
2. Learned DLS only: Model B power table, par=160
3. Venue-par only: standard DLS, venue_avg_score as 1st inn par
4. Both: Model B + venue-par

Uses expanding-window venue_avg_score (no leakage) — same computation
already in features.py's compute_venue_stats().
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
from src.cricket.features import _dls_resource, _DLS_T20_TABLE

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

# ---------------------------------------------------------------------------
# Fitted Model B (power DLS): Z(u,w) = Z0(w) * (1 - exp(-b(w) * u^c))
# Params fitted on pre-2018 data in fit_smooth_resource.py
# ---------------------------------------------------------------------------
_FITTED_PARAMS_B = [5.893059, 0.262321, 0.005489, -3.097951, 0.288546, 0.852728]

def _fitted_b_resource(overs_remaining, wickets_lost):
    """Learned resource % from Model B (power DLS)."""
    overs_remaining = max(0.0, min(20.0, float(overs_remaining)))
    wickets_lost = max(0, min(9, int(wickets_lost)))
    p0, p1, p2, q0, q1, c = _FITTED_PARAMS_B
    z0 = np.exp(p0 - p1 * wickets_lost - p2 * wickets_lost**2)
    b = np.exp(q0 + q1 * wickets_lost)
    val = z0 * (1 - np.exp(-b * max(overs_remaining, 0)**c))
    # Normalize to 0-100 scale (20 overs, 0 wickets = 100%)
    z0_full = np.exp(p0)
    b_full = np.exp(q0)
    par_val = z0_full * (1 - np.exp(-b_full * 20.0**c))
    return val / par_val * 100


# Pre-compute fitted table for fast interpolation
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
    """Fast interpolating lookup into pre-computed fitted table."""
    overs_remaining = max(0.0, min(20.0, float(overs_remaining)))
    wickets_lost = max(0, min(9, int(wickets_lost)))
    ov_floor = int(overs_remaining)
    ov_ceil = min(20, ov_floor + 1)
    frac = overs_remaining - ov_floor
    r_floor = _FITTED_B_TABLE[wickets_lost, ov_floor]
    r_ceil = _FITTED_B_TABLE[wickets_lost, ov_ceil]
    return r_floor + frac * (r_ceil - r_floor)


# ---------------------------------------------------------------------------
# Expanding-window venue average score (same as features.py)
# ---------------------------------------------------------------------------
def build_venue_avg(games_df, shrinkage_k=10, default_par=160):
    """Expanding-window venue average 1st innings score with Bayesian shrinkage.

    shrunk_avg = global_mean + (n / (n + k)) * (venue_mean - global_mean)

    With k=10: after 10 matches, estimate is 50/50 global/local.
    After 30 matches, 75% local. After 100 matches, 91% local.
    With k=0: no shrinkage (raw venue mean, default_par if <1 match).
    """
    venue_scores = {}  # venue -> list of inn1_runs
    global_scores = []  # all inn1_runs seen so far
    venue_avg_map = {}  # match_id -> shrunk venue_avg (pre-game)

    for _, row in games_df.iterrows():
        v = row["venue"]
        prior = venue_scores.get(v, [])
        n = len(prior)

        # Global mean from all prior matches
        global_mean = np.mean(global_scores) if global_scores else default_par

        if n >= 1 and shrinkage_k >= 0:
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


# ---------------------------------------------------------------------------
# Ball-Elo with configurable resource function and par score
# ---------------------------------------------------------------------------
def run_ball_elo(deliveries, games, resource_fn, venue_avg_map,
                 k_per_ball=4, default=1500, fixed_par=160,
                 use_venue_par=False, wkt_k=3.0, wkt_normalizer=10.0):
    """Ball-by-ball player Elo.

    If use_venue_par=True, 1st innings par = venue_avg_score (expanding window).
    2nd innings always uses actual 1st innings total.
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

        inn1_runs = row.get("inn1_runs", fixed_par)

        # 1st innings par
        if use_venue_par:
            inn1_par = venue_avg_map.get(mid, fixed_par)
        else:
            inn1_par = fixed_par

        for inn in [1, 2]:
            idl = md[md["innings"] == inn]
            wkts, legal = 0, 0
            # 2nd innings: always use actual target
            inn_par = inn1_runs if (inn == 2 and inn1_runs > 0) else inn1_par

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

                diff = (actual - exp_ball) * 0.5
                outcome = 1.0 / (1.0 + np.exp(-diff))

                batter, bowler = dl["batter"], dl["bowler"]
                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)
                ee = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                bat_elo[batter] = br + k_per_ball * (outcome - ee)
                bowl_elo[bowler] = bwr + k_per_ball * (ee - outcome)

                if iw and wkt_k > 0:
                    wr = rnw - ra
                    wv = max(wr * inn_par / 100, 0)
                    bonus = wkt_k * wv / wkt_normalizer
                    bowl_elo[bowler] += bonus
                    bat_elo[batter] -= bonus

    return pd.DataFrame(records), bat_elo, bowl_elo


def evaluate(ball_df, feat_base, label="", eval_filter="franchise"):
    """Walk-forward LR evaluation with ball-Elo features swapped in."""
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

    # Ensure rolling features exist
    if "win_pct_diff_10" not in feat.columns:
        feat["win_pct_diff_10"] = feat.get("team1_win_pct_10", 0) - feat.get("team2_win_pct_10", 0)
    if "nrr_diff_10" not in feat.columns:
        feat["nrr_diff_10"] = feat.get("team1_nrr_10", 0) - feat.get("team2_nrr_10", 0)

    FEATURES = ["elo_prob", "venue_avg_score", "venue_bat_first_pct",
                "toss_venue_advantage", "team1_home",
                "bat_elo_diff", "bowl_elo_diff", "win_pct_diff_10", "nrr_diff_10"]
    TARGET = "team1_won"

    preds = []
    for season in sorted(feat[feat["season"] >= 2018]["season"].unique()):
        tr = feat[(feat["season"] >= 2012) & (feat["season"] < season)].dropna(subset=[TARGET])
        if eval_filter == "franchise":
            te = feat[(feat["season"] == season) & (feat["team_type"] == "club")].dropna(subset=[TARGET])
        else:
            te = feat[feat["season"] == season].dropna(subset=[TARGET])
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

    # Per-league
    la = {}
    for nm, evts in LEAGUE_GROUPS.items():
        lp = preds[preds["event"].isin(evts)]
        if len(lp) >= 30 and lp[TARGET].astype(int).nunique() == 2:
            la[nm] = (roc_auc_score(lp[TARGET].astype(int), lp["prob"]), len(lp))

    return auc, ll, la, preds


ELITE_BOWLERS = ["JJ Bumrah", "SL Malinga", "DW Steyn", "SP Narine", "Rashid Khan",
                 "JR Hazlewood", "TA Boult", "PJ Cummins", "KA Pollard"]


def print_result(label, auc, ll, la, elapsed, bowl_elo, base_auc=None):
    d = f"  ΔAUC={auc - base_auc:+.4f}" if base_auc is not None else ""
    print(f"\n  {label}")
    print(f"    Franchise AUC={auc:.4f}  LL={ll:.4f}{d}  ({elapsed:.0f}s)")
    league_strs = [f"{n}={a:.3f}(n={c})" for n, (a, c) in sorted(la.items())]
    for i in range(0, len(league_strs), 3):
        print(f"    {' '.join(league_strs[i:i+3])}")

    if bowl_elo:
        bowl_sorted = sorted(bowl_elo.items(), key=lambda x: x[1], reverse=True)
        n = len(bowl_sorted)
        for p in ELITE_BOWLERS:
            if p in bowl_elo:
                rank = sum(1 for _, v in bowl_sorted if v > bowl_elo[p]) + 1
                print(f"    {p:25s} rank {rank:5d}/{n}  elo={bowl_elo[p]:.0f}")


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    feat_base = pd.read_parquet(DATA_DIR / "features.parquet")

    # Pre-build venue avg maps for each shrinkage level
    shrinkage_levels = [0, 5, 10, 20, 30, 50]
    venue_avg_maps = {}
    for sk in shrinkage_levels:
        venue_avg_maps[sk] = build_venue_avg(games, shrinkage_k=sk)

    print("Venue par distributions by shrinkage:")
    for sk in shrinkage_levels:
        vals = list(venue_avg_maps[sk].values())
        print(f"  k={sk:2d}: range={min(vals):.0f}-{max(vals):.0f}  "
              f"std={np.std(vals):.1f}  mean={np.mean(vals):.0f}")

    configs = [
        ("1. Production (DLS, par=160)",
         {"resource_fn": _dls_resource, "use_venue_par": False,
          "wkt_k": 3.0, "shrinkage_k": None}),
        ("2. Learned DLS only (Model B, par=160)",
         {"resource_fn": _fitted_b_lookup, "use_venue_par": False,
          "wkt_k": 3.0, "shrinkage_k": None}),
    ]

    # Sweep shrinkage on both DLS and learned table
    for sk in [0, 5, 10, 20, 30, 50]:
        configs.append((
            f"3. DLS + venue_avg (shrink_k={sk})",
            {"resource_fn": _dls_resource, "use_venue_par": True,
             "wkt_k": 3.0, "shrinkage_k": sk},
        ))

    for sk in [0, 5, 10, 20, 30, 50]:
        configs.append((
            f"4. Model B + venue_avg (shrink_k={sk})",
            {"resource_fn": _fitted_b_lookup, "use_venue_par": True,
             "wkt_k": 3.0, "shrinkage_k": sk},
        ))

    base_auc = None
    results = []

    print("\n" + "=" * 70)
    print("WALK-FORWARD EVALUATION (franchise leagues, 2018-2026)")
    print("=" * 70)

    for label, cfg in configs:
        t0 = time.time()
        sk = cfg.get("shrinkage_k")
        vmap = venue_avg_maps.get(sk, venue_avg_maps[10]) if sk is not None else {}
        bdf, be, boe = run_ball_elo(
            deliveries, games,
            resource_fn=cfg["resource_fn"],
            venue_avg_map=vmap,
            use_venue_par=cfg["use_venue_par"],
            wkt_k=cfg["wkt_k"],
        )
        auc, ll, la, preds = evaluate(bdf, feat_base)
        elapsed = time.time() - t0

        if base_auc is None:
            base_auc = auc

        print_result(label, auc, ll, la, elapsed, boe, base_auc)
        results.append({"label": label, "auc": auc, "ll": ll, "la": la})

    # ── Summary table ─────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"\n  {'Config':50s} {'AUC':>7s} {'ΔAUC':>8s} {'LL':>7s} {'IPL':>7s} {'BBL':>7s} {'Blast':>7s}")
    print("  " + "-" * 95)
    for r in results:
        ipl = r["la"].get("IPL", (0, 0))[0]
        bbl = r["la"].get("BBL", (0, 0))[0]
        blast = r["la"].get("Blast", (0, 0))[0]
        d = r["auc"] - results[0]["auc"]
        print(f"  {r['label']:50s} {r['auc']:.4f} {d:+8.4f} {r['ll']:.4f} "
              f"{ipl:.3f} {bbl:.3f} {blast:.3f}")


if __name__ == "__main__":
    main()
