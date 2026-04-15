"""Hierarchical venue par: global trend + shrunk venue deviation.

The problem: expanding-window venue_avg lags because:
1. Global T20 scoring has inflated ~20% since 2007
2. Expanding window averages old low-scoring games with new high-scoring ones

Fix: par = global_ewma + shrunk(venue_mean - global_mean_at_venue)

The global EWMA tracks scoring inflation adaptively.
The venue deviation only captures ground-specific effects (small/large,
flat/seaming) with shrinkage toward zero for low-sample venues.

Also tests: league-level pooling (IPL 2024 avg vs BPL 2024 avg).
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


# ---------------------------------------------------------------------------
# Par score strategies
# ---------------------------------------------------------------------------

def build_par_fixed(games_df, par=160):
    """Baseline: fixed par for everyone."""
    return {row["match_id"]: par for _, row in games_df.iterrows()}


def build_par_global_ewma(games_df, halflife=300):
    """Global EWMA of 1st innings scores. Tracks scoring inflation."""
    alpha = 1 - np.exp(-np.log(2) / halflife)
    ewma = 160.0  # initial
    par_map = {}
    for _, row in games_df.iterrows():
        par_map[row["match_id"]] = ewma
        inn1 = row.get("inn1_runs")
        if pd.notna(inn1) and inn1 > 0:
            ewma = alpha * inn1 + (1 - alpha) * ewma
    return par_map


def build_par_league_ewma(games_df, halflife=100):
    """Per-league EWMA, falling back to global EWMA."""
    alpha = 1 - np.exp(-np.log(2) / halflife)
    global_ewma = 160.0
    league_ewma = {}  # event -> ewma
    par_map = {}
    for _, row in games_df.iterrows():
        event = row.get("event", "")
        if event and event in league_ewma:
            par_map[row["match_id"]] = league_ewma[event]
        else:
            par_map[row["match_id"]] = global_ewma
        inn1 = row.get("inn1_runs")
        if pd.notna(inn1) and inn1 > 0:
            global_ewma = alpha * inn1 + (1 - alpha) * global_ewma
            if event:
                prev = league_ewma.get(event, global_ewma)
                league_ewma[event] = alpha * inn1 + (1 - alpha) * prev
    return par_map


def build_par_hierarchical(games_df, global_halflife=300, venue_shrinkage_k=10):
    """Hierarchical: global EWMA + shrunk venue deviation.

    par = global_ewma + (n/(n+k)) * (venue_mean - global_expanding_mean)

    Global EWMA captures scoring inflation.
    Venue deviation captures ground-specific effects.
    Shrinkage toward zero deviation for low-sample venues.
    """
    alpha = 1 - np.exp(-np.log(2) / global_halflife)
    global_ewma = 160.0
    global_scores = []  # for expanding mean (used in venue deviation)
    venue_scores = {}   # venue -> list of inn1_runs

    par_map = {}
    for _, row in games_df.iterrows():
        venue = normalise_venue(row["venue"])

        # Global trend from EWMA
        base = global_ewma

        # Venue deviation from expanding global mean
        prior = venue_scores.get(venue, [])
        n = len(prior)
        if n >= 1:
            venue_mean = np.mean(prior)
            global_expanding = np.mean(global_scores) if global_scores else 160
            deviation = venue_mean - global_expanding
            weight = n / (n + venue_shrinkage_k)
            par = base + weight * deviation
        else:
            par = base

        par_map[row["match_id"]] = par

        inn1 = row.get("inn1_runs")
        if pd.notna(inn1) and inn1 > 0:
            global_ewma = alpha * inn1 + (1 - alpha) * global_ewma
            global_scores.append(inn1)
            venue_scores.setdefault(venue, []).append(inn1)

    return par_map


def build_par_hierarchical_league(games_df, global_halflife=300,
                                   league_halflife=100, venue_shrinkage_k=10):
    """Three-level: global EWMA → league EWMA → venue deviation.

    par = league_ewma + (n/(n+k)) * (venue_mean - league_expanding_mean)

    Falls back to global EWMA when league has no history.
    """
    g_alpha = 1 - np.exp(-np.log(2) / global_halflife)
    l_alpha = 1 - np.exp(-np.log(2) / league_halflife)
    global_ewma = 160.0
    league_ewma = {}
    league_scores = {}  # event -> list of scores
    venue_scores = {}   # (event, venue) -> list of scores

    par_map = {}
    for _, row in games_df.iterrows():
        venue = normalise_venue(row["venue"])
        event = row.get("event", "")

        # Base: league EWMA if available, else global
        base = league_ewma.get(event, global_ewma)

        # Venue deviation from league expanding mean
        key = (event, venue)
        prior = venue_scores.get(key, [])
        n = len(prior)
        if n >= 1 and event:
            venue_mean = np.mean(prior)
            league_expanding = np.mean(league_scores.get(event, [160]))
            deviation = venue_mean - league_expanding
            weight = n / (n + venue_shrinkage_k)
            par = base + weight * deviation
        else:
            par = base

        par_map[row["match_id"]] = par

        inn1 = row.get("inn1_runs")
        if pd.notna(inn1) and inn1 > 0:
            global_ewma = g_alpha * inn1 + (1 - g_alpha) * global_ewma
            if event:
                prev = league_ewma.get(event, global_ewma)
                league_ewma[event] = l_alpha * inn1 + (1 - l_alpha) * prev
                league_scores.setdefault(event, []).append(inn1)
            venue_scores.setdefault(key, []).append(inn1)

    return par_map


# ---------------------------------------------------------------------------
# Ball-Elo
# ---------------------------------------------------------------------------
def run_ball_elo(deliveries, games, resource_fn, par_map,
                 k_per_ball=4, default=1500, wkt_k=3.0, wkt_normalizer=10.0):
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

        for inn in [1, 2]:
            idl = md[md["innings"] == inn]
            wkts, legal = 0, 0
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
    for nm, evts in LEAGUE_GROUPS.items():
        lp = preds[preds["event"].isin(evts)]
        if len(lp) >= 30 and lp[TARGET].astype(int).nunique() == 2:
            la[nm] = (roc_auc_score(lp[TARGET].astype(int), lp["prob"]), len(lp))
    return auc, ll, la


ELITE_BOWLERS = ["JJ Bumrah", "SL Malinga", "DW Steyn", "SP Narine", "Rashid Khan"]


def print_result(label, auc, ll, la, elapsed, bowl_elo, base_auc):
    d = f"  ΔAUC={auc - base_auc:+.4f}"
    print(f"\n  {label}")
    print(f"    Franchise AUC={auc:.4f}  LL={ll:.4f}{d}  ({elapsed:.0f}s)")
    league_strs = [f"{n}={a:.3f}(n={c})" for n, (a, c) in sorted(la.items())]
    for i in range(0, len(league_strs), 4):
        print(f"    {' '.join(league_strs[i:i+4])}")
    bowl_sorted = sorted(bowl_elo.items(), key=lambda x: x[1], reverse=True)
    n = len(bowl_sorted)
    for p in ELITE_BOWLERS:
        if p in bowl_elo:
            rank = sum(1 for _, v in bowl_sorted if v > bowl_elo[p]) + 1
            print(f"    {p:25s} rank {rank:5d}/{n}")


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    feat_base = pd.read_parquet(DATA_DIR / "features.parquet")

    # Show global scoring trend
    print("\nGlobal 1st innings scoring trend:")
    for yr in range(2008, 2027, 3):
        subset = games[(games["season"] >= yr) & (games["season"] < yr + 3)]
        avg = subset["inn1_runs"].mean()
        print(f"  {yr}-{yr+2}: avg={avg:.0f} (n={len(subset)})")

    # Build all par strategies
    print("\nBuilding par strategies...")
    pars = {}

    pars["fixed_160"] = build_par_fixed(games, 160)

    for hl in [200, 300, 500]:
        pars[f"global_ewma_{hl}"] = build_par_global_ewma(games, halflife=hl)

    for lhl in [50, 100, 200]:
        pars[f"league_ewma_{lhl}"] = build_par_league_ewma(games, halflife=lhl)

    for ghl in [300]:
        for vk in [5, 10, 20]:
            pars[f"hier_g{ghl}_v{vk}"] = build_par_hierarchical(
                games, global_halflife=ghl, venue_shrinkage_k=vk)

    for ghl in [300]:
        for lhl in [100]:
            for vk in [5, 10, 20]:
                pars[f"hier3_g{ghl}_l{lhl}_v{vk}"] = build_par_hierarchical_league(
                    games, global_halflife=ghl, league_halflife=lhl,
                    venue_shrinkage_k=vk)

    # Show par values for recent IPL Chinnaswamy game
    chin_games = games[(games["venue"].str.contains("Chinnaswamy", na=False)) &
                        (games["season"] >= 2024) &
                        (games["event"].str.contains("Indian Premier League", na=False))]
    if len(chin_games) > 0:
        mid = chin_games.iloc[-1]["match_id"]
        print(f"\nPar values for recent Chinnaswamy IPL game:")
        for name, pm in sorted(pars.items()):
            print(f"  {name:35s} par={pm.get(mid, 160):.0f}")

    # Evaluate all with Model B resource table
    print("\n" + "=" * 70)
    print("WALK-FORWARD EVALUATION (Model B resource table, franchise 2018-2026)")
    print("=" * 70)

    base_auc = None
    results = []

    for name in ["fixed_160",
                  "global_ewma_200", "global_ewma_300", "global_ewma_500",
                  "league_ewma_50", "league_ewma_100", "league_ewma_200",
                  "hier_g300_v5", "hier_g300_v10", "hier_g300_v20",
                  "hier3_g300_l100_v5", "hier3_g300_l100_v10", "hier3_g300_l100_v20"]:
        pm = pars[name]
        t0 = time.time()
        bdf, be, boe = run_ball_elo(deliveries, games, _fitted_b_lookup, pm, wkt_k=3.0)
        auc, ll, la = evaluate(bdf, feat_base)
        elapsed = time.time() - t0
        if base_auc is None:
            base_auc = auc
        print_result(name, auc, ll, la, elapsed, boe, base_auc)
        results.append({"name": name, "auc": auc, "ll": ll, "la": la})

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"\n  {'Strategy':35s} {'AUC':>7s} {'ΔAUC':>8s} {'LL':>7s} "
          f"{'IPL':>6s} {'BBL':>6s} {'Blast':>6s} {'PSL':>6s}")
    print("  " + "-" * 95)
    for r in results:
        ipl = r["la"].get("IPL", (0, 0))[0]
        bbl = r["la"].get("BBL", (0, 0))[0]
        blast = r["la"].get("Blast", (0, 0))[0]
        psl = r["la"].get("PSL", (0, 0))[0]
        d = r["auc"] - results[0]["auc"]
        print(f"  {r['name']:35s} {r['auc']:.4f} {d:+8.4f} {r['ll']:.4f} "
              f"{ipl:.3f} {bbl:.3f} {blast:.3f} {psl:.3f}")


if __name__ == "__main__":
    main()
