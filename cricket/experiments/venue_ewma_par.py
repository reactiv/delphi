"""Venue-level EWMA par: the missing experiment.

Previous experiments used expanding-window venue means — averaging 2008 games
with 2024 games. This systematically underestimates current scoring at venues
that have changed over time.

Fix: EWMA at every level of the hierarchy:
  par = global_ewma + shrunk(venue_ewma - global_ewma)

The venue EWMA with halflife ~30-50 games tracks current conditions.
Shrinkage toward zero deviation handles low-sample venues.

Also tests: home vs away AUC split (the opus review noted that venue-par
should help away games specifically, where venue_avg_score can't compensate).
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
# Par strategies
# ---------------------------------------------------------------------------

def build_par_fixed(games_df, par=160):
    return {row["match_id"]: par for _, row in games_df.iterrows()}


def build_par_venue_ewma(games_df, global_halflife=300, venue_halflife=30,
                          shrinkage_n=10):
    """EWMA at both global and venue level.

    par = global_ewma + (n_eff / (n_eff + k)) * (venue_ewma - global_ewma)

    n_eff is the effective sample size from the EWMA (approximated as
    min(n_actual, 2 * halflife) to avoid infinite effective N).

    With venue_halflife=30: after 30 games, venue EWMA reflects recent
    conditions with 50% weight on the last 30 games. A venue that went
    from avg 155 in 2012 to 190 in 2024 would show ~185 not ~170.
    """
    g_alpha = 1 - np.exp(-np.log(2) / global_halflife)
    v_alpha = 1 - np.exp(-np.log(2) / venue_halflife)

    global_ewma = 160.0
    venue_ewma = {}    # venue -> ewma
    venue_n = {}       # venue -> count of games seen

    par_map = {}
    for _, row in games_df.iterrows():
        venue = normalise_venue(row["venue"])

        base = global_ewma

        n = venue_n.get(venue, 0)
        if n >= 1:
            v_ewma = venue_ewma[venue]
            deviation = v_ewma - base
            # Effective N capped at 2*halflife (EWMA doesn't accumulate
            # information beyond ~2 halflives)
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

    return par_map


def build_par_expanding(games_df, shrinkage_k=10):
    """Previous best: expanding-window venue mean, shrunk toward global expanding mean."""
    venue_scores = {}
    global_scores = []
    par_map = {}
    for _, row in games_df.iterrows():
        venue = normalise_venue(row["venue"])
        prior = venue_scores.get(venue, [])
        n = len(prior)
        global_mean = np.mean(global_scores) if global_scores else 160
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


# ---------------------------------------------------------------------------
# Evaluation with home/away split
# ---------------------------------------------------------------------------
def evaluate(ball_df, feat_base, home_df=None):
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

    # Per-league
    la = {}
    for nm, evts in LEAGUE_GROUPS.items():
        lp = preds[preds["event"].isin(evts)]
        if len(lp) >= 30 and lp[TARGET].astype(int).nunique() == 2:
            la[nm] = (roc_auc_score(lp[TARGET].astype(int), lp["prob"]), len(lp))

    # Home/away split (opus review: venue-par should help away games specifically)
    if home_df is not None:
        preds_ha = preds.merge(home_df[["match_id", "home_team"]], on="match_id", how="left")
        preds_ha = preds_ha.merge(
            feat[["match_id", "team1"]].drop_duplicates(), on="match_id", how="left"
        )
        # team1 is home if team1 == home_team
        preds_ha["t1_home"] = preds_ha["team1"] == preds_ha["home_team"]

        home_preds = preds_ha[preds_ha["t1_home"].notna()]
        has_home = home_preds[home_preds["home_team"].notna()]
        no_home = home_preds[home_preds["home_team"].isna()]  # neutral venue

        if len(has_home) > 100:
            home_auc = roc_auc_score(has_home[TARGET].astype(int), has_home["prob"])
        else:
            home_auc = np.nan
        if len(no_home) > 100:
            neutral_auc = roc_auc_score(no_home[TARGET].astype(int), no_home["prob"])
        else:
            neutral_auc = np.nan
    else:
        home_auc = neutral_auc = np.nan

    return auc, ll, la, home_auc, neutral_auc


ELITE_BOWLERS = ["JJ Bumrah", "SL Malinga", "DW Steyn", "SP Narine", "Rashid Khan"]


def print_result(label, auc, ll, la, home_auc, neutral_auc, elapsed, bowl_elo, base_auc):
    d = f"  ΔAUC={auc - base_auc:+.4f}"
    ha = f"  home={home_auc:.3f}" if not np.isnan(home_auc) else ""
    na_ = f"  neutral={neutral_auc:.3f}" if not np.isnan(neutral_auc) else ""
    print(f"\n  {label}")
    print(f"    AUC={auc:.4f}  LL={ll:.4f}{d}{ha}{na_}  ({elapsed:.0f}s)")
    league_strs = [f"{n}={a:.3f}(n={c})" for n, (a, c) in sorted(la.items())]
    for i in range(0, len(league_strs), 4):
        print(f"    {' '.join(league_strs[i:i+4])}")
    bowl_sorted = sorted(bowl_elo.items(), key=lambda x: x[1], reverse=True)
    nb = len(bowl_sorted)
    for p in ELITE_BOWLERS:
        if p in bowl_elo:
            rank = sum(1 for _, v in bowl_sorted if v > bowl_elo[p]) + 1
            print(f"    {p:25s} rank {rank:5d}/{nb}  elo={bowl_elo[p]:.0f}")


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    feat_base = pd.read_parquet(DATA_DIR / "features.parquet")

    # Home team info for home/away split
    from src.cricket.features import compute_home_teams
    home_df = compute_home_teams(games)

    # Show what venue EWMA gives for key venues
    print("\nVenue par comparison for recent Chinnaswamy IPL game:")
    test_configs = [
        ("expanding k=10", build_par_expanding(games, shrinkage_k=10)),
        ("ewma g300/v20/k10", build_par_venue_ewma(games, 300, 20, 10)),
        ("ewma g300/v30/k10", build_par_venue_ewma(games, 300, 30, 10)),
        ("ewma g300/v50/k10", build_par_venue_ewma(games, 300, 50, 10)),
        ("ewma g300/v30/k5", build_par_venue_ewma(games, 300, 30, 5)),
        ("ewma g300/v30/k20", build_par_venue_ewma(games, 300, 30, 20)),
    ]
    chin = games[(games["venue"].str.contains("Chinnaswamy", na=False)) &
                  (games["season"] >= 2024) &
                  (games["event"].str.contains("Indian Premier League", na=False))]
    chep = games[(games["venue"].str.contains("Chidambaram", na=False)) &
                  (games["season"] >= 2024) &
                  (games["event"].str.contains("Indian Premier League", na=False))]
    if len(chin) > 0 and len(chep) > 0:
        chin_mid = chin.iloc[-1]["match_id"]
        chep_mid = chep.iloc[-1]["match_id"]
        print(f"  {'Strategy':25s} {'Chinnaswamy':>12s} {'Chepauk':>12s} {'Gap':>8s}")
        print("  " + "-" * 60)
        for name, pm in test_configs:
            cp = pm.get(chin_mid, 160)
            chp = pm.get(chep_mid, 160)
            print(f"  {name:25s} {cp:12.0f} {chp:12.0f} {cp - chp:+8.0f}")
        print(f"  {'actual recent avg':25s} {'~193':>12s} {'~170':>12s} {'+23':>8s}")

    # Build configs for evaluation
    configs = [
        ("fixed_160", build_par_fixed(games, 160)),
        ("expanding_k10", build_par_expanding(games, shrinkage_k=10)),
    ]

    # Sweep venue EWMA halflife and shrinkage
    for vhl in [15, 20, 30, 50, 75]:
        for sk in [5, 10, 20]:
            configs.append((
                f"ewma_v{vhl}_k{sk}",
                build_par_venue_ewma(games, global_halflife=300,
                                      venue_halflife=vhl, shrinkage_n=sk),
            ))

    # Evaluate with Model B
    print("\n" + "=" * 70)
    print("WALK-FORWARD EVALUATION (Model B, franchise 2018-2026)")
    print("=" * 70)

    base_auc = None
    results = []

    for name, pm in configs:
        t0 = time.time()
        bdf, be, boe = run_ball_elo(deliveries, games, _fitted_b_lookup, pm, wkt_k=3.0)
        auc, ll, la, home_auc, neutral_auc = evaluate(bdf, feat_base, home_df)
        elapsed = time.time() - t0
        if base_auc is None:
            base_auc = auc
        print_result(name, auc, ll, la, home_auc, neutral_auc, elapsed, boe, base_auc)
        results.append({"name": name, "auc": auc, "ll": ll, "la": la,
                        "home_auc": home_auc, "neutral_auc": neutral_auc})

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"\n  {'Strategy':20s} {'AUC':>7s} {'ΔAUC':>7s} {'LL':>7s} "
          f"{'IPL':>6s} {'BBL':>6s} {'Blast':>6s} {'PSL':>6s} {'Home':>6s} {'Neut':>6s}")
    print("  " + "-" * 95)
    for r in results:
        ipl = r["la"].get("IPL", (0, 0))[0]
        bbl = r["la"].get("BBL", (0, 0))[0]
        blast = r["la"].get("Blast", (0, 0))[0]
        psl = r["la"].get("PSL", (0, 0))[0]
        d = r["auc"] - results[0]["auc"]
        ha = f"{r['home_auc']:.3f}" if not np.isnan(r["home_auc"]) else "  N/A"
        na_ = f"{r['neutral_auc']:.3f}" if not np.isnan(r["neutral_auc"]) else "  N/A"
        print(f"  {r['name']:20s} {r['auc']:.4f} {d:+7.4f} {r['ll']:.4f} "
              f"{ipl:.3f} {bbl:.3f} {blast:.3f} {psl:.3f} {ha} {na_}")


if __name__ == "__main__":
    main()
