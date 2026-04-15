#!/usr/bin/env python3
"""Credit assignment v2: focused on corrected decomposition.

Round 1 showed sigmoid wins when:
- Centered linear uses exp_combined → clips wickets identically
- Decomposed averages run+wicket channels → dilutes wicket credit 2.5x

This round tests:
1. Additive wicket bonus: run channel (linear) + separate wicket K-update
2. Skill-only wickets: don't credit bowler for run outs
3. Higher K with linear (since spread was narrower)
4. Combined: best of above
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

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "parsed"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cricket.features import _dls_resource

LEAGUE_GROUPS = {
    "IPL": {"Indian Premier League"},
    "BBL": {"Big Bash League"},
    "Blast": {"NatWest T20 Blast", "Vitality Blast", "Vitality Blast Men"},
    "CPL": {"Caribbean Premier League"},
}

SKILL_WICKETS = {"caught", "bowled", "lbw", "caught and bowled", "stumped", "hit wicket"}

ELITE_PACERS = ["JJ Bumrah", "SL Malinga", "TA Boult", "DW Steyn", "DJ Bravo",
                "B Kumar", "JR Hazlewood", "Shaheen Shah Afridi"]
ELITE_SPINNERS = ["SP Narine", "Rashid Khan", "YS Chahal", "Imran Tahir",
                  "A Zampa", "Kuldeep Yadav", "AU Rashid"]


def compute_ball_elo(deliveries_df, games_df, config):
    """Ball-by-ball Elo with configurable architecture."""
    k = config.get("k_per_ball", 4)
    default = config.get("default", 1500)
    par_score = config.get("par_score", 160)
    outcome_fn = config["outcome_fn"]
    shrinkage = config.get("shrinkage_balls", 0)
    skill_only = config.get("skill_wickets_only", False)

    sigmoid_scale = config.get("sigmoid_scale", 0.5)
    linear_scale = config.get("linear_scale", 0.10)
    wkt_k = config.get("wkt_k", 0)  # additive wicket K factor
    wkt_normalizer = config.get("wkt_normalizer", 10.0)  # DLS wkt_value / normalizer

    match_id_order = games_df["match_id"].tolist()
    games_indexed = games_df.set_index("match_id")
    del_sorted = deliveries_df.sort_values(["match_id", "innings", "over", "ball"])
    deliveries_by_match = {mid: grp for mid, grp in del_sorted.groupby("match_id")}

    bat_elo = {}
    bowl_elo = {}
    bat_balls = {}
    bowl_balls = {}
    records = []

    for mid in match_id_order:
        row = games_indexed.loc[mid]
        t1_players = list(row["team1_players"])
        t2_players = list(row["team2_players"])

        def snap(elo_d, balls_d, p):
            raw = elo_d.get(p, default)
            if shrinkage <= 0:
                return raw
            n = balls_d.get(p, 0)
            w = n / (n + shrinkage)
            return default + w * (raw - default)

        records.append({
            "match_id": mid,
            "team1_bat_elo": np.mean([snap(bat_elo, bat_balls, p) for p in t1_players]),
            "team2_bat_elo": np.mean([snap(bat_elo, bat_balls, p) for p in t2_players]),
            "team1_bowl_elo": np.mean([snap(bowl_elo, bowl_balls, p) for p in t1_players]),
            "team2_bowl_elo": np.mean([snap(bowl_elo, bowl_balls, p) for p in t2_players]),
        })

        match_dels = deliveries_by_match.get(mid)
        if match_dels is None:
            continue

        inn1_runs = row.get("inn1_runs", par_score)

        for inn in [1, 2]:
            inn_dels = match_dels[match_dels["innings"] == inn]
            wkts = 0
            legal = 0
            inn_par = inn1_runs if (inn == 2 and inn1_runs > 0) else par_score

            for _, dl in inn_dels.iterrows():
                if not dl["is_legal"]:
                    continue

                ov_rem = 20 - legal / 6
                res_before = _dls_resource(ov_rem, wkts)
                wkts_before = wkts

                legal += 1
                is_wkt = dl["is_wicket"]
                wkt_kind = dl.get("wicket_kind", "")
                if is_wkt:
                    wkts += 1
                ov_rem_after = 20 - legal / 6
                res_after = _dls_resource(ov_rem_after, wkts)

                actual = dl["batter_runs"]
                batter = dl["batter"]
                bowler = dl["bowler"]
                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)
                elo_exp = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                # ── Compute outcome and update ──

                if outcome_fn == "sigmoid":
                    # Production baseline
                    res_consumed = res_before - res_after
                    exp_runs = res_consumed * inn_par / 100
                    diff = (actual - exp_runs) * sigmoid_scale
                    outcome = 1.0 / (1.0 + np.exp(-diff))

                    bat_elo[batter] = br + k * (outcome - elo_exp)
                    bowl_elo[bowler] = bwr + k * (elo_exp - outcome)

                    # Optional: skill-only wickets
                    if skill_only and is_wkt and wkt_kind not in SKILL_WICKETS:
                        # Undo bowler credit for non-skill wickets
                        bowl_elo[bowler] = bwr  # revert

                elif outcome_fn == "sigmoid_skill":
                    # Sigmoid but only credit skill wickets to bowler
                    res_consumed = res_before - res_after
                    exp_runs = res_consumed * inn_par / 100
                    diff = (actual - exp_runs) * sigmoid_scale
                    outcome = 1.0 / (1.0 + np.exp(-diff))

                    bat_elo[batter] = br + k * (outcome - elo_exp)

                    if is_wkt and wkt_kind not in SKILL_WICKETS:
                        # Non-skill wicket: only give bowler credit for the run component
                        # Use non-wicket expected
                        res_no_wkt = _dls_resource(ov_rem_after, wkts_before)
                        ball_res = res_before - res_no_wkt
                        exp_ball = ball_res * inn_par / 100
                        diff_ball = (actual - exp_ball) * sigmoid_scale
                        outcome_ball = 1.0 / (1.0 + np.exp(-diff_ball))
                        bowl_elo[bowler] = bwr + k * (elo_exp - outcome_ball)
                    else:
                        bowl_elo[bowler] = bwr + k * (elo_exp - outcome)

                elif outcome_fn == "additive_wicket":
                    # Linear run channel + additive wicket credit
                    # Run component: uses NON-WICKET expected
                    res_no_wkt = _dls_resource(ov_rem_after, wkts_before)
                    ball_res = res_before - res_no_wkt
                    exp_ball = ball_res * inn_par / 100

                    run_outcome = 0.5 + (actual - exp_ball) * linear_scale
                    run_outcome = max(0.05, min(0.95, run_outcome))

                    # Standard Elo update from runs
                    bat_elo[batter] = br + k * (run_outcome - elo_exp)
                    bowl_elo[bowler] = bwr + k * (elo_exp - run_outcome)

                    # Additive wicket credit (independent of outcome function)
                    if is_wkt and wkt_k > 0:
                        if skill_only and wkt_kind not in SKILL_WICKETS:
                            pass  # no bowler credit for run outs
                        else:
                            wkt_res = res_no_wkt - res_after
                            wkt_val = wkt_res * inn_par / 100
                            bonus = wkt_k * (wkt_val / wkt_normalizer)
                            bowl_elo[bowler] += bonus
                            bat_elo[batter] -= bonus

                elif outcome_fn == "sigmoid_additive":
                    # Sigmoid for runs (using non-wicket expected) + additive wicket
                    res_no_wkt = _dls_resource(ov_rem_after, wkts_before)
                    ball_res = res_before - res_no_wkt
                    exp_ball = ball_res * inn_par / 100

                    diff = (actual - exp_ball) * sigmoid_scale
                    run_outcome = 1.0 / (1.0 + np.exp(-diff))

                    bat_elo[batter] = br + k * (run_outcome - elo_exp)
                    bowl_elo[bowler] = bwr + k * (elo_exp - run_outcome)

                    if is_wkt and wkt_k > 0:
                        if skill_only and wkt_kind not in SKILL_WICKETS:
                            pass
                        else:
                            wkt_res = res_no_wkt - res_after
                            wkt_val = wkt_res * inn_par / 100
                            bonus = wkt_k * (wkt_val / wkt_normalizer)
                            bowl_elo[bowler] += bonus
                            bat_elo[batter] -= bonus

                else:
                    raise ValueError(f"Unknown: {outcome_fn}")

                bat_balls[batter] = bat_balls.get(batter, 0) + 1
                bowl_balls[bowler] = bowl_balls.get(bowler, 0) + 1

    return pd.DataFrame(records), bat_elo, bowl_elo, bat_balls, bowl_balls


def evaluate(config, games, deliveries, feat_base, label=""):
    """Run ball Elo + walk-forward LR evaluation."""
    t0 = time.time()
    ball_df, bat_elo, bowl_elo, bat_balls, bowl_balls = compute_ball_elo(
        deliveries, games, config
    )
    elapsed = time.time() - t0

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

    test_seasons = sorted(feat[feat["season"] >= 2018]["season"].unique())
    all_preds = []

    for season in test_seasons:
        train = feat[(feat["season"] >= 2012) & (feat["season"] < season)].dropna(subset=[TARGET])
        test = feat[(feat["season"] == season) & (feat["team_type"] == "club")].dropna(subset=[TARGET])
        if len(test) == 0:
            continue
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(C=1.0, penalty="l1", solver="saga",
                                      max_iter=5000, random_state=42)),
        ])
        pipe.fit(train[FEATURES], train[TARGET].astype(int))
        probs = pipe.predict_proba(test[FEATURES])[:, 1]
        pdf = test[["match_id", "event", TARGET]].copy()
        pdf["prob"] = probs
        pdf["elo_prob"] = test["elo_prob"].values
        pdf["season"] = season
        all_preds.append(pdf)

    preds = pd.concat(all_preds, ignore_index=True)
    y = preds[TARGET].astype(int)
    auc = roc_auc_score(y, preds["prob"])
    ll = log_loss(y, preds["prob"])

    league_aucs = {}
    for name, events in LEAGUE_GROUPS.items():
        lp = preds[preds["event"].isin(events)]
        if len(lp) >= 30:
            ly = lp[TARGET].astype(int)
            if ly.nunique() == 2:
                league_aucs[name] = (roc_auc_score(ly, lp["prob"]), len(lp))

    # Rating stats (min 200 balls)
    core_bat = [v for p, v in bat_elo.items() if bat_balls.get(p, 0) >= 200]
    core_bowl = [v for p, v in bowl_elo.items() if bowl_balls.get(p, 0) >= 200]

    # Pacer/spinner ranking check
    bowl_sorted = sorted(
        [(p, v) for p, v in bowl_elo.items() if bowl_balls.get(p, 0) >= 200],
        key=lambda x: x[1], reverse=True
    )
    n_bowl = len(bowl_sorted)

    pacer_ranks = {}
    for p in ELITE_PACERS:
        if p in bowl_elo and bowl_balls.get(p, 0) >= 100:
            rank = sum(1 for _, v in bowl_sorted if v > bowl_elo[p]) + 1
            pacer_ranks[p] = (bowl_elo[p], rank)

    spinner_ranks = {}
    for p in ELITE_SPINNERS:
        if p in bowl_elo and bowl_balls.get(p, 0) >= 100:
            rank = sum(1 for _, v in bowl_sorted if v > bowl_elo[p]) + 1
            spinner_ranks[p] = (bowl_elo[p], rank)

    return {
        "label": label, "auc": auc, "ll": ll, "n": len(preds), "elapsed": elapsed,
        "bat_std": np.std(core_bat) if core_bat else 0,
        "bowl_std": np.std(core_bowl) if core_bowl else 0,
        "league_aucs": league_aucs, "n_bowl": n_bowl,
        "pacer_ranks": pacer_ranks, "spinner_ranks": spinner_ranks,
    }


def print_row(r, baseline_auc):
    d = r["auc"] - baseline_auc
    leagues = "  ".join(f"{n}={a:.3f}" for n, (a, _) in sorted(r["league_aucs"].items()))
    print(f"  {r['label']:<50s}  AUC={r['auc']:.4f} ({d:+.4f})  LL={r['ll']:.4f}  "
          f"σ_bat={r['bat_std']:.1f} σ_bowl={r['bowl_std']:.1f}  {r['elapsed']:.0f}s")
    print(f"    {leagues}")

    # Compact pacer/spinner summary
    pr = r["pacer_ranks"]
    sr = r["spinner_ranks"]
    n = r["n_bowl"]
    if pr:
        pacer_med = int(np.median([rk for _, (_, rk) in pr.items()]))
        spinner_med = int(np.median([rk for _, (_, rk) in sr.items()]))
        bump = pr.get("JJ Bumrah", (0, 0))[1]
        mali = pr.get("SL Malinga", (0, 0))[1]
        nari = sr.get("SP Narine", (0, 0))[1]
        rash = sr.get("Rashid Khan", (0, 0))[1]
        print(f"    Bumrah={bump} Malinga={mali} Narine={nari} Rashid={rash}  "
              f"pacer_med={pacer_med}/{n} spinner_med={spinner_med}/{n}")


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    feat_base = pd.read_parquet(DATA_DIR / "features.parquet")

    all_results = []

    # ── Baseline ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("BASELINE: sigmoid (production)")
    print("=" * 70)

    base = evaluate({"outcome_fn": "sigmoid", "sigmoid_scale": 0.5, "k_per_ball": 4},
                    games, deliveries, feat_base, label="sigmoid (production)")
    all_results.append(base)
    print_row(base, base["auc"])
    B = base["auc"]

    # ── Test 1: Skill-only wickets (sigmoid) ─────────────────────────────────
    print("\n" + "=" * 70)
    print("TEST 1: Skill-only wickets (exclude run outs)")
    print("=" * 70)

    r = evaluate({"outcome_fn": "sigmoid_skill", "sigmoid_scale": 0.5, "k_per_ball": 4},
                 games, deliveries, feat_base, label="sigmoid_skill")
    all_results.append(r)
    print_row(r, B)

    # ── Test 2: Additive wicket architecture ─────────────────────────────────
    print("\n" + "=" * 70)
    print("TEST 2: Additive wicket (linear runs + additive wicket K-bonus)")
    print("=" * 70)

    for ls, wk, wn in [(0.10, 2.0, 10), (0.10, 3.0, 10), (0.10, 4.0, 10),
                        (0.12, 2.0, 10), (0.12, 3.0, 10), (0.12, 4.0, 10)]:
        r = evaluate({
            "outcome_fn": "additive_wicket", "linear_scale": ls,
            "wkt_k": wk, "wkt_normalizer": wn, "k_per_ball": 4,
        }, games, deliveries, feat_base,
           label=f"additive ls={ls} wk={wk} wn={wn}")
        all_results.append(r)
        print_row(r, B)

    # ── Test 3: Sigmoid + additive wicket ────────────────────────────────────
    print("\n" + "=" * 70)
    print("TEST 3: Sigmoid for runs (non-wkt expected) + additive wicket bonus")
    print("=" * 70)

    for wk, wn in [(1.0, 10), (2.0, 10), (3.0, 10), (2.0, 5)]:
        r = evaluate({
            "outcome_fn": "sigmoid_additive", "sigmoid_scale": 0.5,
            "wkt_k": wk, "wkt_normalizer": wn, "k_per_ball": 4,
        }, games, deliveries, feat_base,
           label=f"sig_additive wk={wk} wn={wn}")
        all_results.append(r)
        print_row(r, B)

    # ── Test 4: Additive + skill-only ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TEST 4: Best additive + skill-only wickets")
    print("=" * 70)

    # Find best additive
    additive_results = [r for r in all_results if "additive" in r["label"]]
    best_add = max(additive_results, key=lambda r: r["auc"]) if additive_results else base
    print(f"  Best additive so far: {best_add['label']} AUC={best_add['auc']:.4f}")

    # Run best additive + skill-only
    for ls, wk, wn in [(0.10, 3.0, 10), (0.12, 3.0, 10)]:
        r = evaluate({
            "outcome_fn": "additive_wicket", "linear_scale": ls,
            "wkt_k": wk, "wkt_normalizer": wn, "k_per_ball": 4,
            "skill_wickets_only": True,
        }, games, deliveries, feat_base,
           label=f"additive+skill ls={ls} wk={wk}")
        all_results.append(r)
        print_row(r, B)

    # ── Test 5: Higher K factor ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TEST 5: K-factor scan for additive architecture")
    print("=" * 70)

    for K in [3, 5, 6, 8]:
        r = evaluate({
            "outcome_fn": "additive_wicket", "linear_scale": 0.10,
            "wkt_k": 3.0, "wkt_normalizer": 10, "k_per_ball": K,
        }, games, deliveries, feat_base,
           label=f"additive K={K} ls=0.10 wk=3")
        all_results.append(r)
        print_row(r, B)

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY — sorted by AUC")
    print("=" * 70)
    sorted_results = sorted(all_results, key=lambda r: r["auc"], reverse=True)
    for r in sorted_results:
        d = r["auc"] - B
        leagues = "  ".join(f"{n}={a:.3f}" for n, (a, _) in sorted(r["league_aucs"].items()))
        print(f"  {d:+.4f}  {r['auc']:.4f}  {r['label']:<50s}  {leagues}")


if __name__ == "__main__":
    main()
