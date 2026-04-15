#!/usr/bin/env python3
"""Credit assignment experiments for ball-by-ball Elo.

Systematically tests:
1. Centered linear vs sigmoid outcome (Jensen's inequality fix)
2. Decomposed wicket/run channels
3. Empirical baselines replacing DLS
4. Shrinkage for low-sample players

Each change is tested independently. Winning changes accumulate.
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

CORE_LEAGUES = {
    "Indian Premier League", "Big Bash League",
    "Caribbean Premier League",
    "NatWest T20 Blast", "Vitality Blast", "Vitality Blast Men",
}

LEAGUE_GROUPS = {
    "IPL": {"Indian Premier League"},
    "BBL": {"Big Bash League"},
    "Blast": {"NatWest T20 Blast", "Vitality Blast", "Vitality Blast Men"},
    "CPL": {"Caribbean Premier League"},
}

# Known elite players for ranking sanity checks
ELITE_BATTERS = [
    "V Kohli", "AB de Villiers", "DA Warner", "CH Gayle", "RG Sharma",
    "JC Buttler", "KL Rahul", "SA Yadav", "YBK Jaiswal", "SV Samson",
]
ELITE_PACERS = [
    "JJ Bumrah", "SL Malinga", "TA Boult", "DW Steyn", "DJ Bravo",
    "B Kumar", "JR Hazlewood", "Shaheen Shah Afridi", "L Ngidi",
]
ELITE_SPINNERS = [
    "SP Narine", "Rashid Khan", "YS Chahal", "Imran Tahir",
    "A Zampa", "Kuldeep Yadav", "AU Rashid", "MJ Santner",
]


def compute_ball_elo(deliveries_df, games_df, config):
    """Ball-by-ball Elo with configurable outcome function.

    Returns (match_records_df, bat_elo, bowl_elo, bat_balls, bowl_balls).
    """
    k = config.get("k_per_ball", 4)
    default = config.get("default", 1500)
    par_score = config.get("par_score", 160)
    outcome_fn = config["outcome_fn"]
    shrinkage = config.get("shrinkage_balls", 0)

    # Outcome params
    sigmoid_scale = config.get("sigmoid_scale", 0.5)
    linear_scale = config.get("linear_scale", 0.08)
    run_scale = config.get("run_scale", 0.10)
    wkt_scale = config.get("wkt_scale", 0.04)
    w_run = config.get("w_run", 0.5)
    clip_lo = config.get("clip_lo", 0.02)
    clip_hi = config.get("clip_hi", 0.98)
    emp_prior = config.get("emp_prior_weight", 300)

    match_id_order = games_df["match_id"].tolist()
    games_indexed = games_df.set_index("match_id")

    del_sorted = deliveries_df.sort_values(["match_id", "innings", "over", "ball"])
    deliveries_by_match = {mid: grp for mid, grp in del_sorted.groupby("match_id")}

    bat_elo = {}
    bowl_elo = {}
    bat_balls = {}
    bowl_balls = {}

    # Empirical baseline trackers
    emp_runs = np.zeros((21, 10))   # sum of batter_runs per (over_bucket, wkts)
    emp_count = np.zeros((21, 10))  # ball count per bucket

    records = []

    for mid in match_id_order:
        row = games_indexed.loc[mid]
        t1_players = list(row["team1_players"])
        t2_players = list(row["team2_players"])

        # Snapshot with optional shrinkage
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
                if is_wkt:
                    wkts += 1
                ov_rem_after = 20 - legal / 6
                res_after = _dls_resource(ov_rem_after, wkts)

                actual = dl["batter_runs"]
                res_consumed = res_before - res_after
                exp_combined = res_consumed * inn_par / 100

                # ── Per-ball resource (no wicket component) ──
                res_after_no_wkt = _dls_resource(ov_rem_after, wkts_before)
                ball_res = res_before - res_after_no_wkt
                exp_ball = ball_res * inn_par / 100

                # ── Wicket resource (pure wicket cost) ──
                wkt_res = res_after_no_wkt - res_after  # 0 if no wicket
                wkt_val = wkt_res * inn_par / 100

                # ── Empirical expected (expanding window) ──
                ov_bucket = min(int(ov_rem), 20)
                wk_bucket = min(wkts_before, 9)
                n_emp = emp_count[ov_bucket, wk_bucket]
                if n_emp > 0:
                    emp_mean = emp_runs[ov_bucket, wk_bucket] / n_emp
                    exp_emp = (exp_ball * emp_prior + emp_runs[ov_bucket, wk_bucket]) / (emp_prior + n_emp)
                else:
                    exp_emp = exp_ball

                # Update empirical tracker (after computing expected)
                emp_runs[ov_bucket, wk_bucket] += actual
                emp_count[ov_bucket, wk_bucket] += 1

                # ── Compute outcome ──
                if outcome_fn == "sigmoid":
                    diff = (actual - exp_combined) * sigmoid_scale
                    outcome = 1.0 / (1.0 + np.exp(-diff))

                elif outcome_fn == "centered_linear":
                    outcome = 0.5 + (actual - exp_combined) * linear_scale
                    outcome = max(clip_lo, min(clip_hi, outcome))

                elif outcome_fn == "decomposed":
                    r_out = 0.5 + (actual - exp_ball) * run_scale
                    r_out = max(0.05, min(0.95, r_out))
                    if is_wkt:
                        w_out = max(0.05, 0.5 - wkt_val * wkt_scale)
                        outcome = w_run * r_out + (1 - w_run) * w_out
                    else:
                        outcome = r_out

                elif outcome_fn == "empirical_decomposed":
                    r_out = 0.5 + (actual - exp_emp) * run_scale
                    r_out = max(0.05, min(0.95, r_out))
                    if is_wkt:
                        w_out = max(0.05, 0.5 - wkt_val * wkt_scale)
                        outcome = w_run * r_out + (1 - w_run) * w_out
                    else:
                        outcome = r_out

                else:
                    raise ValueError(f"Unknown outcome_fn: {outcome_fn}")

                # Standard Elo update
                batter = dl["batter"]
                bowler = dl["bowler"]
                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)
                elo_exp = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                bat_elo[batter] = br + k * (outcome - elo_exp)
                bowl_elo[bowler] = bwr + k * (elo_exp - outcome)
                bat_balls[batter] = bat_balls.get(batter, 0) + 1
                bowl_balls[bowler] = bowl_balls.get(bowler, 0) + 1

    return pd.DataFrame(records), bat_elo, bowl_elo, bat_balls, bowl_balls


def evaluate(config, games, deliveries, feat_base, label=""):
    """Run ball Elo + walk-forward LR evaluation. Returns results dict."""
    t0 = time.time()
    ball_df, bat_elo, bowl_elo, bat_balls, bowl_balls = compute_ball_elo(
        deliveries, games, config
    )
    elapsed = time.time() - t0

    # Merge into feature matrix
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

        X_tr, y_tr = train[FEATURES], train[TARGET].astype(int)
        X_te, y_te = test[FEATURES], test[TARGET].astype(int)

        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(C=1.0, penalty="l1", solver="saga",
                                      max_iter=5000, random_state=42)),
        ])
        pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)[:, 1]

        pdf = test[["match_id", "date", "team1", "team2", "event", TARGET]].copy()
        pdf["prob"] = probs
        pdf["elo_prob"] = test["elo_prob"].values
        pdf["season"] = season
        all_preds.append(pdf)

    preds = pd.concat(all_preds, ignore_index=True)
    y = preds[TARGET].astype(int)

    # Overall franchise AUC/LL
    auc = roc_auc_score(y, preds["prob"])
    ll = log_loss(y, preds["prob"])
    elo_auc = roc_auc_score(y, preds["elo_prob"])

    # Per-league AUC
    league_aucs = {}
    for name, events in LEAGUE_GROUPS.items():
        lp = preds[preds["event"].isin(events)]
        if len(lp) >= 30:
            ly = lp[TARGET].astype(int)
            if ly.nunique() == 2:
                league_aucs[name] = (roc_auc_score(ly, lp["prob"]), len(lp))

    # Rating distribution stats
    core_bat = [v for p, v in bat_elo.items() if bat_balls.get(p, 0) >= 200]
    core_bowl = [v for p, v in bowl_elo.items() if bowl_balls.get(p, 0) >= 200]
    bat_std = np.std(core_bat) if core_bat else 0
    bowl_std = np.std(core_bowl) if core_bowl else 0

    # Count pacers in top 50 bowlers (crude proxy: not in elite spinner list)
    bowl_sorted = sorted(bowl_elo.items(), key=lambda x: x[1], reverse=True)
    bowl_top50 = [p for p, _ in bowl_sorted[:50] if bowl_balls.get(p, 0) >= 200]

    results = {
        "label": label, "auc": auc, "ll": ll, "elo_auc": elo_auc,
        "n": len(preds), "elapsed": elapsed,
        "bat_std": bat_std, "bowl_std": bowl_std,
        "league_aucs": league_aucs,
        "bat_elo": bat_elo, "bowl_elo": bowl_elo,
        "bat_balls": bat_balls, "bowl_balls": bowl_balls,
    }
    return results


def print_results(r, baseline=None):
    """Print evaluation results with optional comparison to baseline."""
    label = r["label"]
    d_auc = f"  ΔAUC={r['auc'] - baseline['auc']:+.4f}" if baseline else ""
    print(f"\n{'─'*70}")
    print(f"  {label}")
    print(f"  AUC={r['auc']:.4f}  LL={r['ll']:.4f}  (Elo={r['elo_auc']:.4f}){d_auc}")
    print(f"  bat_std={r['bat_std']:.1f}  bowl_std={r['bowl_std']:.1f}  ({r['elapsed']:.0f}s)")

    for name, (lauc, n) in sorted(r["league_aucs"].items()):
        print(f"    {name:6s}  AUC={lauc:.3f}  n={n}")


def print_rankings(r, label=""):
    """Print player ranking sanity checks."""
    bat_elo = r["bat_elo"]
    bowl_elo = r["bowl_elo"]
    bat_balls = r["bat_balls"]
    bowl_balls = r["bowl_balls"]

    # Build sorted lists (min 200 balls)
    bat_sorted = sorted(
        [(p, v) for p, v in bat_elo.items() if bat_balls.get(p, 0) >= 200],
        key=lambda x: x[1], reverse=True,
    )
    bowl_sorted = sorted(
        [(p, v) for p, v in bowl_elo.items() if bowl_balls.get(p, 0) >= 200],
        key=lambda x: x[1], reverse=True,
    )
    n_bat = len(bat_sorted)
    n_bowl = len(bowl_sorted)

    print(f"\n{'─'*70}")
    print(f"  RANKINGS: {label}")
    print(f"  Top 15 batters (min 200 balls):")
    for i, (p, elo) in enumerate(bat_sorted[:15], 1):
        print(f"    {i:2d}. {p:25s}  {elo:.1f}  ({bat_balls[p]} balls)")

    print(f"\n  Top 15 bowlers (min 200 balls):")
    for i, (p, elo) in enumerate(bowl_sorted[:15], 1):
        print(f"    {i:2d}. {p:25s}  {elo:.1f}  ({bowl_balls[p]} balls)")

    print(f"\n  Elite batters:")
    for p in ELITE_BATTERS:
        if p in bat_elo and bat_balls.get(p, 0) >= 100:
            rank = sum(1 for _, v in bat_sorted if v > bat_elo[p]) + 1
            print(f"    {p:25s}  {bat_elo[p]:.1f}  rank {rank:4d}/{n_bat}  ({bat_balls[p]} balls)")

    print(f"\n  Elite pacers:")
    for p in ELITE_PACERS:
        if p in bowl_elo and bowl_balls.get(p, 0) >= 100:
            rank = sum(1 for _, v in bowl_sorted if v > bowl_elo[p]) + 1
            print(f"    {p:25s}  {bowl_elo[p]:.1f}  rank {rank:4d}/{n_bowl}  ({bowl_balls[p]} balls)")

    print(f"\n  Elite spinners:")
    for p in ELITE_SPINNERS:
        if p in bowl_elo and bowl_balls.get(p, 0) >= 100:
            rank = sum(1 for _, v in bowl_sorted if v > bowl_elo[p]) + 1
            print(f"    {p:25s}  {bowl_elo[p]:.1f}  rank {rank:4d}/{n_bowl}  ({bowl_balls[p]} balls)")


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    feat_base = pd.read_parquet(DATA_DIR / "features.parquet")

    results = []

    # ── Phase 1: Sigmoid vs centered linear ──────────────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 1: Outcome function (sigmoid vs centered linear)")
    print("=" * 70)

    baseline_cfg = {
        "outcome_fn": "sigmoid", "sigmoid_scale": 0.5,
        "k_per_ball": 4, "par_score": 160,
    }
    baseline = evaluate(baseline_cfg, games, deliveries, feat_base,
                        label="sigmoid scale=0.5 (production)")
    results.append(baseline)
    print_results(baseline)

    for scale in [0.06, 0.08, 0.10, 0.12]:
        cfg = {
            "outcome_fn": "centered_linear", "linear_scale": scale,
            "k_per_ball": 4, "par_score": 160,
        }
        r = evaluate(cfg, games, deliveries, feat_base,
                     label=f"centered_linear scale={scale}")
        results.append(r)
        print_results(r, baseline)

    # Find best linear scale
    linear_results = [r for r in results if "centered_linear" in r["label"]]
    best_linear = max(linear_results, key=lambda r: r["auc"])
    best_scale = float(best_linear["label"].split("=")[-1])
    print(f"\n  >>> Best linear scale: {best_scale} (AUC={best_linear['auc']:.4f})")

    # If linear beats sigmoid, proceed with linear; otherwise use sigmoid
    phase1_best = max([baseline, best_linear], key=lambda r: r["auc"])
    phase1_fn = phase1_best["label"]
    print(f"  >>> Phase 1 winner: {phase1_fn}")

    # ── Phase 2: Wicket/run decomposition ────────────────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 2: Wicket/run decomposition")
    print("=" * 70)

    for wkt_s, wr in [(0.03, 0.5), (0.04, 0.5), (0.05, 0.5),
                       (0.04, 0.4), (0.04, 0.6)]:
        cfg = {
            "outcome_fn": "decomposed",
            "run_scale": best_scale, "wkt_scale": wkt_s, "w_run": wr,
            "k_per_ball": 4, "par_score": 160,
        }
        r = evaluate(cfg, games, deliveries, feat_base,
                     label=f"decomposed rs={best_scale} ws={wkt_s} wr={wr}")
        results.append(r)
        print_results(r, baseline)

    decomp_results = [r for r in results if "decomposed" in r["label"]]
    best_decomp = max(decomp_results, key=lambda r: r["auc"])
    phase2_best = max([phase1_best, best_decomp], key=lambda r: r["auc"])
    print(f"\n  >>> Phase 2 winner: {phase2_best['label']}")

    # ── Phase 3: Empirical baselines ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 3: Empirical baselines (replace DLS with data-driven expected)")
    print("=" * 70)

    # Parse best decomposed params
    if "decomposed" in phase2_best["label"]:
        parts = phase2_best["label"].split()
        best_ws = float([p for p in parts if p.startswith("ws=")][0].split("=")[1])
        best_wr = float([p for p in parts if p.startswith("wr=")][0].split("=")[1])
    else:
        best_ws = 0.04
        best_wr = 0.5

    for prior in [100, 300, 500]:
        cfg = {
            "outcome_fn": "empirical_decomposed",
            "run_scale": best_scale, "wkt_scale": best_ws, "w_run": best_wr,
            "emp_prior_weight": prior,
            "k_per_ball": 4, "par_score": 160,
        }
        r = evaluate(cfg, games, deliveries, feat_base,
                     label=f"empirical_decomposed prior={prior}")
        results.append(r)
        print_results(r, baseline)

    emp_results = [r for r in results if "empirical" in r["label"]]
    best_emp = max(emp_results, key=lambda r: r["auc"])
    phase3_best = max([phase2_best, best_emp], key=lambda r: r["auc"])
    print(f"\n  >>> Phase 3 winner: {phase3_best['label']}")

    # ── Phase 4: Shrinkage ───────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 4: Shrinkage for low-sample players")
    print("=" * 70)

    # Reconstruct best config
    best_cfg = {}
    bl = phase3_best["label"]
    if "sigmoid" in bl:
        best_cfg = {"outcome_fn": "sigmoid", "sigmoid_scale": 0.5}
    elif "empirical" in bl:
        best_cfg = {
            "outcome_fn": "empirical_decomposed",
            "run_scale": best_scale, "wkt_scale": best_ws, "w_run": best_wr,
            "emp_prior_weight": int(bl.split("prior=")[1]) if "prior=" in bl else 300,
        }
    elif "decomposed" in bl:
        best_cfg = {
            "outcome_fn": "decomposed",
            "run_scale": best_scale, "wkt_scale": best_ws, "w_run": best_wr,
        }
    elif "centered_linear" in bl:
        best_cfg = {"outcome_fn": "centered_linear", "linear_scale": best_scale}
    best_cfg.update({"k_per_ball": 4, "par_score": 160})

    for sb in [100, 200, 300]:
        cfg = {**best_cfg, "shrinkage_balls": sb}
        r = evaluate(cfg, games, deliveries, feat_base,
                     label=f"{phase3_best['label']} + shrinkage={sb}")
        results.append(r)
        print_results(r, baseline)

    shrink_results = [r for r in results if "shrinkage" in r["label"]]
    best_shrink = max(shrink_results, key=lambda r: r["auc"]) if shrink_results else phase3_best
    overall_best = max([phase3_best, best_shrink], key=lambda r: r["auc"])

    # ── Summary table ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  {'Config':<55s}  {'AUC':>6s}  {'ΔAUC':>7s}  {'LL':>6s}  {'bat_σ':>5s}  {'bowl_σ':>6s}")
    print(f"  {'─'*90}")
    for r in results:
        d = r["auc"] - baseline["auc"]
        marker = " <<<" if r is overall_best else ""
        print(f"  {r['label']:<55s}  {r['auc']:.4f}  {d:+.4f}  {r['ll']:.4f}  "
              f"{r['bat_std']:5.1f}  {r['bowl_std']:6.1f}{marker}")

    # ── Rankings for baseline and best ───────────────────────────────────────
    print_rankings(baseline, "SIGMOID BASELINE")
    print_rankings(overall_best, f"BEST: {overall_best['label']}")

    print(f"\n{'='*70}")
    print(f"OVERALL BEST: {overall_best['label']}")
    print(f"  AUC={overall_best['auc']:.4f}  ΔAUC={overall_best['auc'] - baseline['auc']:+.4f}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
