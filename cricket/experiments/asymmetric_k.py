"""Experiment: Asymmetric K-factors for batting vs bowling ball-Elo.

Key insight: within-season bowling performance has ZERO split-half reliability
(r=-0.005 Blast, r=0.008 IPL, r=0.010 BBL), meaning within-season bowling
updates are pure noise. Bowl_elo starts each season predictive (AUC 0.576 in
BBL early games) then degrades to anti-predictive (0.472) as noise overwrites
the pre-season signal.

This experiment tests whether a lower bowling K preserves pre-season signal.
Reports per-league AUC to isolate BBL impact from overall franchise.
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
from src.cricket.features import (
    _fitted_resource, compute_venue_par, compute_home_teams,
)


LEAGUE_GROUPS = {
    "BBL": ["big bash"],
    "Blast": ["blast"],
    "IPL": ["indian premier", "ipl"],
    "CPL": ["caribbean premier"],
    "PSL": ["pakistan super"],
    "SA20": ["sa20"],
    "SMAT": ["mushtaq ali"],
    "Hundred": ["hundred"],
}


def get_league(event):
    if pd.isna(event):
        return "Other"
    event_lower = event.lower()
    for league, patterns in LEAGUE_GROUPS.items():
        if any(p in event_lower for p in patterns):
            return league
    return "Other"


def compute_ball_elo_asymmetric(deliveries_df, games_df, k_bat=4, k_bowl=4,
                                 wkt_k=3.0, wkt_normalizer=10.0,
                                 default=1500, venue_par_map=None,
                                 par_score=160):
    """Ball-by-ball player Elo with separate K for batting and bowling.

    Uses the full production algorithm (sigmoid, venue par, two-channel credit,
    target-aware 2nd innings) from features.py, but with k_bat and k_bowl
    as separate parameters.
    """
    match_id_order = games_df["match_id"].tolist()
    games_indexed = games_df.set_index("match_id")

    del_sorted = deliveries_df.sort_values(["match_id", "innings", "over", "ball"])
    deliveries_by_match = {mid: group for mid, group in del_sorted.groupby("match_id")}

    bat_elo = {}
    bowl_elo = {}

    records = []

    for mid in match_id_order:
        row = games_indexed.loc[mid]
        t1_players = row["team1_players"]
        t2_players = row["team2_players"]

        # Snapshot BEFORE this match
        t1_bat = [bat_elo.get(p, default) for p in t1_players]
        t2_bat = [bat_elo.get(p, default) for p in t2_players]
        t1_bowl = [bowl_elo.get(p, default) for p in t1_players]
        t2_bowl = [bowl_elo.get(p, default) for p in t2_players]

        records.append({
            "match_id": mid,
            "team1_bat_elo": np.mean(t1_bat),
            "team2_bat_elo": np.mean(t2_bat),
            "team1_bowl_elo": np.mean(t1_bowl),
            "team2_bowl_elo": np.mean(t2_bowl),
        })

        # Process deliveries and update Elo
        match_dels = deliveries_by_match.get(mid)
        if match_dels is None:
            continue

        inn1_runs = row.get("inn1_runs", par_score)

        # Venue-adjusted par for 1st innings
        if venue_par_map is not None:
            venue_par, global_par = venue_par_map.get(mid, (par_score, par_score))
        else:
            venue_par, global_par = par_score, par_score

        for innings_num in [1, 2]:
            inn_dels = match_dels[match_dels["innings"] == innings_num]
            wickets_lost = 0
            balls_bowled_legal = 0

            # Target-aware: 2nd innings uses actual target
            if innings_num == 2 and inn1_runs > 0:
                run_par = inn1_runs
                wkt_par = inn1_runs
            else:
                run_par = venue_par
                wkt_par = global_par

            for _, dl in inn_dels.iterrows():
                if not dl["is_legal"]:
                    continue

                overs_remaining = 20 - balls_bowled_legal / 6
                resource_before = _fitted_resource(overs_remaining, wickets_lost)
                wickets_before = wickets_lost

                balls_bowled_legal += 1
                is_wicket = dl["is_wicket"]
                if is_wicket:
                    wickets_lost += 1
                overs_remaining_after = 20 - balls_bowled_legal / 6
                resource_after = _fitted_resource(overs_remaining_after, wickets_lost)

                # Expected runs (ball resource only, no wicket)
                resource_after_no_wkt = _fitted_resource(overs_remaining_after, wickets_before)
                ball_resource = resource_before - resource_after_no_wkt
                expected_runs = ball_resource * run_par / 100

                actual_runs = dl["batter_runs"]

                # Sigmoid outcome
                diff = (actual_runs - expected_runs) * 0.5
                outcome = 1.0 / (1.0 + np.exp(-diff))

                batter = dl["batter"]
                bowler = dl["bowler"]

                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)

                # Expected outcome from Elo difference
                expected = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                # ASYMMETRIC K: batting and bowling use different K-factors
                bat_elo[batter] = br + k_bat * (outcome - expected)
                bowl_elo[bowler] = bwr + k_bowl * (expected - outcome)

                # Wicket channel (uses bowling K for consistency)
                if is_wicket and wkt_k > 0:
                    wkt_resource = resource_after_no_wkt - resource_after
                    wkt_value = wkt_resource * wkt_par / 100
                    wkt_bonus = wkt_k * wkt_value / wkt_normalizer
                    bowl_elo[bowler] += wkt_bonus
                    bat_elo[batter] -= wkt_bonus

    return pd.DataFrame(records)


def evaluate(ball_elo_df, label="", eval_filter="franchise", verbose=True):
    """Walk-forward LR-lean evaluation with per-league AUC breakdown."""
    feat_base = pd.read_parquet(DATA_DIR / "features.parquet")

    # Replace ball-Elo columns
    drop_cols = [c for c in feat_base.columns
                 if c.startswith("team1_bat_elo") or c.startswith("team2_bat_elo")
                 or c.startswith("team1_bowl_elo") or c.startswith("team2_bowl_elo")
                 or c in ("bat_elo_diff", "bowl_elo_diff", "bat_elo_wt_diff",
                          "bowl_elo_wt_diff", "death_bowl_elo_diff", "pp_bat_elo_diff")]
    feat = feat_base.drop(columns=drop_cols, errors="ignore")
    feat = feat.merge(ball_elo_df, on="match_id", how="left")
    feat["bat_elo_diff"] = feat["team1_bat_elo"] - feat["team2_bat_elo"]
    feat["bowl_elo_diff"] = feat["team1_bowl_elo"] - feat["team2_bowl_elo"]

    # Ensure diff features exist
    if "win_pct_diff_10" not in feat.columns:
        feat["win_pct_diff_10"] = feat["team1_win_pct_10"] - feat["team2_win_pct_10"]
    if "nrr_diff_10" not in feat.columns:
        feat["nrr_diff_10"] = feat["team1_nrr_10"] - feat["team2_nrr_10"]

    FEATURE_COLS = [
        "elo_prob", "venue_avg_score", "venue_bat_first_pct",
        "toss_venue_advantage", "team1_home",
        "bat_elo_diff", "bowl_elo_diff",
        "win_pct_diff_10", "nrr_diff_10",
    ]
    TARGET = "team1_won"

    test_seasons = sorted(feat[feat["season"] >= 2018]["season"].unique())

    all_preds = []
    for season in test_seasons:
        train = feat[(feat["season"] >= 2012) & (feat["season"] < season)].copy()
        test = feat[feat["season"] == season].copy()

        if eval_filter == "franchise":
            test = test[test["team_type"] == "club"]
        elif eval_filter == "international":
            test = test[test["team_type"] == "international"]

        if len(test) == 0:
            continue
        train = train.dropna(subset=[TARGET])
        test = test.dropna(subset=[TARGET])

        X_train = train[FEATURE_COLS]
        y_train = train[TARGET].astype(int)
        X_test = test[FEATURE_COLS]
        y_test = test[TARGET].astype(int)

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=1.0, penalty="l1", solver="saga",
                                      max_iter=5000, random_state=42)),
        ])
        pipeline.fit(X_train, y_train)
        probs = pipeline.predict_proba(X_test)[:, 1]

        preds_df = test[["match_id", "date", "team1", "team2", "team_type",
                          "event", TARGET]].copy()
        preds_df["prob"] = probs
        preds_df["elo_prob"] = test["elo_prob"].values
        preds_df["season"] = season
        preds_df["league"] = test["event"].apply(get_league)
        all_preds.append(preds_df)

    preds = pd.concat(all_preds, ignore_index=True)

    y = preds[TARGET].astype(int)
    model_auc = roc_auc_score(y, preds["prob"])
    model_ll = log_loss(y, preds["prob"])
    elo_auc = roc_auc_score(y, preds["elo_prob"])

    if verbose:
        print(f"\n{'='*70}")
        print(f"  {label}")
        print(f"  Overall: n={len(preds)}  AUC={model_auc:.4f} (Elo={elo_auc:.4f})  LL={model_ll:.4f}")

        # Per-league breakdown
        print(f"  {'League':>10s}  {'n':>5s}  {'AUC':>7s}  {'Elo':>7s}  {'ΔAUC':>7s}")
        for league in ["BBL", "Blast", "IPL", "CPL", "PSL", "SA20", "SMAT", "Hundred"]:
            lg = preds[preds["league"] == league]
            if len(lg) < 30:
                continue
            ly = lg[TARGET].astype(int)
            try:
                l_auc = roc_auc_score(ly, lg["prob"])
                l_elo = roc_auc_score(ly, lg["elo_prob"])
                print(f"  {league:>10s}  {len(lg):>5d}  {l_auc:.4f}  {l_elo:.4f}  {l_auc-l_elo:+.4f}")
            except ValueError:
                pass

        # LR coefficients from last fold
        lr_model = pipeline.named_steps["lr"]
        coefs = pd.Series(lr_model.coef_[0], index=FEATURE_COLS).sort_values(
            key=abs, ascending=False)
        print(f"  LR coefs: ", end="")
        for feat_name, val in coefs.items():
            print(f"{feat_name}={val:+.3f} ", end="")
        print()

    return {
        "auc": model_auc, "ll": model_ll, "elo_auc": elo_auc,
        "n": len(preds), "preds": preds,
    }


if __name__ == "__main__":
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")

    print("Computing venue par scores...")
    venue_par_map = compute_venue_par(games)

    # =====================================================================
    # 1. Baseline: symmetric K=4 (current production)
    # =====================================================================
    print("\nComputing baseline (K_bat=4, K_bowl=4)...")
    t0 = time.time()
    baseline_elo = compute_ball_elo_asymmetric(
        deliveries, games, k_bat=4, k_bowl=4,
        venue_par_map=venue_par_map)
    print(f"  Ball-Elo: {time.time()-t0:.0f}s")
    baseline = evaluate(baseline_elo, label="BASELINE: K_bat=4, K_bowl=4")

    # =====================================================================
    # 2. Bowling K scan: fix K_bat=4, vary K_bowl
    # =====================================================================
    print("\n" + "="*70)
    print("BOWLING K SCAN: K_bat=4, K_bowl varies")
    print("="*70)

    results = {}
    for k_bowl in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
        t0 = time.time()
        elo_df = compute_ball_elo_asymmetric(
            deliveries, games, k_bat=4, k_bowl=k_bowl,
            venue_par_map=venue_par_map)
        elapsed = time.time() - t0
        r = evaluate(elo_df, label=f"K_bat=4, K_bowl={k_bowl}")
        results[k_bowl] = r
        d_auc = r["auc"] - baseline["auc"]
        print(f"  vs baseline: ΔAUC={d_auc:+.4f}  ({elapsed:.0f}s)")

    # =====================================================================
    # 3. Batting K scan: fix K_bowl=4, vary K_bat
    # =====================================================================
    print("\n" + "="*70)
    print("BATTING K SCAN: K_bowl=4, K_bat varies")
    print("="*70)

    for k_bat in [2.0, 3.0, 5.0, 6.0]:
        t0 = time.time()
        elo_df = compute_ball_elo_asymmetric(
            deliveries, games, k_bat=k_bat, k_bowl=4,
            venue_par_map=venue_par_map)
        elapsed = time.time() - t0
        r = evaluate(elo_df, label=f"K_bat={k_bat}, K_bowl=4")
        d_auc = r["auc"] - baseline["auc"]
        print(f"  vs baseline: ΔAUC={d_auc:+.4f}  ({elapsed:.0f}s)")

    # =====================================================================
    # 4. Best bowling K + batting K grid
    # =====================================================================
    print("\n" + "="*70)
    print("2D GRID: K_bat x K_bowl")
    print("="*70)

    grid_results = {}
    for k_bat in [3, 4, 5]:
        for k_bowl in [1.0, 1.5, 2.0, 2.5, 3.0]:
            if k_bat == 4 and k_bowl in [1.0, 1.5, 2.0, 2.5, 3.0]:
                # Already computed in scan
                continue
            t0 = time.time()
            elo_df = compute_ball_elo_asymmetric(
                deliveries, games, k_bat=k_bat, k_bowl=k_bowl,
                venue_par_map=venue_par_map)
            r = evaluate(elo_df, label=f"K_bat={k_bat}, K_bowl={k_bowl}", verbose=False)

            # Get per-league AUC
            preds = r["preds"]
            league_aucs = {}
            for league in ["BBL", "Blast", "IPL"]:
                lg = preds[preds["league"] == league]
                if len(lg) >= 30:
                    try:
                        league_aucs[league] = roc_auc_score(
                            lg["team1_won"].astype(int), lg["prob"])
                    except ValueError:
                        pass

            d_auc = r["auc"] - baseline["auc"]
            bbl_str = f"BBL={league_aucs.get('BBL', 0):.3f}" if "BBL" in league_aucs else ""
            blast_str = f"Blast={league_aucs.get('Blast', 0):.3f}" if "Blast" in league_aucs else ""
            ipl_str = f"IPL={league_aucs.get('IPL', 0):.3f}" if "IPL" in league_aucs else ""
            print(f"  K_bat={k_bat}, K_bowl={k_bowl}: AUC={r['auc']:.4f} (Δ={d_auc:+.4f})  "
                  f"{bbl_str}  {blast_str}  {ipl_str}")
            grid_results[(k_bat, k_bowl)] = r

    # =====================================================================
    # 5. Summary
    # =====================================================================
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"  Baseline (K_bat=4, K_bowl=4): AUC={baseline['auc']:.4f}")
    print(f"\n  Bowling K scan (K_bat=4):")
    for k_bowl, r in sorted(results.items()):
        d = r["auc"] - baseline["auc"]
        # Get BBL AUC
        lg = r["preds"][r["preds"]["league"] == "BBL"]
        bbl_auc = roc_auc_score(lg["team1_won"].astype(int), lg["prob"]) if len(lg) >= 30 else 0
        lg2 = r["preds"][r["preds"]["league"] == "Blast"]
        blast_auc = roc_auc_score(lg2["team1_won"].astype(int), lg2["prob"]) if len(lg2) >= 30 else 0
        print(f"    K_bowl={k_bowl:>3.1f}: AUC={r['auc']:.4f} (Δ={d:+.4f})  BBL={bbl_auc:.4f}  Blast={blast_auc:.4f}")
