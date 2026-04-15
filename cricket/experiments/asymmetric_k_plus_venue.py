"""Experiment: Asymmetric K + venue feature fixes.

Combines the best bowling K from the asymmetric K experiment with:
1. Replace venue_bat_first_pct with league-level rolling bat-first rate
2. Drop venue_avg_score (redundant with venue par inside ball-Elo)

Tests the combined effect on BBL and overall franchise AUC.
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
from src.cricket.features import _fitted_resource, compute_venue_par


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
    """Ball-by-ball player Elo with separate K for batting and bowling."""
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

        match_dels = deliveries_by_match.get(mid)
        if match_dels is None:
            continue

        inn1_runs = row.get("inn1_runs", par_score)

        if venue_par_map is not None:
            venue_par, global_par = venue_par_map.get(mid, (par_score, par_score))
        else:
            venue_par, global_par = par_score, par_score

        for innings_num in [1, 2]:
            inn_dels = match_dels[match_dels["innings"] == innings_num]
            wickets_lost = 0
            balls_bowled_legal = 0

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

                resource_after_no_wkt = _fitted_resource(overs_remaining_after, wickets_before)
                ball_resource = resource_before - resource_after_no_wkt
                expected_runs = ball_resource * run_par / 100

                actual_runs = dl["batter_runs"]

                diff = (actual_runs - expected_runs) * 0.5
                outcome = 1.0 / (1.0 + np.exp(-diff))

                batter = dl["batter"]
                bowler = dl["bowler"]

                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)

                expected = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                bat_elo[batter] = br + k_bat * (outcome - expected)
                bowl_elo[bowler] = bwr + k_bowl * (expected - outcome)

                if is_wicket and wkt_k > 0:
                    wkt_resource = resource_after_no_wkt - resource_after
                    wkt_value = wkt_resource * wkt_par / 100
                    wkt_bonus = wkt_k * wkt_value / wkt_normalizer
                    bowl_elo[bowler] += wkt_bonus
                    bat_elo[batter] -= wkt_bonus

    return pd.DataFrame(records)


def compute_league_bat_first_rate(games_df, window=30):
    """Rolling league-level bat-first win rate (expanding window with recency).

    Uses a rolling window of last `window` games per league to adapt faster
    to structural shifts (e.g., BBL's chase dominance shift post-2021).
    """
    games = games_df.copy()
    games["league"] = games["event"].apply(get_league)

    records = {}
    league_results = {}  # league -> list of (team1_won, date)

    for _, row in games.iterrows():
        mid = row["match_id"]
        league = row["league"]

        # Get prior bat-first rate for this league
        prior = league_results.get(league, [])
        if len(prior) >= 5:
            recent = prior[-window:] if window else prior
            rate = np.mean(recent)
        else:
            # Not enough league data — use global expanding window
            all_results = [r for results in league_results.values() for r in results]
            rate = np.mean(all_results) if all_results else 0.5

        records[mid] = rate

        # Update with this game's result
        if pd.notna(row["team1_won"]):
            league_results.setdefault(league, []).append(float(row["team1_won"]))

    return records


def evaluate(ball_elo_df, feature_config, label="", eval_filter="franchise"):
    """Walk-forward evaluation with configurable feature set."""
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

    if "win_pct_diff_10" not in feat.columns:
        feat["win_pct_diff_10"] = feat["team1_win_pct_10"] - feat["team2_win_pct_10"]
    if "nrr_diff_10" not in feat.columns:
        feat["nrr_diff_10"] = feat["team1_nrr_10"] - feat["team2_nrr_10"]

    # Apply feature config: optionally add league bat-first rate
    if "league_bat_first_map" in feature_config:
        feat["league_bat_first_pct"] = feat["match_id"].map(
            feature_config["league_bat_first_map"])

    FEATURE_COLS = list(feature_config["features"])
    TARGET = "team1_won"

    test_seasons = sorted(feat[feat["season"] >= 2018]["season"].unique())

    all_preds = []
    for season in test_seasons:
        train = feat[(feat["season"] >= 2012) & (feat["season"] < season)].copy()
        test = feat[feat["season"] == season].copy()

        if eval_filter == "franchise":
            test = test[test["team_type"] == "club"]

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

    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"  Overall: n={len(preds)}  AUC={model_auc:.4f} (Elo={elo_auc:.4f})  LL={model_ll:.4f}")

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

    return {"auc": model_auc, "ll": model_ll, "n": len(preds), "preds": preds}


if __name__ == "__main__":
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")

    print("Computing venue par scores...")
    venue_par_map = compute_venue_par(games)

    print("Computing league bat-first rates...")
    league_bf_map = compute_league_bat_first_rate(games, window=30)

    # Standard 9 features (baseline)
    BASELINE_FEATURES = [
        "elo_prob", "venue_avg_score", "venue_bat_first_pct",
        "toss_venue_advantage", "team1_home",
        "bat_elo_diff", "bowl_elo_diff",
        "win_pct_diff_10", "nrr_diff_10",
    ]

    # Features with league-level bat-first replacing venue-level
    LEAGUE_BF_FEATURES = [
        "elo_prob", "venue_avg_score", "league_bat_first_pct",
        "toss_venue_advantage", "team1_home",
        "bat_elo_diff", "bowl_elo_diff",
        "win_pct_diff_10", "nrr_diff_10",
    ]

    # Drop venue_avg_score (redundant with venue par inside ball-Elo)
    NO_VENUE_AVG_FEATURES = [
        "elo_prob", "league_bat_first_pct",
        "toss_venue_advantage", "team1_home",
        "bat_elo_diff", "bowl_elo_diff",
        "win_pct_diff_10", "nrr_diff_10",
    ]

    # Drop bowl_elo_diff (noise in BBL)
    NO_BOWL_FEATURES = [
        "elo_prob", "league_bat_first_pct",
        "toss_venue_advantage", "team1_home",
        "bat_elo_diff",
        "win_pct_diff_10", "nrr_diff_10",
    ]

    # =====================================================================
    # 1. Baseline: K_bat=4, K_bowl=4, standard features
    # =====================================================================
    print("\n\nComputing baseline ball-Elo...")
    baseline_elo = compute_ball_elo_asymmetric(
        deliveries, games, k_bat=4, k_bowl=4, venue_par_map=venue_par_map)
    baseline = evaluate(baseline_elo, {"features": BASELINE_FEATURES},
                       label="A. BASELINE: K_bat=4, K_bowl=4, 9 features")

    # =====================================================================
    # 2. Asymmetric K only (K_bowl=2.5)
    # =====================================================================
    print("\nComputing K_bowl=2.5 ball-Elo...")
    asym_elo = compute_ball_elo_asymmetric(
        deliveries, games, k_bat=4, k_bowl=2.5, venue_par_map=venue_par_map)
    asym = evaluate(asym_elo, {"features": BASELINE_FEATURES},
                   label="B. ASYMMETRIC K: K_bat=4, K_bowl=2.5, 9 features")

    # =====================================================================
    # 3. Asymmetric K + league bat-first rate
    # =====================================================================
    asym_lbf = evaluate(asym_elo,
                        {"features": LEAGUE_BF_FEATURES,
                         "league_bat_first_map": league_bf_map},
                        label="C. ASYM K + league bat-first (replaces venue bf)")

    # =====================================================================
    # 4. Asymmetric K + league bat-first + drop venue_avg_score
    # =====================================================================
    asym_no_venue = evaluate(asym_elo,
                             {"features": NO_VENUE_AVG_FEATURES,
                              "league_bat_first_map": league_bf_map},
                             label="D. ASYM K + league bf + drop venue_avg (8 features)")

    # =====================================================================
    # 5. Same but with K_bowl=2.0
    # =====================================================================
    print("\nComputing K_bowl=2.0 ball-Elo...")
    asym2_elo = compute_ball_elo_asymmetric(
        deliveries, games, k_bat=4, k_bowl=2.0, venue_par_map=venue_par_map)
    asym2_no_venue = evaluate(asym2_elo,
                              {"features": NO_VENUE_AVG_FEATURES,
                               "league_bat_first_map": league_bf_map},
                              label="E. K_bowl=2.0 + league bf + drop venue_avg")

    # =====================================================================
    # 6. K_bowl=1.5
    # =====================================================================
    print("\nComputing K_bowl=1.5 ball-Elo...")
    asym15_elo = compute_ball_elo_asymmetric(
        deliveries, games, k_bat=4, k_bowl=1.5, venue_par_map=venue_par_map)
    asym15_no_venue = evaluate(asym15_elo,
                               {"features": NO_VENUE_AVG_FEATURES,
                                "league_bat_first_map": league_bf_map},
                               label="F. K_bowl=1.5 + league bf + drop venue_avg")

    # =====================================================================
    # 7. Drop bowl_elo entirely (oracle test for BBL ceiling)
    # =====================================================================
    asym_no_bowl = evaluate(asym_elo,
                            {"features": NO_BOWL_FEATURES,
                             "league_bat_first_map": league_bf_map},
                            label="G. ASYM K + league bf + drop bowl_elo entirely (7 features)")

    # =====================================================================
    # Summary
    # =====================================================================
    print("\n" + "="*70)
    print("SUMMARY TABLE")
    print("="*70)
    for name, r in [("A. Baseline (prod)", baseline),
                    ("B. +Asym K (K_bowl=2.5)", asym),
                    ("C. +League bat-first", asym_lbf),
                    ("D. +Drop venue_avg (8 feat)", asym_no_venue),
                    ("E. K_bowl=2.0 variant", asym2_no_venue),
                    ("F. K_bowl=1.5 variant", asym15_no_venue),
                    ("G. Drop bowl_elo (7 feat)", asym_no_bowl)]:
        d = r["auc"] - baseline["auc"]
        preds = r["preds"]
        bbl = preds[preds["league"] == "BBL"]
        blast = preds[preds["league"] == "Blast"]
        ipl = preds[preds["league"] == "IPL"]
        try:
            bbl_auc = roc_auc_score(bbl["team1_won"].astype(int), bbl["prob"])
        except:
            bbl_auc = 0
        try:
            blast_auc = roc_auc_score(blast["team1_won"].astype(int), blast["prob"])
        except:
            blast_auc = 0
        try:
            ipl_auc = roc_auc_score(ipl["team1_won"].astype(int), ipl["prob"])
        except:
            ipl_auc = 0
        print(f"  {name:35s}  AUC={r['auc']:.4f} (Δ={d:+.4f})  "
              f"BBL={bbl_auc:.4f}  Blast={blast_auc:.4f}  IPL={ipl_auc:.4f}")
