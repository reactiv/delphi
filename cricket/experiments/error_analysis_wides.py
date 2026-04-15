"""Deep error analysis: ball-Elo extras processing (+0.012 AUC).

Core question: is the signal from wides about player skill, or is it a proxy
for bowling attack composition (pace vs spin)? Fast bowlers bowl ~3x more wides
than spinners. A team's aggregate wide rate could proxy for pace:spin ratio,
which genuinely predicts match outcomes differently by venue/conditions.

Analyses:
1. Per-league AUC breakdown (baseline vs extras)
2. Per-bowler wide rates and Elo inflation
3. Pace vs spin proxy via individual wide rates
4. Which matches flip? Characterize the error reduction
5. Does a clean "team pace fraction" feature replicate the signal?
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
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "parsed"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cricket.features import _DLS_T20_TABLE, _dls_resource

FEATURE_COLS = [
    "elo_prob", "venue_avg_score", "venue_bat_first_pct",
    "toss_venue_advantage", "team1_home",
    "bat_elo_diff", "bowl_elo_diff",
    "win_pct_diff_10", "nrr_diff_10",
]
TARGET = "team1_won"


def compute_ball_elo(deliveries_df, games_df, process_extras=False,
                     extras_penalty=0.8):
    """Ball-by-ball Elo — baseline or with extras processing."""
    k_per_ball = 4
    default = 1500
    par_score = 160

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

        for innings_num in [1, 2]:
            inn_dels = match_dels[match_dels["innings"] == innings_num]
            wickets_lost = 0
            balls_bowled_legal = 0
            inn_par = inn1_runs if innings_num == 2 and inn1_runs > 0 else par_score

            for _, dl in inn_dels.iterrows():
                batter = dl["batter"]
                bowler = dl["bowler"]

                if not dl["is_legal"]:
                    if process_extras:
                        bwr = bowl_elo.get(bowler, default)
                        br = bat_elo.get(batter, default)
                        expected = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))
                        outcome_e = 1 - extras_penalty
                        bowl_elo[bowler] = bwr + k_per_ball * (expected - outcome_e)
                    continue

                overs_remaining = 20 - balls_bowled_legal / 6
                resource_before = _dls_resource(overs_remaining, wickets_lost)

                balls_bowled_legal += 1
                if dl["is_wicket"]:
                    wickets_lost += 1
                overs_remaining_after = 20 - balls_bowled_legal / 6
                resource_after = _dls_resource(overs_remaining_after, wickets_lost)

                resource_consumed = resource_before - resource_after
                expected_runs = resource_consumed * inn_par / 100
                actual_runs = dl["batter_runs"]

                diff = (actual_runs - expected_runs) * 0.5
                outcome = 1.0 / (1.0 + np.exp(-diff))

                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)
                expected = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                bat_elo[batter] = br + k_per_ball * (outcome - expected)
                bowl_elo[bowler] = bwr + k_per_ball * (expected - outcome)

    return pd.DataFrame(records), bat_elo, bowl_elo


def evaluate_with_preds(feat, label="Model"):
    """Walk-forward eval, return per-match predictions."""
    test_seasons = sorted(feat[feat["season"] >= 2018]["season"].unique())
    all_preds = []

    for season in test_seasons:
        train = feat[(feat["season"] >= 2012) & (feat["season"] < season)].copy()
        test = feat[feat["season"] == season].copy()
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

        preds_df = test[["match_id", "date", "team1", "team2", "event",
                          "team_type", TARGET, "elo_prob"]].copy()
        preds_df["prob"] = probs
        preds_df["season"] = season
        all_preds.append(preds_df)

    return pd.concat(all_preds, ignore_index=True)


def prepare_features(feat_base, ball_elo_df):
    """Merge ball-Elo into feature matrix."""
    feat = feat_base.drop(columns=[c for c in feat_base.columns
                                    if c.startswith("team1_bat_elo") or c.startswith("team2_bat_elo")
                                    or c.startswith("team1_bowl_elo") or c.startswith("team2_bowl_elo")
                                    or c in ("bat_elo_diff", "bowl_elo_diff")],
                          errors="ignore")
    feat = feat.merge(ball_elo_df, on="match_id", how="left")
    feat["bat_elo_diff"] = feat["team1_bat_elo"] - feat["team2_bat_elo"]
    feat["bowl_elo_diff"] = feat["team1_bowl_elo"] - feat["team2_bowl_elo"]
    feat["win_pct_diff_10"] = feat["team1_win_pct_10"] - feat["team2_win_pct_10"]
    feat["nrr_diff_10"] = feat["team1_nrr_10"] - feat["team2_nrr_10"]
    return feat


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    feat_base = pd.read_parquet(DATA_DIR / "features.parquet")

    # =====================================================================
    # PART 0: Compute baseline and extras ball-Elo
    # =====================================================================
    print("\nComputing baseline ball-Elo...")
    t0 = time.time()
    base_df, base_bat_elo, base_bowl_elo = compute_ball_elo(
        deliveries, games, process_extras=False)
    print(f"  Done in {time.time()-t0:.1f}s")

    print("Computing extras ball-Elo...")
    t0 = time.time()
    ext_df, ext_bat_elo, ext_bowl_elo = compute_ball_elo(
        deliveries, games, process_extras=True, extras_penalty=0.8)
    print(f"  Done in {time.time()-t0:.1f}s")

    feat_base_merged = prepare_features(feat_base, base_df)
    feat_ext_merged = prepare_features(feat_base, ext_df)

    print("\nEvaluating baseline...")
    preds_base = evaluate_with_preds(feat_base_merged, "Baseline")
    print("Evaluating extras...")
    preds_ext = evaluate_with_preds(feat_ext_merged, "Extras")

    # =====================================================================
    # PART 1: Per-league AUC breakdown
    # =====================================================================
    print("\n" + "=" * 80)
    print("PART 1: PER-LEAGUE AUC BREAKDOWN")
    print("=" * 80)

    # Merge event info
    game_events = games[["match_id", "event"]].drop_duplicates()

    # Normalize event names to major leagues
    LEAGUE_MAP = {
        "Indian Premier League": "IPL",
        "Big Bash League": "BBL",
        "Caribbean Premier League": "CPL",
        "Pakistan Super League": "PSL",
        "Vitality Blast": "T20 Blast",
        "NatWest T20 Blast": "T20 Blast",
        "Vitality Blast Men": "T20 Blast",
        "Bangladesh Premier League": "BPL",
        "The Hundred Men's Competition": "Hundred",
        "SA20": "SA20",
        "Super Smash": "Super Smash",
        "International League T20": "ILT20",
        "Lanka Premier League": "LPL",
        "Major League Cricket": "MLC",
        "ICC Men's T20 World Cup": "T20 WC",
        "ICC World Twenty20": "T20 WC",
    }

    def map_league(event):
        if event in LEAGUE_MAP:
            return LEAGUE_MAP[event]
        return event

    preds_base["league"] = preds_base["event"].map(map_league)
    preds_ext["league"] = preds_ext["event"].map(map_league)

    # Major leagues + T20I
    major = preds_base["league"].value_counts()
    major_leagues = [l for l, n in major.items() if n >= 50]

    print(f"\n{'League':20s} {'n':>5s}  {'Base AUC':>8s}  {'Ext AUC':>8s}  {'ΔAUC':>7s}  {'Base LL':>8s}  {'Ext LL':>8s}  {'ΔLL':>7s}")
    print("-" * 95)

    league_results = []
    for league in sorted(major_leagues):
        b = preds_base[preds_base["league"] == league]
        e = preds_ext[preds_ext["league"] == league]
        if len(b) < 30:
            continue
        y = b[TARGET].astype(int)
        try:
            b_auc = roc_auc_score(y, b["prob"])
            e_auc = roc_auc_score(y, e["prob"])
            b_ll = log_loss(y, b["prob"])
            e_ll = log_loss(y, e["prob"])
            d_auc = e_auc - b_auc
            d_ll = e_ll - b_ll
            print(f"{league:20s} {len(b):5d}  {b_auc:8.4f}  {e_auc:8.4f}  {d_auc:+7.4f}  {b_ll:8.4f}  {e_ll:8.4f}  {d_ll:+7.4f}")
            league_results.append({"league": league, "n": len(b), "d_auc": d_auc, "d_ll": d_ll})
        except ValueError:
            print(f"{league:20s} {len(b):5d}  -- insufficient variance --")

    # Overall segments
    print()
    for seg_name, mask in [("All T20", preds_base.index),
                            ("Franchise", preds_base["team_type"] == "club"),
                            ("International", preds_base["team_type"] == "international")]:
        b = preds_base.loc[mask] if isinstance(mask, pd.Index) else preds_base[mask]
        e = preds_ext.loc[mask] if isinstance(mask, pd.Index) else preds_ext[mask]
        y = b[TARGET].astype(int)
        b_auc = roc_auc_score(y, b["prob"])
        e_auc = roc_auc_score(y, e["prob"])
        b_ll = log_loss(y, b["prob"])
        e_ll = log_loss(y, e["prob"])
        print(f"{'** ' + seg_name:20s} {len(b):5d}  {b_auc:8.4f}  {e_auc:8.4f}  {e_auc-b_auc:+7.4f}  "
              f"{b_ll:8.4f}  {e_ll:8.4f}  {e_ll-b_ll:+7.4f}")

    # =====================================================================
    # PART 2: Per-bowler wide rates and Elo inflation
    # =====================================================================
    print("\n" + "=" * 80)
    print("PART 2: PER-BOWLER WIDE RATES & ELO INFLATION")
    print("=" * 80)

    # Compute per-bowler stats from deliveries
    bowler_stats = deliveries.groupby("bowler").agg(
        total_deliveries=("ball", "count"),
        legal_balls=("is_legal", "sum"),
        wides=("is_wide", "sum"),
        noballs=("is_noball", "sum"),
        runs_conceded=("total_runs", "sum"),
        wickets=("is_wicket", "sum"),
    ).reset_index()
    bowler_stats["extras_total"] = bowler_stats["wides"] + bowler_stats["noballs"]
    bowler_stats["wide_rate"] = bowler_stats["wides"] / bowler_stats["total_deliveries"]
    bowler_stats["extras_rate"] = bowler_stats["extras_total"] / bowler_stats["total_deliveries"]
    bowler_stats["economy"] = bowler_stats["runs_conceded"] / (bowler_stats["legal_balls"] / 6).clip(lower=1)

    # Get Elo difference (extras vs baseline)
    bowler_stats["base_elo"] = bowler_stats["bowler"].map(base_bowl_elo).fillna(1500)
    bowler_stats["ext_elo"] = bowler_stats["bowler"].map(ext_bowl_elo).fillna(1500)
    bowler_stats["elo_inflation"] = bowler_stats["ext_elo"] - bowler_stats["base_elo"]

    # Filter to bowlers with meaningful sample
    active = bowler_stats[bowler_stats["legal_balls"] >= 120].copy()  # >=20 overs career
    print(f"\nActive bowlers (≥120 legal balls): {len(active)}")

    print(f"\nCorrelation between wide_rate and elo_inflation: "
          f"{active['wide_rate'].corr(active['elo_inflation']):.4f}")
    print(f"Correlation between extras_rate and elo_inflation: "
          f"{active['extras_rate'].corr(active['elo_inflation']):.4f}")

    # Distribution of wide rates
    print(f"\nWide rate distribution (active bowlers):")
    for pct in [10, 25, 50, 75, 90]:
        val = active["wide_rate"].quantile(pct / 100)
        print(f"  P{pct}: {val:.4f} ({val*100:.1f}%)")

    # Top 20 most inflated bowlers
    top_inflated = active.nlargest(20, "elo_inflation")
    print(f"\nTop 20 most Elo-inflated bowlers (extras processing):")
    print(f"{'Bowler':30s} {'Wides':>5s} {'WideRate':>8s} {'Balls':>6s} {'Econ':>5s} {'EloΔ':>7s}")
    print("-" * 65)
    for _, r in top_inflated.iterrows():
        print(f"{r['bowler']:30s} {r['wides']:5.0f} {r['wide_rate']:8.4f} "
              f"{r['legal_balls']:6.0f} {r['economy']:5.1f} {r['elo_inflation']:+7.1f}")

    # Bottom 20 (most deflated or least inflated)
    bot_inflated = active.nsmallest(20, "elo_inflation")
    print(f"\nBottom 20 (least inflated / most deflated):")
    print(f"{'Bowler':30s} {'Wides':>5s} {'WideRate':>8s} {'Balls':>6s} {'Econ':>5s} {'EloΔ':>7s}")
    print("-" * 65)
    for _, r in bot_inflated.iterrows():
        print(f"{r['bowler']:30s} {r['wides']:5.0f} {r['wide_rate']:8.4f} "
              f"{r['legal_balls']:6.0f} {r['economy']:5.1f} {r['elo_inflation']:+7.1f}")

    # =====================================================================
    # PART 3: Pace vs spin proxy
    # =====================================================================
    print("\n" + "=" * 80)
    print("PART 3: PACE VS SPIN PROXY VIA WIDE RATE")
    print("=" * 80)

    # Classify bowlers by wide rate: pace proxy (high wide rate) vs spin proxy (low)
    # In T20 cricket, fast bowlers typically have wide rates of 3-6%, spinners 1-2%
    median_wide_rate = active["wide_rate"].median()
    active = active.copy()
    active["is_pace_proxy"] = active["wide_rate"] > median_wide_rate

    print(f"\nMedian wide rate: {median_wide_rate:.4f}")
    print(f"Pace proxy (above median): {active['is_pace_proxy'].sum()} bowlers")
    print(f"Spin proxy (below median): {(~active['is_pace_proxy']).sum()} bowlers")

    pace = active[active["is_pace_proxy"]]
    spin = active[~active["is_pace_proxy"]]
    print(f"\nPace proxy: mean wide rate = {pace['wide_rate'].mean():.4f}, "
          f"mean economy = {pace['economy'].mean():.1f}, "
          f"mean elo_inflation = {pace['elo_inflation'].mean():.1f}")
    print(f"Spin proxy: mean wide rate = {spin['wide_rate'].mean():.4f}, "
          f"mean economy = {spin['economy'].mean():.1f}, "
          f"mean elo_inflation = {spin['elo_inflation'].mean():.1f}")

    # Compute per-match "team pace fraction" from bowling data
    # = fraction of deliveries in each match bowled by high-wide-rate bowlers
    print("\nComputing per-match team pace fraction...")

    pace_bowlers = set(active[active["is_pace_proxy"]]["bowler"])

    # Per match per bowling team: what fraction of balls were bowled by pace-proxy bowlers?
    match_bowl = deliveries.groupby(["match_id", "bowling_team", "bowler"]).agg(
        balls=("ball", "count")
    ).reset_index()

    match_bowl["is_pace"] = match_bowl["bowler"].isin(pace_bowlers)
    team_pace = match_bowl.groupby(["match_id", "bowling_team"]).apply(
        lambda g: g.loc[g["is_pace"], "balls"].sum() / g["balls"].sum()
        if g["balls"].sum() > 0 else np.nan
    ).reset_index(name="pace_frac")

    # Map to team1/team2
    game_teams = games[["match_id", "team1", "team2"]].copy()

    # Team1's bowling = team2's batting opposition, so team1 bowls when bowling_team == team1
    t1_pace = team_pace.merge(game_teams, on="match_id")
    t1_pace_bowl = t1_pace[t1_pace["bowling_team"] == t1_pace["team1"]][["match_id", "pace_frac"]].rename(
        columns={"pace_frac": "team1_pace_frac"})
    t2_pace_bowl = t1_pace[t1_pace["bowling_team"] == t1_pace["team2"]][["match_id", "pace_frac"]].rename(
        columns={"pace_frac": "team2_pace_frac"})

    pace_features = t1_pace_bowl.merge(t2_pace_bowl, on="match_id", how="outer")
    pace_features["pace_frac_diff"] = (pace_features["team1_pace_frac"].fillna(0.5) -
                                        pace_features["team2_pace_frac"].fillna(0.5))

    # Expanding-window version (no leakage): per-team historical pace fraction
    print("Computing expanding-window team pace fraction (no leakage)...")
    team_pace_history = {}  # team -> list of pace_frac values
    pace_ew_records = []

    for _, row in games.iterrows():
        mid = row["match_id"]
        t1, t2 = row["team1"], row["team2"]

        t1_hist = team_pace_history.get(t1, [])
        t2_hist = team_pace_history.get(t2, [])

        t1_pf = np.mean(t1_hist) if len(t1_hist) >= 3 else np.nan
        t2_pf = np.mean(t2_hist) if len(t2_hist) >= 3 else np.nan

        pace_ew_records.append({
            "match_id": mid,
            "team1_pace_frac_ew": t1_pf,
            "team2_pace_frac_ew": t2_pf,
        })

        # Update with this match's data
        match_pace = pace_features[pace_features["match_id"] == mid]
        if len(match_pace) > 0:
            mp = match_pace.iloc[0]
            if not np.isnan(mp.get("team1_pace_frac", np.nan)):
                team_pace_history.setdefault(t1, []).append(mp["team1_pace_frac"])
            if not np.isnan(mp.get("team2_pace_frac", np.nan)):
                team_pace_history.setdefault(t2, []).append(mp["team2_pace_frac"])

    pace_ew_df = pd.DataFrame(pace_ew_records)
    pace_ew_df["pace_frac_diff_ew"] = (pace_ew_df["team1_pace_frac_ew"].fillna(0.5) -
                                        pace_ew_df["team2_pace_frac_ew"].fillna(0.5))

    # =====================================================================
    # PART 4: Test clean "pace fraction diff" as 10th feature
    # =====================================================================
    print("\n" + "=" * 80)
    print("PART 4: CLEAN PACE FRACTION FEATURE TEST")
    print("=" * 80)

    feat_pace = feat_base_merged.merge(pace_ew_df[["match_id", "pace_frac_diff_ew"]],
                                        on="match_id", how="left")

    FEATURE_COLS_PACE = FEATURE_COLS + ["pace_frac_diff_ew"]

    test_seasons = sorted(feat_pace[feat_pace["season"] >= 2018]["season"].unique())
    all_preds_pace = []
    for season in test_seasons:
        train = feat_pace[(feat_pace["season"] >= 2012) & (feat_pace["season"] < season)].copy()
        test = feat_pace[feat_pace["season"] == season].copy()
        if len(test) == 0:
            continue
        train = train.dropna(subset=[TARGET])
        test = test.dropna(subset=[TARGET])
        X_train = train[FEATURE_COLS_PACE]
        y_train = train[TARGET].astype(int)
        X_test = test[FEATURE_COLS_PACE]
        y_test = test[TARGET].astype(int)
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=1.0, penalty="l1", solver="saga",
                                      max_iter=5000, random_state=42)),
        ])
        pipeline.fit(X_train, y_train)
        probs = pipeline.predict_proba(X_test)[:, 1]
        preds_df = test[["match_id", "date", "team1", "team2", "event",
                          "team_type", TARGET, "elo_prob"]].copy()
        preds_df["prob"] = probs
        preds_df["season"] = season
        all_preds_pace.append(preds_df)

    preds_pace = pd.concat(all_preds_pace, ignore_index=True)

    # Print LR coef for last fold
    lr_model = pipeline.named_steps["lr"]
    coefs = pd.Series(lr_model.coef_[0], index=FEATURE_COLS_PACE)
    print(f"\nLR coefficients (last fold) with pace_frac_diff:")
    for feat_name, val in coefs.sort_values(key=abs, ascending=False).items():
        print(f"  {feat_name:30s} {val:+.4f}")

    y_all = preds_base[TARGET].astype(int)
    print(f"\n{'Model':30s} {'AUC':>8s}  {'LL':>8s}")
    print(f"{'Baseline (no extras)':30s} {roc_auc_score(y_all, preds_base['prob']):8.4f}  "
          f"{log_loss(y_all, preds_base['prob']):8.4f}")
    print(f"{'+ Extras processing':30s} {roc_auc_score(y_all, preds_ext['prob']):8.4f}  "
          f"{log_loss(y_all, preds_ext['prob']):8.4f}")
    print(f"{'+ Clean pace_frac_diff':30s} {roc_auc_score(y_all, preds_pace['prob']):8.4f}  "
          f"{log_loss(y_all, preds_pace['prob']):8.4f}")

    # Per segment
    for seg_name, mask_fn in [("Franchise", lambda df: df["team_type"] == "club"),
                               ("International", lambda df: df["team_type"] == "international")]:
        mb = mask_fn(preds_base)
        me = mask_fn(preds_ext)
        mp = mask_fn(preds_pace)
        yb = preds_base.loc[mb, TARGET].astype(int)
        print(f"\n  {seg_name}:")
        print(f"  {'Baseline':25s} AUC={roc_auc_score(yb, preds_base.loc[mb, 'prob']):.4f}")
        print(f"  {'+ Extras':25s} AUC={roc_auc_score(yb, preds_ext.loc[me, 'prob']):.4f}")
        print(f"  {'+ Pace frac':25s} AUC={roc_auc_score(yb, preds_pace.loc[mp, 'prob']):.4f}")

    # =====================================================================
    # PART 5: Which matches flip? Error analysis
    # =====================================================================
    print("\n" + "=" * 80)
    print("PART 5: MATCH-LEVEL ERROR ANALYSIS")
    print("=" * 80)

    merged = preds_base[["match_id", TARGET, "prob", "team1", "team2", "event",
                          "team_type", "elo_prob"]].rename(columns={"prob": "base_prob"})
    merged = merged.merge(preds_ext[["match_id", "prob"]].rename(columns={"prob": "ext_prob"}),
                          on="match_id")

    # Brier score per match: (prob - outcome)^2
    merged["base_brier"] = (merged["base_prob"] - merged[TARGET]) ** 2
    merged["ext_brier"] = (merged["ext_prob"] - merged[TARGET]) ** 2
    merged["brier_improvement"] = merged["base_brier"] - merged["ext_brier"]  # positive = extras better
    merged["prob_shift"] = merged["ext_prob"] - merged["base_prob"]

    print(f"\nTotal matches in test set: {len(merged)}")
    print(f"Matches where extras is better (lower Brier): {(merged['brier_improvement'] > 0).sum()}")
    print(f"Matches where extras is worse: {(merged['brier_improvement'] < 0).sum()}")
    print(f"Mean Brier improvement: {merged['brier_improvement'].mean():.6f}")

    # Which matches benefit most?
    top_improved = merged.nlargest(20, "brier_improvement")
    print(f"\nTop 20 matches where extras helps most:")
    print(f"{'Team1':20s} {'Team2':20s} {'Event':15s} {'Won':>3s} {'Base':>5s} {'Ext':>5s} {'ΔBrier':>7s}")
    print("-" * 80)
    for _, r in top_improved.iterrows():
        print(f"{r['team1'][:20]:20s} {r['team2'][:20]:20s} {str(r['event'])[:15]:15s} "
              f"{int(r[TARGET]):3d} {r['base_prob']:.3f} {r['ext_prob']:.3f} {r['brier_improvement']:+.4f}")

    # Aggregate Brier improvement by league
    league_brier = merged.copy()
    league_brier["league"] = league_brier["event"].map(map_league)
    lb = league_brier.groupby("league").agg(
        n=("match_id", "count"),
        mean_brier_improvement=("brier_improvement", "mean"),
        total_brier_improvement=("brier_improvement", "sum"),
    ).sort_values("mean_brier_improvement", ascending=False)
    lb = lb[lb["n"] >= 30]
    print(f"\nMean Brier improvement by league:")
    print(f"{'League':20s} {'n':>5s} {'Mean ΔBrier':>11s} {'Total ΔBrier':>12s}")
    print("-" * 52)
    for league, r in lb.iterrows():
        print(f"{league:20s} {r['n']:5.0f} {r['mean_brier_improvement']:+11.6f} "
              f"{r['total_brier_improvement']:+12.4f}")

    # =====================================================================
    # PART 6: Wide rates by league (bowling attack composition)
    # =====================================================================
    print("\n" + "=" * 80)
    print("PART 6: WIDE RATES BY LEAGUE")
    print("=" * 80)

    # Per-match wide rate by bowling team
    match_wides = deliveries.groupby(["match_id", "bowling_team"]).agg(
        total_del=("ball", "count"),
        wides=("is_wide", "sum"),
        noballs=("is_noball", "sum"),
    ).reset_index()
    match_wides["wide_rate"] = match_wides["wides"] / match_wides["total_del"]

    # Add event info
    match_wides = match_wides.merge(games[["match_id", "event", "date", "season"]],
                                     on="match_id")
    match_wides["league"] = match_wides["event"].map(map_league)

    # League-level wide rates
    league_wides = match_wides.groupby("league").agg(
        n_innings=("match_id", "count"),
        mean_wide_rate=("wide_rate", "mean"),
        std_wide_rate=("wide_rate", "std"),
        total_wides=("wides", "sum"),
    ).sort_values("mean_wide_rate", ascending=False)
    league_wides = league_wides[league_wides["n_innings"] >= 50]

    print(f"\n{'League':20s} {'Inn':>5s} {'Mean WR':>8s} {'Std WR':>8s} {'Total W':>8s}")
    print("-" * 53)
    for league, r in league_wides.iterrows():
        print(f"{league:20s} {r['n_innings']:5.0f} {r['mean_wide_rate']:8.4f} "
              f"{r['std_wide_rate']:8.4f} {r['total_wides']:8.0f}")

    # Variance IN wide rates within leagues (relevant for predictive signal)
    print(f"\nWithin-league variance of wide rates (higher = more predictive signal):")
    for league in league_wides.index:
        lw = match_wides[match_wides["league"] == league]["wide_rate"]
        print(f"  {league:20s}: CV = {lw.std()/lw.mean():.3f}, "
              f"range = [{lw.quantile(0.1):.4f}, {lw.quantile(0.9):.4f}]")

    # =====================================================================
    # PART 7: Bowler-level — who are the most-inflated bowlers?
    # Known pace/spin classification via wide rate + name recognition
    # =====================================================================
    print("\n" + "=" * 80)
    print("PART 7: TOP INFLATED BOWLERS — PACE VS SPIN PATTERNS")
    print("=" * 80)

    # Quartile analysis
    active = active.copy()
    active["wide_quartile"] = pd.qcut(active["wide_rate"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])

    quartile_stats = active.groupby("wide_quartile").agg(
        n=("bowler", "count"),
        mean_wide_rate=("wide_rate", "mean"),
        mean_elo_inflation=("elo_inflation", "mean"),
        mean_economy=("economy", "mean"),
        mean_base_elo=("base_elo", "mean"),
        mean_ext_elo=("ext_elo", "mean"),
    )
    print(f"\nBowler wide-rate quartiles:")
    print(f"{'Quartile':12s} {'n':>5s} {'Mean WR':>8s} {'Mean Inflation':>14s} {'Mean Econ':>9s} {'Mean Base Elo':>13s}")
    print("-" * 66)
    for q, r in quartile_stats.iterrows():
        print(f"{q:12s} {r['n']:5.0f} {r['mean_wide_rate']:8.4f} "
              f"{r['mean_elo_inflation']:+14.1f} {r['mean_economy']:9.1f} {r['mean_base_elo']:13.1f}")

    # =====================================================================
    # PART 8: Test if removing bowl_elo_diff and adding pace_frac works
    # =====================================================================
    print("\n" + "=" * 80)
    print("PART 8: ABLATION — REMOVE bowl_elo_diff, ADD pace_frac")
    print("=" * 80)

    FEATURE_COLS_NO_BOWL = [f for f in FEATURE_COLS if f != "bowl_elo_diff"]
    FEATURE_COLS_PACE_ONLY = FEATURE_COLS_NO_BOWL + ["pace_frac_diff_ew"]

    for feat_set_name, feat_set in [("9 features (baseline)", FEATURE_COLS),
                                     ("8 features (no bowl_elo)", FEATURE_COLS_NO_BOWL),
                                     ("9 features (bowl_elo → pace_frac)", FEATURE_COLS_PACE_ONLY)]:
        all_preds_abl = []
        for season in test_seasons:
            train = feat_pace[(feat_pace["season"] >= 2012) & (feat_pace["season"] < season)].copy()
            test = feat_pace[feat_pace["season"] == season].copy()
            if len(test) == 0:
                continue
            train = train.dropna(subset=[TARGET])
            test = test.dropna(subset=[TARGET])
            X_train = train[feat_set]
            y_train = train[TARGET].astype(int)
            X_test = test[feat_set]
            pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=1.0, penalty="l1", solver="saga",
                                          max_iter=5000, random_state=42)),
            ])
            pipeline.fit(X_train, y_train)
            probs = pipeline.predict_proba(X_test)[:, 1]
            preds_df = test[["match_id", TARGET, "team_type"]].copy()
            preds_df["prob"] = probs
            all_preds_abl.append(preds_df)

        preds_abl = pd.concat(all_preds_abl, ignore_index=True)
        y = preds_abl[TARGET].astype(int)
        auc = roc_auc_score(y, preds_abl["prob"])
        ll = log_loss(y, preds_abl["prob"])
        f_auc = roc_auc_score(y[preds_abl["team_type"] == "club"],
                               preds_abl.loc[preds_abl["team_type"] == "club", "prob"])
        i_auc = roc_auc_score(y[preds_abl["team_type"] == "international"],
                               preds_abl.loc[preds_abl["team_type"] == "international", "prob"])
        print(f"{feat_set_name:40s}  All={auc:.4f}  Franchise={f_auc:.4f}  Intl={i_auc:.4f}  LL={ll:.4f}")

    # =====================================================================
    # PART 9: Per-bowler wide rate by over (pace bowls death, spin bowls middle)
    # =====================================================================
    print("\n" + "=" * 80)
    print("PART 9: WIDE RATE BY PHASE (PACE VS SPIN VALIDATION)")
    print("=" * 80)

    # If our pace/spin classification is correct:
    # - Pace bowlers should bowl more in powerplay (0-5) and death (15-19)
    # - Spin bowlers should bowl more in middle (6-14)
    deliveries_with_phase = deliveries.copy()
    deliveries_with_phase["phase"] = pd.cut(
        deliveries_with_phase["over"],
        bins=[-1, 5, 14, 20],
        labels=["powerplay", "middle", "death"],
    )

    bowler_phase = deliveries_with_phase.groupby(["bowler", "phase"]).agg(
        balls=("ball", "count"),
    ).reset_index()
    bowler_phase_wide = bowler_phase.pivot(index="bowler", columns="phase", values="balls").fillna(0)
    bowler_phase_wide["total"] = bowler_phase_wide.sum(axis=1)
    bowler_phase_wide["pp_frac"] = bowler_phase_wide["powerplay"] / bowler_phase_wide["total"]
    bowler_phase_wide["mid_frac"] = bowler_phase_wide["middle"] / bowler_phase_wide["total"]
    bowler_phase_wide["death_frac"] = bowler_phase_wide["death"] / bowler_phase_wide["total"]

    # Merge with pace/spin classification
    bowler_phase_wide = bowler_phase_wide.merge(
        active[["bowler", "is_pace_proxy", "wide_rate"]].set_index("bowler"),
        left_index=True, right_index=True, how="inner")

    pace_phase = bowler_phase_wide[bowler_phase_wide["is_pace_proxy"]]
    spin_phase = bowler_phase_wide[~bowler_phase_wide["is_pace_proxy"]]

    print(f"\nPhase distribution (validating pace/spin classification):")
    print(f"{'':15s} {'Powerplay':>10s} {'Middle':>10s} {'Death':>10s}")
    print(f"{'Pace proxy':15s} {pace_phase['pp_frac'].mean():10.3f} "
          f"{pace_phase['mid_frac'].mean():10.3f} {pace_phase['death_frac'].mean():10.3f}")
    print(f"{'Spin proxy':15s} {spin_phase['pp_frac'].mean():10.3f} "
          f"{spin_phase['mid_frac'].mean():10.3f} {spin_phase['death_frac'].mean():10.3f}")

    # The key validation: pace bowlers should have higher pp_frac and death_frac
    pp_diff = pace_phase['pp_frac'].mean() - spin_phase['pp_frac'].mean()
    death_diff = pace_phase['death_frac'].mean() - spin_phase['death_frac'].mean()
    mid_diff = pace_phase['mid_frac'].mean() - spin_phase['mid_frac'].mean()
    print(f"\nDifference (pace - spin):")
    print(f"  Powerplay: {pp_diff:+.3f}")
    print(f"  Middle:    {mid_diff:+.3f}")
    print(f"  Death:     {death_diff:+.3f}")
    if pp_diff > 0 and death_diff > 0 and mid_diff < 0:
        print("  ✓ Phase distribution validates pace/spin proxy")
    else:
        print("  ✗ Phase distribution does NOT validate pace/spin proxy")

    # =====================================================================
    # PART 10: Direct test — does wide-rate-based Elo inflation add
    # predictive power ABOVE baseline bowl_elo_diff?
    # =====================================================================
    print("\n" + "=" * 80)
    print("PART 10: ORTHOGONALITY — IS EXTRAS SIGNAL INDEPENDENT OF SKILL?")
    print("=" * 80)

    # Compute per-bowler-per-match wide count (expanding window, no leakage)
    # Then compute per-team aggregate for use as a feature
    print("Computing per-bowler expanding-window wide rates...")

    bowler_wide_history = {}  # bowler -> (total_deliveries, total_wides)
    team_wide_records = []

    for _, row in games.iterrows():
        mid = row["match_id"]
        t1_players = row["team1_players"]
        t2_players = row["team2_players"]

        # Snapshot: team's bowler-level wide rates before this match
        t1_wide_rates = []
        t2_wide_rates = []
        for p in t1_players:
            hist = bowler_wide_history.get(p)
            if hist and hist[0] >= 30:  # min 30 deliveries
                t1_wide_rates.append(hist[1] / hist[0])
        for p in t2_players:
            hist = bowler_wide_history.get(p)
            if hist and hist[0] >= 30:
                t2_wide_rates.append(hist[1] / hist[0])

        t1_wr = np.mean(t1_wide_rates) if t1_wide_rates else np.nan
        t2_wr = np.mean(t2_wide_rates) if t2_wide_rates else np.nan

        team_wide_records.append({
            "match_id": mid,
            "team1_bowler_wr": t1_wr,
            "team2_bowler_wr": t2_wr,
        })

        # Update bowler histories with this match's deliveries
        match_dels = deliveries[deliveries["match_id"] == mid]
        for bowler, group in match_dels.groupby("bowler"):
            n_del = len(group)
            n_wide = group["is_wide"].sum()
            prev = bowler_wide_history.get(bowler, (0, 0))
            bowler_wide_history[bowler] = (prev[0] + n_del, prev[1] + n_wide)

    team_wr_df = pd.DataFrame(team_wide_records)
    team_wr_df["bowler_wr_diff"] = (team_wr_df["team1_bowler_wr"].fillna(0.03) -
                                     team_wr_df["team2_bowler_wr"].fillna(0.03))

    # Test: baseline + bowler_wr_diff as 10th feature
    feat_wr = feat_base_merged.merge(team_wr_df[["match_id", "bowler_wr_diff"]],
                                      on="match_id", how="left")
    FEATURE_COLS_WR = FEATURE_COLS + ["bowler_wr_diff"]

    all_preds_wr = []
    for season in test_seasons:
        train = feat_wr[(feat_wr["season"] >= 2012) & (feat_wr["season"] < season)].copy()
        test = feat_wr[feat_wr["season"] == season].copy()
        if len(test) == 0:
            continue
        train = train.dropna(subset=[TARGET])
        test = test.dropna(subset=[TARGET])
        X_train = train[FEATURE_COLS_WR]
        y_train = train[TARGET].astype(int)
        X_test = test[FEATURE_COLS_WR]
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=1.0, penalty="l1", solver="saga",
                                      max_iter=5000, random_state=42)),
        ])
        pipeline.fit(X_train, y_train)
        probs = pipeline.predict_proba(X_test)[:, 1]
        preds_df = test[["match_id", TARGET, "team_type"]].copy()
        preds_df["prob"] = probs
        all_preds_wr.append(preds_df)

    preds_wr = pd.concat(all_preds_wr, ignore_index=True)

    # Coefficients
    lr_model = pipeline.named_steps["lr"]
    coefs = pd.Series(lr_model.coef_[0], index=FEATURE_COLS_WR)
    print(f"\nLR coefficients with bowler_wr_diff:")
    for feat_name, val in coefs.sort_values(key=abs, ascending=False).items():
        print(f"  {feat_name:30s} {val:+.4f}")

    y = preds_wr[TARGET].astype(int)
    auc_wr = roc_auc_score(y, preds_wr["prob"])
    ll_wr = log_loss(y, preds_wr["prob"])
    print(f"\nBaseline + bowler_wr_diff: AUC={auc_wr:.4f}, LL={ll_wr:.4f}")
    print(f"Baseline alone:           AUC={roc_auc_score(y_all, preds_base['prob']):.4f}")
    print(f"Extras processing:        AUC={roc_auc_score(y_all, preds_ext['prob']):.4f}")

    # Correlation between bowler_wr_diff and bowl_elo inflation
    merged_check = feat_base_merged[["match_id"]].merge(
        team_wr_df[["match_id", "bowler_wr_diff"]], on="match_id", how="left"
    ).merge(
        ext_df[["match_id", "team1_bowl_elo", "team2_bowl_elo"]], on="match_id", how="left", suffixes=("", "_ext")
    ).merge(
        base_df[["match_id", "team1_bowl_elo", "team2_bowl_elo"]], on="match_id", how="left", suffixes=("_ext", "_base")
    )
    merged_check["bowl_elo_inflation_diff"] = (
        (merged_check["team1_bowl_elo_ext"] - merged_check["team1_bowl_elo_base"]) -
        (merged_check["team2_bowl_elo_ext"] - merged_check["team2_bowl_elo_base"])
    )

    corr = merged_check["bowler_wr_diff"].corr(merged_check["bowl_elo_inflation_diff"])
    print(f"\nCorrelation(bowler_wr_diff, bowl_elo_inflation_diff): {corr:.4f}")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print("""
Key questions answered:
1. Per-league: Where does the AUC improvement concentrate?
2. Per-bowler: Which bowlers get inflated and are they pace or spin?
3. Phase validation: Does the pace/spin proxy match expected phase usage?
4. Clean feature: Can a pace_frac or bowler_wr_diff feature replicate the signal?
5. Orthogonality: Is the extras signal independent of baseline bowl_elo skill?
""")


if __name__ == "__main__":
    main()
