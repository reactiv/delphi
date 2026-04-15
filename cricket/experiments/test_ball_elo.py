"""Test harness for ball-by-ball Elo improvements.

Re-runs ball-Elo computation with configurable parameters, then evaluates
via walk-forward LR-lean model. Prints comparison vs baseline.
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

# Import DLS table and helpers from features
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cricket.features import _DLS_T20_TABLE, _dls_resource


def compute_ball_elo_experiment(deliveries_df, games_df, config):
    """Ball-by-ball player Elo with configurable experiment settings.

    config dict keys:
        k_per_ball: K factor per ball (default 4)
        default: default Elo rating (default 1500)
        par_score: fixed par score, or None for dynamic (default 160)
        outcome_fn: 'linear' (current), 'sigmoid', 'sigmoid_scaled' (default 'linear')
        sigmoid_scale: scale for sigmoid (default 1.0)
        wicket_bonus: extra Elo points penalty for batter on dismissal (default 0)
        skill_wickets_only: only credit bowler for skill dismissals (default False)
        process_extras: penalize bowler for wides/no-balls (default False)
        extras_penalty: outcome value for extras (0=worst for bowler) (default 0.2)
        venue_par_scores: dict of venue -> expanding avg score (computed if par_score=None)
    """
    k_per_ball = config.get("k_per_ball", 4)
    default = config.get("default", 1500)
    par_score_fixed = config.get("par_score", 160)
    outcome_fn = config.get("outcome_fn", "linear")
    sigmoid_scale = config.get("sigmoid_scale", 1.0)
    wicket_bonus = config.get("wicket_bonus", 0)
    skill_wickets_only = config.get("skill_wickets_only", False)
    process_extras = config.get("process_extras", False)
    extras_penalty = config.get("extras_penalty", 0.2)

    SKILL_WICKETS = {"caught", "bowled", "lbw", "caught and bowled", "stumped", "hit wicket"}

    match_id_order = games_df["match_id"].tolist()
    games_indexed = games_df.set_index("match_id")

    del_sorted = deliveries_df.sort_values(["match_id", "innings", "over", "ball"])
    deliveries_by_match = {mid: group for mid, group in del_sorted.groupby("match_id")}

    bat_elo = {}
    bowl_elo = {}
    bat_balls = {}   # player -> total legal balls faced
    bowl_balls = {}  # player -> total legal balls bowled

    # Dynamic venue par scores (expanding window)
    venue_scores = {}  # venue -> list of first innings scores

    # League difficulty scaling
    league_scale = config.get("league_scale", False)
    league_bat_elos = {}  # event -> list of player Elos seen in that league
    league_bowl_elos = {}

    # Recency decay
    recency_decay = config.get("recency_decay", 0)  # per-day decay factor (0 = disabled)
    player_last_date = {}  # player -> last match date

    records = []

    for mid in match_id_order:
        row = games_indexed.loc[mid]
        t1_players = row["team1_players"]
        t2_players = row["team2_players"]
        match_date = row["date"]

        # Apply recency decay: regress toward default based on days since last appearance
        if recency_decay > 0:
            for p in list(t1_players) + list(t2_players):
                if p in player_last_date:
                    days_gap = (match_date - player_last_date[p]).days
                    if days_gap > 0:
                        decay = recency_decay ** days_gap
                        if p in bat_elo:
                            bat_elo[p] = default + decay * (bat_elo[p] - default)
                        if p in bowl_elo:
                            bowl_elo[p] = default + decay * (bowl_elo[p] - default)
                player_last_date[p] = match_date

        # Determine par score for this match
        if par_score_fixed is not None:
            par_score = par_score_fixed
        else:
            venue = row["venue"]
            scores = venue_scores.get(venue, [])
            if len(scores) >= 3:
                par_score = np.mean(scores)
            else:
                all_scores = [s for v_scores in venue_scores.values() for s in v_scores]
                par_score = np.mean(all_scores) if all_scores else 160
            venue_scores.setdefault(venue, []).append(row["inn1_runs"])

        # Snapshot before this match
        t1_bat = [bat_elo.get(p, default) for p in t1_players]
        t2_bat = [bat_elo.get(p, default) for p in t2_players]

        # Bowling aggregation: optionally filter to active bowlers only
        bowl_agg = config.get("bowl_agg", "all")  # "all", "top5", "top6", "active"
        bowl_min_balls = config.get("bowl_min_balls", 10)

        def get_bowl_team(players):
            elos = [(bowl_elo.get(p, default), bowl_balls.get(p, 0)) for p in players]
            if bowl_agg == "all":
                return [e for e, _ in elos]
            elif bowl_agg.startswith("top"):
                n = int(bowl_agg[3:])
                # Sort by balls bowled descending, take top N
                sorted_elos = sorted(elos, key=lambda x: x[1], reverse=True)
                return [e for e, _ in sorted_elos[:n]]
            elif bowl_agg == "active":
                active = [(e, b) for e, b in elos if b >= bowl_min_balls]
                if len(active) >= 3:
                    return [e for e, _ in active]
                return [e for e, _ in elos]
            return [e for e, _ in elos]

        t1_bowl = get_bowl_team(t1_players)
        t2_bowl = get_bowl_team(t2_players)

        # League difficulty scaling: normalize by league mean
        if league_scale:
            event = row.get("event", "")
            league_bat = league_bat_elos.get(event, [])
            league_bowl = league_bowl_elos.get(event, [])
            if len(league_bat) >= 50:  # need enough data
                bat_offset = np.mean(league_bat) - default
                bowl_offset = np.mean(league_bowl) - default
            else:
                bat_offset = 0
                bowl_offset = 0
            # Adjusted: player Elo minus league mean bias
            t1_bat = [v - bat_offset for v in t1_bat]
            t2_bat = [v - bat_offset for v in t2_bat]
            t1_bowl = [v - bowl_offset for v in t1_bowl]
            t2_bowl = [v - bowl_offset for v in t2_bowl]
            # Record player Elos for this league (expanding window)
            for p in list(t1_players) + list(t2_players):
                league_bat_elos.setdefault(event, []).append(bat_elo.get(p, default))
                league_bowl_elos.setdefault(event, []).append(bowl_elo.get(p, default))

        records.append({
            "match_id": mid,
            "team1_bat_elo": np.mean(t1_bat),
            "team2_bat_elo": np.mean(t2_bat),
            "team1_bowl_elo": np.mean(t1_bowl),
            "team2_bowl_elo": np.mean(t2_bowl),
        })

        # Process deliveries
        match_dels = deliveries_by_match.get(mid)
        if match_dels is None:
            continue

        # Target-aware par score for 2nd innings
        target_aware = config.get("target_aware", False)
        inn1_runs = row.get("inn1_runs", 160)

        for innings_num in [1, 2]:
            inn_dels = match_dels[match_dels["innings"] == innings_num]
            wickets_lost = 0
            balls_bowled_legal = 0

            # Determine par for this innings
            if target_aware and innings_num == 2 and inn1_runs > 0:
                inn_par = inn1_runs  # 2nd innings par = target
            else:
                inn_par = par_score

            for _, dl in inn_dels.iterrows():
                batter = dl["batter"]
                bowler = dl["bowler"]

                if not dl["is_legal"]:
                    # Handle extras (wides/no-balls)
                    if process_extras:
                        extras_mode = config.get("extras_mode", "bowler_only")
                        bwr = bowl_elo.get(bowler, default)
                        br = bat_elo.get(batter, default)
                        expected = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))
                        outcome_e = 1 - extras_penalty
                        extras_k = config.get("extras_k", k_per_ball)
                        if extras_mode == "bowler_only":
                            bowl_elo[bowler] = bwr + extras_k * (expected - outcome_e)
                        elif extras_mode == "symmetric":
                            bat_elo[batter] = br + extras_k * (outcome_e - expected)
                            bowl_elo[bowler] = bwr + extras_k * (expected - outcome_e)
                        elif extras_mode == "inflate_only":
                            # Just add fixed amount to bowler (no Elo expected)
                            bowl_elo[bowler] = bwr + extras_k * extras_penalty
                    continue

                # State BEFORE this ball
                overs_remaining = 20 - balls_bowled_legal / 6
                resource_before = _dls_resource(overs_remaining, wickets_lost)

                # State AFTER this ball
                balls_bowled_legal += 1
                is_wicket = dl["is_wicket"]
                if is_wicket:
                    wickets_lost += 1
                overs_remaining_after = 20 - balls_bowled_legal / 6
                resource_after = _dls_resource(overs_remaining_after, wickets_lost)

                resource_consumed = resource_before - resource_after
                expected_runs = resource_consumed * inn_par / 100
                actual_runs = dl["batter_runs"]

                # Compute outcome based on chosen function
                if outcome_fn == "linear":
                    if expected_runs > 0:
                        outcome = actual_runs / (expected_runs * 2)
                        outcome = max(0.0, min(1.0, outcome))
                    else:
                        outcome = 0.5
                elif outcome_fn == "sigmoid":
                    diff = (actual_runs - expected_runs) * sigmoid_scale
                    outcome = 1.0 / (1.0 + np.exp(-diff))
                elif outcome_fn == "sigmoid_noscale":
                    # Sigmoid without DLS — just based on runs vs global average
                    avg_runs_per_ball = par_score / 120  # ~1.33 for par=160
                    diff = (actual_runs - avg_runs_per_ball) * sigmoid_scale
                    outcome = 1.0 / (1.0 + np.exp(-diff))
                else:
                    raise ValueError(f"Unknown outcome_fn: {outcome_fn}")

                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)
                expected = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                # Base Elo update
                bat_update = k_per_ball * (outcome - expected)
                bowl_update = k_per_ball * (expected - outcome)

                # Wicket bonus
                if is_wicket and wicket_bonus > 0:
                    wicket_kind = dl.get("wicket_kind", "")
                    if skill_wickets_only:
                        if wicket_kind in SKILL_WICKETS:
                            bat_update -= wicket_bonus
                            bowl_update += wicket_bonus
                    else:
                        bat_update -= wicket_bonus
                        bowl_update += wicket_bonus

                # Skill wickets only: don't credit bowler for run outs
                if skill_wickets_only and is_wicket:
                    wicket_kind = dl.get("wicket_kind", "")
                    if wicket_kind not in SKILL_WICKETS and wicket_bonus == 0:
                        # Revert bowler update for non-skill wickets
                        bowl_update = 0  # bowler gets no credit for run outs

                bat_elo[batter] = br + bat_update
                bowl_elo[bowler] = bwr + bowl_update
                bat_balls[batter] = bat_balls.get(batter, 0) + 1
                bowl_balls[bowler] = bowl_balls.get(bowler, 0) + 1

    return pd.DataFrame(records)


def evaluate_experiment(config, label="Experiment", eval_filter="franchise"):
    """Run ball-Elo experiment and evaluate with LR-lean model.

    eval_filter: "franchise" (default), "international", or "all"
        Controls which matches are in the TEST set. Training always uses all data.
    """
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    feat_base = pd.read_parquet(DATA_DIR / "features.parquet")

    t0 = time.time()
    ball_elo_df = compute_ball_elo_experiment(deliveries, games, config)
    elapsed = time.time() - t0

    # Replace ball-Elo columns in feature matrix
    feat = feat_base.drop(columns=[c for c in feat_base.columns
                                    if c.startswith("team1_bat_elo") or c.startswith("team2_bat_elo")
                                    or c.startswith("team1_bowl_elo") or c.startswith("team2_bowl_elo")
                                    or c in ("bat_elo_diff", "bowl_elo_diff", "bat_elo_wt_diff",
                                             "bowl_elo_wt_diff", "death_bowl_elo_diff", "pp_bat_elo_diff")],
                          errors="ignore")
    feat = feat.merge(ball_elo_df, on="match_id", how="left")
    feat["bat_elo_diff"] = feat["team1_bat_elo"] - feat["team2_bat_elo"]
    feat["bowl_elo_diff"] = feat["team1_bowl_elo"] - feat["team2_bowl_elo"]

    # Add diff features for lean model
    feat["win_pct_diff_10"] = feat["team1_win_pct_10"] - feat["team2_win_pct_10"]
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

        # Filter test set only (train on all data)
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

        preds_df = test[["match_id", "date", "team1", "team2", "team_type", TARGET]].copy()
        preds_df["prob"] = probs
        preds_df["elo_prob"] = test["elo_prob"].values
        preds_df["season"] = season
        all_preds.append(preds_df)

    preds = pd.concat(all_preds, ignore_index=True)

    print(f"\n{'='*70}")
    print(f"EXPERIMENT: {label}  [eval: {eval_filter}, n={len(preds)}]")
    print(f"Config: {config}")
    print(f"Ball-Elo computation: {elapsed:.1f}s")
    print(f"{'='*70}")

    y = preds[TARGET].astype(int)
    model_auc = roc_auc_score(y, preds["prob"])
    model_ll = log_loss(y, preds["prob"])
    elo_auc = roc_auc_score(y, preds["elo_prob"])
    elo_ll = log_loss(y, preds["elo_prob"].clip(0.05, 0.95))

    results = {
        "n": len(preds), "auc": model_auc, "ll": model_ll,
        "elo_auc": elo_auc, "elo_ll": elo_ll,
    }
    print(f"  n={len(preds):>5}  AUC={model_auc:.4f} (Elo={elo_auc:.4f})  "
          f"LL={model_ll:.4f} (Elo={elo_ll:.4f})")

    # Per-season breakdown
    for season in test_seasons:
        sp = preds[preds["season"] == season]
        if len(sp) < 10:
            continue
        sy = sp[TARGET].astype(int)
        try:
            s_auc = roc_auc_score(sy, sp["prob"])
            s_elo_auc = roc_auc_score(sy, sp["elo_prob"])
            print(f"    {season}: n={len(sp):>4}  AUC={s_auc:.4f} (Elo={s_elo_auc:.4f})")
        except ValueError:
            print(f"    {season}: n={len(sp):>4}  -- insufficient variance --")

    # Print LR coefficients from last fold
    lr_model = pipeline.named_steps["lr"]
    coefs = pd.Series(lr_model.coef_[0], index=FEATURE_COLS).sort_values(key=abs, ascending=False)
    print(f"\n  LR coefficients (last fold):")
    for feat_name, val in coefs.items():
        print(f"    {feat_name:30s} {val:+.4f}")

    return results


# Baseline reference values (franchise-only eval)
BASELINE = None  # Will be set by first run


def print_comparison(results, baseline, label="Experiment"):
    """Print comparison vs baseline."""
    if baseline is None:
        return False
    d_auc = results["auc"] - baseline["auc"]
    d_ll = results["ll"] - baseline["ll"]
    verdict = "BETTER" if d_auc > 0.001 else ("WORSE" if d_auc < -0.001 else "FLAT")
    print(f"\n  vs Baseline:  ΔAUC={d_auc:+.4f}  ΔLL={d_ll:+.4f}  {verdict}")
    return d_auc > 0.001


if __name__ == "__main__":
    EVAL = "franchise"  # Drop internationals until further notice

    # ---- Experiment 0: Pre-ball-Elo baseline (linear outcome, no improvements) ----
    print("\n" + "=" * 70)
    print(f"FRANCHISE-ONLY EVALUATION — Re-running all experiments")
    print("=" * 70)

    pre_ball_elo = evaluate_experiment({
        "k_per_ball": 4, "par_score": 160, "outcome_fn": "linear",
        "wicket_bonus": 0, "process_extras": False,
    }, label="0. Linear outcome (pre-sigmoid baseline)", eval_filter=EVAL)

    BASELINE = pre_ball_elo

    # ---- Experiment 1: Sigmoid outcome ----
    sigmoid = evaluate_experiment({
        "k_per_ball": 4, "par_score": 160, "outcome_fn": "sigmoid",
        "sigmoid_scale": 0.5, "process_extras": False,
    }, label="1. + Sigmoid outcome", eval_filter=EVAL)
    print_comparison(sigmoid, BASELINE, "Sigmoid vs linear")

    # ---- Experiment 2: Sigmoid + target-aware ----
    target = evaluate_experiment({
        "k_per_ball": 4, "par_score": 160, "outcome_fn": "sigmoid",
        "sigmoid_scale": 0.5, "target_aware": True,
        "process_extras": False,
    }, label="2. + Target-aware 2nd innings", eval_filter=EVAL)
    print_comparison(target, sigmoid, "Target vs sigmoid")
    print_comparison(target, BASELINE, "Target vs linear baseline")

    # ---- Experiment 3: Sigmoid + target + extras ----
    extras = evaluate_experiment({
        "k_per_ball": 4, "par_score": 160, "outcome_fn": "sigmoid",
        "sigmoid_scale": 0.5, "target_aware": True,
        "process_extras": True, "extras_penalty": 0.8,
        "extras_mode": "bowler_only",
    }, label="3. + Extras processing", eval_filter=EVAL)
    print_comparison(extras, target, "Extras vs target")
    print_comparison(extras, BASELINE, "Extras vs linear baseline")

    # ---- Experiment 4: K-factor scan ----
    print("\n" + "=" * 70)
    print("K-FACTOR SCAN (with sigmoid + target-aware)")
    print("=" * 70)
    for k in [2, 3, 4, 5, 6, 8]:
        r = evaluate_experiment({
            "k_per_ball": k, "par_score": 160, "outcome_fn": "sigmoid",
            "sigmoid_scale": 0.5, "target_aware": True,
            "process_extras": False,
        }, label=f"K={k}", eval_filter=EVAL)
        print_comparison(r, target, f"K={k} vs K=4")

    # ---- Experiment 5: Sigmoid scale scan ----
    print("\n" + "=" * 70)
    print("SIGMOID SCALE SCAN (with target-aware, K=4)")
    print("=" * 70)
    for scale in [0.3, 0.4, 0.5, 0.6, 0.7, 1.0]:
        r = evaluate_experiment({
            "k_per_ball": 4, "par_score": 160, "outcome_fn": "sigmoid",
            "sigmoid_scale": scale, "target_aware": True,
            "process_extras": False,
        }, label=f"scale={scale}", eval_filter=EVAL)
        print_comparison(r, target, f"scale={scale} vs 0.5")

    # ---- Summary ----
    print("\n" + "=" * 70)
    print("SUMMARY (franchise-only)")
    print("=" * 70)
    print(f"  {'Experiment':40s}  {'AUC':>7s}  {'LL':>7s}  {'ΔAUC vs baseline':>16s}")
    print(f"  {'-'*75}")
    for name, r in [("0. Linear (baseline)", pre_ball_elo),
                     ("1. + Sigmoid", sigmoid),
                     ("2. + Target-aware", target),
                     ("3. + Extras", extras)]:
        d = r["auc"] - pre_ball_elo["auc"]
        print(f"  {name:40s}  {r['auc']:.4f}  {r['ll']:.4f}  {d:+.4f}")
    print(f"\n  Elo baseline: AUC={pre_ball_elo['elo_auc']:.4f}  LL={pre_ball_elo['elo_ll']:.4f}")
