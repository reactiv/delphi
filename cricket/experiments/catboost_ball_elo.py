#!/usr/bin/env python3
"""Replace DLS with CatBoost-learned ball values in the Elo system.

Train CatBoost to predict end-of-innings score from game state (first innings
only). Use the predicted delta (score_after - score_before) as the ball value
for Elo updates. No sigmoid — linear mapping only. Compare apples to apples
against DLS with the same linear mapping.

Walk-forward: for each season Y, train on first-innings data from seasons < Y.
"""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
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

STATE_COLS = ["legal_balls", "balls_remaining", "wickets_lost",
              "wickets_remaining", "runs", "run_rate"]


def build_first_innings_states(deliveries, games):
    """Build game-state rows for all legal deliveries in first innings.

    Returns DataFrame with state before each ball + final score.
    Used for training and for computing CatBoost ball values.
    """
    games_idx = games.set_index("match_id")
    del_sorted = deliveries.sort_values(["match_id", "innings", "over", "ball"])
    del_inn1 = del_sorted[del_sorted["innings"] == 1]

    rows = []
    for mid, grp in del_inn1.groupby("match_id"):
        if mid not in games_idx.index:
            continue
        game = games_idx.loc[mid]
        final_score = game["inn1_runs"]
        season = game["season"]
        if pd.isna(final_score) or final_score <= 0:
            continue

        legal = 0
        wkts = 0
        runs = 0

        for _, dl in grp.iterrows():
            if dl["is_legal"]:
                overs = legal / 6
                rows.append((
                    mid, season, legal, 120 - legal, wkts, 10 - wkts,
                    runs, runs / overs if overs > 0 else 0.0,
                    dl["total_runs"], int(dl["is_wicket"]),
                    final_score,
                ))
                legal += 1
                runs += dl["total_runs"]
                if dl["is_wicket"]:
                    wkts += 1
            else:
                runs += dl["total_runs"]

    return pd.DataFrame(rows, columns=[
        "match_id", "season", "legal_balls", "balls_remaining",
        "wickets_lost", "wickets_remaining", "runs", "run_rate",
        "ball_total_runs", "ball_is_wicket", "final_score",
    ])


def train_catboost_walkforward(inn1_states, seasons):
    """Train CatBoost models walk-forward and return ball values per season.

    For each season Y: train on <Y, predict Y. Returns dict {season: model}.
    """
    models = {}
    for season in seasons:
        train = inn1_states[inn1_states["season"] < season]
        if len(train) < 5000:
            continue
        model = CatBoostRegressor(
            iterations=500, depth=6, learning_rate=0.05,
            l2_leaf_reg=3, random_seed=42, verbose=0,
        )
        model.fit(train[STATE_COLS], train["final_score"])
        models[season] = model
    return models


def precompute_catboost_ball_values(deliveries, games, models):
    """Compute CatBoost ball values for ALL deliveries (both innings).

    For each legal delivery, compute:
      ball_value = model.predict(state_after) - model.predict(state_before)

    Uses the model trained on data before the match's season.
    For second innings, uses the same first-innings model.
    """
    games_idx = games.set_index("match_id")
    del_sorted = deliveries.sort_values(["match_id", "innings", "over", "ball"])

    # Process per match
    match_ids = games["match_id"].tolist()
    results = {}  # (match_id, innings, over, ball) -> ball_value

    # Batch process: collect all states, predict in bulk per season
    season_batches = {}  # season -> list of (key, state_before, state_after)

    for mid in match_ids:
        if mid not in games_idx.index:
            continue
        game = games_idx.loc[mid]
        season = game["season"]
        if season not in models:
            continue

        match_dels = del_sorted[del_sorted["match_id"] == mid]

        for inn in [1, 2]:
            inn_dels = match_dels[match_dels["innings"] == inn]
            legal = 0
            wkts = 0
            runs = 0

            for _, dl in inn_dels.iterrows():
                if dl["is_legal"]:
                    overs = legal / 6
                    rr = runs / overs if overs > 0 else 0.0

                    state_before = [legal, 120 - legal, wkts, 10 - wkts, runs, rr]

                    # State after
                    legal_after = legal + 1
                    wkts_after = wkts + (1 if dl["is_wicket"] else 0)
                    runs_after = runs + dl["total_runs"]
                    overs_after = legal_after / 6
                    rr_after = runs_after / overs_after if overs_after > 0 else 0.0
                    state_after = [legal_after, 120 - legal_after, wkts_after,
                                   10 - wkts_after, runs_after, rr_after]

                    key = (mid, inn, dl["over"], dl["ball"])
                    season_batches.setdefault(season, []).append(
                        (key, state_before, state_after)
                    )

                    legal += 1
                    runs += dl["total_runs"]
                    if dl["is_wicket"]:
                        wkts += 1
                else:
                    runs += dl["total_runs"]

    # Batch predict per season
    print(f"  Predicting ball values for {sum(len(v) for v in season_batches.values()):,} deliveries...")
    for season, batch in sorted(season_batches.items()):
        model = models[season]
        keys = [b[0] for b in batch]
        before = np.array([b[1] for b in batch])
        after = np.array([b[2] for b in batch])

        pred_before = model.predict(before)
        pred_after = model.predict(after)
        values = pred_after - pred_before

        for key, val in zip(keys, values):
            results[key] = val

    return results


def run_ball_elo(deliveries, games, ball_values_cb, config):
    """Run ball-by-ball Elo with configurable value source.

    config["value_source"]: "catboost", "dls_linear", "dls_sigmoid", "production"
    """
    value_source = config["value_source"]
    K = config.get("k_per_ball", 4)
    default = 1500
    linear_scale = config.get("linear_scale", 0.08)
    wkt_k = config.get("wkt_k", 0)
    wkt_norm = config.get("wkt_normalizer", 10.0)

    match_ids = games["match_id"].tolist()
    games_idx = games.set_index("match_id")
    del_sorted = deliveries.sort_values(["match_id", "innings", "over", "ball"])
    del_by_match = {m: g for m, g in del_sorted.groupby("match_id")}

    bat_elo = {}
    bowl_elo = {}
    records = []

    for mid in match_ids:
        row = games_idx.loc[mid]
        t1p = list(row["team1_players"])
        t2p = list(row["team2_players"])

        records.append({
            "match_id": mid,
            "team1_bat_elo": np.mean([bat_elo.get(p, default) for p in t1p]),
            "team2_bat_elo": np.mean([bat_elo.get(p, default) for p in t2p]),
            "team1_bowl_elo": np.mean([bowl_elo.get(p, default) for p in t1p]),
            "team2_bowl_elo": np.mean([bowl_elo.get(p, default) for p in t2p]),
        })

        match_dels = del_by_match.get(mid)
        if match_dels is None:
            continue

        inn1_runs = row.get("inn1_runs", 160)

        for inn in [1, 2]:
            inn_dels = match_dels[match_dels["innings"] == inn]
            wkts = 0
            legal = 0
            inn_par = inn1_runs if (inn == 2 and inn1_runs > 0) else 160

            for _, dl in inn_dels.iterrows():
                if not dl["is_legal"]:
                    continue

                batter = dl["batter"]
                bowler = dl["bowler"]
                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)
                elo_exp = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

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

                # ── Compute outcome based on value source ──

                if value_source == "catboost":
                    key = (mid, inn, dl["over"], dl["ball"])
                    bv = ball_values_cb.get(key, 0.0)
                    outcome = 0.5 + bv * linear_scale
                    outcome = max(0.02, min(0.98, outcome))

                elif value_source == "dls_linear":
                    # DLS combined expected (same as current production but linear not sigmoid)
                    res_consumed = res_before - res_after
                    exp_runs = res_consumed * inn_par / 100
                    dls_ball_value = actual - exp_runs
                    outcome = 0.5 + dls_ball_value * linear_scale
                    outcome = max(0.02, min(0.98, outcome))

                elif value_source == "dls_sigmoid":
                    # Current production sigmoid (no additive wicket)
                    res_consumed = res_before - res_after
                    exp_runs = res_consumed * inn_par / 100
                    diff = (actual - exp_runs) * 0.5
                    outcome = 1.0 / (1.0 + np.exp(-diff))

                elif value_source == "production":
                    # Full production: sigmoid on ball resource + additive wicket
                    res_no_wkt = _dls_resource(ov_rem_after, wkts_before)
                    ball_res = res_before - res_no_wkt
                    exp_ball = ball_res * inn_par / 100
                    diff = (actual - exp_ball) * 0.5
                    outcome = 1.0 / (1.0 + np.exp(-diff))

                else:
                    raise ValueError(value_source)

                bat_elo[batter] = br + K * (outcome - elo_exp)
                bowl_elo[bowler] = bwr + K * (elo_exp - outcome)

                # Additive wicket credit (production only)
                if value_source == "production" and is_wkt and wkt_k > 0:
                    res_no_wkt = _dls_resource(ov_rem_after, wkts_before)
                    wkt_res = res_no_wkt - res_after
                    wkt_val = wkt_res * inn_par / 100
                    bonus = wkt_k * wkt_val / wkt_norm
                    bowl_elo[bowler] += bonus
                    bat_elo[batter] -= bonus

    return pd.DataFrame(records), bat_elo, bowl_elo


def evaluate(ball_df, feat_base):
    """Walk-forward LR evaluation."""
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
    preds = []
    for season in sorted(feat[feat["season"] >= 2018]["season"].unique()):
        tr = feat[(feat["season"] >= 2012) & (feat["season"] < season)].dropna(subset=[TARGET])
        te = feat[(feat["season"] == season) & (feat["team_type"] == "club")].dropna(subset=[TARGET])
        if len(te) == 0:
            continue
        pipe = Pipeline([
            ("i", SimpleImputer(strategy="median")),
            ("s", StandardScaler()),
            ("lr", LogisticRegression(C=1, penalty="l1", solver="saga",
                                      max_iter=5000, random_state=42)),
        ])
        pipe.fit(tr[FEATURES], tr[TARGET].astype(int))
        pdf = te[["match_id", "event", TARGET]].copy()
        pdf["prob"] = pipe.predict_proba(te[FEATURES])[:, 1]
        pdf["season"] = season
        preds.append(pdf)

    preds = pd.concat(preds)
    y = preds[TARGET].astype(int)
    auc = roc_auc_score(y, preds["prob"])
    ll = log_loss(y, preds["prob"])

    league_aucs = {}
    for name, events in LEAGUE_GROUPS.items():
        lp = preds[preds["event"].isin(events)]
        if len(lp) >= 30 and lp[TARGET].astype(int).nunique() == 2:
            league_aucs[name] = roc_auc_score(lp[TARGET].astype(int), lp["prob"])

    return auc, ll, league_aucs


def print_result(label, auc, ll, league_aucs, elapsed, baseline_auc=None):
    d = f"  ΔAUC={auc - baseline_auc:+.4f}" if baseline_auc else ""
    leagues = "  ".join(f"{n}={a:.3f}" for n, a in sorted(league_aucs.items()))
    print(f"  {label:<55s}  AUC={auc:.4f}  LL={ll:.4f}{d}  ({elapsed:.0f}s)")
    print(f"    {leagues}")


ELITE_PACERS = ["JJ Bumrah", "SL Malinga", "TA Boult", "DW Steyn", "DJ Bravo", "B Kumar"]
ELITE_SPINNERS = ["SP Narine", "Rashid Khan", "YS Chahal", "Imran Tahir", "A Zampa"]


def print_rankings(bat_elo, bowl_elo, label=""):
    bowl_sorted = sorted(
        [(p, v) for p, v in bowl_elo.items()],
        key=lambda x: x[1], reverse=True
    )
    n = len(bowl_sorted)
    print(f"\n  Bowler rankings ({label}):")
    for p in ELITE_PACERS + ELITE_SPINNERS:
        if p in bowl_elo:
            rank = sum(1 for _, v in bowl_sorted if v > bowl_elo[p]) + 1
            tag = "pace" if p in ELITE_PACERS else "spin"
            print(f"    {p:25s}  {bowl_elo[p]:7.1f}  rank {rank:5d}/{n}  ({tag})")


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    feat_base = pd.read_parquet(DATA_DIR / "features.parquet")

    # ── Build first-innings states and train CatBoost walk-forward ─────────
    print("\nBuilding first-innings game states...")
    inn1_states = build_first_innings_states(deliveries, games)
    print(f"  {len(inn1_states):,} rows from {inn1_states['match_id'].nunique()} matches")

    seasons = sorted(games["season"].unique())
    print(f"\nTraining CatBoost models walk-forward ({len(seasons)} seasons)...")
    t0 = time.time()
    models = train_catboost_walkforward(inn1_states, seasons)
    print(f"  Trained {len(models)} models in {time.time() - t0:.0f}s")

    print("\nPrecomputing CatBoost ball values for all deliveries...")
    t0 = time.time()
    ball_values_cb = precompute_catboost_ball_values(deliveries, games, models)
    print(f"  Computed {len(ball_values_cb):,} ball values in {time.time() - t0:.0f}s")

    # ── Run experiments ───────────────────────────────────────────────────
    results = []

    # 1. Production baseline (sigmoid + additive wicket)
    print("\n" + "=" * 70)
    print("COMPARING VALUE SOURCES (apples to apples)")
    print("=" * 70)

    t0 = time.time()
    bdf, bat_e, bowl_e = run_ball_elo(deliveries, games, ball_values_cb, {
        "value_source": "production", "k_per_ball": 4, "wkt_k": 3.0,
    })
    auc, ll, la = evaluate(bdf, feat_base)
    elapsed = time.time() - t0
    print_result("production (DLS sigmoid + additive wkt)", auc, ll, la, elapsed)
    print_rankings(bat_e, bowl_e, "production")
    baseline_auc = auc

    # 2. DLS + sigmoid only (no additive wicket)
    t0 = time.time()
    bdf, bat_e, bowl_e = run_ball_elo(deliveries, games, ball_values_cb, {
        "value_source": "dls_sigmoid", "k_per_ball": 4,
    })
    auc, ll, la = evaluate(bdf, feat_base)
    elapsed = time.time() - t0
    print_result("DLS sigmoid (no additive wkt)", auc, ll, la, elapsed, baseline_auc)

    # 3. DLS + linear (apples to apples with CatBoost)
    for scale in [0.06, 0.08, 0.10, 0.12]:
        t0 = time.time()
        bdf, bat_e, bowl_e = run_ball_elo(deliveries, games, ball_values_cb, {
            "value_source": "dls_linear", "k_per_ball": 4, "linear_scale": scale,
        })
        auc, ll, la = evaluate(bdf, feat_base)
        elapsed = time.time() - t0
        print_result(f"DLS linear scale={scale}", auc, ll, la, elapsed, baseline_auc)
        if scale == 0.10:
            print_rankings(bat_e, bowl_e, f"DLS linear {scale}")

    # 4. CatBoost + linear
    for scale in [0.04, 0.06, 0.08, 0.10, 0.12, 0.15]:
        t0 = time.time()
        bdf, bat_e, bowl_e = run_ball_elo(deliveries, games, ball_values_cb, {
            "value_source": "catboost", "k_per_ball": 4, "linear_scale": scale,
        })
        auc, ll, la = evaluate(bdf, feat_base)
        elapsed = time.time() - t0
        print_result(f"CatBoost linear scale={scale}", auc, ll, la, elapsed, baseline_auc)
        if scale == 0.08:
            print_rankings(bat_e, bowl_e, f"CatBoost linear {scale}")

    # 5. CatBoost + different K
    print("\n  K-factor scan for best CatBoost scale:")
    for K in [3, 5, 6]:
        t0 = time.time()
        bdf, bat_e, bowl_e = run_ball_elo(deliveries, games, ball_values_cb, {
            "value_source": "catboost", "k_per_ball": K, "linear_scale": 0.08,
        })
        auc, ll, la = evaluate(bdf, feat_base)
        elapsed = time.time() - t0
        print_result(f"CatBoost K={K} scale=0.08", auc, ll, la, elapsed, baseline_auc)

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
