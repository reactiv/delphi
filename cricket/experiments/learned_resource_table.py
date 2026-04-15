#!/usr/bin/env python3
"""Data-driven replacement for the DLS resource table.

Train CatBoost to predict final innings score from (balls_remaining, wickets_lost)
ONLY — no runs, no run_rate, keeping it player-blind like DLS.

Generate a lookup table: expected_score[balls_remaining][wickets_lost].
Use this in the Elo system as a drop-in DLS replacement.

ball_expected_runs = table[b][w] - table[b-1][w]        (run value of one ball)
wicket_value       = table[b-1][w] - table[b-1][w+1]    (value of a dismissal)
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


def build_training_data(deliveries, games):
    """Build (balls_remaining, wickets_lost, remaining_runs) for first innings.

    Target is REMAINING runs (final - runs_so_far), not total final score.
    This gives the model a meaningful gradient: more balls remaining = more
    expected remaining runs.
    """
    games_idx = games.set_index("match_id")
    del_sorted = deliveries.sort_values(["match_id", "innings", "over", "ball"])
    del_inn1 = del_sorted[del_sorted["innings"] == 1]

    rows = []
    for mid, grp in del_inn1.groupby("match_id"):
        if mid not in games_idx.index:
            continue
        game = games_idx.loc[mid]
        final = game["inn1_runs"]
        season = game["season"]
        if pd.isna(final) or final <= 0:
            continue

        legal = 0
        wkts = 0
        runs = 0
        for _, dl in grp.iterrows():
            if dl["is_legal"]:
                remaining = final - runs
                rows.append((season, 120 - legal, wkts, remaining))
                legal += 1
                runs += dl["total_runs"]
                if dl["is_wicket"]:
                    wkts += 1
            else:
                runs += dl["total_runs"]

    return pd.DataFrame(rows, columns=["season", "balls_remaining", "wickets_lost", "remaining_runs"])


def train_and_build_tables(train_data, seasons):
    """Walk-forward: train on <season, build lookup table for season.

    Returns dict {season: table} where table is ndarray [121][11].
    table[b][w] = expected final score with b balls remaining and w wickets lost.
    """
    tables = {}
    for season in seasons:
        tr = train_data[train_data["season"] < season]
        if len(tr) < 3000:
            continue

        model = CatBoostRegressor(
            iterations=300, depth=4, learning_rate=0.05,
            l2_leaf_reg=5, random_seed=42, verbose=0,
        )
        model.fit(tr[["balls_remaining", "wickets_lost"]], tr["remaining_runs"])

        # Build 121×11 lookup table
        grid_b = np.arange(121)
        grid_w = np.arange(11)
        bb, ww = np.meshgrid(grid_b, grid_w, indexing="ij")
        X_grid = np.column_stack([bb.ravel(), ww.ravel()])
        preds = model.predict(X_grid)
        table = preds.reshape(121, 11)

        # Ensure monotonicity: more balls = higher score, more wickets = lower score
        # (CatBoost should learn this, but enforce for safety)
        for w in range(11):
            for b in range(1, 121):
                table[b][w] = max(table[b][w], table[b - 1][w])
        for b in range(121):
            for w in range(1, 11):
                table[b][w] = min(table[b][w], table[b][w - 1])

        tables[season] = table

    return tables


def print_table_comparison(table, label="Learned"):
    """Print learned table vs DLS at key states."""
    print(f"\n  {label} table vs DLS (expected runs per ball):")
    print(f"  {'State':>20s}  {'Learned RPB':>11s}  {'DLS RPB':>8s}  {'Δ':>6s}  {'Learned wkt':>11s}  {'DLS wkt':>8s}")
    print(f"  {'─' * 75}")

    for b, w in [(120, 0), (90, 1), (90, 3), (60, 2), (60, 4),
                  (30, 3), (30, 5), (18, 3), (12, 4), (6, 3), (6, 6)]:
        # Learned: expected runs per ball
        if b > 0:
            l_rpb = table[b][w] - table[b - 1][w]
        else:
            l_rpb = 0
        # DLS: resource per ball
        ov_rem = b / 6
        ov_rem_after = (b - 1) / 6
        dls_rpb = (_dls_resource(ov_rem, w) - _dls_resource(ov_rem_after, w)) * 160 / 100

        # Wicket value
        if w < 10:
            l_wkt = table[max(b - 1, 0)][w] - table[max(b - 1, 0)][w + 1]
        else:
            l_wkt = 0
        dls_wkt = (_dls_resource(ov_rem_after, w) - _dls_resource(ov_rem_after, min(w + 1, 9))) * 160 / 100

        delta = l_rpb - dls_rpb
        ov_label = f"{20 - b // 6}.{b % 6} ov, {w}w"
        print(f"  {ov_label:>20s}  {l_rpb:>11.3f}  {dls_rpb:>8.3f}  {delta:>+6.3f}  {l_wkt:>11.2f}  {dls_wkt:>8.2f}")


def run_ball_elo(deliveries, games, tables, config):
    """Ball-by-ball Elo using learned resource table or DLS."""
    source = config["source"]  # "learned", "dls_sigmoid", "production"
    K = config.get("k_per_ball", 4)
    default = 1500
    outcome_fn = config.get("outcome_fn", "sigmoid")  # "sigmoid" or "linear"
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
        season = row["season"]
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

        table = tables.get(season) if source == "learned" else None
        inn1_runs = row.get("inn1_runs", 160)

        for inn in [1, 2]:
            inn_dels = match_dels[match_dels["innings"] == inn]
            wkts = 0
            legal = 0
            inn_par = inn1_runs if (inn == 2 and inn1_runs > 0) else 160

            for _, dl in inn_dels.iterrows():
                if not dl["is_legal"]:
                    continue

                balls_rem = 120 - legal
                batter = dl["batter"]
                bowler = dl["bowler"]
                br = bat_elo.get(batter, default)
                bwr = bowl_elo.get(bowler, default)
                elo_exp = 1.0 / (1.0 + 10 ** ((bwr - br) / 400))

                is_wkt = dl["is_wicket"]
                actual = dl["batter_runs"]
                wkts_before = wkts

                legal += 1
                if is_wkt:
                    wkts += 1

                if source == "learned" and table is not None:
                    # Learned resource table
                    b = min(balls_rem, 120)
                    w = min(wkts_before, 10)
                    b_after = max(b - 1, 0)
                    w_after = min(wkts_before + (1 if is_wkt else 0), 10)

                    # Expected runs for this ball (no wicket component)
                    exp_runs = table[b][w] - table[b_after][w]

                    # Wicket value
                    wkt_val = table[b_after][w] - table[b_after][min(w + 1, 10)] if is_wkt else 0

                    if outcome_fn == "sigmoid":
                        diff = (actual - exp_runs) * 0.5
                        outcome = 1.0 / (1.0 + np.exp(-diff))
                    else:
                        outcome = 0.5 + (actual - exp_runs) * linear_scale
                        outcome = max(0.02, min(0.98, outcome))

                    bat_elo[batter] = br + K * (outcome - elo_exp)
                    bowl_elo[bowler] = bwr + K * (elo_exp - outcome)

                    if is_wkt and wkt_k > 0:
                        bonus = wkt_k * wkt_val / wkt_norm
                        bowl_elo[bowler] += bonus
                        bat_elo[batter] -= bonus

                elif source == "production":
                    # Full production: DLS sigmoid + additive wicket
                    ov_rem = balls_rem / 6
                    ov_rem_after = (balls_rem - 1) / 6
                    res_before = _dls_resource(ov_rem, wkts_before)
                    res_no_wkt = _dls_resource(ov_rem_after, wkts_before)
                    res_after = _dls_resource(ov_rem_after, min(wkts_before + (1 if is_wkt else 0), 9))

                    exp_ball = (res_before - res_no_wkt) * inn_par / 100
                    diff = (actual - exp_ball) * 0.5
                    outcome = 1.0 / (1.0 + np.exp(-diff))

                    bat_elo[batter] = br + K * (outcome - elo_exp)
                    bowl_elo[bowler] = bwr + K * (elo_exp - outcome)

                    if is_wkt and wkt_k > 0:
                        wkt_res = res_no_wkt - res_after
                        wkt_val = wkt_res * inn_par / 100
                        bonus = wkt_k * wkt_val / wkt_norm
                        bowl_elo[bowler] += bonus
                        bat_elo[batter] -= bonus

                elif source == "dls_sigmoid":
                    ov_rem = balls_rem / 6
                    ov_rem_after = (balls_rem - 1) / 6
                    res_before = _dls_resource(ov_rem, wkts_before)
                    res_after = _dls_resource(ov_rem_after, min(wkts_before + (1 if is_wkt else 0), 9))
                    exp = (res_before - res_after) * inn_par / 100
                    diff = (actual - exp) * 0.5
                    outcome = 1.0 / (1.0 + np.exp(-diff))

                    bat_elo[batter] = br + K * (outcome - elo_exp)
                    bowl_elo[bowler] = bwr + K * (elo_exp - outcome)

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


ELITE_PACERS = ["JJ Bumrah", "SL Malinga", "TA Boult", "DW Steyn", "DJ Bravo", "B Kumar"]
ELITE_SPINNERS = ["SP Narine", "Rashid Khan", "YS Chahal", "Imran Tahir", "A Zampa"]


def print_result(label, auc, ll, la, elapsed, bat_elo, bowl_elo, base_auc=None):
    d = f"  ΔAUC={auc - base_auc:+.4f}" if base_auc else ""
    leagues = "  ".join(f"{n}={a:.3f}" for n, a in sorted(la.items()))
    print(f"  {label:<50s}  AUC={auc:.4f}  LL={ll:.4f}{d}  ({elapsed:.0f}s)")
    print(f"    {leagues}")

    # Compact bowler check
    bowl_sorted = sorted(bowl_elo.items(), key=lambda x: x[1], reverse=True)
    n = len(bowl_sorted)
    ranks = {}
    for p in ELITE_PACERS + ELITE_SPINNERS:
        if p in bowl_elo:
            ranks[p] = sum(1 for _, v in bowl_sorted if v > bowl_elo[p]) + 1
    pace_r = [ranks[p] for p in ELITE_PACERS if p in ranks]
    spin_r = [ranks[p] for p in ELITE_SPINNERS if p in ranks]
    bump = ranks.get("JJ Bumrah", "?")
    mali = ranks.get("SL Malinga", "?")
    nari = ranks.get("SP Narine", "?")
    rash = ranks.get("Rashid Khan", "?")
    print(f"    Bumrah={bump} Malinga={mali} Narine={nari} Rashid={rash}  "
          f"pace_med={int(np.median(pace_r))}/{n} spin_med={int(np.median(spin_r))}/{n}")


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")
    feat_base = pd.read_parquet(DATA_DIR / "features.parquet")

    print("\nBuilding training data (first innings only)...")
    train_data = build_training_data(deliveries, games)
    print(f"  {len(train_data):,} rows")

    seasons = sorted(games["season"].unique())
    print(f"\nTraining learned resource tables walk-forward...")
    t0 = time.time()
    tables = train_and_build_tables(train_data, seasons)
    print(f"  Built {len(tables)} tables in {time.time() - t0:.0f}s")

    # Show table comparison for the most recent model
    latest = max(tables.keys())
    print_table_comparison(tables[latest], f"Learned (season {latest})")

    # ── Experiments ───────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("LEARNED TABLE vs DLS")
    print("=" * 70)

    # 1. Production baseline
    t0 = time.time()
    bdf, be, boe = run_ball_elo(deliveries, games, tables, {
        "source": "production", "k_per_ball": 4, "wkt_k": 3.0,
    })
    auc, ll, la = evaluate(bdf, feat_base)
    print_result("production (DLS sigmoid + wkt)", auc, ll, la, time.time() - t0, be, boe)
    BASE = auc

    # 2. DLS sigmoid only
    t0 = time.time()
    bdf, be, boe = run_ball_elo(deliveries, games, tables, {
        "source": "dls_sigmoid", "k_per_ball": 4,
    })
    auc, ll, la = evaluate(bdf, feat_base)
    print_result("DLS sigmoid (no wkt bonus)", auc, ll, la, time.time() - t0, be, boe, BASE)

    # 3. Learned table + sigmoid (apples to apples with DLS sigmoid)
    for wk in [0, 2.0, 3.0, 4.0]:
        t0 = time.time()
        bdf, be, boe = run_ball_elo(deliveries, games, tables, {
            "source": "learned", "outcome_fn": "sigmoid",
            "k_per_ball": 4, "wkt_k": wk, "wkt_normalizer": 10.0,
        })
        auc, ll, la = evaluate(bdf, feat_base)
        lbl = f"learned sigmoid wk={wk}" if wk else "learned sigmoid (no wkt)"
        print_result(lbl, auc, ll, la, time.time() - t0, be, boe, BASE)

    # 4. Learned table + linear
    for scale in [0.08, 0.10, 0.12]:
        for wk in [0, 3.0]:
            t0 = time.time()
            bdf, be, boe = run_ball_elo(deliveries, games, tables, {
                "source": "learned", "outcome_fn": "linear",
                "linear_scale": scale, "k_per_ball": 4,
                "wkt_k": wk, "wkt_normalizer": 10.0,
            })
            auc, ll, la = evaluate(bdf, feat_base)
            lbl = f"learned linear s={scale} wk={wk}"
            print_result(lbl, auc, ll, la, time.time() - t0, be, boe, BASE)

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
