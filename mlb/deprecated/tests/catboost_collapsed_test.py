"""Test collapsed outcome taxonomy: 13 classes → 6 classes.

Hypothesis: collapsing all out types (K, GO, FO, DP, SF, SB, FC, OTHER)
into a single OUT class lets CatBoost focus capacity on run-relevant
distinctions (WALK, SINGLE, DOUBLE, TRIPLE, HR).

Evaluates with xwOBA AUC diagnostic (12 sec) vs the 13-class baseline.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss, roc_auc_score

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.generative.data import (
    PlayerStatsLookup, prepare_game_sequences,
    extract_lineup, extract_starting_pitcher,
)
from src.mlb.generative.predictor import (
    FEATURE_COLS, CAT_FEATURES, NUM_OUTCOMES,
    _to_catboost_pool, build_feature_row_for_sim,
)
from catboost_ablation import build_feature_matrix_fast, _load_pas_multi, _load_ratings, naive_log_loss


# Collapsed taxonomy: 6 classes
# OUT=0, WALK=1, SINGLE=2, DOUBLE=3, TRIPLE=4, HR=5
COLLAPSED_NAMES = ["OUT", "WALK", "SINGLE", "DOUBLE", "TRIPLE", "HR"]
NUM_COLLAPSED = 6

# Map from 13-class to 6-class
# Original: K=0, GO=1, FO=2, DP=3, SF=4, SB=5, BB=6, 1B=7, 2B=8, 3B=9, HR=10, FC=11, OTHER=12
COLLAPSE_MAP = np.array([0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 0, 0], dtype=np.int32)

# wOBA weights for 6-class layout
WOBA_WEIGHTS_6 = np.array([0, 0.69, 0.89, 1.27, 1.62, 2.10])


def collapse_targets(y_13: np.ndarray) -> np.ndarray:
    """Map 13-class targets to 6-class."""
    return COLLAPSE_MAP[y_13]


def train_model_collapsed(X_tr, y_tr, depth=3, iterations=1000, lr=0.05):
    """Train CatBoost on 6-class collapsed targets."""
    n_es = max(1000, int(len(y_tr) * 0.05))
    model = CatBoostClassifier(
        iterations=iterations, depth=depth, learning_rate=lr,
        loss_function="MultiClass", classes_count=NUM_COLLAPSED,
        eval_metric="MultiClass", random_seed=42, verbose=0,
        early_stopping_rounds=50,
    )
    train_pool = _to_catboost_pool(X_tr[:-n_es], y_tr[:-n_es])
    es_pool = _to_catboost_pool(X_tr[-n_es:], y_tr[-n_es:])
    model.fit(train_pool, eval_set=es_pool)
    return model


def train_model_13(X_tr, y_tr, depth=3, iterations=1000, lr=0.05):
    """Train baseline 13-class model."""
    n_es = max(1000, int(len(y_tr) * 0.05))
    model = CatBoostClassifier(
        iterations=iterations, depth=depth, learning_rate=lr,
        loss_function="MultiClass", classes_count=NUM_OUTCOMES,
        eval_metric="MultiClass", random_seed=42, verbose=0,
        early_stopping_rounds=50,
    )
    train_pool = _to_catboost_pool(X_tr[:-n_es], y_tr[:-n_es])
    es_pool = _to_catboost_pool(X_tr[-n_es:], y_tr[-n_es:])
    model.fit(train_pool, eval_set=es_pool)
    return model


def game_level_diagnostic(
    model, test_games, val_pa, player_lookup, park_map,
    woba_weights, n_classes,
):
    """Fast game-level diagnostic: matchup probs → team differentials → AUC."""
    rows = []

    for _, row in test_games.iterrows():
        gid = row["game_id"]
        game_pas = val_pa[val_pa["game_id"] == gid]
        if len(game_pas) < 10:
            continue

        home_lineup = extract_lineup(game_pas, "bottom")[:9]
        away_lineup = extract_lineup(game_pas, "top")[:9]
        while len(home_lineup) < 9: home_lineup.append(0)
        while len(away_lineup) < 9: away_lineup.append(0)
        home_sp = extract_starting_pitcher(game_pas, "bottom")
        away_sp = extract_starting_pitcher(game_pas, "top")
        pf = park_map.get(gid, 1.0)

        def get_probs(lineup, sp, is_home):
            sp_stats = player_lookup.get_pitcher(sp, gid)
            X_rows = []
            for pos, bid in enumerate(lineup):
                bat_stats = player_lookup.get_batter(bid, gid)
                x = build_feature_row_for_sim(
                    outs=1, inning=1, is_home_batting=is_home,
                    score_diff=0, batting_order_pos=pos,
                    batter_id=bid, bat_stats=bat_stats, bat_hand=bat_stats[1],
                    pitcher_id=sp, pit_stats=sp_stats, pit_hand=sp_stats[1],
                    park_factor=pf,
                )
                X_rows.append(x)
            X = np.array(X_rows, dtype=np.float32)
            return model.predict_proba(_to_catboost_pool(X))

        home_probs = get_probs(home_lineup, away_sp, True)
        away_probs = get_probs(away_lineup, home_sp, False)

        home_xwoba = (home_probs * woba_weights).sum(axis=1).mean()
        away_xwoba = (away_probs * woba_weights).sum(axis=1).mean()

        # OBP: for 6-class, on-base = classes 1-5; for 13-class, classes 6-10
        if n_classes == 6:
            home_obp = home_probs[:, 1:6].sum(axis=1).mean()
            away_obp = away_probs[:, 1:6].sum(axis=1).mean()
            home_hr = home_probs[:, 5].mean()
            away_hr = away_probs[:, 5].mean()
        else:
            home_obp = home_probs[:, 6:11].sum(axis=1).mean()
            away_obp = away_probs[:, 6:11].sum(axis=1).mean()
            home_hr = home_probs[:, 10].mean()
            away_hr = away_probs[:, 10].mean()

        elo_prob = 1.0 / (1.0 + 10 ** (
            -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
              + config.ELO_HOME_ADV) / 400
        )) if "elo_home" in row.index else 0.5

        rows.append({
            "game_id": gid,
            "home_win": int(row["home_win"]),
            "xwoba_diff": home_xwoba - away_xwoba,
            "obp_diff": home_obp - away_obp,
            "hr_diff": home_hr - away_hr,
            "elo_prob": elo_prob,
        })

    df = pd.DataFrame(rows)
    y = df["home_win"].values

    return {
        "xwoba_auc": roc_auc_score(y, df["xwoba_diff"].values),
        "obp_auc": roc_auc_score(y, df["obp_diff"].values),
        "hr_auc": roc_auc_score(y, df["hr_diff"].values),
        "elo_auc": roc_auc_score(y, df["elo_prob"].values),
        "n_games": len(df),
    }


def run():
    print("Loading data...", flush=True)
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)
    games = compute_elo(games)
    park_map = dict(zip(games["game_id"], games["park_factor"]))
    bat_ratings, pit_ratings = _load_ratings()

    train_seasons = [2022, 2023]
    all_ids = set(train_seasons) | {2024}
    gids = set(games[games["season"].isin(all_ids)]["game_id"])
    bat_sub = bat_ratings[bat_ratings["game_id"].isin(gids)].copy()
    pit_sub = pit_ratings[pit_ratings["game_id"].isin(gids)].copy()

    print("Preparing features...", flush=True)
    train_pa = _load_pas_multi(train_seasons)
    train_prep = prepare_game_sequences(train_pa, games)
    X_tr, y_tr_13 = build_feature_matrix_fast(train_prep, bat_sub, pit_sub, park_map)
    y_tr_6 = collapse_targets(y_tr_13)

    player_lookup = PlayerStatsLookup(bat_sub, pit_sub, train_prep)

    val_pa = _load_pas_multi([2024])
    val_prep = prepare_game_sequences(val_pa, games)
    X_val, y_val_13 = build_feature_matrix_fast(val_prep, bat_sub, pit_sub, park_map)
    y_val_6 = collapse_targets(y_val_13)

    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()

    # Print class distributions
    print(f"\n13-class distribution (val):")
    from src.mlb.generative.data import PAOutcome
    for c in range(NUM_OUTCOMES):
        pct = (y_val_13 == c).mean() * 100
        print(f"  {PAOutcome(c).name:20s}: {pct:5.1f}%")

    print(f"\n6-class distribution (val):")
    for c in range(NUM_COLLAPSED):
        pct = (y_val_6 == c).mean() * 100
        print(f"  {COLLAPSED_NAMES[c]:20s}: {pct:5.1f}%")

    # ── Train both models ──
    print(f"\n{'='*60}")
    print("EXPERIMENT: 13-class vs 6-class (collapsed outs)")
    print(f"{'='*60}\n")

    # Baseline: 13-class
    print("Training 13-class baseline...", flush=True)
    t0 = time.time()
    model_13 = train_model_13(X_tr, y_tr_13)
    t_13 = time.time() - t0
    iter_13 = getattr(model_13, "best_iteration_", 1000)
    print(f"  {iter_13} iters, {t_13:.0f}s", flush=True)

    # Collapsed: 6-class
    print("Training 6-class collapsed...", flush=True)
    t0 = time.time()
    model_6 = train_model_collapsed(X_tr, y_tr_6)
    t_6 = time.time() - t0
    iter_6 = getattr(model_6, "best_iteration_", 1000)
    print(f"  {iter_6} iters, {t_6:.0f}s", flush=True)

    # ── PA-level metrics ──
    print("\n── PA-level evaluation ──")
    probs_13 = model_13.predict_proba(_to_catboost_pool(X_val))
    probs_6 = model_6.predict_proba(_to_catboost_pool(X_val))

    ll_13 = log_loss(y_val_13, probs_13)
    ll_6 = log_loss(y_val_6, probs_6)
    naive_13 = naive_log_loss(y_val_13, NUM_OUTCOMES)
    naive_6 = naive_log_loss(y_val_6, NUM_COLLAPSED)

    print(f"  13-class: LL={ll_13:.5f}, naive={naive_13:.5f}, lift={((naive_13-ll_13)/naive_13*100):.2f}%")
    print(f"   6-class: LL={ll_6:.5f}, naive={naive_6:.5f}, lift={((naive_6-ll_6)/naive_6*100):.2f}%")

    # ── Game-level diagnostic ──
    print("\n── Game-level xwOBA diagnostic ──")

    # 13-class wOBA weights
    woba_13 = np.array([0, 0, 0, 0, 0, 0, 0.69, 0.89, 1.27, 1.62, 2.10, 0, 0])

    print("  Running 13-class diagnostic...", flush=True)
    t0 = time.time()
    diag_13 = game_level_diagnostic(
        model_13, test_games, val_pa, player_lookup, park_map,
        woba_13, 13,
    )
    t_diag_13 = time.time() - t0

    print("  Running 6-class diagnostic...", flush=True)
    t0 = time.time()
    diag_6 = game_level_diagnostic(
        model_6, test_games, val_pa, player_lookup, park_map,
        WOBA_WEIGHTS_6, 6,
    )
    t_diag_6 = time.time() - t0

    # ── Results ──
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"\n{'Metric':<20} {'13-class':>10} {'6-class':>10} {'Delta':>10}")
    print("-" * 55)
    print(f"{'xwOBA AUC':<20} {diag_13['xwoba_auc']:>10.4f} {diag_6['xwoba_auc']:>10.4f} "
          f"{diag_6['xwoba_auc']-diag_13['xwoba_auc']:>+10.4f}")
    print(f"{'OBP AUC':<20} {diag_13['obp_auc']:>10.4f} {diag_6['obp_auc']:>10.4f} "
          f"{diag_6['obp_auc']-diag_13['obp_auc']:>+10.4f}")
    print(f"{'HR AUC':<20} {diag_13['hr_auc']:>10.4f} {diag_6['hr_auc']:>10.4f} "
          f"{diag_6['hr_auc']-diag_13['hr_auc']:>+10.4f}")
    print(f"{'Elo AUC':<20} {diag_13['elo_auc']:>10.4f} {'-':>10}")
    print(f"{'Diag time (s)':<20} {t_diag_13:>10.1f} {t_diag_6:>10.1f}")
    print(f"{'Train time (s)':<20} {t_13:>10.0f} {t_6:>10.0f}")
    print(f"{'Games evaluated':<20} {diag_13['n_games']:>10} {diag_6['n_games']:>10}")

    delta_xwoba = diag_6['xwoba_auc'] - diag_13['xwoba_auc']
    print(f"\nΔxwOBA AUC (6-class minus 13-class): {delta_xwoba:+.4f}")
    if delta_xwoba > 0:
        print("→ Collapsed taxonomy IMPROVES game-level prediction")
    else:
        print("→ Collapsed taxonomy does NOT improve game-level prediction")


if __name__ == "__main__":
    run()
