"""Test class weighting schemes for CatBoost PA predictor.

Fast diagnostic: compute matchup-level PA probs, aggregate to game-level
xwOBA/OBP differentials, measure AUC vs actual game outcomes.
No simulation needed.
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


# wOBA linear weights for aggregating to game-level features
WOBA_WEIGHTS = np.array([0, 0, 0, 0, 0, 0, 0.69, 0.89, 1.27, 1.62, 2.10, 0, 0])

# Class weight schemes
WEIGHT_SCHEMES = {
    "natural": None,  # CatBoost default
    "balanced": "balanced",  # computed from frequencies
    "run_light": [1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 5, 1, 1],
    "run_heavy": [1, 1, 1, 1, 1, 1, 3, 3, 5, 5, 10, 1, 1],
    "run_extreme": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 5, 5, 10, 10, 20, 0.5, 0.5],
    "hr_focus": [1, 1, 1, 1, 1, 1, 2, 1, 2, 2, 15, 1, 1],
    "out_down": [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 1, 1, 1, 1, 1, 0.3, 0.3],
}


def compute_balanced_weights(y: np.ndarray) -> list[float]:
    counts = np.bincount(y, minlength=NUM_OUTCOMES).astype(float)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (NUM_OUTCOMES * counts)
    return weights.tolist()


def train_model(X_tr, y_tr, class_weights, depth=3, iterations=1000, lr=0.05):
    """Train CatBoost with given class weights."""
    n_es = max(1000, int(len(y_tr) * 0.05))

    cw = None
    if class_weights == "balanced":
        cw = compute_balanced_weights(y_tr)
    elif isinstance(class_weights, list):
        cw = class_weights

    model = CatBoostClassifier(
        iterations=iterations, depth=depth, learning_rate=lr,
        loss_function="MultiClass", classes_count=NUM_OUTCOMES,
        class_weights=cw,
        eval_metric="MultiClass", random_seed=42, verbose=0,
        early_stopping_rounds=50,
    )
    train_pool = _to_catboost_pool(X_tr[:-n_es], y_tr[:-n_es])
    es_pool = _to_catboost_pool(X_tr[-n_es:], y_tr[-n_es:])
    model.fit(train_pool, eval_set=es_pool)
    return model


def game_level_diagnostic(
    model: CatBoostClassifier,
    test_games: pd.DataFrame,
    val_pa: pd.DataFrame,
    player_lookup: PlayerStatsLookup,
    park_map: dict,
) -> dict:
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

        home_xwoba = (home_probs * WOBA_WEIGHTS).sum(axis=1).mean()
        away_xwoba = (away_probs * WOBA_WEIGHTS).sum(axis=1).mean()
        home_obp = home_probs[:, 6:11].sum(axis=1).mean()
        away_obp = away_probs[:, 6:11].sum(axis=1).mean()
        home_hr = home_probs[:, 10].mean()
        away_hr = away_probs[:, 10].mean()
        home_k = home_probs[:, 0].mean()
        away_k = away_probs[:, 0].mean()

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
            "k_diff": -(home_k - away_k),  # negate: fewer Ks = better
            "elo_prob": elo_prob,
        })

    df = pd.DataFrame(rows)
    y = df["home_win"].values

    return {
        "xwoba_auc": roc_auc_score(y, df["xwoba_diff"].values),
        "obp_auc": roc_auc_score(y, df["obp_diff"].values),
        "hr_auc": roc_auc_score(y, df["hr_diff"].values),
        "k_auc": roc_auc_score(y, df["k_diff"].values),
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

    # Prepare training data
    print("Preparing features...", flush=True)
    train_pa = _load_pas_multi(train_seasons)
    train_prep = prepare_game_sequences(train_pa, games)
    X_tr, y_tr = build_feature_matrix_fast(train_prep, bat_sub, pit_sub, park_map)

    player_lookup = PlayerStatsLookup(bat_sub, pit_sub, train_prep)

    # Prepare val
    val_pa = _load_pas_multi([2024])
    val_prep = prepare_game_sequences(val_pa, games)
    X_val, y_val = build_feature_matrix_fast(val_prep, bat_sub, pit_sub, park_map)
    naive = naive_log_loss(y_val)

    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()

    print(f"\nTesting {len(WEIGHT_SCHEMES)} weighting schemes\n", flush=True)
    print(f"{'Scheme':<14} {'PA LL':>8} {'Lift%':>6} {'xwOBA':>7} {'OBP':>7} "
          f"{'HR':>7} {'K':>7} {'Iters':>5} {'Time':>6}", flush=True)
    print("-" * 75, flush=True)

    results = []

    for name, weights in WEIGHT_SCHEMES.items():
        t0 = time.time()

        model = train_model(X_tr, y_tr, weights)
        best_iter = getattr(model, "best_iteration_", 1000)

        # PA-level eval (on natural distribution, regardless of training weights)
        val_probs = model.predict_proba(_to_catboost_pool(X_val))
        pa_ll = log_loss(y_val, val_probs)
        pa_lift = (naive - pa_ll) / naive * 100

        # Game-level diagnostic
        diag = game_level_diagnostic(model, test_games, val_pa, player_lookup, park_map)
        elapsed = time.time() - t0

        results.append({
            "name": name,
            "pa_ll": pa_ll,
            "pa_lift_pct": pa_lift,
            "xwoba_auc": diag["xwoba_auc"],
            "obp_auc": diag["obp_auc"],
            "hr_auc": diag["hr_auc"],
            "k_auc": diag["k_auc"],
            "best_iter": best_iter,
            "elapsed": elapsed,
        })

        print(f"{name:<14} {pa_ll:>8.5f} {pa_lift:>5.2f}% {diag['xwoba_auc']:>7.4f} "
              f"{diag['obp_auc']:>7.4f} {diag['hr_auc']:>7.4f} {diag['k_auc']:>7.4f} "
              f"{best_iter:>5} {elapsed:>5.0f}s", flush=True)

    # Summary
    df = pd.DataFrame(results)
    elo_auc = diag["elo_auc"]
    print(f"\nElo AUC: {elo_auc:.4f}", flush=True)
    print(f"\n{'='*60}", flush=True)
    print("RANKED BY xwOBA AUC", flush=True)
    print(f"{'='*60}", flush=True)
    print(df.sort_values("xwoba_auc", ascending=False)[
        ["name", "pa_lift_pct", "xwoba_auc", "obp_auc", "hr_auc", "k_auc"]
    ].to_string(index=False), flush=True)

    df.to_csv("catboost_classweight_results.csv", index=False)
    print(f"\nSaved to catboost_classweight_results.csv", flush=True)


if __name__ == "__main__":
    run()
