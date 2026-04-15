"""Focused test: can decay weighting make 3-5yr history beat 2yr flat?

Baselines from prior ablation:
  2yr flat: 2.06% lift
  1yr flat: 1.84% lift
  3yr flat: 1.74% lift
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss

from src.mlb import config
from src.mlb.game_predict import compute_park_factors
from src.mlb.generative.data import prepare_game_sequences
from src.mlb.generative.predictor import _to_catboost_pool, NUM_OUTCOMES
from catboost_ablation import (
    build_feature_matrix_fast, _load_pas_multi, _load_ratings, naive_log_loss,
)

VAL_SEASON = 2024
DEPTH = 3
ITERS = 1000
LR = 0.05


def main():
    print("Loading data...", flush=True)
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)
    bat_ratings, pit_ratings = _load_ratings()

    available = [s for s in config.SEASONS if s < VAL_SEASON]  # [2019..2023]

    experiments = []

    # Baselines already known — include 2yr as reference only
    experiments.append({
        "name": "2yr_flat_ref",
        "train_seasons": available[-2:],
        "decay": "flat",
    })

    # Exponential decay on 3yr, 4yr, 5yr
    for n in [3, 4, 5]:
        if n > len(available):
            continue
        for hl in [0.5, 0.75, 1.0, 1.5, 2.0]:
            experiments.append({
                "name": f"{n}yr_exp_hl{hl}",
                "train_seasons": available[-n:],
                "decay": "exponential",
                "halflife": hl,
            })

    # Linear recency on 3yr, 4yr, 5yr (oldest gets weight floor)
    for n in [3, 4, 5]:
        if n > len(available):
            continue
        for floor in [0.1, 0.3, 0.5]:
            experiments.append({
                "name": f"{n}yr_lin_f{floor}",
                "train_seasons": available[-n:],
                "decay": "linear",
                "floor": floor,
            })

    print(f"\n{len(experiments)} experiments\n", flush=True)
    print(f"{'Experiment':<22} {'Seasons':>8} {'LL':>9} {'Lift':>9} {'Lift%':>7} {'Iters':>5} {'Time':>6}",
          flush=True)
    print("-" * 75, flush=True)

    # Cache prepared data by season tuple
    _prep_cache = {}
    _feat_cache = {}

    results = []

    for exp in experiments:
        seasons = tuple(exp["train_seasons"])

        # Cache feature matrices (before weighting)
        if seasons not in _feat_cache:
            train_pa = _load_pas_multi(list(seasons))
            train_prep = prepare_game_sequences(train_pa, games)

            all_ids = set(seasons) | {VAL_SEASON}
            gids = set(games[games["season"].isin(all_ids)]["game_id"])
            bat_sub = bat_ratings[bat_ratings["game_id"].isin(gids)].copy()
            pit_sub = pit_ratings[pit_ratings["game_id"].isin(gids)].copy()
            park_map = dict(zip(games["game_id"], games.get("park_factor", 1.0)))

            X_tr, y_tr = build_feature_matrix_fast(train_prep, bat_sub, pit_sub, park_map)

            # Map each row to its season for weighting
            pa_seasons = train_prep["game_id"].map(
                dict(zip(games["game_id"], games["season"]))
            ).values

            # Val (only build once)
            if "val" not in _feat_cache:
                val_pa = _load_pas_multi([VAL_SEASON])
                val_prep = prepare_game_sequences(val_pa, games)
                X_val, y_val = build_feature_matrix_fast(val_prep, bat_sub, pit_sub, park_map)
                _feat_cache["val"] = (X_val, y_val)

            _feat_cache[seasons] = (X_tr, y_tr, pa_seasons)

        X_tr, y_tr, pa_seasons = _feat_cache[seasons]
        X_val, y_val = _feat_cache["val"]

        # Compute sample weights
        ages = VAL_SEASON - pa_seasons  # 1 = most recent season, N = oldest
        decay = exp["decay"]

        # Fill NaN ages (unmapped game_ids) with max age
        ages = np.nan_to_num(ages, nan=float(ages[~np.isnan(ages)].max()) if np.any(~np.isnan(ages)) else 1.0)

        if decay == "flat":
            weights = None
        elif decay == "exponential":
            hl = exp["halflife"]
            weights = np.exp(-np.log(2) * ages / hl).astype(np.float32)
        elif decay == "linear":
            floor = exp["floor"]
            max_age = ages.max()
            if max_age > 0:
                weights = (floor + (1.0 - floor) * (1.0 - (ages - 1) / max_age)).astype(np.float32)
            else:
                weights = None

        # Train
        t0 = time.time()
        train_pool = _to_catboost_pool(X_tr, y_tr)
        if weights is not None:
            train_pool.set_weight(weights)

        n_es = max(1000, int(len(y_tr) * 0.05))
        es_pool = _to_catboost_pool(X_tr[-n_es:], y_tr[-n_es:])

        model = CatBoostClassifier(
            iterations=ITERS, depth=DEPTH, learning_rate=LR,
            loss_function="MultiClass", classes_count=NUM_OUTCOMES,
            eval_metric="MultiClass", random_seed=42, verbose=0,
            early_stopping_rounds=50,
        )
        model.fit(train_pool, eval_set=es_pool)
        best_iter = getattr(model, "best_iteration_", ITERS)

        probs = model.predict_proba(_to_catboost_pool(X_val))
        ll = log_loss(y_val, probs)
        naive = naive_log_loss(y_val)
        lift = naive - ll
        elapsed = time.time() - t0

        results.append({
            "name": exp["name"],
            "n_seasons": len(exp["train_seasons"]),
            "log_loss": ll,
            "lift": lift,
            "lift_pct": lift / naive * 100,
            "best_iter": best_iter,
            "elapsed": elapsed,
        })

        print(f"{exp['name']:<22} {len(exp['train_seasons']):>8} {ll:>9.5f} {lift:>9.5f} "
              f"{lift/naive*100:>6.2f}% {best_iter:>5} {elapsed:>5.0f}s", flush=True)

    # Summary
    df = pd.DataFrame(results).sort_values("lift", ascending=False)
    print(f"\n{'='*60}", flush=True)
    print("RANKED BY LIFT", flush=True)
    print(f"{'='*60}", flush=True)
    print(df[["name", "n_seasons", "log_loss", "lift", "lift_pct", "best_iter"]].to_string(index=False),
          flush=True)
    df.to_csv("catboost_decay_results.csv", index=False)
    print(f"\nSaved to catboost_decay_results.csv", flush=True)


if __name__ == "__main__":
    main()
