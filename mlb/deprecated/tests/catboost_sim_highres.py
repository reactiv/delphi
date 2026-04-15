"""High-resolution sim comparison: base vs enriched with 4096 sims.

Run on a random 500-game subset to keep total time reasonable.
Uses cached models from prior runs.
"""
from __future__ import annotations

import pickle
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
    PAPredictor, FEATURE_COLS, CAT_FEATURES, NUM_OUTCOMES,
    _to_catboost_pool,
)
from src.mlb.generative.simulate import simulate_game_batch
from catboost_ablation import _load_pas_multi, _load_ratings, build_feature_matrix_fast
from catboost_enriched_test import build_enriched_matrix, to_pool
from catboost_sim_test import EnrichedCatBoostPredictor, build_pregame_snapshots


N_SIMS = 4096
N_GAMES = 500  # random subset


class BaseCatBoostPredictor(PAPredictor):
    def __init__(self, model):
        self.model = model
    def predict_proba(self, X):
        return self.model.predict_proba(_to_catboost_pool(X))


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

    # Load or train base model
    from pathlib import Path
    base_path = Path("models/generative/base_2yr/catboost_base.cbm")
    if base_path.exists():
        print("Loading cached base model...", flush=True)
        base_model = CatBoostClassifier()
        base_model.load_model(str(base_path))
    else:
        print("Training base model...", flush=True)
        base_path.parent.mkdir(parents=True, exist_ok=True)
        train_pa = _load_pas_multi(train_seasons)
        train_prep = prepare_game_sequences(train_pa, games)
        X_tr, y_tr = build_feature_matrix_fast(train_prep, bat_sub, pit_sub, park_map)
        n_es = max(1000, int(len(y_tr) * 0.05))
        base_model = CatBoostClassifier(
            iterations=1000, depth=3, learning_rate=0.05,
            loss_function="MultiClass", classes_count=NUM_OUTCOMES,
            eval_metric="MultiClass", random_seed=42, verbose=100,
            early_stopping_rounds=50,
        )
        base_model.fit(
            _to_catboost_pool(X_tr[:-n_es], y_tr[:-n_es]),
            eval_set=_to_catboost_pool(X_tr[-n_es:], y_tr[-n_es:]),
        )
        base_model.save_model(str(base_path))
        print(f"  Saved to {base_path}", flush=True)

    # Load enriched model + snapshots (already cached)
    print("Loading enriched model + snapshots...", flush=True)
    enr_model = CatBoostClassifier()
    enr_model.load_model("models/generative/enriched_2yr/catboost_enriched.cbm")
    with open("models/generative/enriched_2yr/snapshots.pkl", "rb") as f:
        bat_timeline, pit_timeline, bat_cols, pit_cols = pickle.load(f)

    # Player lookup
    train_pa = _load_pas_multi(train_seasons)
    train_prep = prepare_game_sequences(train_pa, games)
    player_lookup = PlayerStatsLookup(bat_sub, pit_sub, train_prep)

    # Build game infos (random subset)
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = _load_pas_multi([2024])

    all_game_infos = []
    for _, row in test_games.iterrows():
        gid = row["game_id"]
        game_pas = val_pa[val_pa["game_id"] == gid]
        if len(game_pas) < 10:
            continue
        home_lineup = extract_lineup(game_pas, "bottom")
        away_lineup = extract_lineup(game_pas, "top")
        while len(home_lineup) < 9:
            home_lineup.append(0)
        while len(away_lineup) < 9:
            away_lineup.append(0)
        all_game_infos.append({
            "game_id": gid,
            "season": row["season"],
            "home_lineup": home_lineup[:9],
            "away_lineup": away_lineup[:9],
            "home_sp": extract_starting_pitcher(game_pas, "bottom"),
            "away_sp": extract_starting_pitcher(game_pas, "top"),
            "park_factor": park_map.get(gid, 1.0),
            "home_win": int(row["home_win"]),
            "elo_prob": 1.0 / (1.0 + 10 ** (
                -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
                  + config.ELO_HOME_ADV) / 400
            )) if "elo_home" in row.index else 0.5,
        })

    # Random subset
    rng = np.random.RandomState(42)
    subset = rng.choice(len(all_game_infos), min(N_GAMES, len(all_game_infos)), replace=False)
    game_infos = [all_game_infos[i] for i in sorted(subset)]
    print(f"\nSimulating {len(game_infos)} games × {N_SIMS} sims each\n", flush=True)

    # Run both models
    predictors = {
        "base": BaseCatBoostPredictor(base_model),
        "enriched": EnrichedCatBoostPredictor(
            enr_model, bat_timeline, pit_timeline, bat_cols, pit_cols),
    }

    all_results = {}
    for model_name, predictor in predictors.items():
        print(f"--- {model_name} ---", flush=True)
        t0 = time.time()
        preds = []

        for i, info in enumerate(game_infos):
            if model_name == "enriched":
                predictor.set_game(info["game_id"])

            r = simulate_game_batch(
                predictor=predictor,
                home_lineup=info["home_lineup"],
                away_lineup=info["away_lineup"],
                home_sp=info["home_sp"],
                away_sp=info["away_sp"],
                player_lookup=player_lookup,
                game_id=info["game_id"],
                season=info["season"],
                park_factor=info["park_factor"],
                n_sims=N_SIMS,
                seed=info["game_id"] * 1000,
            )
            preds.append({
                "game_id": info["game_id"],
                "model_prob": np.clip(r["home_win_prob"], 0.01, 0.99),
                "home_win": info["home_win"],
                "elo_prob": info["elo_prob"],
                "mean_home": r["mean_home_runs"],
                "mean_away": r["mean_away_runs"],
            })

            if (i + 1) % 100 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                print(f"  {i+1}/{len(game_infos)} ({rate:.1f} g/s, "
                      f"ETA {(len(game_infos)-i-1)/rate:.0f}s)", flush=True)

        elapsed = time.time() - t0
        pdf = pd.DataFrame(preds)
        y = pdf["home_win"].values
        p = pdf["model_prob"].values
        p_elo = pdf["elo_prob"].values

        auc = roc_auc_score(y, p)
        elo_auc = roc_auc_score(y, p_elo)
        ll = log_loss(y, p)

        print(f"  {model_name}: AUC={auc:.4f}  ΔAUC={auc-elo_auc:+.4f}  "
              f"LL={ll:.4f}  runs={pdf['mean_home'].mean():.1f}+{pdf['mean_away'].mean():.1f}  "
              f"time={elapsed:.0f}s", flush=True)
        all_results[model_name] = {"auc": auc, "delta_auc": auc - elo_auc, "ll": ll}

    print(f"\n{'='*60}", flush=True)
    print(f"HIGH-RES COMPARISON ({len(game_infos)} games, {N_SIMS} sims)", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"  Elo AUC:      {elo_auc:.4f}", flush=True)
    for name, res in all_results.items():
        print(f"  {name:12s}:  AUC={res['auc']:.4f}  ΔAUC={res['delta_auc']:+.4f}  LL={res['ll']:.4f}",
              flush=True)


if __name__ == "__main__":
    run()
