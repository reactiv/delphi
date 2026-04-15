"""Run ONLY the enriched model simulation. Base results already known:
  Base AUC: 0.5748, Elo AUC: 0.5876, ΔAUC: -0.0128

Trains enriched CatBoost once, saves it, then simulates.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import log_loss, roc_auc_score

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.generative.data import (
    PAOutcome, PlayerStatsLookup, prepare_game_sequences,
    extract_lineup, extract_starting_pitcher,
)
from src.mlb.generative.predictor import (
    PAPredictor, FEATURE_COLS, CAT_FEATURES, NUM_OUTCOMES,
    _to_catboost_pool,
)
from src.mlb.generative.simulate import simulate_game_batch
from catboost_ablation import build_feature_matrix_fast, _load_pas_multi, _load_ratings
from catboost_enriched_test import compute_player_features, build_enriched_matrix, to_pool
from catboost_sim_test import EnrichedCatBoostPredictor, build_pregame_snapshots

CACHE_DIR = Path("models/generative/enriched_2yr")


def run(val_season: int = 2024, n_sims: int = 1024):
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
    all_ids = set(train_seasons) | {val_season}
    gids = set(games[games["season"].isin(all_ids)]["game_id"])
    bat_sub = bat_ratings[bat_ratings["game_id"].isin(gids)].copy()
    pit_sub = pit_ratings[pit_ratings["game_id"].isin(gids)].copy()

    # ── Train or load enriched model ──
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    model_path = CACHE_DIR / "catboost_enriched.cbm"
    cols_path = CACHE_DIR / "cols.pkl"

    if model_path.exists():
        print("Loading cached enriched model...", flush=True)
        enr_model = CatBoostClassifier()
        enr_model.load_model(str(model_path))
        with open(cols_path, "rb") as f:
            all_cols, new_cols = pickle.load(f)
    else:
        print("Training enriched CatBoost...", flush=True)
        train_pa = _load_pas_multi(train_seasons)
        train_prep = prepare_game_sequences(train_pa, games)
        X_tr, y_tr, all_cols, new_cols = build_enriched_matrix(
            train_prep, bat_sub, pit_sub, park_map, games)

        n_es = max(1000, int(len(y_tr) * 0.05))
        enr_model = CatBoostClassifier(
            iterations=1000, depth=3, learning_rate=0.05,
            loss_function="MultiClass", classes_count=NUM_OUTCOMES,
            eval_metric="MultiClass", random_seed=42, verbose=100,
            early_stopping_rounds=50,
        )
        enr_model.fit(
            to_pool(X_tr[:-n_es], all_cols, new_cols, y_tr[:-n_es]),
            eval_set=to_pool(X_tr[-n_es:], all_cols, new_cols, y_tr[-n_es:]),
        )
        print(f"  best_iter={getattr(enr_model, 'best_iteration_', 1000)}", flush=True)
        enr_model.save_model(str(model_path))
        with open(cols_path, "wb") as f:
            pickle.dump((all_cols, new_cols), f)
        print(f"  Saved to {model_path}", flush=True)

    # ── Build player snapshots ──
    snaps_path = CACHE_DIR / "snapshots.pkl"
    if snaps_path.exists():
        print("Loading cached snapshots...", flush=True)
        with open(snaps_path, "rb") as f:
            bat_snaps, pit_snaps, bat_cols, pit_cols = pickle.load(f)
    else:
        print("Building player snapshots...", flush=True)
        all_pa = _load_pas_multi(train_seasons + [val_season])
        all_prep = prepare_game_sequences(all_pa, games)
        test_gids = set(games[games["season"] == val_season]["game_id"])
        bat_snaps, pit_snaps, bat_cols, pit_cols = build_pregame_snapshots(
            all_prep, games, test_gids)
        with open(snaps_path, "wb") as f:
            pickle.dump((bat_snaps, pit_snaps, bat_cols, pit_cols), f)
        print(f"  Saved {len(bat_snaps)} bat + {len(pit_snaps)} pit snapshots", flush=True)

    # ── Build game infos ──
    train_pa = _load_pas_multi(train_seasons)
    train_prep = prepare_game_sequences(train_pa, games)
    player_lookup = PlayerStatsLookup(bat_sub, pit_sub, train_prep)

    test_games = games[games["season"] == val_season].dropna(subset=["home_win"]).copy()
    val_pa = _load_pas_multi([val_season])

    game_infos = []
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
        game_infos.append({
            "game_id": gid,
            "season": row["season"],
            "home_lineup": home_lineup[:9],
            "away_lineup": away_lineup[:9],
            "home_sp": extract_starting_pitcher(game_pas, "bottom"),
            "away_sp": extract_starting_pitcher(game_pas, "top"),
            "park_factor": park_map.get(gid, 1.0),
        })

    # ── Simulate ──
    predictor = EnrichedCatBoostPredictor(
        enr_model, bat_snaps, pit_snaps, bat_cols, pit_cols)

    print(f"\nSimulating {len(game_infos)} games × {n_sims} sims...", flush=True)
    t0 = time.time()
    sim_results = []

    for i, info in enumerate(game_infos):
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
            n_sims=n_sims,
            seed=info["game_id"] * 1000,
        )
        r["game_id"] = info["game_id"]
        sim_results.append(r)

        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            print(f"  {i+1}/{len(game_infos)} ({rate:.1f} games/s, "
                  f"ETA {(len(game_infos)-i-1)/rate:.0f}s)", flush=True)

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.0f}s", flush=True)

    # ── Evaluate ──
    pred_map = {r["game_id"]: r for r in sim_results}
    preds = []
    for _, row in test_games.iterrows():
        gid = row["game_id"]
        if gid not in pred_map:
            continue
        sr = pred_map[gid]
        elo_prob = 1.0 / (1.0 + 10 ** (
            -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
              + config.ELO_HOME_ADV) / 400
        )) if "elo_home" in row.index else 0.5
        preds.append({
            "game_id": gid,
            "model_prob": np.clip(sr["home_win_prob"], 0.01, 0.99),
            "home_win": int(row["home_win"]),
            "elo_prob": elo_prob,
            "mean_home": sr["mean_home_runs"],
            "mean_away": sr["mean_away_runs"],
        })

    pdf = pd.DataFrame(preds)
    y = pdf["home_win"].values
    p = pdf["model_prob"].values
    p_elo = pdf["elo_prob"].values

    auc = roc_auc_score(y, p)
    elo_auc = roc_auc_score(y, p_elo)
    ll = log_loss(y, p)

    print(f"\n{'='*60}", flush=True)
    print(f"ENRICHED MODEL RESULTS ({len(pdf)} games)", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"  AUC:       {auc:.4f}", flush=True)
    print(f"  Elo AUC:   {elo_auc:.4f}", flush=True)
    print(f"  ΔAUC:      {auc - elo_auc:+.4f}", flush=True)
    print(f"  Log-loss:  {ll:.4f}", flush=True)
    print(f"  Runs/game: home={pdf['mean_home'].mean():.1f}, away={pdf['mean_away'].mean():.1f}", flush=True)
    print(f"\nComparison:", flush=True)
    print(f"  Base:     AUC=0.5748  ΔAUC=-0.0128", flush=True)
    print(f"  Enriched: AUC={auc:.4f}  ΔAUC={auc-elo_auc:+.4f}", flush=True)
    print(f"  Elo:      AUC={elo_auc:.4f}", flush=True)

    pdf.to_csv("enriched_sim_predictions_2024.csv", index=False)


if __name__ == "__main__":
    run()
