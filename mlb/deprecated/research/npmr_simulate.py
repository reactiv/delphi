"""
NPMR + Monte Carlo Game Simulation: Walk-forward evaluation.

Uses the NPMR multinomial PA outcome model as the engine for the existing
game simulator. Each game is simulated N times by sampling PA outcomes
from NPMR's predicted probability distribution for each batter-pitcher
matchup, advancing runners via the state machine, and counting runs.

P(home_win) = fraction of simulations where home team wins.

Caches full per-sim run distributions to disk so we can re-analyse
without re-running the expensive simulation.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from src.mlb import config
from src.mlb.npmr import NPMR, RESULT_MAP
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.generative.data import (
    PlayerStatsLookup,
    extract_lineup,
    extract_starting_pitcher,
    prepare_game_sequences,
)
from src.mlb.generative.simulate import simulate_game_batch
from src.mlb.generative.npmr_predictor import NPMRPredictor


CACHE_DIR = Path("data/npmr_sim_cache")


def _load_pas(seasons: list[int]) -> pd.DataFrame:
    frames = []
    for s in seasons:
        path = config.PARSED_DIR / f"plate_appearances_{s}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _load_ratings():
    bat_path = config.FEATURES_DIR / "ewma_shift1" / "rv_batter.parquet"
    pit_path = config.FEATURES_DIR / "ewma_shift1" / "rv_pitcher.parquet"
    bat = pd.read_parquet(bat_path) if bat_path.exists() else pd.DataFrame(
        columns=["game_id", "batter_id", "bat_rv_rate"]
    )
    pit = pd.read_parquet(pit_path) if pit_path.exists() else pd.DataFrame(
        columns=["game_id", "pitcher_id", "pit_rv_rate"]
    )
    return bat, pit


def prepare_npmr_training_data(pa_df: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    pa = pa_df.merge(games[["game_id", "venue"]], on="game_id", how="inner")
    pa = pa[pa["result"].isin(RESULT_MAP)].copy()
    pa["outcome"] = pa["result"].map(RESULT_MAP)
    pa = pa.dropna(subset=["venue"])
    pa["is_home"] = (pa["half_inning"] == "bottom").astype(float)
    hand_map = {"L": 0, "R": 1, "S": 2}
    pa["batter_hand_num"] = pa["batter_side"].map(hand_map).fillna(1)
    pa["pitcher_hand_num"] = pa["pitcher_hand"].map(hand_map).fillna(1)
    pa["is_opposite_hand"] = (pa["batter_hand_num"] != pa["pitcher_hand_num"]).astype(float)
    return pa


def _build_game_infos(test_games, test_pa, park_factors):
    infos = []
    for _, row in test_games.iterrows():
        gid = row["game_id"]
        season = row["season"]
        game_pas = test_pa[test_pa["game_id"] == gid]
        if len(game_pas) < 10:
            continue
        home_lineup = extract_lineup(game_pas, "bottom")
        away_lineup = extract_lineup(game_pas, "top")
        while len(home_lineup) < 9:
            home_lineup.append(0)
        while len(away_lineup) < 9:
            away_lineup.append(0)
        home_sp = extract_starting_pitcher(game_pas, "bottom")
        away_sp = extract_starting_pitcher(game_pas, "top")
        infos.append({
            "game_id": gid,
            "season": season,
            "home_lineup": home_lineup[:9],
            "away_lineup": away_lineup[:9],
            "home_sp": home_sp,
            "away_sp": away_sp,
            "park_factor": park_factors.get(gid, 1.0),
        })
    return infos


def simulate_and_cache(
    predictor: NPMRPredictor,
    game_infos: list[dict],
    player_lookup: PlayerStatsLookup,
    test_season: int,
    n_sims: int = 1024,
) -> list[dict]:
    """Simulate games and cache full run distributions to disk.

    Cache file: data/npmr_sim_cache/{test_season}.pkl
    Contains list of dicts, each with:
      - game_id, home_win_prob, mean_home_runs, mean_away_runs
      - home_scores: np.ndarray[n_sims]  (full distribution)
      - away_scores: np.ndarray[n_sims]
    """
    cache_path = CACHE_DIR / f"{test_season}.pkl"

    if cache_path.exists():
        print(f"  Loading cached simulations from {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    results = []
    n_games = len(game_infos)
    t0 = time.time()

    for i, info in enumerate(game_infos):
        r = simulate_game_batch(
            predictor=predictor,
            home_lineup=info["home_lineup"],
            away_lineup=info["away_lineup"],
            home_sp=info["home_sp"],
            away_sp=info["away_sp"],
            player_lookup=player_lookup,
            game_id=info["game_id"],
            season=info.get("season", 2024),
            park_factor=info.get("park_factor", 1.0),
            n_sims=n_sims,
            seed=info["game_id"] * 1000,
        )
        r["game_id"] = info["game_id"]
        results.append(r)

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (n_games - i - 1) / rate
            print(f"    {i+1}/{n_games} games ({rate:.1f} games/s, ETA {eta:.0f}s)")

    # Cache to disk
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(results, f)
    print(f"  Cached {len(results)} game simulations to {cache_path}")

    return results


def run(test_seasons=None, n_sims=1024):
    if test_seasons is None:
        test_seasons = [2024]

    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)
    park_factor_map = dict(zip(games["game_id"], games["park_factor"]))
    games = compute_elo(games)

    bat_ratings, pit_ratings = _load_ratings()

    all_results = []

    for test_season in test_seasons:
        print(f"\n{'='*60}")
        print(f"Test season: {test_season}")
        print(f"{'='*60}")
        t0 = time.time()

        train_seasons = [s for s in config.SEASONS if s < test_season]

        # ── Train NPMR ──
        print(f"  Loading PAs for {train_seasons}...")
        train_pa = _load_pas(train_seasons)
        test_pa = _load_pas([test_season])

        npmr_train = prepare_npmr_training_data(train_pa, games)
        print(f"  Training NPMR on {len(npmr_train):,} PAs...")

        model = NPMR(
            lam_batter=0.0001, lam_pitcher=0.0001, lam_stadium=0.0001,
            max_iter=500, tol=1e-7, verbose=True, step_size=0.5,
        )
        model.fit(
            npmr_train["batter_id"].values,
            npmr_train["pitcher_id"].values,
            npmr_train["venue"].values,
            npmr_train["is_home"].values,
            npmr_train["is_opposite_hand"].values,
            npmr_train["outcome"].values,
        )

        bsv = np.linalg.svd(model.B_batter_, compute_uv=False)
        print(f"  Batter rank: {(bsv > 0.1).sum()}, SVs: {np.round(bsv[:5], 2)}")

        predictor = NPMRPredictor(model, venue="average")

        # ── Player lookup ──
        train_game_ids = set(games[games["season"] < test_season]["game_id"])
        test_game_ids = set(games[games["season"] == test_season]["game_id"])
        bat_all = bat_ratings[bat_ratings["game_id"].isin(train_game_ids | test_game_ids)]
        pit_all = pit_ratings[pit_ratings["game_id"].isin(train_game_ids | test_game_ids)]
        train_pa_prep = prepare_game_sequences(train_pa, games)
        player_lookup = PlayerStatsLookup(bat_all, pit_all, train_pa_prep)

        # ── Simulate ──
        test_games_df = games[games["season"] == test_season].dropna(subset=["home_win"])
        print(f"  Building game infos for {len(test_games_df)} games...")
        game_infos = _build_game_infos(test_games_df, test_pa, park_factor_map)
        print(f"  Simulating {len(game_infos)} games ({n_sims} sims each)...")

        t_sim = time.time()
        sim_results = simulate_and_cache(
            predictor, game_infos, player_lookup, test_season, n_sims,
        )
        print(f"  Simulation done in {time.time() - t_sim:.1f}s")

        # ── Evaluate ──
        pred_map = {r["game_id"]: r for r in sim_results}
        preds = []
        for _, row in test_games_df.iterrows():
            gid = row["game_id"]
            if gid not in pred_map:
                continue
            sr = pred_map[gid]
            preds.append({
                "game_id": gid,
                "model_prob": np.clip(sr["home_win_prob"], 0.01, 0.99),
                "home_win": int(row["home_win"]),
                "actual_home_runs": int(row["home_runs"]),
                "actual_away_runs": int(row["away_runs"]),
                "sim_home_mean": sr["mean_home_runs"],
                "sim_away_mean": sr["mean_away_runs"],
                "sim_home_std": sr["home_scores"].std(),
                "sim_away_std": sr["away_scores"].std(),
                "elo_prob": 1.0 / (1.0 + 10 ** (
                    -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
                      + config.ELO_HOME_ADV) / 400
                )) if "elo_home" in row.index else 0.5,
            })

        pred_df = pd.DataFrame(preds)
        y = pred_df["home_win"].values
        p = pred_df["model_prob"].values
        p_elo = pred_df["elo_prob"].values

        auc = roc_auc_score(y, p)
        ll = log_loss(y, p)
        elo_auc = roc_auc_score(y, p_elo)

        mean_home = pred_df["sim_home_mean"].mean()
        mean_away = pred_df["sim_away_mean"].mean()
        elapsed = time.time() - t0

        print(f"\n  Results for {test_season} ({len(pred_df)} games):")
        print(f"    NPMR sim AUC:  {auc:.4f}")
        print(f"    Elo AUC:       {elo_auc:.4f}")
        print(f"    ΔAUC vs Elo:   {auc - elo_auc:+.4f}")
        print(f"    Log-loss:      {ll:.4f}")
        print(f"    Sim runs/game: home={mean_home:.1f}, away={mean_away:.1f}")
        print(f"    Pred std:      {p.std():.4f}")
        print(f"    Time:          {elapsed:.0f}s")

        # Save predictions CSV
        pred_df.to_csv(f"npmr_sim_predictions_{test_season}.csv", index=False)

        all_results.append({
            "test_season": test_season,
            "n_games": len(pred_df),
            "auc": auc,
            "elo_auc": elo_auc,
            "delta_auc": auc - elo_auc,
            "log_loss": ll,
            "mean_home_runs": mean_home,
            "mean_away_runs": mean_away,
            "pred_std": p.std(),
        })

    # ── Summary ──
    print(f"\n{'='*60}")
    print("COMPARISON")
    print(f"{'='*60}")

    try:
        gen_base = pd.read_csv("gen_results_walkforward.csv")
        print("\nCatBoost generative baseline:")
        print(gen_base.to_string(index=False))
    except FileNotFoundError:
        pass

    try:
        main_base = pd.read_csv("results_walkforward.csv")
        print("\nMain ensemble baseline:")
        print(main_base.to_string(index=False))
    except FileNotFoundError:
        pass

    print("\nNPMR simulation results:")
    res_df = pd.DataFrame(all_results)
    print(res_df.to_string(index=False))
    res_df.to_csv("npmr_sim_results.csv", index=False)


if __name__ == "__main__":
    run()
