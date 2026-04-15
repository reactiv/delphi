"""Walk-forward evaluation harness for generative baseball model."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from mlb import config
from mlb.game_predict import compute_elo, compute_park_factors
from mlb.generative.data import (
    GameSequenceDataset,
    PlayerStatsLookup,
    extract_lineup,
    extract_starting_pitcher,
    prepare_game_sequences,
)
from mlb.generative.model import BaseballMLP, ModelConfig
from mlb.generative.simulate import predict_games, simulate_game_batch
from mlb.generative.train import TrainConfig, get_device, load_model, train_model


def _load_all_pas(seasons: list[int]) -> pd.DataFrame:
    """Load plate appearances for the given seasons."""
    frames = []
    for s in seasons:
        path = config.PARSED_DIR / f"plate_appearances_{s}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _load_ratings() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cached EWMA ratings."""
    bat_path = config.FEATURES_DIR / "ewma_shift1" / "rv_batter.parquet"
    pit_path = config.FEATURES_DIR / "ewma_shift1" / "rv_pitcher.parquet"
    bat = pd.read_parquet(bat_path) if bat_path.exists() else pd.DataFrame(
        columns=["game_id", "batter_id", "bat_rv_rate"]
    )
    pit = pd.read_parquet(pit_path) if pit_path.exists() else pd.DataFrame(
        columns=["game_id", "pitcher_id", "pit_rv_rate"]
    )
    return bat, pit


def _build_game_infos(
    test_games: pd.DataFrame,
    test_pa: pd.DataFrame,
    park_factors: dict[int, float],
) -> list[dict]:
    """Build game info dicts for simulation from actual lineups."""
    infos = []
    for _, row in test_games.iterrows():
        gid = row["game_id"]
        season = row["season"]
        game_pas = test_pa[test_pa["game_id"] == gid]
        if len(game_pas) < 10:
            continue

        home_lineup = extract_lineup(game_pas, "bottom")
        away_lineup = extract_lineup(game_pas, "top")

        # Ensure we have 9 batters (pad with zeros if needed)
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


def run_generative_walkforward(
    test_seasons: list[int] | None = None,
    n_sims: int = 1024,
    temperature: float = 1.0,
    model_config: ModelConfig | None = None,
    train_config: TrainConfig | None = None,
    force_retrain: bool = False,
) -> pd.DataFrame:
    """Full walk-forward evaluation of the generative model.

    Returns DataFrame with per-season results.
    """
    if test_seasons is None:
        test_seasons = config.TEST_SEASONS
    if model_config is None:
        model_config = ModelConfig()
    if train_config is None:
        train_config = TrainConfig()

    device = get_device(train_config)

    # Load all data
    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)

    # Compute park factors (walk-forward safe — uses only prior data)
    games = compute_park_factors(games)
    park_factor_map = dict(zip(games["game_id"], games["park_factor"]))

    # Compute Elo for baseline comparison
    games = compute_elo(games)

    # Load EWMA ratings
    bat_ratings, pit_ratings = _load_ratings()

    all_predictions = []
    season_results = []

    for test_season in test_seasons:
        print(f"\n{'='*60}")
        print(f"Test season: {test_season}")
        print(f"{'='*60}")

        t_start = time.time()

        # Train/test split
        train_seasons = [s for s in config.SEASONS if s < test_season]
        if not train_seasons:
            print(f"  No training data for {test_season}, skipping")
            continue

        # Load PAs
        print(f"  Loading PAs for training ({train_seasons})...")
        train_pa = _load_all_pas(train_seasons)
        test_pa = _load_all_pas([test_season])

        if len(train_pa) == 0 or len(test_pa) == 0:
            print(f"  Missing PA data, skipping")
            continue

        # Prepare sequences
        print(f"  Preparing training sequences...")
        train_pa_prep = prepare_game_sequences(train_pa, games)

        # Build player stats lookup (from all available ratings)
        train_game_ids = set(games[games["season"] < test_season]["game_id"])
        bat_train = bat_ratings[bat_ratings["game_id"].isin(train_game_ids)]
        pit_train = pit_ratings[pit_ratings["game_id"].isin(train_game_ids)]
        # Include test season ratings too (they're shifted by 1 game, walk-forward safe)
        test_game_ids = set(games[games["season"] == test_season]["game_id"])
        bat_test = bat_ratings[bat_ratings["game_id"].isin(test_game_ids)]
        pit_test = pit_ratings[pit_ratings["game_id"].isin(test_game_ids)]
        bat_all = pd.concat([bat_train, bat_test], ignore_index=True)
        pit_all = pd.concat([pit_train, pit_test], ignore_index=True)

        player_lookup = PlayerStatsLookup(bat_all, pit_all, train_pa_prep)

        # Build training dataset
        train_games = games[games["season"].isin(train_seasons)].copy()
        train_dataset = GameSequenceDataset(
            train_pa_prep, train_games, player_lookup, park_factor_map
        )

        # Train or load model
        save_dir = config.MODELS_DIR / "generative" / str(test_season)
        if save_dir.exists() and (save_dir / "model.pt").exists() and not force_retrain:
            print(f"  Loading cached model from {save_dir}")
            model = load_model(save_dir, device=str(device))
            model.to(device)
        else:
            print(f"  Training model ({len(train_dataset)} games)...")
            model, train_metrics = train_model(
                train_dataset, model_config, train_config, save_dir
            )

        # Simulate test games
        test_games = games[games["season"] == test_season].dropna(subset=["home_win"]).copy()
        print(f"  Building game infos for {len(test_games)} test games...")
        game_infos = _build_game_infos(test_games, test_pa, park_factor_map)

        print(f"  Simulating {len(game_infos)} games ({n_sims} sims each)...")
        t_sim = time.time()
        sim_results = predict_games(
            model, game_infos, player_lookup,
            n_sims=n_sims, temperature=temperature, device=device,
        )
        sim_elapsed = time.time() - t_sim
        print(f"  Simulation done in {sim_elapsed:.1f}s")

        # Build predictions DataFrame
        pred_map = {r["game_id"]: r["home_win_prob"] for r in sim_results}
        preds = []
        for _, row in test_games.iterrows():
            gid = row["game_id"]
            if gid in pred_map:
                preds.append({
                    "game_id": gid,
                    "model_prob": np.clip(pred_map[gid], 0.01, 0.99),
                    "home_win": int(row["home_win"]),
                    "test_season": test_season,
                    "elo_prob": 1.0 / (1.0 + 10 ** (
                        -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
                          + config.ELO_HOME_ADV) / 400
                    )) if "elo_home" in row.index else 0.5,
                })

        pred_df = pd.DataFrame(preds)
        if len(pred_df) == 0:
            print(f"  No predictions for {test_season}")
            continue

        # Evaluate
        y_true = pred_df["home_win"].values
        y_pred = pred_df["model_prob"].values
        y_elo = pred_df["elo_prob"].values

        ll = log_loss(y_true, y_pred)
        auc = roc_auc_score(y_true, y_pred)
        elo_auc = roc_auc_score(y_true, y_elo)
        naive_ll = log_loss(y_true, np.full(len(y_true), y_true.mean()))

        # Score distribution from simulations
        mean_home = np.mean([r["mean_home_runs"] for r in sim_results])
        mean_away = np.mean([r["mean_away_runs"] for r in sim_results])
        home_win_rate = y_pred.mean()
        pred_std = y_pred.std()

        elapsed = time.time() - t_start

        season_results.append({
            "test_season": test_season,
            "n_games": len(pred_df),
            "log_loss": ll,
            "auc": auc,
            "elo_auc": elo_auc,
            "delta_auc": auc - elo_auc,
            "naive_ll": naive_ll,
            "mean_home_runs": mean_home,
            "mean_away_runs": mean_away,
            "pred_mean": home_win_rate,
            "pred_std": pred_std,
            "elapsed_s": elapsed,
        })

        print(f"\n  Season {test_season} results:")
        print(f"    Games: {len(pred_df)}")
        print(f"    AUC:       {auc:.4f} (Elo: {elo_auc:.4f}, ΔAUC: {auc - elo_auc:+.4f})")
        print(f"    Log-loss:  {ll:.4f} (naive: {naive_ll:.4f})")
        print(f"    Pred std:  {pred_std:.4f} (mean: {home_win_rate:.3f})")
        print(f"    Sim runs:  home={mean_home:.1f}, away={mean_away:.1f}")
        print(f"    Time:      {elapsed:.0f}s")

        # Save predictions
        pred_path = config.PROJECT_ROOT / f"gen_predictions_{test_season}.csv"
        pred_df.to_csv(pred_path, index=False)
        all_predictions.append(pred_df)

    # Summary
    if season_results:
        results_df = pd.DataFrame(season_results)
        print(f"\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")

        # Weighted means
        total_games = results_df["n_games"].sum()
        w_auc = (results_df["auc"] * results_df["n_games"]).sum() / total_games
        w_elo = (results_df["elo_auc"] * results_df["n_games"]).sum() / total_games
        w_ll = (results_df["log_loss"] * results_df["n_games"]).sum() / total_games

        print(f"  Weighted AUC:       {w_auc:.4f}")
        print(f"  Weighted Elo AUC:   {w_elo:.4f}")
        print(f"  Weighted ΔAUC:      {w_auc - w_elo:+.4f}")
        print(f"  Weighted Log-Loss:  {w_ll:.4f}")
        print(f"  Total games:        {total_games}")

        results_df.to_csv(
            config.PROJECT_ROOT / "gen_results_walkforward.csv", index=False
        )
        return results_df

    return pd.DataFrame()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generative model walk-forward evaluation")
    parser.add_argument("--seasons", nargs="+", type=int, default=None)
    parser.add_argument("--n-sims", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    tc = TrainConfig(device=args.device)
    run_generative_walkforward(
        test_seasons=args.seasons,
        n_sims=args.n_sims,
        temperature=args.temperature,
        force_retrain=args.retrain,
        train_config=tc,
    )
