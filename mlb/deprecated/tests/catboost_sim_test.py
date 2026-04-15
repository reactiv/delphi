"""Test whether enriched PA-level lift translates to game-level AUC.

Trains enriched CatBoost, wraps it in a PAPredictor that looks up
pre-computed player feature snapshots during simulation, runs Monte Carlo
on 2024 games, compares AUC vs base model and Elo.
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
    PAOutcome, PlayerStatsLookup, prepare_game_sequences,
    extract_lineup, extract_starting_pitcher,
)
from src.mlb.generative.predictor import (
    PAPredictor, FEATURE_COLS, CAT_FEATURES, NUM_OUTCOMES,
    _to_catboost_pool, build_feature_row_for_sim,
)
from src.mlb.generative.simulate import simulate_game_batch
from catboost_ablation import build_feature_matrix_fast, _load_pas_multi, _load_ratings
from catboost_enriched_test import compute_player_features, EWMA_HALFLIFE_PA


# ---------------------------------------------------------------------------
# Pre-compute per-player enriched feature snapshots
# ---------------------------------------------------------------------------

def build_player_snapshots(
    pa_prep: pd.DataFrame,
    games: pd.DataFrame,
) -> tuple[dict, dict, list[str]]:
    """Build (player_id, game_id) -> enriched feature vector lookups.

    Returns (batter_snapshots, pitcher_snapshots, feature_names).
    Each snapshot is a dict: (player_id, game_id) -> np.ndarray of enriched features.
    """
    df_enriched, new_cols = compute_player_features(pa_prep, games)

    # Split into batter and pitcher features
    bat_cols = [c for c in new_cols if c.startswith("bat_")]
    pit_cols = [c for c in new_cols if c.startswith("pit_")]

    # Build batter snapshots: for each (batter_id, game_id), store the feature vector
    # Use the LAST PA per batter per game (most up-to-date within-game)
    bat_snaps = {}
    for (bid, gid), group in df_enriched.groupby(["batter_id", "game_id"]):
        last_row = group.iloc[-1]
        bat_snaps[(int(bid), int(gid))] = last_row[bat_cols].values.astype(np.float32)

    pit_snaps = {}
    for (pid, gid), group in df_enriched.groupby(["pitcher_id", "game_id"]):
        last_row = group.iloc[-1]
        pit_snaps[(int(pid), int(gid))] = last_row[pit_cols].values.astype(np.float32)

    return bat_snaps, pit_snaps, bat_cols, pit_cols


def build_pregame_snapshots(
    pa_prep: pd.DataFrame,
    games: pd.DataFrame,
    test_game_ids: set[int],
) -> tuple[dict, dict, list[str], list[str]]:
    """Build per-player latest-prior-game snapshots for simulation.

    For each player, stores a time-ordered list of (game_id, features).
    The predictor looks up the most recent snapshot before the target game.
    """
    df_enriched, new_cols = compute_player_features(pa_prep, games)

    bat_cols = [c for c in new_cols if c.startswith("bat_")]
    pit_cols = [c for c in new_cols if c.startswith("pit_")]

    # Sort by date for temporal ordering
    date_map = dict(zip(games["game_id"], pd.to_datetime(games["game_date"])))
    df_enriched["_date"] = df_enriched["game_id"].map(date_map)
    df_enriched = df_enriched.sort_values(["_date", "game_id", "pa_number"])

    # For each player, get LAST PA per game (most up-to-date within that game)
    # Then sort by date so we can do bisect lookups
    bat_last = df_enriched.groupby(["batter_id", "game_id"]).last().reset_index()
    bat_last = bat_last.sort_values(["batter_id", "_date"])
    pit_last = df_enriched.groupby(["pitcher_id", "game_id"]).last().reset_index()
    pit_last = pit_last.sort_values(["pitcher_id", "_date"])

    # Build player_id -> (sorted game_ids[], features[]) for bisect lookup
    bat_timeline: dict[int, tuple[list[int], list[np.ndarray]]] = {}
    for bid, group in bat_last.groupby("batter_id"):
        gids = group["game_id"].values.tolist()
        feats = [row[bat_cols].values.astype(np.float32) for _, row in group.iterrows()]
        bat_timeline[int(bid)] = (gids, feats)

    pit_timeline: dict[int, tuple[list[int], list[np.ndarray]]] = {}
    for pid, group in pit_last.groupby("pitcher_id"):
        gids = group["game_id"].values.tolist()
        feats = [row[pit_cols].values.astype(np.float32) for _, row in group.iterrows()]
        pit_timeline[int(pid)] = (gids, feats)

    return bat_timeline, pit_timeline, bat_cols, pit_cols


# ---------------------------------------------------------------------------
# Enriched CatBoost predictor (wraps model + snapshots)
# ---------------------------------------------------------------------------

class EnrichedCatBoostPredictor(PAPredictor):
    """CatBoost predictor that appends enriched features via timeline lookups.

    For each player, finds their most recent snapshot before the target game.
    """

    def __init__(
        self,
        model: CatBoostClassifier,
        bat_timeline: dict,  # player_id -> (game_ids[], features[])
        pit_timeline: dict,
        bat_cols: list[str],
        pit_cols: list[str],
        game_id: int = 0,
    ):
        self.model = model
        self.bat_timeline = bat_timeline
        self.pit_timeline = pit_timeline
        self.n_bat = len(bat_cols)
        self.n_pit = len(pit_cols)
        self.all_cols = FEATURE_COLS + bat_cols + pit_cols
        self.game_id = game_id
        self._default_bat = np.zeros(self.n_bat, dtype=np.float32)
        self._default_pit = np.zeros(self.n_pit, dtype=np.float32)
        # Cache per-game lookups
        self._bat_cache: dict[int, np.ndarray] = {}
        self._pit_cache: dict[int, np.ndarray] = {}

    def set_game(self, game_id: int):
        self.game_id = game_id
        self._bat_cache.clear()
        self._pit_cache.clear()

    def _lookup_bat(self, player_id: int) -> np.ndarray:
        if player_id in self._bat_cache:
            return self._bat_cache[player_id]
        timeline = self.bat_timeline.get(player_id)
        if timeline is None:
            self._bat_cache[player_id] = self._default_bat
            return self._default_bat
        gids, feats = timeline
        # Find latest game_id strictly before self.game_id
        # game_ids are sorted chronologically (by date, not by id value)
        # Use the last entry with game_id < self.game_id, or the last entry
        # with game_id == self.game_id (entering-game state)
        best = None
        for i in range(len(gids) - 1, -1, -1):
            if gids[i] <= self.game_id:
                best = feats[i]
                break
        result = best if best is not None else self._default_bat
        self._bat_cache[player_id] = result
        return result

    def _lookup_pit(self, player_id: int) -> np.ndarray:
        if player_id in self._pit_cache:
            return self._pit_cache[player_id]
        timeline = self.pit_timeline.get(player_id)
        if timeline is None:
            self._pit_cache[player_id] = self._default_pit
            return self._default_pit
        gids, feats = timeline
        best = None
        for i in range(len(gids) - 1, -1, -1):
            if gids[i] <= self.game_id:
                best = feats[i]
                break
        result = best if best is not None else self._default_pit
        self._pit_cache[player_id] = result
        return result

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Accept [N, 14] base features, append enriched, predict."""
        N = X.shape[0]
        X_enriched = np.zeros((N, self.n_bat + self.n_pit), dtype=np.float32)

        for i in range(N):
            bid = int(X[i, 5])  # batter_id
            pid = int(X[i, 9])  # pitcher_id
            X_enriched[i, :self.n_bat] = self._lookup_bat(bid)
            X_enriched[i, self.n_bat:] = self._lookup_pit(pid)

        X_full = np.hstack([X, X_enriched])

        # Convert to CatBoost pool
        df = pd.DataFrame(X_full, columns=self.all_cols)
        for col in CAT_FEATURES:
            df[col] = df[col].astype(int).astype(str)
        from catboost import Pool
        pool = Pool(df, cat_features=CAT_FEATURES)
        return self.model.predict_proba(pool)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(val_season: int = 2024, n_sims: int = 1024, n_train_seasons: int = 2):
    print("Loading data...", flush=True)
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)
    games = compute_elo(games)
    park_map = dict(zip(games["game_id"], games["park_factor"]))

    bat_ratings, pit_ratings = _load_ratings()
    available = [s for s in config.SEASONS if s < val_season]
    train_seasons = available[-n_train_seasons:]

    print(f"Train: {train_seasons}, Val: {val_season}", flush=True)

    # ── Prepare data ──
    print("Preparing PAs...", flush=True)
    train_pa = _load_pas_multi(train_seasons)
    val_pa = _load_pas_multi([val_season])
    train_prep = prepare_game_sequences(train_pa, games)
    val_prep = prepare_game_sequences(val_pa, games)

    # Combine train+val PAs for snapshot computation (val features use shift(1))
    all_pa = _load_pas_multi(train_seasons + [val_season])
    all_prep = prepare_game_sequences(all_pa, games)

    all_ids = set(train_seasons) | {val_season}
    gids = set(games[games["season"].isin(all_ids)]["game_id"])
    bat_sub = bat_ratings[bat_ratings["game_id"].isin(gids)].copy()
    pit_sub = pit_ratings[pit_ratings["game_id"].isin(gids)].copy()

    # ── Train base model ──
    print("Building base features...", flush=True)
    X_tr_base, y_tr = build_feature_matrix_fast(train_prep, bat_sub, pit_sub, park_map)

    print("Training base CatBoost...", flush=True)
    t0 = time.time()
    n_es = max(1000, int(len(y_tr) * 0.05))
    base_model = CatBoostClassifier(
        iterations=1000, depth=3, learning_rate=0.05,
        loss_function="MultiClass", classes_count=NUM_OUTCOMES,
        eval_metric="MultiClass", random_seed=42, verbose=100,
        early_stopping_rounds=50,
    )
    base_pool = _to_catboost_pool(X_tr_base[:-n_es], y_tr[:-n_es])
    es_pool = _to_catboost_pool(X_tr_base[-n_es:], y_tr[-n_es:])
    base_model.fit(base_pool, eval_set=es_pool)
    print(f"  Base trained in {time.time()-t0:.0f}s (best_iter={getattr(base_model, 'best_iteration_', 1000)})",
          flush=True)

    # ── Train enriched model ──
    print("Computing enriched features...", flush=True)
    from catboost_enriched_test import build_enriched_matrix, to_pool
    X_tr_enr, y_tr_enr, all_cols, new_cols = build_enriched_matrix(
        train_prep, bat_sub, pit_sub, park_map, games)

    print("Training enriched CatBoost...", flush=True)
    t0 = time.time()
    enr_model = CatBoostClassifier(
        iterations=1000, depth=3, learning_rate=0.05,
        loss_function="MultiClass", classes_count=NUM_OUTCOMES,
        eval_metric="MultiClass", random_seed=42, verbose=100,
        early_stopping_rounds=50,
    )
    n_es_e = max(1000, int(len(y_tr_enr) * 0.05))
    enr_train_pool = to_pool(X_tr_enr[:-n_es_e], all_cols, new_cols, y_tr_enr[:-n_es_e])
    enr_es_pool = to_pool(X_tr_enr[-n_es_e:], all_cols, new_cols, y_tr_enr[-n_es_e:])
    enr_model.fit(enr_train_pool, eval_set=enr_es_pool)
    print(f"  Enriched trained in {time.time()-t0:.0f}s (best_iter={getattr(enr_model, 'best_iteration_', 1000)})",
          flush=True)

    # ── Build player snapshots for simulation ──
    print("Building player snapshots...", flush=True)
    test_gids = set(games[games["season"] == val_season]["game_id"])
    bat_snaps, pit_snaps, bat_cols, pit_cols = build_pregame_snapshots(
        all_prep, games, test_gids)
    print(f"  Batter snapshots: {len(bat_snaps)}, Pitcher snapshots: {len(pit_snaps)}", flush=True)

    # ── Build PlayerStatsLookup for simulator ──
    player_lookup = PlayerStatsLookup(bat_sub, pit_sub, train_prep)

    # ── Simulate games ──
    test_games = games[games["season"] == val_season].dropna(subset=["home_win"]).copy()
    val_pa_for_lineups = val_pa  # need raw PA for lineup extraction

    game_infos = []
    for _, row in test_games.iterrows():
        gid = row["game_id"]
        game_pas = val_pa_for_lineups[val_pa_for_lineups["game_id"] == gid]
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

    print(f"\nSimulating {len(game_infos)} games × {n_sims} sims each...", flush=True)

    # Simulate with both models
    class BaseCatBoostPredictor(PAPredictor):
        def __init__(self, model):
            self.model = model
        def predict_proba(self, X):
            return self.model.predict_proba(_to_catboost_pool(X))

    for model_name, predictor in [
        ("base", BaseCatBoostPredictor(base_model)),
        ("enriched", EnrichedCatBoostPredictor(
            enr_model, bat_snaps, pit_snaps, bat_cols, pit_cols)),
    ]:
        print(f"\n--- {model_name} model ---", flush=True)
        t0 = time.time()
        sim_results = []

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
        print(f"  Simulation done in {elapsed:.0f}s", flush=True)

        # Evaluate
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

        print(f"\n  {model_name} results ({len(pdf)} games):", flush=True)
        print(f"    AUC:       {auc:.4f}", flush=True)
        print(f"    Elo AUC:   {elo_auc:.4f}", flush=True)
        print(f"    ΔAUC:      {auc - elo_auc:+.4f}", flush=True)
        print(f"    Log-loss:  {ll:.4f}", flush=True)
        print(f"    Runs/game: home={pdf['mean_home'].mean():.1f}, away={pdf['mean_away'].mean():.1f}",
              flush=True)


if __name__ == "__main__":
    run()
