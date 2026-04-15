"""Test enriched time-varying player features for CatBoost PA predictor.

Adds to the base 14 features:
  - Outcome-specific EWMAs (K rate, HR rate, BB rate, GB rate) for batter & pitcher
  - Recent-minus-career delta (form signal)
  - Days since last appearance (rest/rust)
  - Season-to-date PA count (shrinkage proxy)
  - has_time=True for CatBoost ordered boosting

All features computed walk-forward safe (only prior PAs).
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import log_loss

from src.mlb import config
from src.mlb.game_predict import compute_park_factors
from src.mlb.generative.data import prepare_game_sequences, PAOutcome
from src.mlb.generative.predictor import FEATURE_COLS, CAT_FEATURES, NUM_OUTCOMES
from catboost_ablation import (
    build_feature_matrix_fast, _load_pas_multi, _load_ratings, naive_log_loss,
)

EWMA_HALFLIFE_PA = 100  # PAs for outcome-specific EWMA


def compute_player_features(pa_prep: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Compute time-varying player features from PA history.

    All features use only strictly prior PAs (shifted by 1).
    Returns DataFrame aligned with pa_prep index.
    """
    df = pa_prep.copy()
    df["_orig_order"] = np.arange(len(df))

    # Add game_date for temporal features
    date_map = dict(zip(games["game_id"], pd.to_datetime(games["game_date"])))
    df["game_date"] = df["game_id"].map(date_map)

    # Sort chronologically for EWMA computation
    df = df.sort_values(["game_date", "game_id", "pa_number"]).reset_index(drop=True)

    # Binary outcome indicators
    df["is_K"] = (df["outcome"] == PAOutcome.STRIKEOUT).astype(float)
    df["is_HR"] = (df["outcome"] == PAOutcome.HOME_RUN).astype(float)
    df["is_BB"] = (df["outcome"] == PAOutcome.WALK).astype(float)
    df["is_GB"] = (df["outcome"] == PAOutcome.GROUNDOUT).astype(float)

    alpha = 1 - np.exp(-np.log(2) / EWMA_HALFLIFE_PA)

    # ── Batter features ──
    for prefix, id_col in [("bat", "batter_id"), ("pit", "pitcher_id")]:
        grouped = df.groupby(id_col)

        for outcome_name in ["K", "HR", "BB", "GB"]:
            col = f"is_{outcome_name}"
            # Shifted EWMA: use only prior PAs
            ewma = grouped[col].transform(
                lambda x: x.ewm(alpha=alpha, adjust=False).mean().shift(1)
            )
            df[f"{prefix}_{outcome_name}_rate"] = ewma

            # Career rate (expanding mean, shifted)
            career = grouped[col].transform(
                lambda x: x.expanding().mean().shift(1)
            )
            df[f"{prefix}_{outcome_name}_career"] = career

            # Recent minus career delta (form signal)
            df[f"{prefix}_{outcome_name}_delta"] = ewma - career

        # Season-to-date PA count (within season)
        df[f"{prefix}_season_pa"] = df.groupby([id_col, "season"]).cumcount()

        # Days since last appearance
        last_date = grouped["game_date"].shift(1)
        df[f"{prefix}_days_rest"] = (df["game_date"] - last_date).dt.days.clip(0, 60)

    # Fill NaN (first appearances) with 0
    # Drop raw binary indicators (is_K, is_HR, etc.) — those are derived from the target
    new_cols = [c for c in df.columns
                if c not in pa_prep.columns and c not in ("game_date", "_orig_order")
                and not c.startswith("is_")]
    df[new_cols] = df[new_cols].fillna(0)

    return df, new_cols


def build_enriched_matrix(
    pa_prep: pd.DataFrame,
    bat_ratings: pd.DataFrame,
    pit_ratings: pd.DataFrame,
    park_map: dict,
    games: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build base features + enriched time-varying features."""
    # Base 14 features
    X_base, y = build_feature_matrix_fast(pa_prep, bat_ratings, pit_ratings, park_map)

    # Enriched features
    df_enriched, new_cols = compute_player_features(pa_prep, games)

    # Restore original row order using saved index
    df_enriched_aligned = df_enriched.sort_values("_orig_order").reset_index(drop=True)

    X_new = df_enriched_aligned[new_cols].values.astype(np.float32)

    all_cols = FEATURE_COLS + new_cols
    X = np.hstack([X_base, X_new])

    return X, y, all_cols, new_cols


def to_pool(X, all_cols, new_cols, y=None):
    """Convert to CatBoost Pool with proper categorical handling."""
    df = pd.DataFrame(X, columns=all_cols)
    for col in CAT_FEATURES:
        df[col] = df[col].astype(int).astype(str)
    return Pool(df, label=y, cat_features=CAT_FEATURES)


def run_test(val_season: int = 2024):
    print("Loading data...", flush=True)
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)
    bat_ratings, pit_ratings = _load_ratings()

    park_map = dict(zip(games["game_id"], games.get("park_factor", 1.0)))

    experiments = []
    available = [s for s in config.SEASONS if s < val_season]

    # Test with 2yr and 5yr training (the key comparison)
    for n_seasons in [2, 5]:
        if n_seasons > len(available):
            continue
        train_seasons = available[-n_seasons:]
        experiments.append({"name": f"base_{n_seasons}yr", "train_seasons": train_seasons, "enriched": False})
        experiments.append({"name": f"enriched_{n_seasons}yr", "train_seasons": train_seasons, "enriched": True})
        experiments.append({"name": f"enriched_hastime_{n_seasons}yr", "train_seasons": train_seasons,
                           "enriched": True, "has_time": True})

    print(f"\n{len(experiments)} experiments\n", flush=True)
    print(f"{'Experiment':<30} {'LL':>9} {'Lift':>9} {'Lift%':>7} {'Iters':>5} {'Time':>6}", flush=True)
    print("-" * 72, flush=True)

    results = []

    for exp in experiments:
        t0 = time.time()
        train_seasons = exp["train_seasons"]

        print(f"  Building features for {exp['name']}...", flush=True)

        train_pa = _load_pas_multi(train_seasons)
        val_pa = _load_pas_multi([val_season])
        train_prep = prepare_game_sequences(train_pa, games)
        val_prep = prepare_game_sequences(val_pa, games)

        all_ids = set(train_seasons) | {val_season}
        gids = set(games[games["season"].isin(all_ids)]["game_id"])
        bat_sub = bat_ratings[bat_ratings["game_id"].isin(gids)].copy()
        pit_sub = pit_ratings[pit_ratings["game_id"].isin(gids)].copy()

        if exp.get("enriched", False):
            X_tr, y_tr, all_cols, new_cols = build_enriched_matrix(
                train_prep, bat_sub, pit_sub, park_map, games)
            X_val, y_val, _, _ = build_enriched_matrix(
                val_prep, bat_sub, pit_sub, park_map, games)

            # Hold out last 5% for early stopping (excluded from training)
            n_es = max(1000, int(len(y_tr) * 0.05))
            train_pool = to_pool(X_tr[:-n_es], all_cols, new_cols, y_tr[:-n_es])
            es_pool = to_pool(X_tr[-n_es:], all_cols, new_cols, y_tr[-n_es:])
            val_pool = to_pool(X_val, all_cols, new_cols)
        else:
            X_tr, y_tr = build_feature_matrix_fast(train_prep, bat_sub, pit_sub, park_map)
            X_val, y_val = build_feature_matrix_fast(val_prep, bat_sub, pit_sub, park_map)

            from src.mlb.generative.predictor import _to_catboost_pool
            n_es = max(1000, int(len(y_tr) * 0.05))
            train_pool = _to_catboost_pool(X_tr[:-n_es], y_tr[:-n_es])
            es_pool = _to_catboost_pool(X_tr[-n_es:], y_tr[-n_es:])
            val_pool = _to_catboost_pool(X_val)

        params = dict(
            iterations=1000, depth=3, learning_rate=0.05,
            loss_function="MultiClass", classes_count=NUM_OUTCOMES,
            eval_metric="MultiClass", random_seed=42, verbose=0,
            early_stopping_rounds=50,
        )
        if exp.get("has_time", False):
            params["has_time"] = True

        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=es_pool)
        best_iter = getattr(model, "best_iteration_", 1000)

        probs = model.predict_proba(val_pool)
        ll = log_loss(y_val, probs)
        naive = naive_log_loss(y_val)
        lift = naive - ll
        elapsed = time.time() - t0

        results.append({
            "name": exp["name"],
            "n_seasons": len(train_seasons),
            "log_loss": ll,
            "lift": lift,
            "lift_pct": lift / naive * 100,
            "best_iter": best_iter,
            "elapsed": elapsed,
        })

        print(f"{exp['name']:<30} {ll:>9.5f} {lift:>9.5f} "
              f"{lift/naive*100:>6.2f}% {best_iter:>5} {elapsed:>5.0f}s", flush=True)

    df = pd.DataFrame(results).sort_values("lift", ascending=False)
    print(f"\n{'='*60}", flush=True)
    print("RANKED BY LIFT", flush=True)
    print(f"{'='*60}", flush=True)
    print(df[["name", "n_seasons", "log_loss", "lift", "lift_pct", "best_iter"]].to_string(index=False),
          flush=True)
    df.to_csv("catboost_enriched_results.csv", index=False)
    print(f"\nSaved to catboost_enriched_results.csv", flush=True)


if __name__ == "__main__":
    run_test()
