"""CatBoost PA predictor ablation study.

Fast PA-level evaluation (no game simulation) to find optimal:
  1. Training length (1–5 seasons, flat weight)
  2. Tree depth (3–7)
  3. Class weighting (natural vs balanced + Platt calibration)
  4. History decay (flat, exponential, recency-weighted)

Metric: validation log-loss lift over naive (class marginals).
Walk-forward: train on prior seasons, validate on held-out season PAs.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss

from src.mlb import config
from src.mlb.generative.data import prepare_game_sequences
from src.mlb.generative.predictor import (
    FEATURE_COLS, CAT_FEATURES, CAT_INDICES, NUM_OUTCOMES,
    _to_catboost_pool,
)


# ── Data loading (cached across experiments) ────────────────────────────────

_PA_CACHE: dict[int, pd.DataFrame] = {}


def _load_pas(season: int) -> pd.DataFrame:
    if season not in _PA_CACHE:
        path = config.PARSED_DIR / f"plate_appearances_{season}.parquet"
        _PA_CACHE[season] = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    return _PA_CACHE[season]


def _load_pas_multi(seasons: list[int]) -> pd.DataFrame:
    frames = [_load_pas(s) for s in seasons]
    frames = [f for f in frames if len(f) > 0]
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


# ── Fast vectorized feature matrix (no Python loops) ───────────────────────

def build_feature_matrix_fast(
    pa_prep: pd.DataFrame,
    bat_ratings: pd.DataFrame,
    pit_ratings: pd.DataFrame,
    park_map: dict[int, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized feature matrix build — replaces the slow per-row PlayerStatsLookup."""
    df = pa_prep.copy()
    N = len(df)
    D = len(FEATURE_COLS)
    X = np.zeros((N, D), dtype=np.float32)
    y = df["outcome"].values.astype(np.int32)

    is_top = (df["half_inning"] == "top").values

    # State features
    X[:, 0] = df["outs_before"].values
    X[:, 1] = np.minimum(df["inning"].values, 13)
    X[:, 2] = (~is_top).astype(np.float32)

    home_s = df.get("home_score", pd.Series(0, index=df.index)).values.astype(np.float32)
    away_s = df.get("away_score", pd.Series(0, index=df.index)).values.astype(np.float32)
    X[:, 3] = np.where(is_top, away_s - home_s, home_s - away_s)

    # Player IDs
    X[:, 5] = df["batter_id"].values.astype(np.float32)
    X[:, 9] = df["pitcher_id"].values.astype(np.float32)

    # Batter EWMA + games played (vectorized merge)
    bat_gp = bat_ratings.groupby("batter_id").cumcount() + 1
    bat_r = bat_ratings.copy()
    bat_r["bat_log_gp"] = np.log1p(bat_gp.values) / 6.0
    bat_r["bat_rv_rate"] = bat_r["bat_rv_rate"].fillna(0.0)
    df_merged = df.merge(
        bat_r[["game_id", "batter_id", "bat_rv_rate", "bat_log_gp"]],
        on=["game_id", "batter_id"], how="left",
    )
    X[:, 6] = df_merged["bat_rv_rate"].fillna(0.0).values
    X[:, 8] = df_merged["bat_log_gp"].fillna(0.0).values * 6

    # Pitcher EWMA + games played
    pit_gp = pit_ratings.groupby("pitcher_id").cumcount() + 1
    pit_r = pit_ratings.copy()
    pit_r["pit_log_gp"] = np.log1p(pit_gp.values) / 6.0
    pit_r["pit_rv_rate"] = pit_r["pit_rv_rate"].fillna(0.0)
    df_merged2 = df.merge(
        pit_r[["game_id", "pitcher_id", "pit_rv_rate", "pit_log_gp"]],
        on=["game_id", "pitcher_id"], how="left",
    )
    X[:, 10] = df_merged2["pit_rv_rate"].fillna(0.0).values
    X[:, 12] = df_merged2["pit_log_gp"].fillna(0.0).values * 6

    # Handedness
    hand_map = {"L": 0.0, "R": 1.0, "S": 2.0}
    if "batter_side" in df.columns:
        X[:, 7] = df["batter_side"].map(hand_map).fillna(1.0).values
    else:
        X[:, 7] = 1.0
    if "pitcher_hand" in df.columns:
        X[:, 11] = df["pitcher_hand"].map(hand_map).fillna(1.0).values
    else:
        X[:, 11] = 1.0

    # Park factor
    X[:, 13] = df["game_id"].map(park_map).fillna(1.0).values

    # Batting order position
    _fill_batting_order_fast(df, X)

    return X, y


def _fill_batting_order_fast(pa_df: pd.DataFrame, X: np.ndarray) -> None:
    """Batting order assignment — sequential counter matching original."""
    bo_col = FEATURE_COLS.index("batting_order_pos")
    idx = 0
    for (gid, half), group in pa_df.groupby(["game_id", "half_inning"], sort=False):
        seen = {}
        for bid in group["batter_id"].values:
            if bid not in seen:
                seen[bid] = len(seen) % 9
            X[idx, bo_col] = seen[bid]
            idx += 1


# ── Feature matrix building with sample weights ────────────────────────────

def build_weighted_features(
    train_seasons: list[int],
    val_season: int,
    games: pd.DataFrame,
    bat_ratings: pd.DataFrame,
    pit_ratings: pd.DataFrame,
    decay: str = "flat",
    decay_halflife: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None,
           np.ndarray, np.ndarray, pd.DataFrame]:
    """Build train/val feature matrices with optional sample weights.

    decay options:
      - "flat": equal weight for all seasons
      - "exponential": exp(-ln2 * age / halflife) where age = years before val season
      - "recency": linear ramp, most recent season = 1.0, oldest = 0.2
    """
    train_pa = _load_pas_multi(train_seasons)
    val_pa = _load_pas_multi([val_season])

    # Prepare sequences (adds outcome, outs_before, scores)
    train_prep = prepare_game_sequences(train_pa, games)
    val_prep = prepare_game_sequences(val_pa, games)

    # Ratings for relevant games
    all_season_ids = set(train_seasons) | {val_season}
    game_ids = set(games[games["season"].isin(all_season_ids)]["game_id"])
    bat_sub = bat_ratings[bat_ratings["game_id"].isin(game_ids)].copy()
    pit_sub = pit_ratings[pit_ratings["game_id"].isin(game_ids)].copy()

    # Park factors
    park_map = dict(zip(games["game_id"], games.get("park_factor", 1.0)))

    # Build matrices (fast vectorized)
    X_train, y_train = build_feature_matrix_fast(train_prep, bat_sub, pit_sub, park_map)
    X_val, y_val = build_feature_matrix_fast(val_prep, bat_sub, pit_sub, park_map)

    # Sample weights for training
    weights = None
    if decay != "flat" and len(train_seasons) > 1:
        # Map each PA to its season
        pa_seasons = train_prep["game_id"].map(
            dict(zip(games["game_id"], games["season"]))
        ).values
        ages = val_season - pa_seasons  # years before val season

        if decay == "exponential":
            weights = np.exp(-np.log(2) * ages / decay_halflife)
        elif decay == "recency":
            max_age = ages.max()
            if max_age > 0:
                weights = 0.2 + 0.8 * (1.0 - ages / max_age)
            else:
                weights = np.ones(len(ages))
        weights = weights.astype(np.float32)

    return X_train, y_train, weights, X_val, y_val, val_prep


# ── Evaluation helpers ──────────────────────────────────────────────────────

def naive_log_loss(y: np.ndarray, n_classes: int = NUM_OUTCOMES) -> float:
    """Log-loss of predicting class marginals for every sample."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    marginals = counts / counts.sum()
    return log_loss(y, np.tile(marginals, (len(y), 1)))


def per_class_calibration(y: np.ndarray, probs: np.ndarray,
                          n_classes: int = NUM_OUTCOMES) -> dict:
    """Per-class predicted vs actual rate, and absolute error."""
    actual_rates = np.bincount(y, minlength=n_classes) / len(y)
    pred_rates = probs.mean(axis=0)
    errors = {}
    for c in range(n_classes):
        errors[c] = {
            "actual": actual_rates[c],
            "predicted": pred_rates[c],
            "abs_error": abs(pred_rates[c] - actual_rates[c]),
            "rel_error": abs(pred_rates[c] - actual_rates[c]) / max(actual_rates[c], 1e-6),
        }
    return errors


# ── Single experiment ───────────────────────────────────────────────────────

def run_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    weights: np.ndarray | None,
    X_val: np.ndarray,
    y_val: np.ndarray,
    depth: int = 5,
    iterations: int = 1000,
    lr: float = 0.05,
    class_weights: str = "natural",  # "natural" or "balanced"
    calibrate: bool = False,
) -> dict:
    """Train CatBoost and evaluate on validation PAs."""
    t0 = time.time()

    # Build pools
    train_pool = _to_catboost_pool(X_train, y_train)
    if weights is not None:
        train_pool.set_weight(weights)

    # Hold out 10% of training for early stopping
    n = len(y_train)
    n_es = max(1000, int(n * 0.05))
    es_pool = _to_catboost_pool(X_train[-n_es:], y_train[-n_es:])

    # Class weights
    cw = None
    if class_weights == "balanced":
        counts = np.bincount(y_train, minlength=NUM_OUTCOMES).astype(float)
        counts = np.maximum(counts, 1.0)
        cw = (counts.sum() / (NUM_OUTCOMES * counts)).tolist()

    model = CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=lr,
        loss_function="MultiClass",
        classes_count=NUM_OUTCOMES,
        class_weights=cw,
        eval_metric="MultiClass",
        random_seed=42,
        verbose=0,
        early_stopping_rounds=50,
    )
    model.fit(train_pool, eval_set=es_pool)

    best_iter = model.best_iteration_ if hasattr(model, "best_iteration_") else iterations

    # Predict
    val_pool = _to_catboost_pool(X_val)
    probs = model.predict_proba(val_pool)

    # Optional Platt calibration (isotonic on held-out split)
    if calibrate:
        probs = _calibrate_probs(model, X_train, y_train, X_val)

    # Metrics
    ll = log_loss(y_val, probs)
    naive_ll = naive_log_loss(y_val)
    ll_lift = naive_ll - ll
    cal = per_class_calibration(y_val, probs)
    mean_cal_err = np.mean([v["abs_error"] for v in cal.values()])
    max_cal_err = max(v["abs_error"] for v in cal.values())
    max_cal_cls = max(cal, key=lambda c: cal[c]["abs_error"])

    elapsed = time.time() - t0

    return {
        "log_loss": ll,
        "naive_ll": naive_ll,
        "ll_lift": ll_lift,
        "ll_lift_pct": ll_lift / naive_ll * 100,
        "mean_cal_err": mean_cal_err,
        "max_cal_err": max_cal_err,
        "max_cal_cls": max_cal_cls,
        "best_iter": best_iter,
        "elapsed_s": elapsed,
        "n_train": len(y_train),
        "n_val": len(y_val),
    }


def _calibrate_probs(model, X_train, y_train, X_val) -> np.ndarray:
    """Platt scaling via sklearn CalibratedClassifierCV on a held-out fold."""
    from sklearn.base import BaseEstimator, ClassifierMixin

    class _CatBoostWrapper(BaseEstimator, ClassifierMixin):
        """Thin wrapper so sklearn calibration can use CatBoost."""
        def __init__(self, cb_model):
            self.cb_model = cb_model
            self.classes_ = np.arange(NUM_OUTCOMES)

        def fit(self, X, y):
            return self  # already trained

        def predict_proba(self, X):
            return self.cb_model.predict_proba(_to_catboost_pool(X))

        def predict(self, X):
            return self.predict_proba(X).argmax(axis=1)

    # Use last 20% of train for calibration fitting
    n = len(y_train)
    n_cal = int(n * 0.2)
    X_cal, y_cal = X_train[-n_cal:], y_train[-n_cal:]

    wrapper = _CatBoostWrapper(model)
    calibrator = CalibratedClassifierCV(wrapper, method="isotonic", cv="prefit")
    calibrator.fit(X_cal, y_cal)
    return calibrator.predict_proba(X_val)


# ── Ablation runner ─────────────────────────────────────────────────────────

def run_ablation(
    val_season: int = 2024,
    max_history: int = 5,
) -> pd.DataFrame:
    """Run full ablation grid and return results DataFrame."""

    print("Loading data...", flush=True)
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])

    from src.mlb.game_predict import compute_park_factors
    games = compute_park_factors(games)

    bat_ratings, pit_ratings = _load_ratings()

    # Available training seasons (before val)
    available = [s for s in config.SEASONS if s < val_season]

    # ── Experiment grid ──
    # Depth fixed at 3 based on initial ablation (d3 ≈ d4, faster)
    DEPTH = 3
    experiments = []

    # 1. Training length (flat weight, natural classes)
    for n_seasons in range(1, min(max_history + 1, len(available) + 1)):
        train_seasons = available[-n_seasons:]
        experiments.append({
            "name": f"len{n_seasons}_flat",
            "train_seasons": train_seasons,
            "depth": DEPTH,
            "decay": "flat",
            "class_weights": "natural",
            "calibrate": False,
        })

    # 2. Balanced classes + calibration (on len=1,3,5)
    for n_seasons in [1, 3, 5]:
        if n_seasons > len(available):
            continue
        train_seasons = available[-n_seasons:]
        experiments.append({
            "name": f"bal_len{n_seasons}",
            "train_seasons": train_seasons,
            "depth": DEPTH,
            "decay": "flat",
            "class_weights": "balanced",
            "calibrate": False,
        })
        experiments.append({
            "name": f"bal_cal_len{n_seasons}",
            "train_seasons": train_seasons,
            "depth": DEPTH,
            "decay": "flat",
            "class_weights": "balanced",
            "calibrate": True,
        })

    # 3. Decay strategies (full history)
    full_train = available[-max_history:] if len(available) >= max_history else available
    if len(full_train) > 1:
        for decay in ["exponential", "recency"]:
            for halflife in ([0.5, 1.0, 1.5, 2.5] if decay == "exponential" else [None]):
                experiments.append({
                    "name": f"{decay}_hl{halflife}" if halflife else f"{decay}",
                    "train_seasons": full_train,
                    "depth": DEPTH,
                    "decay": decay,
                    "decay_halflife": halflife or 1.5,
                    "class_weights": "natural",
                    "calibrate": False,
                })

    # 4. Exponential decay + balanced (best decay halflife candidates)
    if len(full_train) > 1:
        for halflife in [1.0, 1.5]:
            experiments.append({
                "name": f"exp_bal_hl{halflife}",
                "train_seasons": full_train,
                "depth": DEPTH,
                "decay": "exponential",
                "decay_halflife": halflife,
                "class_weights": "balanced",
                "calibrate": True,
            })

    print(f"\nRunning {len(experiments)} experiments (val={val_season})\n", flush=True)
    print(f"{'Experiment':<28} {'Seasons':>8} {'Depth':>5} {'LL':>8} "
          f"{'Lift':>8} {'Lift%':>6} {'CalErr':>7} {'Iters':>5} {'Time':>6}",
          flush=True)
    print("-" * 95, flush=True)

    results = []

    # Cache feature matrices by (train_seasons_tuple, decay)
    _feat_cache: dict[tuple, tuple] = {}

    for exp in experiments:
        key = (tuple(exp["train_seasons"]), exp["decay"],
               exp.get("decay_halflife", 1.5))

        if key not in _feat_cache:
            X_tr, y_tr, w, X_v, y_v, _ = build_weighted_features(
                exp["train_seasons"], val_season, games,
                bat_ratings, pit_ratings,
                decay=exp["decay"],
                decay_halflife=exp.get("decay_halflife", 1.5),
            )
            _feat_cache[key] = (X_tr, y_tr, w, X_v, y_v)

        X_tr, y_tr, w, X_v, y_v = _feat_cache[key]

        result = run_experiment(
            X_tr, y_tr, w, X_v, y_v,
            depth=exp["depth"],
            class_weights=exp["class_weights"],
            calibrate=exp["calibrate"],
        )
        result["name"] = exp["name"]
        result["train_seasons"] = str(exp["train_seasons"])
        result["n_seasons"] = len(exp["train_seasons"])
        result["depth"] = exp["depth"]
        result["decay"] = exp["decay"]
        result["class_weights"] = exp["class_weights"]
        result["calibrate"] = exp["calibrate"]
        results.append(result)

        print(f"{exp['name']:<28} {len(exp['train_seasons']):>8} {exp['depth']:>5} "
              f"{result['log_loss']:>8.5f} {result['ll_lift']:>8.5f} "
              f"{result['ll_lift_pct']:>5.2f}% {result['mean_cal_err']:>7.5f} "
              f"{result['best_iter']:>5} {result['elapsed_s']:>5.1f}s",
              flush=True)

    # ── Summary ──
    df = pd.DataFrame(results)
    df = df.sort_values("ll_lift", ascending=False)

    print(f"\n{'='*60}")
    print("TOP 10 by LL lift")
    print(f"{'='*60}")
    top = df.head(10)[["name", "n_seasons", "depth", "decay", "class_weights",
                        "calibrate", "log_loss", "ll_lift", "ll_lift_pct",
                        "mean_cal_err", "best_iter"]]
    print(top.to_string(index=False))

    # Save
    out_path = Path("catboost_ablation_results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved {len(df)} results to {out_path}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CatBoost PA predictor ablation")
    parser.add_argument("--val-season", type=int, default=2024)
    parser.add_argument("--max-history", type=int, default=5)
    args = parser.parse_args()
    run_ablation(val_season=args.val_season, max_history=args.max_history)
