#!/usr/bin/env python3
"""Test whether blending model predictions with Polymarket prices improves AUC.

Since Polymarket prices only exist for 2025, we can't train on them in the
standard walkforward (2024 training has no poly data). Instead we:

1. Take existing model predictions for 2025 (from walkforward)
2. Merge with Polymarket closing prices (12h horizon = best coverage)
3. Train a logistic blend on first half of 2025, test on second half
4. Also evaluate simple fixed-weight blends

Usage:
    uv run polymarket_blend_test.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score


def load_data() -> pd.DataFrame:
    """Load and merge model predictions with Polymarket prices."""
    preds = pd.read_csv("predictions_2025.csv")
    market = pd.read_csv("market_comparison.csv")

    # market_comparison has poly prices keyed by game_id
    df = preds.merge(
        market[["game_id", "poly_price_5m", "poly_price_6h", "poly_price_12h", "poly_price_24h"]],
        on="game_id",
        how="left",
    )

    # Need game_date for temporal split
    from mlb import config
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet", columns=["game_id", "game_date"])
    df = df.merge(games, on="game_id", how="left")
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values("game_date").reset_index(drop=True)

    return df


def evaluate_blend(y: np.ndarray, model_p: np.ndarray, poly_p: np.ndarray, elo_auc: float | None = None):
    """Try various blend strategies and report results."""
    model_p = model_p.clip(0.01, 0.99)
    poly_p = poly_p.clip(0.01, 0.99)

    model_auc = roc_auc_score(y, model_p)
    model_ll = log_loss(y, model_p)
    poly_auc = roc_auc_score(y, poly_p)
    poly_ll = log_loss(y, poly_p)

    print(f"  Model alone:      AUC={model_auc:.4f}  LL={model_ll:.4f}")
    print(f"  Polymarket alone:  AUC={poly_auc:.4f}  LL={poly_ll:.4f}")

    # Fixed-weight blends
    best_auc, best_alpha = 0, 0
    print(f"\n  {'Alpha':>6s}  {'AUC':>7s}  {'LL':>7s}  {'ΔAUC vs model':>14s}")
    print(f"  {'-'*40}")
    for alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        blended = alpha * model_p + (1 - alpha) * poly_p
        auc = roc_auc_score(y, blended)
        ll = log_loss(y, blended)
        delta = auc - model_auc
        marker = " <--" if auc == max(best_auc, auc) and alpha not in (0.0, 1.0) else ""
        print(f"  {alpha:6.1f}  {auc:7.4f}  {ll:7.4f}  {delta:+14.4f}{marker}")
        if auc > best_auc:
            best_auc = auc
            best_alpha = alpha

    print(f"\n  Best blend: α={best_alpha:.1f} → AUC={best_auc:.4f} (ΔAUC vs model: {best_auc - model_auc:+.4f})")
    if elo_auc is not None:
        print(f"  ΔAUC vs Elo: model={model_auc - elo_auc:+.4f}, best blend={best_auc - elo_auc:+.4f}")

    return best_alpha, best_auc


def temporal_cv_blend(df: pd.DataFrame, poly_col: str, n_folds: int = 5):
    """Temporal cross-validation: train blend weights on past, test on future."""
    valid = df[df[poly_col].notna() & (df[poly_col] > 0.01) & (df[poly_col] < 0.99)].copy()
    print(f"\n{'='*60}")
    print(f"Temporal CV blend using {poly_col} ({len(valid)} games)")
    print(f"Date range: {valid['game_date'].min().date()} → {valid['game_date'].max().date()}")
    print(f"{'='*60}")

    # Split into temporal folds
    valid = valid.sort_values("game_date").reset_index(drop=True)
    fold_size = len(valid) // n_folds

    all_preds = []
    all_y = []

    for fold in range(1, n_folds):
        train_end = fold * fold_size
        test_end = (fold + 1) * fold_size if fold < n_folds - 1 else len(valid)
        tr = valid.iloc[:train_end]
        te = valid.iloc[train_end:test_end]

        # Features: model log-odds + poly log-odds
        def to_logodds(p):
            p = p.clip(0.01, 0.99)
            return np.log(p / (1 - p))

        X_tr = np.column_stack([to_logodds(tr["model_prob"].values), to_logodds(tr[poly_col].values)])
        X_te = np.column_stack([to_logodds(te["model_prob"].values), to_logodds(te[poly_col].values)])
        y_tr = tr["home_win"].values
        y_te = te["home_win"].values

        # LogReg blend (light regularization)
        lr = LogisticRegression(C=1.0, max_iter=1000)
        lr.fit(X_tr, y_tr)
        pred = lr.predict_proba(X_te)[:, 1]

        all_preds.extend(pred)
        all_y.extend(y_te)

    all_preds = np.array(all_preds)
    all_y = np.array(all_y)

    blend_auc = roc_auc_score(all_y, all_preds)
    blend_ll = log_loss(all_y, all_preds)

    # Compare to model-only on same games
    cv_games = valid.iloc[fold_size:]  # same games as CV test sets
    model_auc = roc_auc_score(cv_games["home_win"].values, cv_games["model_prob"].values.clip(0.01, 0.99))
    model_ll = log_loss(cv_games["home_win"].values, cv_games["model_prob"].values.clip(0.01, 0.99))
    poly_auc = roc_auc_score(cv_games["home_win"].values, cv_games[poly_col].values.clip(0.01, 0.99))

    print(f"\n  Temporal CV results ({len(all_y)} test games across {n_folds-1} folds):")
    print(f"  Model alone:       AUC={model_auc:.4f}  LL={model_ll:.4f}")
    print(f"  Poly alone:        AUC={poly_auc:.4f}")
    print(f"  LogReg blend:      AUC={blend_auc:.4f}  LL={blend_ll:.4f}")
    print(f"  ΔAUC (blend-model): {blend_auc - model_auc:+.4f}")

    return blend_auc, model_auc


def train_test_split_blend(df: pd.DataFrame, poly_col: str):
    """Simple first-half / second-half temporal split."""
    valid = df[df[poly_col].notna() & (df[poly_col] > 0.01) & (df[poly_col] < 0.99)].copy()
    valid = valid.sort_values("game_date").reset_index(drop=True)

    mid = len(valid) // 2
    tr = valid.iloc[:mid]
    te = valid.iloc[mid:]

    print(f"\n{'='*60}")
    print(f"Train/test split using {poly_col}")
    print(f"Train: {len(tr)} games ({tr['game_date'].min().date()} → {tr['game_date'].max().date()})")
    print(f"Test:  {len(te)} games ({te['game_date'].min().date()} → {te['game_date'].max().date()})")
    print(f"{'='*60}")

    evaluate_blend(
        te["home_win"].values,
        te["model_prob"].values,
        te[poly_col].values,
    )


def main():
    df = load_data()
    print(f"Total 2025 predictions: {len(df)}")
    for col in ["poly_price_5m", "poly_price_6h", "poly_price_12h", "poly_price_24h"]:
        n = df[col].notna().sum()
        print(f"  {col}: {n} games ({n/len(df)*100:.1f}%)")

    # ── Test each horizon ──
    for poly_col in ["poly_price_12h", "poly_price_6h", "poly_price_5m", "poly_price_24h"]:
        n_valid = df[poly_col].notna().sum()
        if n_valid < 200:
            print(f"\nSkipping {poly_col}: only {n_valid} games")
            continue

        # Fixed-weight grid on full data (in-sample, for reference)
        valid = df[df[poly_col].notna() & (df[poly_col] > 0.01) & (df[poly_col] < 0.99)]
        print(f"\n{'='*60}")
        print(f"In-sample blend grid: {poly_col} ({len(valid)} games)")
        print(f"{'='*60}")
        evaluate_blend(valid["home_win"].values, valid["model_prob"].values, valid[poly_col].values)

        # Temporal CV (out-of-sample)
        temporal_cv_blend(df, poly_col)

        # Simple train/test split
        train_test_split_blend(df, poly_col)


if __name__ == "__main__":
    main()
