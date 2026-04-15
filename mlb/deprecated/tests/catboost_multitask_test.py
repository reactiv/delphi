"""Two-stage player quality model via cross-validated predictions.

Stage 1: Train CatBoost regressors to predict run-relevant PA targets
         (woba_val, is_hr, is_xbh, is_k) from existing features.
         Use cross_val_predict for training data (no leakage).

Stage 2: Add stage-1 predicted qualities as new features alongside
         existing features (including player_id). Train 13-class PA model.
         Run xwOBA AUC diagnostic.

The cross-val predictions are "what the model thinks this player's quality
would be" — regularized, denoised player embeddings projected onto
run-relevant axes.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.generative.data import (
    PAOutcome, PlayerStatsLookup, prepare_game_sequences,
    extract_lineup, extract_starting_pitcher,
)
from src.mlb.generative.predictor import (
    FEATURE_COLS, CAT_FEATURES, NUM_OUTCOMES,
    _to_catboost_pool, build_feature_row_for_sim,
)
from catboost_ablation import (
    build_feature_matrix_fast, _load_pas_multi, _load_ratings, naive_log_loss,
)


# ── Per-PA targets for stage 1 ──────────────────────────────────────────────

WOBA_MAP = {
    PAOutcome.WALK: 0.69, PAOutcome.SINGLE: 0.89,
    PAOutcome.DOUBLE: 1.27, PAOutcome.TRIPLE: 1.62,
    PAOutcome.HOME_RUN: 2.10,
}

STAGE1_TARGETS = ["pred_woba", "pred_hr", "pred_xbh", "pred_k"]


def compute_pa_targets(y_13: np.ndarray) -> dict[str, np.ndarray]:
    """Compute run-relevant binary/continuous targets from 13-class labels."""
    return {
        "pred_woba": np.array([WOBA_MAP.get(PAOutcome(c), 0.0) for c in y_13], dtype=np.float32),
        "pred_hr": (y_13 == PAOutcome.HOME_RUN).astype(np.float32),
        "pred_xbh": np.isin(y_13, [PAOutcome.DOUBLE, PAOutcome.TRIPLE, PAOutcome.HOME_RUN]).astype(np.float32),
        "pred_k": (y_13 == PAOutcome.STRIKEOUT).astype(np.float32),
    }


# ── Stage 1: Cross-validated quality predictions ────────────────────────────

def _to_regressor_pool(X, y=None):
    """Pool for regressors — same categoricals as classifier."""
    from catboost import Pool
    df = pd.DataFrame(X, columns=FEATURE_COLS)
    for col in CAT_FEATURES:
        df[col] = df[col].astype(int).astype(str)
    return Pool(df, label=y, cat_features=CAT_FEATURES)


def stage1_cross_val_predict(
    X_train: np.ndarray,
    targets_train: dict[str, np.ndarray],
    X_val: np.ndarray,
    n_folds: int = 5,
    depth: int = 3,
    iterations: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Train stage-1 regressors with CV, return predicted qualities for train and val.

    Returns:
        train_preds: [N_train, len(STAGE1_TARGETS)]
        val_preds: [N_val, len(STAGE1_TARGETS)]
    """
    n_train = len(X_train)
    n_val = len(X_val)
    n_targets = len(STAGE1_TARGETS)

    train_preds = np.zeros((n_train, n_targets), dtype=np.float32)
    val_preds = np.zeros((n_val, n_targets), dtype=np.float32)

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    for t_idx, target_name in enumerate(STAGE1_TARGETS):
        y_target = targets_train[target_name]
        print(f"  Stage 1: {target_name} (mean={y_target.mean():.4f})", flush=True)

        # Cross-val predict for training data
        fold_val_preds = np.zeros(n_val, dtype=np.float64)

        for fold_i, (tr_idx, te_idx) in enumerate(kf.split(X_train)):
            model = CatBoostRegressor(
                iterations=iterations, depth=depth, learning_rate=0.05,
                loss_function="RMSE", random_seed=42 + fold_i,
                verbose=0, early_stopping_rounds=30,
            )
            # Hold out last 5% of fold-train for early stopping
            n_es = max(500, int(len(tr_idx) * 0.05))
            tr_pool = _to_regressor_pool(X_train[tr_idx[:-n_es]], y_target[tr_idx[:-n_es]])
            es_pool = _to_regressor_pool(X_train[tr_idx[-n_es:]], y_target[tr_idx[-n_es:]])
            model.fit(tr_pool, eval_set=es_pool)

            # OOF predictions for train
            te_pool = _to_regressor_pool(X_train[te_idx])
            train_preds[te_idx, t_idx] = model.predict(te_pool)

            # Accumulate val predictions (average across folds)
            val_pool = _to_regressor_pool(X_val)
            fold_val_preds += model.predict(val_pool)

        val_preds[:, t_idx] = fold_val_preds / n_folds

        # Clip predictions to reasonable range
        if target_name == "pred_woba":
            train_preds[:, t_idx] = np.clip(train_preds[:, t_idx], 0, 2.5)
            val_preds[:, t_idx] = np.clip(val_preds[:, t_idx], 0, 2.5)
        else:
            train_preds[:, t_idx] = np.clip(train_preds[:, t_idx], 0, 1)
            val_preds[:, t_idx] = np.clip(val_preds[:, t_idx], 0, 1)

    return train_preds, val_preds


# ── Extended feature handling ────────────────────────────────────────────────

EXTENDED_COLS = FEATURE_COLS + STAGE1_TARGETS
EXTENDED_CAT = CAT_FEATURES  # stage1 preds are numeric, not categorical


def _to_extended_pool(X_ext, y=None):
    """Pool for the extended feature set (base + stage1 predictions)."""
    from catboost import Pool
    df = pd.DataFrame(X_ext, columns=EXTENDED_COLS)
    for col in EXTENDED_CAT:
        df[col] = df[col].astype(int).astype(str)
    return Pool(df, label=y, cat_features=EXTENDED_CAT)


# ── Game-level diagnostic ────────────────────────────────────────────────────

WOBA_WEIGHTS_13 = np.array([0, 0, 0, 0, 0, 0, 0.69, 0.89, 1.27, 1.62, 2.10, 0, 0])


def game_level_diagnostic(
    model, test_games, val_pa, player_lookup, park_map,
    stage1_models, extended=False,
):
    """xwOBA diagnostic with optional stage-1 quality features."""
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
            X_base = np.array(X_rows, dtype=np.float32)

            if extended and stage1_models:
                # Get stage-1 predictions for these matchup rows
                s1_preds = np.zeros((len(X_base), len(STAGE1_TARGETS)), dtype=np.float32)
                for t_idx, (target_name, models) in enumerate(stage1_models.items()):
                    pool = _to_regressor_pool(X_base)
                    pred = np.mean([m.predict(pool) for m in models], axis=0)
                    s1_preds[:, t_idx] = pred
                X_ext = np.hstack([X_base, s1_preds])
                return model.predict_proba(_to_extended_pool(X_ext))
            else:
                return model.predict_proba(_to_catboost_pool(X_base))

        home_probs = get_probs(home_lineup, away_sp, True)
        away_probs = get_probs(away_lineup, home_sp, False)

        home_xwoba = (home_probs * WOBA_WEIGHTS_13).sum(axis=1).mean()
        away_xwoba = (away_probs * WOBA_WEIGHTS_13).sum(axis=1).mean()
        home_obp = home_probs[:, 6:11].sum(axis=1).mean()
        away_obp = away_probs[:, 6:11].sum(axis=1).mean()
        home_hr = home_probs[:, 10].mean()
        away_hr = away_probs[:, 10].mean()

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
            "elo_prob": elo_prob,
        })

    df = pd.DataFrame(rows)
    y = df["home_win"].values

    return {
        "xwoba_auc": roc_auc_score(y, df["xwoba_diff"].values),
        "obp_auc": roc_auc_score(y, df["obp_diff"].values),
        "hr_auc": roc_auc_score(y, df["hr_diff"].values),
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

    print("Preparing features...", flush=True)
    train_pa = _load_pas_multi(train_seasons)
    train_prep = prepare_game_sequences(train_pa, games)
    X_tr, y_tr = build_feature_matrix_fast(train_prep, bat_sub, pit_sub, park_map)

    player_lookup = PlayerStatsLookup(bat_sub, pit_sub, train_prep)

    val_pa = _load_pas_multi([2024])
    val_prep = prepare_game_sequences(val_pa, games)
    X_val, y_val = build_feature_matrix_fast(val_prep, bat_sub, pit_sub, park_map)

    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()

    # ── Stage 1: Cross-validated quality predictions ──
    print(f"\n{'='*60}")
    print("STAGE 1: Cross-validated player quality predictions")
    print(f"{'='*60}\n")

    targets_train = compute_pa_targets(y_tr)
    t0 = time.time()
    train_s1, val_s1 = stage1_cross_val_predict(
        X_tr, targets_train, X_val,
        n_folds=5, depth=3, iterations=500,
    )
    stage1_time = time.time() - t0
    print(f"\nStage 1 total: {stage1_time:.0f}s", flush=True)

    # Check stage-1 prediction quality
    targets_val = compute_pa_targets(y_val)
    print("\nStage 1 val correlations (predicted vs actual):")
    for t_idx, name in enumerate(STAGE1_TARGETS):
        actual = targets_val[name]
        predicted = val_s1[:, t_idx]
        corr = np.corrcoef(actual, predicted)[0, 1]
        print(f"  {name}: r={corr:.4f}, pred_mean={predicted.mean():.4f}, actual_mean={actual.mean():.4f}")

    # ── Build extended feature matrices ──
    X_tr_ext = np.hstack([X_tr, train_s1])
    X_val_ext = np.hstack([X_val, val_s1])

    # ── Stage 2: Train PA models ──
    print(f"\n{'='*60}")
    print("STAGE 2: 13-class PA model comparison")
    print(f"{'='*60}\n")

    n_es = max(1000, int(len(y_tr) * 0.05))

    # Baseline: original features only
    print("Training baseline (14 features)...", flush=True)
    t0 = time.time()
    model_base = CatBoostClassifier(
        iterations=1000, depth=3, learning_rate=0.05,
        loss_function="MultiClass", classes_count=NUM_OUTCOMES,
        eval_metric="MultiClass", random_seed=42, verbose=0,
        early_stopping_rounds=50,
    )
    model_base.fit(
        _to_catboost_pool(X_tr[:-n_es], y_tr[:-n_es]),
        eval_set=_to_catboost_pool(X_tr[-n_es:], y_tr[-n_es:]),
    )
    base_time = time.time() - t0
    base_iter = getattr(model_base, "best_iteration_", 1000)
    print(f"  {base_iter} iters, {base_time:.0f}s", flush=True)

    # Extended: original + stage-1 predicted qualities
    print("Training extended (14 + 4 quality features)...", flush=True)
    t0 = time.time()
    model_ext = CatBoostClassifier(
        iterations=1000, depth=3, learning_rate=0.05,
        loss_function="MultiClass", classes_count=NUM_OUTCOMES,
        eval_metric="MultiClass", random_seed=42, verbose=0,
        early_stopping_rounds=50,
    )
    model_ext.fit(
        _to_extended_pool(X_tr_ext[:-n_es], y_tr[:-n_es]),
        eval_set=_to_extended_pool(X_tr_ext[-n_es:], y_tr[-n_es:]),
    )
    ext_time = time.time() - t0
    ext_iter = getattr(model_ext, "best_iteration_", 1000)
    print(f"  {ext_iter} iters, {ext_time:.0f}s", flush=True)

    # ── PA-level eval ──
    print("\n── PA-level evaluation ──")
    probs_base = model_base.predict_proba(_to_catboost_pool(X_val))
    probs_ext = model_ext.predict_proba(_to_extended_pool(X_val_ext))
    ll_base = log_loss(y_val, probs_base)
    ll_ext = log_loss(y_val, probs_ext)
    naive = naive_log_loss(y_val)
    print(f"  Baseline:  LL={ll_base:.5f}, lift={(naive-ll_base)/naive*100:.2f}%")
    print(f"  Extended:  LL={ll_ext:.5f}, lift={(naive-ll_ext)/naive*100:.2f}%")

    # ── Game-level diagnostic ──
    # For the diagnostic, we need stage-1 models trained on ALL training data
    # (not cross-val) to predict qualities for new matchup rows
    print("\n── Training stage-1 models on full train for diagnostic ──", flush=True)
    stage1_full_models: dict[str, list] = {}
    for t_idx, target_name in enumerate(STAGE1_TARGETS):
        y_target = targets_train[target_name]
        model_s1 = CatBoostRegressor(
            iterations=500, depth=3, learning_rate=0.05,
            loss_function="RMSE", random_seed=42, verbose=0,
            early_stopping_rounds=30,
        )
        n_es_s1 = max(500, int(len(y_target) * 0.05))
        model_s1.fit(
            _to_regressor_pool(X_tr[:-n_es_s1], y_target[:-n_es_s1]),
            eval_set=_to_regressor_pool(X_tr[-n_es_s1:], y_target[-n_es_s1:]),
        )
        stage1_full_models[target_name] = [model_s1]
    print("  Done.", flush=True)

    print("\n── Game-level xwOBA diagnostic ──")

    print("  Running baseline diagnostic...", flush=True)
    t0 = time.time()
    diag_base = game_level_diagnostic(
        model_base, test_games, val_pa, player_lookup, park_map,
        stage1_models=None, extended=False,
    )
    t_diag_base = time.time() - t0

    print("  Running extended diagnostic...", flush=True)
    t0 = time.time()
    diag_ext = game_level_diagnostic(
        model_ext, test_games, val_pa, player_lookup, park_map,
        stage1_models=stage1_full_models, extended=True,
    )
    t_diag_ext = time.time() - t0

    # ── Results ──
    print(f"\n{'='*60}")
    print("RESULTS: Two-Stage Player Quality Model")
    print(f"{'='*60}")
    print(f"\n{'Metric':<20} {'Baseline':>10} {'Extended':>10} {'Delta':>10}")
    print("-" * 55)
    print(f"{'xwOBA AUC':<20} {diag_base['xwoba_auc']:>10.4f} {diag_ext['xwoba_auc']:>10.4f} "
          f"{diag_ext['xwoba_auc']-diag_base['xwoba_auc']:>+10.4f}")
    print(f"{'OBP AUC':<20} {diag_base['obp_auc']:>10.4f} {diag_ext['obp_auc']:>10.4f} "
          f"{diag_ext['obp_auc']-diag_base['obp_auc']:>+10.4f}")
    print(f"{'HR AUC':<20} {diag_base['hr_auc']:>10.4f} {diag_ext['hr_auc']:>10.4f} "
          f"{diag_ext['hr_auc']-diag_base['hr_auc']:>+10.4f}")
    print(f"{'Elo AUC':<20} {diag_base['elo_auc']:>10.4f} {'-':>10}")
    print(f"{'PA LL lift%':<20} {(naive-ll_base)/naive*100:>9.2f}% {(naive-ll_ext)/naive*100:>9.2f}%")
    print(f"{'Diag time (s)':<20} {t_diag_base:>10.1f} {t_diag_ext:>10.1f}")
    print(f"{'Train time (s)':<20} {base_time:>10.0f} {ext_time:>10.0f}")
    print(f"{'Stage 1 time (s)':<20} {'-':>10} {stage1_time:>10.0f}")
    print(f"{'Games evaluated':<20} {diag_base['n_games']:>10} {diag_ext['n_games']:>10}")

    # Feature importance for extended model
    print(f"\n── Feature importance (extended model, top 10) ──")
    imp = model_ext.get_feature_importance()
    feat_imp = sorted(zip(EXTENDED_COLS, imp), key=lambda x: -x[1])
    for name, importance in feat_imp[:10]:
        marker = " ★" if name in STAGE1_TARGETS else ""
        print(f"  {name:<25} {importance:>6.1f}{marker}")

    delta = diag_ext['xwoba_auc'] - diag_base['xwoba_auc']
    print(f"\nΔxwOBA AUC: {delta:+.4f}")
    if delta > 0:
        print("→ Two-stage quality features IMPROVE game-level prediction")
    else:
        print("→ Two-stage quality features do NOT improve game-level prediction")


if __name__ == "__main__":
    run()
