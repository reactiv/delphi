"""Check how well stage-1 predicted qualities predict game outcomes directly.

For each game: compute stage-1 predicted woba/hr/xbh/k for each batter
in lineup vs opposing SP, aggregate to team differentials, measure AUC.

This tells us whether the player quality embeddings carry game-level
signal independent of the 13-class PA model.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import roc_auc_score

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.generative.data import (
    PAOutcome, PlayerStatsLookup, prepare_game_sequences,
    extract_lineup, extract_starting_pitcher,
)
from src.mlb.generative.predictor import (
    FEATURE_COLS, CAT_FEATURES, build_feature_row_for_sim,
)
from catboost_ablation import build_feature_matrix_fast, _load_pas_multi, _load_ratings

WOBA_MAP = {
    PAOutcome.WALK: 0.69, PAOutcome.SINGLE: 0.89,
    PAOutcome.DOUBLE: 1.27, PAOutcome.TRIPLE: 1.62,
    PAOutcome.HOME_RUN: 2.10,
}

STAGE1_TARGETS = {
    "pred_woba": lambda y: np.array([WOBA_MAP.get(PAOutcome(c), 0.0) for c in y], dtype=np.float32),
    "pred_hr": lambda y: (y == PAOutcome.HOME_RUN).astype(np.float32),
    "pred_xbh": lambda y: np.isin(y, [PAOutcome.DOUBLE, PAOutcome.TRIPLE, PAOutcome.HOME_RUN]).astype(np.float32),
    "pred_k": lambda y: (y == PAOutcome.STRIKEOUT).astype(np.float32),
    "pred_obp": lambda y: np.isin(y, [PAOutcome.WALK, PAOutcome.SINGLE, PAOutcome.DOUBLE, PAOutcome.TRIPLE, PAOutcome.HOME_RUN]).astype(np.float32),
}


def _to_pool(X, y=None):
    from catboost import Pool
    df = pd.DataFrame(X, columns=FEATURE_COLS)
    for col in CAT_FEATURES:
        df[col] = df[col].astype(int).astype(str)
    return Pool(df, label=y, cat_features=CAT_FEATURES)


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
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()

    # Train stage-1 models on full training data
    print(f"\nTraining {len(STAGE1_TARGETS)} stage-1 regressors...", flush=True)
    models = {}
    n_es = max(500, int(len(y_tr) * 0.05))
    for name, target_fn in STAGE1_TARGETS.items():
        y_target = target_fn(y_tr)
        model = CatBoostRegressor(
            iterations=500, depth=3, learning_rate=0.05,
            loss_function="RMSE", random_seed=42, verbose=0,
            early_stopping_rounds=30,
        )
        model.fit(
            _to_pool(X_tr[:-n_es], y_target[:-n_es]),
            eval_set=_to_pool(X_tr[-n_es:], y_target[-n_es:]),
        )
        best = getattr(model, "best_iteration_", 500)
        print(f"  {name}: {best} iters, target_mean={y_target.mean():.4f}", flush=True)
        models[name] = model

    # Game-level diagnostic: use stage-1 predictions directly
    print(f"\nRunning game-level diagnostic ({len(test_games)} games)...", flush=True)
    t0 = time.time()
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

        def get_quality(lineup, sp, is_home):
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
            X = np.array(X_rows, dtype=np.float32)
            pool = _to_pool(X)
            return {name: model.predict(pool).mean() for name, model in models.items()}

        home_q = get_quality(home_lineup, away_sp, True)
        away_q = get_quality(away_lineup, home_sp, False)

        elo_prob = 1.0 / (1.0 + 10 ** (
            -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
              + config.ELO_HOME_ADV) / 400
        )) if "elo_home" in row.index else 0.5

        r = {"game_id": gid, "home_win": int(row["home_win"]), "elo_prob": elo_prob}
        for name in STAGE1_TARGETS:
            r[f"{name}_diff"] = home_q[name] - away_q[name]
        # Composite: wOBA-weighted quality
        r["composite_diff"] = r["pred_woba_diff"]
        rows.append(r)

    elapsed = time.time() - t0
    df = pd.DataFrame(rows)
    y = df["home_win"].values
    print(f"  {len(df)} games, {elapsed:.1f}s\n", flush=True)

    # AUC for each quality signal
    print(f"{'='*60}")
    print("STAGE-1 QUALITY PREDICTIONS AS DIRECT GAME PREDICTORS")
    print(f"{'='*60}\n")
    print(f"{'Signal':<25} {'AUC':>8} {'ΔAUC vs Elo':>12}")
    print("-" * 48)

    elo_auc = roc_auc_score(y, df["elo_prob"].values)
    print(f"{'Elo (reference)':<25} {elo_auc:>8.4f} {'—':>12}")

    for name in STAGE1_TARGETS:
        col = f"{name}_diff"
        auc = roc_auc_score(y, df[col].values)
        delta = auc - elo_auc
        print(f"{name + '_diff':<25} {auc:>8.4f} {delta:>+12.4f}")

    # Correlation between quality signals
    print(f"\n── Correlations between quality differentials ──")
    qual_cols = [f"{n}_diff" for n in STAGE1_TARGETS]
    corr = df[qual_cols + ["elo_prob"]].corr()
    print(corr.round(3).to_string())

    # How much do quality signals add to Elo? (simple logistic blend)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    print(f"\n── Logistic regression: Elo + quality signals → P(home_win) ──")
    scaler = StandardScaler()

    combos = [
        ("Elo only", ["elo_prob"]),
        ("pred_woba_diff only", ["pred_woba_diff"]),
        ("pred_obp_diff only", ["pred_obp_diff"]),
        ("pred_k_diff only", ["pred_k_diff"]),
        ("Elo + pred_woba_diff", ["elo_prob", "pred_woba_diff"]),
        ("Elo + pred_obp_diff", ["elo_prob", "pred_obp_diff"]),
        ("Elo + all quality", ["elo_prob"] + qual_cols),
        ("All quality (no Elo)", qual_cols),
    ]

    print(f"\n{'Combo':<30} {'AUC':>8} {'ΔAUC vs Elo':>12}")
    print("-" * 53)
    for label, cols in combos:
        X_lr = scaler.fit_transform(df[cols].values)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        lr.fit(X_lr, y)
        prob = lr.predict_proba(X_lr)[:, 1]
        auc = roc_auc_score(y, prob)
        delta = auc - elo_auc
        print(f"{label:<30} {auc:>8.4f} {delta:>+12.4f}")


if __name__ == "__main__":
    run()
