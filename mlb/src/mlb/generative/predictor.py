"""PA outcome predictors — pluggable components for the generative framework.

Separates the prediction model from the simulation engine.
Any predictor just needs: predict_proba(state_features) -> [N, 13] probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .data import PAOutcome, STATE_DIM, PlayerStatsLookup

NUM_OUTCOMES = 13


# ---------------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------------

class PAPredictor:
    """Base class for PA outcome predictors."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Given feature matrix [N, D], return [N, 13] class probabilities."""
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path: Path) -> "PAPredictor":
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Feature builder — shared across predictors
# ---------------------------------------------------------------------------

# Feature columns in order
# NOTE: runner_on_* intentionally excluded — they create a feedback loop
# in autoregressive simulation. The state machine handles runner-dependent
# outcomes (DP, SF) via sampling. The model focuses on player+situation.
FEATURE_COLS = [
    # State features (from game state)
    "outs_before",          # 0-2, categorical
    "inning",               # 1-13+
    "is_home_batting",      # bool
    "score_diff",           # int, batting team perspective (start of half-inning)
    "batting_order_pos",    # 0-8, categorical
    # Player features
    "batter_id",            # categorical: player ID
    "bat_ewma",             # float, EWMA run value rate
    "bat_hand",             # categorical: L=0, R=1, S=2
    "bat_games",            # int, games played
    "pitcher_id",           # categorical: player ID
    "pit_ewma",             # float
    "pit_hand",             # categorical: L=0, R=1
    "pit_games",            # int
    # Park
    "park_factor",          # float ~1.0
]

CAT_FEATURES = ["outs_before", "batting_order_pos", "batter_id", "bat_hand",
                "pitcher_id", "pit_hand"]
CAT_INDICES = [FEATURE_COLS.index(c) for c in CAT_FEATURES]


def build_feature_matrix(
    pa_df: pd.DataFrame,
    player_lookup: PlayerStatsLookup,
    park_factors: dict[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build feature matrix X and target y from prepared PA DataFrame.

    Returns (X [N, D], y [N]) where y is PAOutcome class index.
    """
    N = len(pa_df)
    D = len(FEATURE_COLS)
    X = np.zeros((N, D), dtype=np.float32)
    y = pa_df["outcome"].values.astype(np.int32)

    park_factors = park_factors or {}

    # Vectorized state features (no runner features — see module docstring)
    is_top = (pa_df["half_inning"] == "top").values
    X[:, 0] = pa_df["outs_before"].values                     # outs_before
    X[:, 1] = np.minimum(pa_df["inning"].values, 13)          # inning
    X[:, 2] = (~is_top).astype(np.float32)                    # is_home_batting

    # Score diff from batting team perspective (start of half-inning)
    home_s = pa_df.get("home_score", pd.Series(0, index=pa_df.index)).values.astype(np.float32)
    away_s = pa_df.get("away_score", pd.Series(0, index=pa_df.index)).values.astype(np.float32)
    X[:, 3] = np.where(is_top, away_s - home_s, home_s - away_s)  # score_diff

    # Player IDs (categorical)
    gids = pa_df["game_id"].values
    bids = pa_df["batter_id"].values
    pids = pa_df["pitcher_id"].values
    X[:, 5] = bids.astype(np.float32)    # batter_id
    X[:, 9] = pids.astype(np.float32)    # pitcher_id

    # Player features — batch lookup
    for i in range(N):
        bat_s = player_lookup.get_batter(int(bids[i]), int(gids[i]))
        pit_s = player_lookup.get_pitcher(int(pids[i]), int(gids[i]))
        X[i, 6] = bat_s[0]     # bat_ewma
        X[i, 8] = bat_s[2] * 6 # bat_games
        X[i, 10] = pit_s[0]    # pit_ewma
        X[i, 12] = pit_s[2] * 6  # pit_games

    # Handedness (vectorized)
    hand_map = {"L": 0.0, "R": 1.0, "S": 2.0}
    if "batter_side" in pa_df.columns:
        X[:, 7] = pa_df["batter_side"].map(hand_map).fillna(1.0).values
    else:
        X[:, 7] = 1.0
    if "pitcher_hand" in pa_df.columns:
        X[:, 11] = pa_df["pitcher_hand"].map(hand_map).fillna(1.0).values
    else:
        X[:, 11] = 1.0

    # Park factor (vectorized)
    X[:, 13] = pa_df["game_id"].map(park_factors).fillna(1.0).values

    # Batting order position
    _fill_batting_order(pa_df, X)

    return X, y


def _hand_code(h) -> float:
    h = str(h).upper().strip()
    if h == "L":
        return 0.0
    if h == "S":
        return 2.0
    return 1.0  # R or default


def _fill_batting_order(pa_df: pd.DataFrame, X: np.ndarray) -> None:
    """Fill batting order position by tracking unique batters per game+half."""
    bo_col = FEATURE_COLS.index("batting_order_pos")
    idx = 0
    for (gid, half), group in pa_df.groupby(["game_id", "half_inning"], sort=False):
        seen = {}
        for _, row in group.iterrows():
            bid = row["batter_id"]
            if bid not in seen:
                seen[bid] = len(seen) % 9
            X[idx, bo_col] = seen[bid]
            idx += 1


def build_feature_row_for_sim(
    outs: int,
    inning: int,
    is_home_batting: bool,
    score_diff: int,
    batting_order_pos: int,
    batter_id: int,
    bat_stats: np.ndarray,
    bat_hand: float,
    pitcher_id: int,
    pit_stats: np.ndarray,
    pit_hand: float,
    park_factor: float,
) -> np.ndarray:
    """Build a single feature row for simulation (no runner features)."""
    x = np.zeros(len(FEATURE_COLS), dtype=np.float32)
    x[0] = outs                    # outs_before (categorical)
    x[1] = min(inning, 13)        # inning
    x[2] = 1.0 if is_home_batting else 0.0  # is_home_batting
    x[3] = score_diff             # score_diff
    x[4] = batting_order_pos      # batting_order_pos (categorical)
    x[5] = batter_id              # batter_id (categorical)
    x[6] = bat_stats[0]           # bat_ewma
    x[7] = bat_hand               # bat_hand (categorical)
    x[8] = bat_stats[2] * 6       # bat_games
    x[9] = pitcher_id             # pitcher_id (categorical)
    x[10] = pit_stats[0]          # pit_ewma
    x[11] = pit_hand              # pit_hand (categorical)
    x[12] = pit_stats[2] * 6      # pit_games
    x[13] = park_factor           # park_factor
    return x


# ---------------------------------------------------------------------------
# CatBoost predictor
# ---------------------------------------------------------------------------

def _to_catboost_pool(X: np.ndarray, y: np.ndarray | None = None):
    """Convert feature matrix to CatBoost Pool with proper categorical handling."""
    from catboost import Pool
    df = pd.DataFrame(X, columns=FEATURE_COLS)
    for col in CAT_FEATURES:
        df[col] = df[col].astype(int).astype(str)
    return Pool(df, label=y, cat_features=CAT_FEATURES)


class CatBoostPredictor(PAPredictor):
    """CatBoost multiclass classifier for PA outcomes.

    Handles categoricals natively, fast to train, strong on tabular data.
    """

    def __init__(self, model=None, iterations: int = 500, depth: int = 5,
                 lr: float = 0.05):
        self.model = model
        self.iterations = iterations
        self.depth = depth
        self.lr = lr

    def train(self, X: np.ndarray, y: np.ndarray,
              X_val: np.ndarray | None = None, y_val: np.ndarray | None = None,
              verbose: int = 50) -> dict:
        """Train the CatBoost model."""
        from catboost import CatBoostClassifier, Pool

        # CatBoost needs int columns for categoricals
        train_pool = _to_catboost_pool(X, y)
        eval_pool = _to_catboost_pool(X_val, y_val) if X_val is not None else None

        self.model = CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.lr,
            loss_function="MultiClass",
            classes_count=NUM_OUTCOMES,
            # No class weights — let the model learn true base rates
            eval_metric="MultiClass",
            random_seed=42,
            verbose=verbose,
            early_stopping_rounds=50 if eval_pool else None,
        )
        self.model.fit(train_pool, eval_set=eval_pool)

        return {
            "best_iteration": self.model.best_iteration_ if hasattr(self.model, "best_iteration_") else self.iterations,
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return [N, 13] class probabilities."""
        return self.model.predict_proba(_to_catboost_pool(X))

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path / "catboost_pa.cbm"))
        with open(path / "meta.json", "w") as f:
            json.dump({
                "type": "catboost",
                "iterations": self.iterations,
                "depth": self.depth,
                "lr": self.lr,
            }, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "CatBoostPredictor":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier()
        model.load_model(str(path / "catboost_pa.cbm"))
        pred = cls(model=model)
        return pred
