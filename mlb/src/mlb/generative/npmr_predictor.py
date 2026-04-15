"""NPMR adapter for the generative game simulator.

Maps the 9-class NPMR output (K, G, F, BB, HBP, 1B, 2B, 3B, HR) to the
13-class PAOutcome space used by the simulator's runner advancement state
machine: STRIKEOUT, GROUNDOUT, FLYOUT, DOUBLE_PLAY, SAC_FLY, SAC_BUNT,
WALK, SINGLE, DOUBLE, TRIPLE, HOME_RUN, FIELDERS_CHOICE, OTHER.

Sub-categories (DP, SF, SB, FC) are allocated as proportional splits of
the parent NPMR category, estimated from historical MLB base rates.
"""
from __future__ import annotations

import numpy as np
from scipy.special import softmax

from ..npmr import NPMR, OUTCOME_CATEGORIES
from .predictor import PAPredictor, FEATURE_COLS, NUM_OUTCOMES
from .data import PAOutcome


# ── Historical split rates (estimated from MLB 2019-2024 averages) ─────
# These split parent NPMR categories into simulator sub-categories.
# Source: proportion of sub-category within parent category.

# Groundout (NPMR "G") splits into: GROUNDOUT, DOUBLE_PLAY, SAC_BUNT, FIELDERS_CHOICE
# Approximate rates within all ground-ball outs:
_GROUNDOUT_DP_RATE = 0.09       # ~9% of groundouts are GIDP
_GROUNDOUT_SAC_BUNT_RATE = 0.013  # ~1.3% are sac bunts
_GROUNDOUT_FC_RATE = 0.015       # ~1.5% are fielder's choice
_GROUNDOUT_PURE_RATE = 1.0 - _GROUNDOUT_DP_RATE - _GROUNDOUT_SAC_BUNT_RATE - _GROUNDOUT_FC_RATE

# Flyout (NPMR "F") splits into: FLYOUT, SAC_FLY
_FLYOUT_SF_RATE = 0.03          # ~3% of flyouts are sac flies
_FLYOUT_PURE_RATE = 1.0 - _FLYOUT_SF_RATE

# Walk (NPMR "BB") absorbs HBP — in the simulator, WALK covers BB+HBP+CI


class NPMRPredictor(PAPredictor):
    """Adapter: plugs NPMR into the game simulator's PAPredictor interface.

    The simulator calls predict_proba(X) where X is [N, 14] with CatBoost
    feature columns. We extract batter_id (col 5), pitcher_id (col 9),
    bat_hand (col 7), pit_hand (col 11), is_home_batting (col 2) to
    query the NPMR model, then split the 9-class output into 13 classes.
    """

    # Column indices in the simulator's feature matrix
    _COL_IS_HOME = FEATURE_COLS.index("is_home_batting")
    _COL_BATTER_ID = FEATURE_COLS.index("batter_id")
    _COL_BAT_HAND = FEATURE_COLS.index("bat_hand")
    _COL_PITCHER_ID = FEATURE_COLS.index("pitcher_id")
    _COL_PIT_HAND = FEATURE_COLS.index("pit_hand")

    def __init__(self, model: NPMR, venue: str = "average"):
        self.model = model
        self.venue = venue

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Convert NPMR 9-class predictions to 13-class simulator space."""
        n = X.shape[0]

        # Extract features from the simulator's feature matrix
        batter_ids = X[:, self._COL_BATTER_ID].astype(int)
        pitcher_ids = X[:, self._COL_PITCHER_ID].astype(int)
        is_home = X[:, self._COL_IS_HOME].astype(float)
        bat_hand = X[:, self._COL_BAT_HAND].astype(int)
        pit_hand = X[:, self._COL_PIT_HAND].astype(int)

        # Opposite hand indicator
        is_opp = (bat_hand != pit_hand).astype(float)

        # Query NPMR: [N, 9] probabilities over (K, G, F, BB, HBP, 1B, 2B, 3B, HR)
        venues = np.array([self.venue] * n)
        probs_9 = self.model.predict_proba(
            batter_ids, pitcher_ids, venues, is_home, is_opp,
        )

        # ── Map 9 classes → 13 classes ──
        probs_13 = np.zeros((n, NUM_OUTCOMES), dtype=np.float64)

        # K → STRIKEOUT (0)
        probs_13[:, PAOutcome.STRIKEOUT] = probs_9[:, 0]

        # G → GROUNDOUT + DOUBLE_PLAY + SAC_BUNT + FIELDERS_CHOICE
        g = probs_9[:, 1]
        probs_13[:, PAOutcome.GROUNDOUT] = g * _GROUNDOUT_PURE_RATE
        probs_13[:, PAOutcome.DOUBLE_PLAY] = g * _GROUNDOUT_DP_RATE
        probs_13[:, PAOutcome.SAC_BUNT] = g * _GROUNDOUT_SAC_BUNT_RATE
        probs_13[:, PAOutcome.FIELDERS_CHOICE] = g * _GROUNDOUT_FC_RATE

        # F → FLYOUT + SAC_FLY
        f = probs_9[:, 2]
        probs_13[:, PAOutcome.FLYOUT] = f * _FLYOUT_PURE_RATE
        probs_13[:, PAOutcome.SAC_FLY] = f * _FLYOUT_SF_RATE

        # BB + HBP → WALK (simulator's WALK covers all)
        probs_13[:, PAOutcome.WALK] = probs_9[:, 3] + probs_9[:, 4]

        # Hits map directly
        probs_13[:, PAOutcome.SINGLE] = probs_9[:, 5]
        probs_13[:, PAOutcome.DOUBLE] = probs_9[:, 6]
        probs_13[:, PAOutcome.TRIPLE] = probs_9[:, 7]
        probs_13[:, PAOutcome.HOME_RUN] = probs_9[:, 8]

        # OTHER (triple play) ~ 0
        probs_13[:, PAOutcome.OTHER] = 0.0

        # Ensure normalisation
        row_sums = probs_13.sum(axis=1, keepdims=True)
        probs_13 /= row_sums

        return probs_13.astype(np.float32)
