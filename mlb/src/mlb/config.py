"""Configuration for MLB prediction pipeline."""
from pathlib import Path
import os

# ── Paths ──
# src/mlb/config.py → project root is two levels up
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PARSED_DIR = DATA_DIR / "parsed"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = PROJECT_ROOT / "models"

# ── API ──
BDL_BASE_URL = "https://api.balldontlie.io/mlb/v1"
BDL_API_KEY = os.environ.get("BDL_API_KEY", "5a419431-e595-4cbb-9eba-6b906f5f9259")
BDL_RATE_LIMIT = 600  # requests per minute (GOAT tier)
BDL_PER_PAGE = 100    # max per page

# ── Seasons ──
# MLB season years (2019 = 2019 season). 2020 is 60-game COVID season.
SEASONS = list(range(2014, 2027))  # 2014–2026
TEST_SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]

def season_label(year: int) -> str:
    return str(year)

# ── Run Expectancy Model ──
RE_ITERATIONS = 500
RE_DEPTH = 5
RE_LR = 0.05

# State features for run expectancy model
RE_STATE_FEATURES = [
    # Base-out state (core RE24)
    "runner_on_first", "runner_on_second", "runner_on_third",
    "outs",
    # Game context
    "inning", "is_top", "score_diff", "is_home_batting",
    # Plate appearance context
    "batter_side",       # L=0, R=1, S=2
    "pitcher_hand",      # L=0, R=1
    "pitcher_pitch_count",
    "game_pitch_count",
    # Prior PA context (lag features)
    "prev_pa_result",
    "prev_pa_runs_scored",
]
RE_CAT_FEATURES = ["batter_side", "pitcher_hand", "prev_pa_result"]

# ── Player Ratings ──
EWMA_HALFLIFE_BATTER = 50    # plate appearances (~25 games)
EWMA_HALFLIFE_SP = 5         # starts
EWMA_HALFLIFE_RP = 15        # appearances
ROSTER_LOOKBACK = 10         # games for projected roster

# ── Elo ──
# Tuned 538-style Elo (validated on 2021-2025, see ELO_538_BASELINE.md)
ELO_K = 6.0           # Update speed (tuned: higher than 538's 4.25, +0.0014 AUC)
ELO_HOME_ADV = 20.0   # Home advantage in Elo points (538 value, insensitive 20-28)
ELO_MEAN_REVERT = 0.8 # Season carry-over: retain 80% of deviation from 1500 (tuned)

# SP rolling Game Score parameters
ELO_RGS_COEFF = 3.5      # Elo pts per rGS unit above team avg (re-tuned for K=6)
ELO_RGS_ALPHA = 0.15     # EWMA decay for pitcher rolling game score
ELO_RGS_TEAM_ALPHA = 0.08  # EWMA decay for team rolling game score
ELO_RGS_DEFAULT = 45.0   # Default rGS for unknown pitchers (below average)
ELO_RGS_SEASON_REGRESS = 0.4  # Regress pitcher/team rGS 40% toward 50 between seasons

# Bullpen overlay parameters
ELO_BP_QUALITY_COEFF = 0.75   # Elo pts per bullpen rGS unit above 50
ELO_BP_QUALITY_ALPHA = 0.06   # EWMA decay for team bullpen quality
ELO_BP_FATIGUE_COEFF = -0.7   # Elo pts per reliever out in last 3 days (negative = hurts)

# Ensemble weights (market + Elo, see scripts/ensemble_experiment.py)
ENSEMBLE_MARKET_WEIGHT = 0.65  # Sportsbook closing odds weight
ENSEMBLE_ELO_WEIGHT = 0.35    # 538 Elo probability weight

# ── Generative Model ──
GENERATIVE_DIR = MODELS_DIR / "generative"

# ── Game Prediction ──
TARGET = "home_win"

# ── Play types for credit assignment ──
# Plate appearance results that represent batting outcomes
BATTING_OUTCOMES = {
    "single", "double", "triple", "home_run", "homerun",
    "walk", "hit_by_pitch", "intentional_walk",
    "strikeout", "strikeout_looking", "strikeout_swinging",
    "groundout", "flyout", "lineout", "pop_out", "forceout",
    "fielders_choice", "double_play", "triple_play",
    "grounded_into_double_play", "sacrifice_fly", "sacrifice_bunt",
    "field_error", "bunt_groundout", "bunt_pop_out",
    "catcher_interf",
}
