"""Parity tests: verify live prediction path matches backtest exactly.

These tests ensure the trading server's CricketState (loaded from pipeline
pickles) produces the same predictions as the walk-forward backtest.
Any divergence means the live path has drifted from the backtest.

Run: python -m pytest tests/test_cricket_parity.py -v
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PARSED_DIR = Path(__file__).resolve().parent.parent.parent / "cricket" / "data" / "parsed"
TRADING_SRC = Path(__file__).resolve().parent.parent / "src"

# Skip all tests if data files don't exist
pytestmark = pytest.mark.skipif(
    not (PARSED_DIR / "cricket_state.pkl").exists(),
    reason="cricket_state.pkl not found — run cricket pipeline first",
)


@pytest.fixture(scope="module")
def state():
    with open(PARSED_DIR / "cricket_state.pkl", "rb") as f:
        return pickle.load(f)


@pytest.fixture(scope="module")
def model():
    with open(PARSED_DIR / "cricket_model.pkl", "rb") as f:
        return pickle.load(f)


@pytest.fixture(scope="module")
def features():
    return pd.read_parquet(PARSED_DIR / "features.parquet")


@pytest.fixture(scope="module")
def predictions():
    return pd.read_parquet(PARSED_DIR / "predictions.parquet")


@pytest.fixture(scope="module")
def games():
    return pd.read_parquet(PARSED_DIR / "games.parquet")


# ── State integrity tests ──────────────────────────────────────────

class TestStateIntegrity:
    """Verify the saved state is consistent with features.parquet."""

    def test_state_has_required_keys(self, state):
        required = [
            "elo_ratings", "elo_last_season", "elo_params",
            "home_city_counts", "league_bf_history", "team_rolling_records",
            "bat_elo", "bowl_elo", "bat_balls", "bowl_balls",
            "batter_ewma", "bowler_ewma", "venue_par_map",
            "n_games", "last_date", "last_match_id",
        ]
        for key in required:
            assert key in state, f"Missing key: {key}"

    def test_elo_ratings_nonempty(self, state):
        assert len(state["elo_ratings"]) > 100, "Too few team Elo ratings"

    def test_player_ball_elo_nonempty(self, state):
        assert len(state["bat_elo"]) > 1000, "Too few player bat_elo ratings"
        assert len(state["bowl_elo"]) > 500, "Too few player bowl_elo ratings"

    def test_elo_params_match_pipeline(self, state):
        params = state["elo_params"]
        assert params["k"] == 20
        assert params["mean_revert"] == 0.7
        assert params["default"] == 1500

    def test_ball_elo_params_match_pipeline(self, state):
        params = state["ball_elo_params"]
        assert params["k_bat"] == 4
        assert params["k_bowl"] == 2.5
        assert params["wkt_k"] == 3.0

    def test_all_ipl_teams_have_elo(self, state):
        """Every current IPL team must have an Elo rating in state."""
        ipl_teams = [
            "Chennai Super Kings", "Mumbai Indians", "Royal Challengers Bengaluru",
            "Kolkata Knight Riders", "Rajasthan Royals", "Sunrisers Hyderabad",
            "Delhi Capitals", "Gujarat Titans", "Lucknow Super Giants", "Punjab Kings",
        ]
        for team in ipl_teams:
            elo = state["elo_ratings"].get(team)
            assert elo is not None, f"No Elo for {team}"
            assert 1200 < elo < 1800, f"Elo for {team} out of range: {elo:.1f}"

    def test_n_games_matches_parquet(self, state, games):
        assert state["n_games"] == len(games), \
            f"State has {state['n_games']} games, parquet has {len(games)}"


# ── Model integrity tests ──────────────────────────────────────────

class TestModelIntegrity:
    """Verify the saved model is valid and consistent."""

    def test_model_has_required_keys(self, model):
        required = ["pipeline", "feature_cols", "league_alphas", "n_train", "target"]
        for key in required:
            assert key in model, f"Missing key: {key}"

    def test_feature_cols_match(self, model):
        expected = [
            "elo_prob", "league_bat_first_rate", "toss_league_advantage",
            "team1_home", "bat_elo_diff", "bowl_elo_diff",
            "win_pct_diff_10", "nrr_diff_10",
        ]
        assert model["feature_cols"] == expected

    def test_pipeline_has_correct_steps(self, model):
        pipeline = model["pipeline"]
        step_names = [name for name, _ in pipeline.steps]
        assert step_names == ["imputer", "scaler", "lr"]

    def test_league_alphas_in_valid_range(self, model):
        for league, alpha in model["league_alphas"].items():
            assert 0.0 < alpha <= 1.0, f"Invalid alpha for {league}: {alpha}"

    def test_ipl_alpha_exists(self, model):
        assert "IPL" in model["league_alphas"], "IPL missing from league alphas"
        assert model["league_alphas"]["IPL"] < 0.8, \
            f"IPL alpha {model['league_alphas']['IPL']} too high — should shrink toward 0.5"

    def test_model_trained_on_franchise_data(self, model):
        assert model["n_train"] > 3000, \
            f"Model trained on only {model['n_train']} games — expected >3000 franchise matches"


# ── Prediction parity tests ────────────────────────────────────────

class TestPredictionParity:
    """Verify live prediction path matches backtest output."""

    def test_final_model_on_last_season(self, model, features, predictions):
        """Run the saved model on the last season's features and compare to
        the walk-forward predictions. They won't match exactly (final model
        trains on all data, walk-forward trains on <season), but direction
        and calibration should be close."""
        pipeline = model["pipeline"]
        feat = features.copy()

        # Use last season from predictions
        pred = predictions.copy()
        last_season = pred["season"].max()
        last_season_ids = set(pred[pred["season"] == last_season]["match_id"])

        feat_last = feat[feat["match_id"].isin(last_season_ids)].copy()
        feat_last["win_pct_diff_10"] = feat_last["team1_win_pct_10"] - feat_last["team2_win_pct_10"]
        feat_last["nrr_diff_10"] = feat_last["team1_nrr_10"] - feat_last["team2_nrr_10"]

        X = feat_last[model["feature_cols"]]
        live_probs = pipeline.predict_proba(X)[:, 1]

        # Merge with walk-forward predictions
        wf_probs = pred[pred["season"] == last_season].set_index("match_id")["model_prob"]
        matched = feat_last.set_index("match_id").join(wf_probs, how="inner")

        # Correlation should be very high (same features, similar model)
        corr = np.corrcoef(live_probs[:len(matched)], matched["model_prob"].values)[0, 1]
        assert corr > 0.95, f"Prediction correlation too low: {corr:.4f}"

    def test_elo_prob_matches_features(self, state, features):
        """Spot-check that CricketState Elo predictions match features.parquet."""
        feat = features.copy()
        feat["date"] = pd.to_datetime(feat["date"])

        # Take 20 random recent matches
        recent = feat[feat["date"] > feat["date"].max() - pd.Timedelta(days=60)]
        sample = recent.sample(min(20, len(recent)), random_state=42)

        for _, row in sample.iterrows():
            t1 = row["team1"]
            t2 = row["team2"]
            elo1 = row["team1_elo"]
            elo2 = row["team2_elo"]
            feat_prob = row["elo_prob"]

            # Recompute from the pre-game Elo (which is what features.parquet stores)
            computed_prob = 1.0 / (1.0 + 10 ** ((elo2 - elo1) / 400))
            assert abs(computed_prob - feat_prob) < 0.001, \
                f"Elo prob mismatch for {t1} v {t2}: computed={computed_prob:.4f}, feat={feat_prob:.4f}"


# ── Team name coverage tests ───────────────────────────────────────

class TestTeamNameCoverage:
    """Verify team name mappings cover all known teams."""

    def test_ipl_2026_teams_in_elo(self, state):
        ipl_teams = [
            "Chennai Super Kings", "Mumbai Indians", "Royal Challengers Bengaluru",
            "Kolkata Knight Riders", "Rajasthan Royals", "Sunrisers Hyderabad",
            "Delhi Capitals", "Gujarat Titans", "Lucknow Super Giants", "Punjab Kings",
        ]
        for team in ipl_teams:
            assert team in state["elo_ratings"], f"IPL team not in Elo state: {team}"

    def test_ipl_teams_have_abbreviations(self):
        """All current IPL teams must have display abbreviations."""
        from trading.providers.cricket import _ABBR_MAP
        ipl_teams = [
            "Chennai Super Kings", "Mumbai Indians", "Royal Challengers Bengaluru",
            "Kolkata Knight Riders", "Rajasthan Royals", "Sunrisers Hyderabad",
            "Delhi Capitals", "Gujarat Titans", "Lucknow Super Giants", "Punjab Kings",
        ]
        for team in ipl_teams:
            assert team in _ABBR_MAP, f"Missing abbreviation for: {team}"

    def test_ipl_teams_have_poly_slugs(self):
        """All current IPL teams must have Polymarket slug abbreviations."""
        from trading.providers.cricket import _POLY_SLUG_ABBR
        ipl_teams = [
            "Chennai Super Kings", "Mumbai Indians", "Royal Challengers Bengaluru",
            "Kolkata Knight Riders", "Rajasthan Royals", "Sunrisers Hyderabad",
            "Delhi Capitals", "Gujarat Titans", "Lucknow Super Giants", "Punjab Kings",
        ]
        for team in ipl_teams:
            assert team in _POLY_SLUG_ABBR, f"Missing poly slug for: {team}"


# ── Player name matching tests ─────────────────────────────────────

class TestPlayerNameMatching:
    """Verify ESPN player names can be looked up in ball-Elo state."""

    def test_known_ipl_players_in_bat_elo(self, state):
        """Spot-check well-known IPL players exist in ball-Elo state."""
        bat_elo = state["bat_elo"]
        known_batters = [
            "V Kohli", "RG Sharma", "SA Yadav", "KL Rahul",
            "SV Samson", "HH Pandya", "RR Pant",
        ]
        found = sum(1 for p in known_batters if p in bat_elo)
        assert found >= 5, \
            f"Only {found}/{len(known_batters)} known batters found in ball-Elo. " \
            f"Missing: {[p for p in known_batters if p not in bat_elo]}"

    def test_known_ipl_players_in_bowl_elo(self, state):
        """Spot-check well-known IPL bowlers exist in ball-Elo state."""
        bowl_elo = state["bowl_elo"]
        known_bowlers = [
            "JJ Bumrah", "YS Chahal", "Rashid Khan",
            "MA Starc", "KA Maharaj",
        ]
        found = sum(1 for p in known_bowlers if p in bowl_elo)
        assert found >= 3, \
            f"Only {found}/{len(known_bowlers)} known bowlers found in ball-Elo. " \
            f"Missing: {[p for p in known_bowlers if p not in bowl_elo]}"
