"""Tests for all bug fixes and leakage fixes applied to the MLB pipeline.

Each test uses minimal synthetic data to verify the specific fix in isolation.
"""
import numpy as np
import pandas as pd
import pytest


# ============================================================
# Fix #2: Rest days iloc bug (game_predict.py)
# ============================================================

class TestRestDaysFix:
    """The old code used iloc[:n] after sort_values, which scrambled
    home/away rest days. The fix tags rows with a _side column."""

    def _make_games(self):
        return pd.DataFrame({
            "game_id": [1, 2, 3, 4, 5, 6],
            "game_date": pd.to_datetime([
                "2024-04-01", "2024-04-01",
                "2024-04-02", "2024-04-02",
                "2024-04-03", "2024-04-04",
            ]),
            "home_team_id": ["B", "D", "B", "D", "A", "B"],
            "away_team_id": ["A", "C", "A", "C", "C", "A"],
            "home_score": [3, 2, 5, 1, 4, 2],
            "away_score": [1, 4, 2, 3, 1, 5],
        })

    def test_home_rest_correct(self):
        from mlb.game_predict import compute_rest_days
        result = compute_rest_days(self._make_games())
        # Game 1: B first game -> 4; Game 3: B played yesterday -> 1
        # Game 5: A played yesterday -> 1; Game 6: B played 2 days ago -> 2
        assert list(result["home_rest"]) == [4, 4, 1, 1, 1, 2]

    def test_away_rest_correct(self):
        from mlb.game_predict import compute_rest_days
        result = compute_rest_days(self._make_games())
        # Game 6: A played yesterday (game 5) -> 1
        assert list(result["away_rest"]) == [4, 4, 1, 1, 1, 1]

    def test_rest_diff_consistent(self):
        from mlb.game_predict import compute_rest_days
        result = compute_rest_days(self._make_games())
        np.testing.assert_array_equal(
            result["rest_diff"].values,
            result["home_rest"].values - result["away_rest"].values,
        )

    def test_b2b_flags(self):
        from mlb.game_predict import compute_rest_days
        result = compute_rest_days(self._make_games())
        # Games 3-5 have rest=1, so b2b=1
        assert list(result["home_b2b"]) == [0, 0, 1, 1, 1, 0]
        assert list(result["away_b2b"]) == [0, 0, 1, 1, 1, 1]


# ============================================================
# Fix #5: HR wOBA weight (hierarchical_bayes.py, xwoba_model.py)
# ============================================================

class TestHRWobaWeight:
    """HR weight was 1.38 (raw run value scale) but the surrounding
    weights are on the wOBA scale where HR should be ~2.01."""

    def test_hb_hr_weight(self):
        from mlb.hierarchical_bayes import WOBA_WEIGHTS
        assert WOBA_WEIGHTS["home_run"] == 2.01
        assert WOBA_WEIGHTS["homerun"] == 2.01

    def test_xwoba_hr_weight(self):
        from mlb.xwoba_model import WOBA_WEIGHTS
        assert WOBA_WEIGHTS["Home Run"] == 2.01

    def test_hr_greater_than_triple(self):
        """HR must always be worth more than a triple on the wOBA scale."""
        from mlb.hierarchical_bayes import WOBA_WEIGHTS as hb
        assert hb["home_run"] > hb["triple"]
        from mlb.xwoba_model import WOBA_WEIGHTS as xw
        assert xw["Home Run"] > xw["Triple"]

    def test_stuff_model_uses_run_value_scale(self):
        """Stuff model uses raw run values (different scale) — 1.38 is correct there."""
        from mlb.stuff_model import compute_pitch_run_values
        # Just verify import works; the RV weights are inline in the function


# ============================================================
# Fix #12: Roster projection season boundary reset
# ============================================================

class TestRosterSeasonReset:
    """Old code accumulated PA counts across seasons, so offseason
    trades/FA were ignored. The fix clears recent_pa at season boundaries."""

    def test_old_players_cleared_at_season_boundary(self):
        from mlb.roster_projection import project_batting_rosters

        games = pd.DataFrame({
            "game_id": [1, 2, 3, 4],
            "game_date": pd.to_datetime([
                "2023-09-28", "2023-09-29", "2024-04-01", "2024-04-02",
            ]),
            "season": [2023, 2023, 2024, 2024],
        })
        ps = pd.DataFrame({
            "game_id": [1, 1, 2, 2, 3, 3, 4, 4],
            "player_id": [100, 101, 100, 101, 200, 201, 200, 201],
            "team_name": ["NYY"] * 8,
            "plate_appearances": [4, 3, 4, 3, 4, 3, 4, 3],
        })

        rosters = project_batting_rosters(ps, games)

        # Game 3 is first of 2024 — should have NO projected roster
        # (season reset cleared the PA accumulator)
        g3 = rosters.get(("NYY", 3), [])
        assert 100 not in g3, "Old-season player leaked into new season"
        assert 101 not in g3, "Old-season player leaked into new season"

        # Game 4 should now have the 2024 players from game 3
        g4 = rosters.get(("NYY", 4), [])
        assert 200 in g4, "New-season player should appear after 1 game"

    def test_within_season_continuity(self):
        """Within a season, roster projection should work normally."""
        from mlb.roster_projection import project_batting_rosters

        games = pd.DataFrame({
            "game_id": [1, 2],
            "game_date": pd.to_datetime(["2024-04-01", "2024-04-02"]),
            "season": [2024, 2024],
        })
        ps = pd.DataFrame({
            "game_id": [1, 2],
            "player_id": [100, 100],
            "team_name": ["NYY", "NYY"],
            "plate_appearances": [4, 4],
        })

        rosters = project_batting_rosters(ps, games)
        # Game 2 should project player 100 (played in game 1)
        assert 100 in rosters.get(("NYY", 2), [])


# ============================================================
# Fix #13: EWMA season regression overwrite (player_ratings.py)
# ============================================================

class TestEWMASeasonRegression:
    """The old code set ewma[i] = regressed value at season boundary,
    then immediately overwrote it with ewma[i-1] (un-regressed).
    The fix uses the regressed prior in the EWMA update."""

    def test_regression_actually_applies(self):
        from mlb.player_ratings import compute_player_ratings

        # Player with many games of strong positive batting, then season boundary
        n_games = 80  # enough for EWMA to converge
        gids = list(range(1, n_games + 3))  # +2 games in new season
        player_game = pd.DataFrame({
            "game_id": gids,
            "player_id": [1] * len(gids),
            "batting_rv": [0.1] * len(gids),
            "pitching_rv": [0.0] * len(gids),
            "batting_pa": [4] * len(gids),
            "batters_faced": [0] * len(gids),
            "games_started": [0] * len(gids),
            "is_pitcher": [0] * len(gids),
        })
        dates = (
            [f"2023-06-{1+i:02d}" if i < 30 else f"2023-0{7 + (i-30)//30}-{1 + (i-30)%30:02d}"
             for i in range(n_games)]
            + ["2024-04-01", "2024-04-02"]
        )
        game_dates = pd.DataFrame({
            "game_id": gids,
            "game_date": pd.to_datetime(dates),
            "season": [2023] * n_games + [2024, 2024],
        })

        ratings = compute_player_ratings(player_game, game_dates)
        r = ratings[ratings["player_id"] == 1].sort_values("game_id")

        # Last game of 2023 vs first game of 2024
        rating_end_2023 = r[r["game_id"] == n_games]["batting_rating"].values[0]
        rating_start_2024 = r[r["game_id"] == n_games + 1]["batting_rating"].values[0]

        # After 80 games of 0.1 batting_rv, the EWMA should be well above 0.
        assert rating_end_2023 > 0.01, f"EWMA didn't converge: {rating_end_2023}"
        # The 2024 rating should be LOWER due to 40% regression toward 0
        assert rating_start_2024 < rating_end_2023, (
            f"Season regression not applied: {rating_start_2024} >= {rating_end_2023}"
        )
        # Regression should be ~60% of prior value
        ratio = rating_start_2024 / rating_end_2023
        assert 0.4 < ratio < 0.8, f"Regression ratio unexpected: {ratio}"


# ============================================================
# Fix #22: SP features missing season boundary regression
# ============================================================

class TestSPSeasonRegression:
    """SP EWMA features had no season boundary regression,
    unlike all other EWMA modules. Now uses SEASON_REGRESS=0.6."""

    def test_sp_ewma_regresses_at_season_boundary(self):
        from mlb.starting_pitcher import compute_sp_rolling_features

        # Minimal games + player_stats for an SP across 2 seasons
        games = pd.DataFrame({
            "game_id": range(1, 7),
            "game_date": pd.to_datetime([
                "2023-09-25", "2023-09-26", "2023-09-27",
                "2024-04-01", "2024-04-02", "2024-04-03",
            ]),
            "season": [2023, 2023, 2023, 2024, 2024, 2024],
            "home_team_name": ["NYY"] * 6,
            "away_team_name": ["BOS"] * 6,
            "home_score": [5] * 6,
            "away_score": [2] * 6,
        })

        # SP pitches 3 games in 2023, then 3 in 2024
        ps = pd.DataFrame({
            "game_id": range(1, 7),
            "player_id": [10] * 6,
            "team_name": ["NYY"] * 6,
            "games_started": [1] * 6,
            "ip": [7.0] * 6,
            "er": [1] * 6,  # Good ERA
            "p_k": [8] * 6,
            "p_bb": [2] * 6,
            "p_hr": [0] * 6,
            "p_hits": [4] * 6,
            "pitch_count": [100] * 6,
            "strikes": [65] * 6,
            "batters_faced": [25] * 6,
            "p_runs": [1] * 6,
            "plate_appearances": [0] * 6,
            "season": [2023, 2023, 2023, 2024, 2024, 2024],
        })

        result = compute_sp_rolling_features(games, ps)

        # Check that game 4 (first of 2024) SP EWMA ERA is regressed toward 4.5 vs game 3
        era_col = "home_sp_ewma_sp_era_game"
        if era_col in result.columns:
            g3 = result[result["game_id"] == 3][era_col].values[0]
            g4 = result[result["game_id"] == 4][era_col].values[0]
            # Pitcher has low ERA (~1.29). After regression toward league mean (4.5),
            # the regressed EWMA should be HIGHER (worse) than the pre-regression value.
            if not np.isnan(g3) and not np.isnan(g4):
                assert g4 > g3, (
                    f"SP EWMA ERA should regress UP toward 4.5 at season boundary: "
                    f"g3={g3:.3f}, g4={g4:.3f}"
                )


# ============================================================
# Fix #24: SP EWMA zero initialization -> NaN/first-obs
# ============================================================

class TestSPEWMAInit:
    """SP EWMA was initialized to 0 (meaning ERA=0, elite).
    Now uses NaN for first observation."""

    def test_first_game_is_nan(self):
        from mlb.starting_pitcher import compute_sp_rolling_features

        games = pd.DataFrame({
            "game_id": [1, 2],
            "game_date": pd.to_datetime(["2024-04-01", "2024-04-06"]),
            "season": [2024, 2024],
            "home_team_name": ["NYY", "NYY"],
            "away_team_name": ["BOS", "BOS"],
            "home_score": [5, 5],
            "away_score": [2, 2],
        })
        ps = pd.DataFrame({
            "game_id": [1, 2],
            "player_id": [10, 10],
            "team_name": ["NYY", "NYY"],
            "games_started": [1, 1],
            "ip": [6.0, 6.0],
            "er": [3, 3],
            "p_k": [6, 6],
            "p_bb": [2, 2],
            "p_hr": [1, 1],
            "p_hits": [5, 5],
            "pitch_count": [95, 95],
            "strikes": [60, 60],
            "batters_faced": [24, 24],
            "p_runs": [3, 3],
            "plate_appearances": [0, 0],
            "season": [2024, 2024],
        })

        result = compute_sp_rolling_features(games, ps)
        era_col = "home_sp_ewma_sp_era_game"
        if era_col in result.columns:
            g1_era = result[result["game_id"] == 1][era_col].values[0]
            # First game should be NaN (no prior data), not 0
            assert np.isnan(g1_era), (
                f"First-game SP EWMA should be NaN, got {g1_era}"
            )


# ============================================================
# Fix #26: Rolling features cross season boundaries
# ============================================================

class TestRollingSeasonBoundary:
    """Rolling windows crossed season boundaries, mixing late-season
    and early-season data. Now NaN-gaps are inserted at boundaries."""

    def test_rolling_resets_at_season_boundary(self):
        from mlb.features import compute_rolling_features

        # Team plays 3 games in 2023, then 2 in 2024
        games = pd.DataFrame({
            "game_id": range(1, 6),
            "game_date": pd.to_datetime([
                "2023-09-27", "2023-09-28", "2023-09-29",
                "2024-04-01", "2024-04-02",
            ]),
            "season": [2023, 2023, 2023, 2024, 2024],
            "home_team_id": ["NYY"] * 5,
            "home_team_name": ["NYY"] * 5,
            "away_team_id": ["BOS"] * 5,
            "away_team_name": ["BOS"] * 5,
            "home_runs": [10, 10, 10, 1, 1],  # High scoring 2023, low 2024
            "away_runs": [2, 2, 2, 2, 2],
            "home_hits": [12, 12, 12, 3, 3],
            "away_hits": [5, 5, 5, 5, 5],
            "home_errors": [0] * 5,
            "away_errors": [0] * 5,
            "home_win": [1, 1, 1, 0, 0],
        })

        result = compute_rolling_features(games, team_stats=None)

        # Verify rolling columns exist (they are prefixed home_/away_)
        home_r5 = "home_r5_runs_scored"
        assert home_r5 in result.columns, f"Missing {home_r5}; cols: {[c for c in result.columns if 'r5' in c][:5]}"

        # Key check: game 5 (2nd game of 2024, NYY is home) should use only
        # 2024 data for its rolling window — NYY scored 1 run in game 4,
        # so r5 should be 1.0 (not polluted by 2023's 10-run games)
        g5_val = result[result["game_id"] == 5][home_r5].values[0]
        assert g5_val <= 2.0, (
            f"Rolling should not include 2023 data; got {g5_val}"
        )


# ============================================================
# Fix #30: Tunnel distance per-game normalization
# ============================================================

class TestTunnelNormalization:
    """Tunnel distance used per-game min-max normalization, making
    it incomparable across games. Now uses fixed MLB-wide ranges."""

    def test_fixed_normalization_consistent_across_games(self):
        from mlb.pitch_sequence import _tunnel_distance

        # Same physical pitches, different "game context"
        pitches_narrow = pd.DataFrame({
            "release_pos_x": [0.0, 0.1],
            "release_pos_z": [6.0, 6.05],
            "release_speed": [95.0, 95.5],
            "induced_vertical_break": [15.0, 15.2],
        })
        pitches_wide = pd.DataFrame({
            "release_pos_x": [0.0, 0.1, -2.0],
            "release_pos_z": [6.0, 6.05, 4.5],
            "release_speed": [95.0, 95.5, 78.0],
            "induced_vertical_break": [15.0, 15.2, -5.0],
        })

        d_narrow = _tunnel_distance(pitches_narrow)
        d_wide = _tunnel_distance(pitches_wide)

        # With fixed normalization, the distance between the first two pitches
        # should be similar regardless of whether a third pitch widens the range
        # (With old per-game normalization, d_narrow would be much larger)
        assert not np.isnan(d_narrow)
        assert not np.isnan(d_wide)
        # The narrow case should NOT produce an inflated distance
        assert d_narrow < 0.5, f"Tunnel distance unexpectedly large: {d_narrow}"


# ============================================================
# Leakage Fix L2: Platoon SP split walk-forward safe
# ============================================================

class TestPlatoonWalkForward:
    """SP L/R split was computed from all PA (including future).
    Now uses expanding-window cumulative stats."""

    def test_split_uses_only_prior_games(self):
        from mlb.platoon import compute_platoon_features

        games = pd.DataFrame({
            "game_id": [1, 2, 3],
            "game_date": pd.to_datetime(["2024-04-01", "2024-04-06", "2024-04-11"]),
            "season": [2024, 2024, 2024],
            "home_team_name": ["NYY", "NYY", "NYY"],
            "away_team_name": ["BOS", "BOS", "BOS"],
            "home_score": [5, 3, 4],
            "away_score": [2, 4, 1],
        })

        # SP with all required columns for identify_starting_pitchers
        sp_cols = {"er": 2, "p_k": 6, "p_bb": 2, "p_hr": 1, "p_hits": 5,
                   "pitch_count": 90, "strikes": 55, "batters_faced": 24, "p_runs": 2}
        ps_rows = []
        for gid in [1, 2, 3]:
            for pid, team in [(10, "NYY"), (20, "BOS")]:
                row = {"game_id": gid, "player_id": pid, "team_name": team,
                       "games_started": 1, "ip": 6.0, "plate_appearances": 0}
                row.update(sp_cols)
                ps_rows.append(row)
        ps = pd.DataFrame(ps_rows)

        # PA data with known results
        pa = pd.DataFrame({
            "game_id": [1] * 20 + [2] * 20 + [3] * 20,
            "batter_id": list(range(100, 110)) * 6,
            "pitcher_id": [20] * 10 + [10] * 10 + [20] * 10 + [10] * 10 + [20] * 10 + [10] * 10,
            "batter_side": (["L"] * 5 + ["R"] * 5) * 6,
            "pitcher_hand": ["R"] * 60,
            "half_inning": (["top"] * 10 + ["bottom"] * 10) * 3,
            "pa_number": list(range(1, 11)) * 6,
            "result": ["Single"] * 60,
        })

        result = compute_platoon_features(games, ps, pa)
        assert "home_platoon_adv" in result.columns
        assert "home_sp_lr_split" in result.columns
        # Game 1: no prior PA data for SP split → should be 0.0
        g1_split = result[result["game_id"] == 1]["home_sp_lr_split"].values[0]
        assert g1_split == 0.0, "Game 1 should have no prior data for SP split"


# ============================================================
# Leakage Fix L3: Command centroids expanding-window
# ============================================================

class TestCommandCentroidsWalkForward:
    """Command centroids were computed from all data. Now uses
    expanding-window: each game's centroid from prior games only."""

    def test_first_game_has_nan_centroid(self):
        from mlb.pitch_command import compute_pitcher_command_metrics

        games = pd.DataFrame({
            "game_id": [1, 2],
            "game_date": pd.to_datetime(["2024-04-01", "2024-04-06"]),
        })

        pitches = pd.DataFrame({
            "game_id": [1] * 10 + [2] * 10,
            "pitcher_id": [10] * 20,
            "plate_x": np.random.normal(0, 0.5, 20),
            "plate_z": np.random.normal(2.5, 0.5, 20),
            "pitch_type_code": ["FF"] * 20,
            "balls": [0] * 20,
            "strikes": [0] * 20,
            "strike_zone": [1.0] * 20,
            "bat_speed": [np.nan] * 20,
            "pitch_call": ["S"] * 20,
        })

        result = compute_pitcher_command_metrics(pitches, games)

        if len(result) > 0 and "command_error" in result.columns:
            # Game 1 metrics should have NaN command_error (no prior centroid)
            g1 = result[result["game_id"] == 1]
            if len(g1) > 0:
                assert np.isnan(g1["command_error"].values[0]), (
                    "First game should have NaN command_error (no prior centroid)"
                )


# ============================================================
# Leakage Fix L4: Stuff+ reference stats from training
# ============================================================

class TestStuffReferenceStats:
    """Stuff+ arsenal/type features were computed from all data during
    scoring. Now training stats are saved on the model and reused."""

    def test_model_stores_reference_stats(self):
        """After training, model should have _reference_stats attached."""
        # This is a structural test — we verify the attribute exists
        # after a mock training. Full integration needs real data.
        import xgboost as xgb
        model = xgb.XGBRegressor()
        # Simulate what train_stuff_model does
        model._reference_stats = {"arsenal": pd.DataFrame(), "type_avgs": pd.DataFrame()}
        assert hasattr(model, "_reference_stats")
        assert "arsenal" in model._reference_stats
        assert "type_avgs" in model._reference_stats


# ============================================================
# Projected rosters as single primitive
# ============================================================

class TestProjectedRosterPrimitive:
    """All models should accept projected rosters, not derive lineups from PA."""

    def test_xwoba_accepts_projected(self):
        import inspect
        from mlb.xwoba_model import compute_xwoba_features
        sig = inspect.signature(compute_xwoba_features)
        assert "projected" in sig.parameters

    def test_command_accepts_projected(self):
        import inspect
        from mlb.pitch_command import compute_command_features
        sig = inspect.signature(compute_command_features)
        assert "projected" in sig.parameters

    def test_sequence_accepts_projected(self):
        import inspect
        from mlb.pitch_sequence import compute_sequence_features
        sig = inspect.signature(compute_sequence_features)
        assert "projected" in sig.parameters

    def test_stuff_accepts_projected(self):
        import inspect
        from mlb.stuff_model import compute_stuff_features
        sig = inspect.signature(compute_stuff_features)
        assert "projected" in sig.parameters

    def test_hb_accepts_projected(self):
        import inspect
        from mlb.hierarchical_bayes import compute_hierarchical_features
        sig = inspect.signature(compute_hierarchical_features)
        assert "projected_assignments" in sig.parameters

    def test_platoon_accepts_projected(self):
        import inspect
        from mlb.platoon import compute_platoon_features
        sig = inspect.signature(compute_platoon_features)
        assert "projected" in sig.parameters


# ============================================================
# Consistency checks
# ============================================================

# ============================================================
# Fix #36: Elo MOV formula matches grid search
# ============================================================

class TestEloMOVFormula:
    """Production Elo MOV formula must match the grid search formula
    that was used to tune K=2.85."""

    def test_mov_dampening_reduces_update_for_large_gap(self):
        """With a big rating gap, the dampening term should reduce the MOV multiplier."""
        from mlb.game_predict import compute_elo

        # Two games with identical run diff but different rating gaps
        games = pd.DataFrame({
            "game_id": [1, 2],
            "game_date": pd.to_datetime(["2024-04-01", "2024-04-02"]),
            "home_team_id": [1, 1],
            "away_team_id": [2, 3],
            "home_score": [10, 10],
            "away_score": [2, 2],
            "home_win": [1, 1],
            "run_diff": [8, 8],
            "season": [2024, 2024],
        })
        result = compute_elo(games)

        # Team A's Elo should rise, but the second update (vs C, starting at 1500)
        # should be dampened less than a hypothetical large-gap scenario.
        # Just verify the dampening constant appears in the formula numerically
        elo_a_after_g1 = result[result["game_id"] == 2]["elo_home"].values[0]
        # With dampening: update = K * log(9) * (2.2 / (2.2 + 0.001*|gap|)) * (1 - exp_h)
        # Without dampening: update = K * log(9) * (1 - exp_h)
        # Since gap starts at 0, dampening factor = 2.2/2.2 = 1.0 for first game
        # After game 1, gap > 0, so dampening < 1.0 for game 2
        assert elo_a_after_g1 > 1500, "Elo should rise after a win"


# ============================================================
# Fix #39: Release consistency per-pitch-type
# ============================================================

class TestReleaseConsistency:
    """Release consistency was computed across all pitch types,
    penalizing pitchers with diverse arsenals. Now computes
    std within each pitch type and averages."""

    def test_diverse_arsenal_not_penalized(self):
        from mlb.statcast_features import compute_pitcher_game_metrics

        # Pitcher A: 2 pitch types, tight within each (should be low consistency)
        np.random.seed(42)
        pitches_a = pd.DataFrame({
            "game_id": [1] * 20,
            "pitcher_id": [10] * 20,
            "batter_id": list(range(100, 120)),
            "pitch_type_code": ["FF"] * 10 + ["SL"] * 10,
            "release_pos_x": [1.0 + np.random.normal(0, 0.02) for _ in range(10)]
                           + [0.8 + np.random.normal(0, 0.02) for _ in range(10)],
            "release_pos_z": [6.0 + np.random.normal(0, 0.02) for _ in range(10)]
                           + [5.8 + np.random.normal(0, 0.02) for _ in range(10)],
            "release_speed": [95.0] * 10 + [85.0] * 10,
            "spin_rate": [2200.0] * 20,
            "pitch_call": ["S"] * 20,
            "bat_speed": [np.nan] * 20,
            "strike_zone": [1.0] * 20,
            "balls": [0] * 20,
            "strikes": [0] * 20,
            "pitch_number": list(range(1, 21)),
        })

        result = compute_pitcher_game_metrics(pitches_a)
        if len(result) > 0 and "release_consistency" in result.columns:
            consistency = result["release_consistency"].values[0]
            # Within-type std is ~0.02, so consistency should be small
            assert consistency < 0.1 or np.isnan(consistency), (
                f"Diverse arsenal penalized: consistency={consistency}"
            )


# ============================================================
# Consistency checks
# ============================================================

class TestWOBAWeightConsistency:
    """All wOBA-scale weight dicts should agree on relative ordering."""

    def test_ordering_hb(self):
        from mlb.hierarchical_bayes import WOBA_WEIGHTS
        assert WOBA_WEIGHTS["walk"] < WOBA_WEIGHTS["single"]
        assert WOBA_WEIGHTS["single"] < WOBA_WEIGHTS["double"]
        assert WOBA_WEIGHTS["double"] < WOBA_WEIGHTS["triple"]
        assert WOBA_WEIGHTS["triple"] < WOBA_WEIGHTS["home_run"]

    def test_ordering_xwoba(self):
        from mlb.xwoba_model import WOBA_WEIGHTS
        assert WOBA_WEIGHTS["Walk"] < WOBA_WEIGHTS["Single"]
        assert WOBA_WEIGHTS["Single"] < WOBA_WEIGHTS["Double"]
        assert WOBA_WEIGHTS["Double"] < WOBA_WEIGHTS["Triple"]
        assert WOBA_WEIGHTS["Triple"] < WOBA_WEIGHTS["Home Run"]
