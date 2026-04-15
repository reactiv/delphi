#!/usr/bin/env python3
"""Parity tests: verify server predictions match the reference Elo model.

If these diverge, we trade on wrong probabilities.

Tests:
  1. Loop parity: _run_elo_capture_state (the REAL server code) produces
     identical per-game probs as run_elo_consolidated.
  2. predict_game unit test: exact expected values with known state.
  3. Platt scaling: hardcoded params vs walk-forward, recent seasons only.
  4. Player ID smoke test: BDL lineup IDs exist in model state.
  5. End-to-end: _build_predictions pipeline for a known date.
  6. Component arithmetic: margin components sum correctly.

Usage:
    uv run python tests/test_prediction_parity.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
if scripts_dir not in sys.path:
    sys.path.insert(0, scripts_dir)

from mlb import config
from elo_538_baseline import compute_sp_game_scores, compute_bullpen_features, run_elo_538
from elo_consolidated import (
    run_elo_consolidated,
    apply_platt_walkforward,
    compute_sp_outs,
    compute_pitcher_handedness,
    extract_starting_lineups,
    precompute_lineup_overlays,
    compute_venue_offsets,
    compute_missing_regulars,
    compute_sp_career_starts,
    MISSING_REG_COEFF,
    SP_MIN_STARTS,
)
from mlb.server.state import EloState, _run_elo_capture_state


def load_and_precompute():
    """Load data and run all preprocessing."""
    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    print("Preprocessing...")
    games = compute_sp_game_scores(games, pa)
    games = compute_bullpen_features(games, pa)
    sp_outs_map = compute_sp_outs(games, pa)
    pitcher_hand = compute_pitcher_handedness(pa)
    lineups = extract_starting_lineups(pa)
    lineup_overlays = precompute_lineup_overlays(games, lineups, pa)
    games_basic = run_elo_538(games.copy(), use_sp=True, use_bullpen=True)
    games_v = games.merge(games_basic[["game_id", "elo_prob"]], on="game_id", how="left")
    venue_offsets = compute_venue_offsets(games_v, prior_n=150)
    missing_regulars = compute_missing_regulars(games, lineups)
    sp_career = compute_sp_career_starts(games)

    return dict(
        games=games, pa=pa, sp_outs_map=sp_outs_map, pitcher_hand=pitcher_hand,
        lineups=lineups, lineup_overlays=lineup_overlays, venue_offsets=venue_offsets,
        missing_regulars=missing_regulars, sp_career=sp_career,
    )


# ═══════════════════════════════════════════════════════════════
# Test 1: Loop parity — the real _run_elo_capture_state vs reference
# ═══════════════════════════════════════════════════════════════

def test_loop_parity(data):
    """The REAL _run_elo_capture_state from state.py must produce
    identical per-game probabilities as run_elo_consolidated."""
    print("\n" + "=" * 70)
    print("TEST 1: Elo loop parity (state.py vs reference)")
    print("=" * 70)

    games = data["games"]

    # Reference
    ref = run_elo_consolidated(
        games,
        pitcher_hand=data["pitcher_hand"],
        sp_outs_map=data["sp_outs_map"],
        venue_offsets=data["venue_offsets"],
        lineup_overlays=data["lineup_overlays"],
        missing_regulars=data["missing_regulars"],
        sp_career=data["sp_career"],
        credit_split=1.0, hand_weight=0.20, ip_weight_rgs=True,
        use_venue=True, lineup_coeff=2.0,
        missing_reg_coeff=MISSING_REG_COEFF, sp_min_starts=SP_MIN_STARTS,
    )
    ref_probs = dict(zip(ref["game_id"], ref["elo_prob"]))

    # REAL server code with prob recording
    state, our_probs = _run_elo_capture_state(
        games=games,
        pitcher_hand=data["pitcher_hand"],
        sp_outs_map=data["sp_outs_map"],
        venue_offsets=data["venue_offsets"],
        lineup_overlays=data["lineup_overlays"],
        missing_regulars=data["missing_regulars"],
        sp_career=data["sp_career"],
        record_probs=True,
    )

    diffs = []
    for gid, our_p in our_probs.items():
        ref_p = ref_probs.get(gid)
        if ref_p is not None:
            diffs.append(abs(our_p - ref_p))

    diffs = np.array(diffs)
    print(f"  Compared {len(diffs)} games")
    print(f"  Mean |Δprob|: {diffs.mean():.10f}")
    print(f"  Max  |Δprob|: {diffs.max():.10f}")

    assert diffs.max() < 1e-10, (
        f"CRITICAL: Elo loops diverge! Max diff = {diffs.max():.2e}. "
        f"The server code (_run_elo_capture_state in state.py) does not "
        f"match the reference model (run_elo_consolidated)."
    )

    # State sanity checks
    assert len(state.elo) == 30
    assert len(state.pitcher_rgs) > 1000
    assert len(state.sp_career_starts) > 0
    for tid, elo in state.elo.items():
        assert 1200 < elo < 1800, f"Team {tid} Elo={elo} out of range"

    print(f"  State: {len(state.elo)} teams, {len(state.pitcher_rgs)} pitchers")
    print("  PASS")
    return state, ref


# ═══════════════════════════════════════════════════════════════
# Test 2: predict_game unit test with known state
# ═══════════════════════════════════════════════════════════════

def test_predict_game_unit():
    """Test predict_game with hand-constructed state and exact expected values.
    No tolerance needed — we compute the expected value by hand."""
    print("\n" + "=" * 70)
    print("TEST 2: predict_game unit test (exact values)")
    print("=" * 70)

    from mlb.server.state import (
        HOME_ADV, RGS_COEFF, RGS_DEFAULT, BP_QUALITY_COEFF, BATTER_WOBA_DEFAULT,
    )

    state = EloState(
        elo={1: 1550.0, 2: 1450.0},
        elo_vs={(1, "R"): 1560.0, (2, "L"): 1440.0,
                (1, "L"): 1540.0, (2, "R"): 1460.0},
        pitcher_rgs={100: 60.0, 200: 45.0},
        team_rgs={1: 52.0, 2: 48.0},
        team_bp_rgs={1: 55.0, 2: 45.0},
        batter_woba={},
        team_lineup_avg={1: 0.310, 2: 0.310},
        team_recent_lineups={},
        pitcher_hand={100: "R", 200: "L"},
        venue_offsets={2026: {"Test Park": 5.0}},
        sp_career_starts={100: 50, 200: 3},
        platt_a=0.0,  # No Platt distortion for exact test
        platt_b=1.0,
        current_season=2026,
    )

    # Predict: team 2 @ team 1, SP 200 (LHP) vs SP 100 (RHP), at Test Park
    pred = state.predict_game(
        home_team_id=1, away_team_id=2, venue="Test Park",
        home_sp=100, away_sp=200, season=2026,
    )

    # Compute expected by hand:
    # Handedness: home team vs away SP hand (L): elo_vs[(1,'L')] = 1540
    #             away team vs home SP hand (R): elo_vs[(2,'R')] = 1460
    # Blend: home_eff = 0.8*1550 + 0.2*1540 = 1548
    #        away_eff = 0.8*1450 + 0.2*1460 = 1452
    hand_weight = 0.20
    elo_h_eff = (1 - hand_weight) * 1550.0 + hand_weight * 1540.0  # 1548
    elo_a_eff = (1 - hand_weight) * 1450.0 + hand_weight * 1460.0  # 1452
    team_margin = elo_h_eff - elo_a_eff  # 96
    venue_adj = 5.0
    margin_team = team_margin + HOME_ADV + venue_adj  # 96 + 20 + 5 = 121

    # SP: home rgs=60 vs team=52, away rgs=45 vs team=48
    sp_adj = RGS_COEFF * ((60.0 - 52.0) - (45.0 - 48.0))  # 3.5 * (8 - (-3)) = 3.5 * 11 = 38.5

    # BP: (55-50) - (45-50) = 5 - (-5) = 10, * 0.75 = 7.5
    bp_adj = BP_QUALITY_COEFF * ((55.0 - 50.0) - (45.0 - 50.0))  # 7.5

    # No lineup, no fatigue, no missing regulars
    total = margin_team + sp_adj + bp_adj  # 121 + 38.5 + 7.5 = 167
    expected_prob = 1 / (1 + 10 ** (-total / 400))

    # With Platt (a=0, b=1) = identity
    assert abs(pred.home_win_prob - round(expected_prob, 4)) < 0.0001, (
        f"predict_game={pred.home_win_prob}, expected={expected_prob:.4f}"
    )
    assert abs(pred.components["total_margin"] - total) < 0.2
    assert abs(pred.components["sp_adj"] - sp_adj) < 0.2
    assert abs(pred.components["bp_adj"] - bp_adj) < 0.2

    # Tradeable: away SP has 3 career starts < 5 → not tradeable
    assert pred.tradeable is False, "Should be non-tradeable (away SP < 5 starts)"

    # No lineup → confidence should reflect that
    assert pred.confidence == "no_lineup"

    # Test season carry: predict for 2027 (future season)
    pred_future = state.predict_game(
        home_team_id=1, away_team_id=2, venue="Test Park",
        home_sp=100, away_sp=200, season=2027,
    )
    # Elo should regress: 1550 * 0.8 + 1500 * 0.2 = 1540
    #                      1450 * 0.8 + 1500 * 0.2 = 1460
    # So margin shrinks toward 0 → probability closer to 0.5
    assert pred_future.home_win_prob < pred.home_win_prob, (
        f"Season carry should reduce home advantage: "
        f"2026={pred.home_win_prob}, 2027={pred_future.home_win_prob}"
    )

    print(f"  Basic prediction: {pred.home_win_prob} (expected {expected_prob:.4f})")
    print(f"  Tradeable flag: correctly False (SP < 5 starts)")
    print(f"  Season carry: 2026={pred.home_win_prob} > 2027={pred_future.home_win_prob}")
    print("  PASS")


# ═══════════════════════════════════════════════════════════════
# Test 3: Platt scaling parity (recent seasons only)
# ═══════════════════════════════════════════════════════════════

def test_platt_parity(ref):
    print("\n" + "=" * 70)
    print("TEST 3: Platt scaling parity (hardcoded vs walk-forward)")
    print("=" * 70)

    ref_cal = apply_platt_walkforward(ref, "elo_prob", "elo_prob_cal")

    a, b = 0.04, 0.77
    raw = ref["elo_prob"].values
    logit = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
    our_cal = np.clip(1 / (1 + np.exp(-(a + b * logit))), 0.01, 0.99)

    mask = (ref_cal["season_type"] == "regular") & ref_cal["home_win"].notna()
    for season in sorted(ref_cal[mask]["season"].unique()):
        s_mask = mask & (ref_cal["season"] == season)
        if s_mask.sum() < 100:
            continue
        diff = np.abs(ref_cal.loc[s_mask, "elo_prob_cal"].values - our_cal[s_mask.values])
        print(f"  {season}: mean|Δ|={diff.mean():.5f}  max|Δ|={diff.max():.5f}  (n={s_mask.sum()})")

    recent_mask = mask & (ref_cal["season"] >= 2021)
    recent_diff = np.abs(ref_cal.loc[recent_mask, "elo_prob_cal"].values - our_cal[recent_mask.values])
    print(f"\n  Recent (2021+): mean|Δ|={recent_diff.mean():.5f}  max|Δ|={recent_diff.max():.5f}")

    assert recent_diff.mean() < 0.005, (
        f"Recent mean Platt diff {recent_diff.mean():.5f} > 0.5%"
    )
    assert recent_diff.max() < 0.01, (
        f"Recent max Platt diff {recent_diff.max():.5f} > 1%"
    )
    print("  PASS")


# ═══════════════════════════════════════════════════════════════
# Test 4: Player ID smoke test
# ═══════════════════════════════════════════════════════════════

def test_player_id_smoke():
    """Verify BDL lineup player IDs exist in the model state."""
    print("\n" + "=" * 70)
    print("TEST 4: Player ID smoke test (BDL IDs in model state)")
    print("=" * 70)

    from datetime import date
    from mlb.server.fetch_upcoming import fetch_games_for_date
    from mlb.server.state import DEFAULT_STATE_PATH, RGS_DEFAULT

    state = EloState.load(DEFAULT_STATE_PATH)

    # Try a date with scheduled games
    test_date = date(2026, 4, 11)
    games = fetch_games_for_date(test_date)
    if not games:
        print("  SKIP: No games for test date")
        return

    sp_found = 0
    sp_missing = 0
    sp_missing_names = []
    batter_found = 0
    batter_missing = 0

    for g in games:
        for sp, label in [(g.home_sp, "home"), (g.away_sp, "away")]:
            if sp is None:
                continue
            if sp.id in state.pitcher_rgs:
                sp_found += 1
            else:
                sp_missing += 1
                sp_missing_names.append(f"{sp.name} (id={sp.id}, {g.home_team_abbr if label == 'home' else g.away_team_abbr})")

        for lineup, label in [(g.home_lineup, "home"), (g.away_lineup, "away")]:
            for p in lineup:
                if p.id in state.batter_woba:
                    batter_found += 1
                else:
                    batter_missing += 1

    print(f"  SPs: {sp_found} found, {sp_missing} missing in pitcher_rgs")
    if sp_missing_names:
        for name in sp_missing_names:
            print(f"    MISSING SP: {name} → will use rGS default ({RGS_DEFAULT})")

    print(f"  Batters: {batter_found} found, {batter_missing} missing in batter_woba")

    # Critical: if >50% of SPs are missing, something is very wrong
    total_sp = sp_found + sp_missing
    if total_sp > 0:
        sp_hit_rate = sp_found / total_sp
        print(f"  SP hit rate: {sp_hit_rate:.0%}")
        assert sp_hit_rate > 0.5, (
            f"CRITICAL: Only {sp_hit_rate:.0%} of SPs found in model state. "
            f"BDL player IDs may not match historical data."
        )

    total_bat = batter_found + batter_missing
    if total_bat > 0:
        bat_hit_rate = batter_found / total_bat
        print(f"  Batter hit rate: {bat_hit_rate:.0%}")
        # Batters may include rookies, so lower threshold
        assert bat_hit_rate > 0.3, (
            f"Only {bat_hit_rate:.0%} of batters found in model state."
        )

    print("  PASS")


# ═══════════════════════════════════════════════════════════════
# Test 5: End-to-end pipeline test
# ═══════════════════════════════════════════════════════════════

def test_end_to_end():
    """Test _build_predictions maps BDL data correctly to predict_game."""
    print("\n" + "=" * 70)
    print("TEST 5: End-to-end pipeline (_build_predictions)")
    print("=" * 70)

    from datetime import date
    from mlb.server.app import _build_predictions, _load_lookups, _load_state
    from mlb.server.fetch_upcoming import fetch_games_for_date
    from mlb.server.state import DEFAULT_STATE_PATH

    # Load app state
    _load_lookups()
    _load_state()
    state = EloState.load(DEFAULT_STATE_PATH)

    test_date = date(2026, 4, 11)

    # Get predictions through the app pipeline
    result = _build_predictions(test_date)
    assert "games" in result, "Missing 'games' key"
    assert len(result["games"]) > 0, "No games returned"

    # Also get raw game data
    raw_games = fetch_games_for_date(test_date)
    raw_by_id = {g.game_id: g for g in raw_games}

    print(f"  {len(result['games'])} games from pipeline, {len(raw_games)} from BDL")
    assert len(result["games"]) == len(raw_games), "Game count mismatch"

    mismatches = 0
    for pred in result["games"]:
        gid = pred["game_id"]
        raw = raw_by_id.get(gid)
        assert raw is not None, f"Game {gid} not in BDL response"

        # Verify team IDs match
        assert pred["home"]["id"] == raw.home_team_id, (
            f"Home team ID mismatch: {pred['home']['id']} vs {raw.home_team_id}"
        )
        assert pred["away"]["id"] == raw.away_team_id, (
            f"Away team ID mismatch: {pred['away']['id']} vs {raw.away_team_id}"
        )

        # Verify SP mapping
        if raw.home_sp:
            assert pred["home_sp"] is not None, f"Game {gid}: home SP lost in pipeline"
            assert pred["home_sp"]["id"] == raw.home_sp.id, "Home SP ID mismatch"
        if raw.away_sp:
            assert pred["away_sp"] is not None, f"Game {gid}: away SP lost in pipeline"
            assert pred["away_sp"]["id"] == raw.away_sp.id, "Away SP ID mismatch"

        # Verify probabilities are valid
        hp = pred["home_win_prob"]
        ap = pred["away_win_prob"]
        assert 0.01 <= hp <= 0.99, f"Home prob {hp} out of range"
        assert abs(hp + ap - 1.0) < 0.001, f"Probs don't sum to 1: {hp} + {ap}"

        # Cross-check: call predict_game directly with same inputs
        home_sp_id = raw.home_sp.id if raw.home_sp else None
        away_sp_id = raw.away_sp.id if raw.away_sp else None
        home_lineup_ids = [p.id for p in raw.home_lineup] if raw.home_lineup else None
        away_lineup_ids = [p.id for p in raw.away_lineup] if raw.away_lineup else None

        direct = state.predict_game(
            home_team_id=raw.home_team_id, away_team_id=raw.away_team_id,
            venue=raw.venue, home_sp=home_sp_id, away_sp=away_sp_id,
            home_lineup=home_lineup_ids, away_lineup=away_lineup_ids,
            season=test_date.year,
        )

        if abs(hp - direct.home_win_prob) > 0.001:
            print(f"  MISMATCH {raw.away_team_abbr}@{raw.home_team_abbr}: "
                  f"pipeline={hp}, direct={direct.home_win_prob}")
            mismatches += 1

    assert mismatches == 0, f"{mismatches} pipeline vs direct prediction mismatches"
    print(f"  All {len(result['games'])} games: pipeline == direct predict_game")
    print("  PASS")


# ═══════════════════════════════════════════════════════════════
# Test 6: Component arithmetic
# ═══════════════════════════════════════════════════════════════

def test_component_arithmetic():
    print("\n" + "=" * 70)
    print("TEST 6: Component arithmetic")
    print("=" * 70)

    from datetime import date
    from mlb.server.fetch_upcoming import fetch_games_for_date
    from mlb.server.state import DEFAULT_STATE_PATH

    state = EloState.load(DEFAULT_STATE_PATH)
    games = fetch_games_for_date(date(2026, 4, 11))

    for g in games:
        home_sp_id = g.home_sp.id if g.home_sp else None
        away_sp_id = g.away_sp.id if g.away_sp else None
        home_lineup_ids = [p.id for p in g.home_lineup] if g.home_lineup else None
        away_lineup_ids = [p.id for p in g.away_lineup] if g.away_lineup else None

        pred = state.predict_game(
            home_team_id=g.home_team_id, away_team_id=g.away_team_id,
            venue=g.venue, home_sp=home_sp_id, away_sp=away_sp_id,
            home_lineup=home_lineup_ids, away_lineup=away_lineup_ids,
            season=2026,
        )

        c = pred.components
        computed = (c["team_elo_margin"] + c["home_advantage"] + c["venue_adj"]
                    + c["sp_adj"] + c["bp_adj"] + c["lineup_adj"] + c["missing_adj"])

        # 7 components each rounded to 0.1 → max rounding error 0.35
        assert abs(computed - c["total_margin"]) < 0.5, (
            f"{g.away_team_abbr}@{g.home_team_abbr}: "
            f"sum={computed:.1f} != total={c['total_margin']:.1f}"
        )

        # Verify margin → raw_prob consistency
        expected_raw = 1 / (1 + 10 ** (-c["total_margin"] / 400))
        assert abs(c["raw_prob"] - round(expected_raw, 4)) < 0.002

    print(f"  All {len(games)} games: components consistent")
    print("  PASS")


# ═══════════════════════════════════════════════════════════════

def main():
    data = load_and_precompute()

    state, ref = test_loop_parity(data)
    test_predict_game_unit()
    test_platt_parity(ref)
    test_player_id_smoke()
    test_end_to_end()
    test_component_arithmetic()

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
