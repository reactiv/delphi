"""Monte Carlo game simulation for win probability estimation.

Works with any PAPredictor (CatBoost, MLP, etc.) — the predictor just needs
to return [N, 13] class probabilities from a feature matrix.
"""
from __future__ import annotations

import numpy as np

from .data import (
    GameState, PAOutcome, advance_state,
    PlayerStatsLookup,
)
from .predictor import (
    PAPredictor, build_feature_row_for_sim, NUM_OUTCOMES, FEATURE_COLS,
)


def simulate_game_batch(
    predictor: PAPredictor,
    home_lineup: list[int],       # 9 batter_ids
    away_lineup: list[int],       # 9 batter_ids
    home_sp: int,                 # starting pitcher_id
    away_sp: int,
    player_lookup: PlayerStatsLookup,
    game_id: int = 0,
    season: int = 2024,
    park_factor: float = 1.0,
    n_sims: int = 1024,
    temperature: float = 1.0,
    max_pa: int = 150,
    sp_batter_limit: int = 27,
    seed: int | None = None,
) -> dict:
    """Simulate N games in parallel, return win probability and stats."""
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()

    # Pre-compute player stats
    home_bat_stats = [player_lookup.get_batter(bid, game_id) for bid in home_lineup]
    away_bat_stats = [player_lookup.get_batter(bid, game_id) for bid in away_lineup]
    home_sp_stats = player_lookup.get_pitcher(home_sp, game_id)
    away_sp_stats = player_lookup.get_pitcher(away_sp, game_id)
    # Generic reliever: league-average EWMA, right-handed, ~50 games experience
    generic_rp = np.array([0.0, 1.0, np.log1p(50) / 6.0], dtype=np.float32)

    # Handedness lookup (from player stats: index 1)
    home_bat_hand = [s[1] for s in home_bat_stats]  # already coded 0/1/2
    away_bat_hand = [s[1] for s in away_bat_stats]
    home_sp_hand = home_sp_stats[1]
    away_sp_hand = away_sp_stats[1]
    generic_rp_hand = 1.0  # default R

    # Initialize N parallel game states
    states = [GameState(season=season) for _ in range(n_sims)]
    home_pit_bf = [0] * n_sims
    away_pit_bf = [0] * n_sims

    home_wins = 0.0
    home_runs_total = 0
    away_runs_total = 0

    for step in range(max_pa):
        active = [i for i in range(n_sims) if not states[i].game_over]
        if not active:
            break

        n_active = len(active)
        n_feat = len(FEATURE_COLS)
        X = np.zeros((n_active, n_feat), dtype=np.float32)

        for j, idx in enumerate(active):
            s = states[idx]

            # Determine current batter and pitcher
            if s.is_top:
                pos = s.away_order_pos % len(away_lineup)
                bid = away_lineup[pos]
                bat_s = away_bat_stats[pos]
                bat_h = away_bat_hand[pos]
                if home_pit_bf[idx] < sp_batter_limit:
                    pid = home_sp
                    pit_s = home_sp_stats
                    pit_h = home_sp_hand
                else:
                    # Use SP's ID so CatBoost sees a known categorical value,
                    # but with league-avg stats (generic reliever profile)
                    pid = home_sp
                    pit_s = generic_rp
                    pit_h = generic_rp_hand
            else:
                pos = s.home_order_pos % len(home_lineup)
                bid = home_lineup[pos]
                bat_s = home_bat_stats[pos]
                bat_h = home_bat_hand[pos]
                if away_pit_bf[idx] < sp_batter_limit:
                    pid = away_sp
                    pit_s = away_sp_stats
                    pit_h = away_sp_hand
                else:
                    pid = away_sp
                    pit_s = generic_rp
                    pit_h = generic_rp_hand

            X[j] = build_feature_row_for_sim(
                outs=s.outs,
                inning=s.inning,
                is_home_batting=not s.is_top,
                score_diff=s.score_diff_batting,
                batting_order_pos=pos,
                batter_id=bid,
                bat_stats=bat_s, bat_hand=bat_h,
                pitcher_id=pid,
                pit_stats=pit_s, pit_hand=pit_h,
                park_factor=park_factor,
            )

        # Get probabilities from predictor
        probs = predictor.predict_proba(X)  # [n_active, 13]

        # Apply temperature
        if temperature != 1.0:
            log_probs = np.log(np.clip(probs, 1e-10, 1.0)) / temperature
            log_probs -= log_probs.max(axis=1, keepdims=True)
            probs = np.exp(log_probs)
            probs /= probs.sum(axis=1, keepdims=True)

        # Sample outcomes
        outcomes_np = np.array([
            rng.choice(NUM_OUTCOMES, p=probs[j])
            for j in range(n_active)
        ])

        # Advance states and track batters faced
        for j, idx in enumerate(active):
            if states[idx].is_top:
                home_pit_bf[idx] += 1
            else:
                away_pit_bf[idx] += 1

            outcome = PAOutcome(int(outcomes_np[j]))
            states[idx] = advance_state(states[idx], outcome, rng=rng)

    # Collect per-sim scores
    home_scores = np.empty(n_sims, dtype=np.int32)
    away_scores = np.empty(n_sims, dtype=np.int32)
    for i in range(n_sims):
        s = states[i]
        home_scores[i] = s.home_score
        away_scores[i] = s.away_score
        if s.home_score > s.away_score:
            home_wins += 1
        elif s.home_score == s.away_score:
            home_wins += 0.5
        home_runs_total += s.home_score
        away_runs_total += s.away_score

    return {
        "home_win_prob": home_wins / n_sims,
        "mean_home_runs": home_runs_total / n_sims,
        "mean_away_runs": away_runs_total / n_sims,
        "n_sims": n_sims,
        "home_scores": home_scores,
        "away_scores": away_scores,
    }


def predict_games(
    predictor: PAPredictor,
    game_infos: list[dict],
    player_lookup: PlayerStatsLookup,
    n_sims: int = 1024,
    temperature: float = 1.0,
) -> list[dict]:
    """Predict win probability for a list of games."""
    results = []
    for i, info in enumerate(game_infos):
        result = simulate_game_batch(
            predictor=predictor,
            home_lineup=info["home_lineup"],
            away_lineup=info["away_lineup"],
            home_sp=info["home_sp"],
            away_sp=info["away_sp"],
            player_lookup=player_lookup,
            game_id=info["game_id"],
            season=info.get("season", 2024),
            park_factor=info.get("park_factor", 1.0),
            n_sims=n_sims,
            temperature=temperature,
            seed=info["game_id"] * 1000,
        )
        result["game_id"] = info["game_id"]
        results.append(result)

        if (i + 1) % 100 == 0:
            print(f"  Simulated {i + 1}/{len(game_infos)} games")

    return results
