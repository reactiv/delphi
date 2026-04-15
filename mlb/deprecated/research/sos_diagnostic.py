#!/usr/bin/env python3
"""Diagnostic: Does strength-of-schedule leak into RE player ratings?

For each player-game, we have:
  - Their EWMA batting/pitching rating (from RE model)
  - The opponent's Elo entering that game

If SOS contaminates RE ratings, players who recently faced weak opponents
will have inflated RE ratings, and vice versa. We test this by correlating
each player's RE rating with the rolling average Elo of their recent opponents.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mlb import config
from mlb.walkforward import load_games, load_plate_appearances
from mlb.game_predict import compute_elo
from mlb.run_expectancy import train_run_expectancy, score_plate_appearances, enrich_pa_with_scores
from mlb.run_value import compute_run_values, assign_credit, aggregate_player_game
from mlb.player_ratings import compute_player_ratings


def main():
    # ── Load data ──
    print("Loading data...")
    games = load_games()
    pa = load_plate_appearances()

    # Compute Elo ratings
    print("Computing Elo ratings...")
    games = compute_elo(games)

    # Build opponent Elo map: for each (game_id, team_id) → opponent Elo
    # We need player → team mapping from PA data
    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    # Ensure PA has season for credit aggregation
    if "season" not in pa.columns:
        pa = pa.merge(games[["game_id", "season"]].drop_duplicates(), on="game_id", how="left")

    # ── RE pipeline (use cached model for speed) ──
    print("Running RE pipeline...")
    test_season = 2024  # train on <2024
    train_gids = set(games[games["season"] < test_season]["game_id"])

    cache_path = config.MODELS_DIR / f"re_model_huber_ens_{test_season}.cbm"
    re_model = train_run_expectancy(pa, train_gids, games=games, cache_path=cache_path, n_seeds=3)

    scored_pa = score_plate_appearances(pa, re_model)
    enriched_pa = enrich_pa_with_scores(pa, games)
    scored_pa["runs_on_pa"] = enriched_pa["runs_on_pa"].values

    # Ensure season survives scoring
    if "season" not in scored_pa.columns:
        scored_pa = scored_pa.merge(games[["game_id", "season"]].drop_duplicates(), on="game_id", how="left")

    pa_with_rv = compute_run_values(scored_pa)
    credits = assign_credit(pa_with_rv)
    player_game = aggregate_player_game(credits)

    print("Computing player ratings...")
    # Drop season from player_game to avoid duplicate after merge with game_dates
    pg_input = player_game.drop(columns=["season"], errors="ignore")
    ratings = compute_player_ratings(pg_input, game_dates)

    # ── Build player → team → opponent Elo mapping ──
    # From PA data: each batter/pitcher appears in a game on a specific team
    # half_inning == "top" means away team batting, "bottom" means home team batting
    print("Building player-team-opponent mapping...")

    # Get team assignment per player per game from PA data
    batter_teams = pa[["game_id", "batter_id", "half_inning"]].drop_duplicates()
    batter_teams["is_home"] = (batter_teams["half_inning"].str.lower() == "bottom").astype(int)
    batter_teams = batter_teams.rename(columns={"batter_id": "player_id"})

    pitcher_teams = pa[["game_id", "pitcher_id", "half_inning"]].drop_duplicates()
    # Pitcher is on the fielding team: top = home pitcher, bottom = away pitcher
    pitcher_teams["is_home"] = (pitcher_teams["half_inning"].str.lower() == "top").astype(int)
    pitcher_teams = pitcher_teams.rename(columns={"pitcher_id": "player_id"})

    player_team = pd.concat([
        batter_teams[["game_id", "player_id", "is_home"]],
        pitcher_teams[["game_id", "player_id", "is_home"]],
    ]).drop_duplicates()

    # Merge with Elo to get opponent's Elo
    elo_cols = games[["game_id", "elo_home", "elo_away"]].drop_duplicates()
    player_team = player_team.merge(elo_cols, on="game_id")
    # Opponent Elo = the other team's Elo
    player_team["opp_elo"] = np.where(
        player_team["is_home"] == 1,
        player_team["elo_away"],
        player_team["elo_home"],
    )

    # ── Merge ratings with opponent info ──
    print("Merging ratings with opponent Elo...")
    merged = ratings.merge(
        player_team[["game_id", "player_id", "opp_elo", "is_home"]],
        on=["game_id", "player_id"],
        how="inner",
    )
    merged = merged.merge(game_dates[["game_id", "game_date"]], on="game_id")
    merged = merged.sort_values(["player_id", "game_date"])

    # ── Compute rolling average opponent Elo per player ──
    # Use same EWMA halflife as batting ratings for fair comparison
    alpha = 1 - np.exp(-np.log(2) / config.EWMA_HALFLIFE_BATTER)

    print("Computing rolling opponent Elo per player...")
    rolling_opp_elo = []
    for pid, pdf in merged.groupby("player_id"):
        ewma_opp = np.zeros(len(pdf))
        opp_elos = pdf["opp_elo"].values
        seasons = pdf["season"].values
        for i in range(1, len(pdf)):
            prior = ewma_opp[i - 1]
            if seasons[i] != seasons[i - 1]:
                prior = prior * 0.6 + 1500 * 0.4  # same season regress
            ewma_opp[i] = alpha * opp_elos[i - 1] + (1 - alpha) * prior
        pdf = pdf.copy()
        pdf["rolling_opp_elo"] = ewma_opp
        rolling_opp_elo.append(pdf)

    df = pd.concat(rolling_opp_elo)

    # ── Filter to meaningful samples ──
    # Skip early games (EWMA hasn't warmed up) and players with few games
    df = df[df["games_played"] >= 20].copy()

    # Center opponent Elo around 1500 for interpretability
    df["opp_elo_centered"] = df["rolling_opp_elo"] - 1500

    # ── Analysis ──
    print("\n" + "=" * 70)
    print("SOS CONTAMINATION IN RE PLAYER RATINGS")
    print("=" * 70)

    # 1. Overall correlation: batting rating vs rolling opponent Elo
    mask_bat = df["batting_rating"].abs() > 0.001  # has meaningful batting rating
    bat_df = df[mask_bat]

    r_bat, p_bat = stats.pearsonr(bat_df["opp_elo_centered"], bat_df["batting_rating"])
    print(f"\n1. BATTING RATING vs Rolling Opponent Elo")
    print(f"   N = {len(bat_df):,} player-games")
    print(f"   Pearson r = {r_bat:.4f}  (p = {p_bat:.2e})")
    print(f"   Direction: {'weak opponents → higher rating' if r_bat < 0 else 'weak opponents → lower rating'}")

    # 2. Pitching rating vs rolling opponent Elo
    mask_pitch = df["pitching_rating"].abs() > 0.001
    pitch_df = df[mask_pitch]

    r_pitch, p_pitch = stats.pearsonr(pitch_df["opp_elo_centered"], pitch_df["pitching_rating"])
    print(f"\n2. PITCHING RATING vs Rolling Opponent Elo")
    print(f"   N = {len(pitch_df):,} player-games")
    print(f"   Pearson r = {r_pitch:.4f}  (p = {p_pitch:.2e})")
    print(f"   Direction: {'weak opponents → higher rating' if r_pitch < 0 else 'strong opponents → higher rating'}")

    # 3. Quantile analysis: split players by opponent quality quintile
    print(f"\n3. BATTING RATING BY OPPONENT QUALITY QUINTILE")
    bat_df = bat_df.copy()
    bat_df["opp_q"] = pd.qcut(bat_df["opp_elo_centered"], 5, labels=False)
    q_stats = bat_df.groupby("opp_q").agg(
        mean_bat_rating=("batting_rating", "mean"),
        median_bat_rating=("batting_rating", "median"),
        mean_opp_elo=("rolling_opp_elo", "mean"),
        count=("batting_rating", "count"),
    )
    print(f"   {'Quintile':>8} {'Opp Elo':>8} {'Mean BatRat':>12} {'Median BatRat':>14} {'N':>8}")
    for q, row in q_stats.iterrows():
        label = ["Weakest", "Weak", "Average", "Strong", "Strongest"][q]
        print(f"   {label:>8} {row['mean_opp_elo']:8.0f} {row['mean_bat_rating']:12.4f} {row['median_bat_rating']:14.4f} {row['count']:8.0f}")

    spread = q_stats["mean_bat_rating"].iloc[0] - q_stats["mean_bat_rating"].iloc[-1]
    print(f"\n   Spread (weakest - strongest opp): {spread:+.4f}")

    # 4. Same for pitching
    print(f"\n4. PITCHING RATING BY OPPONENT QUALITY QUINTILE")
    pitch_df = pitch_df.copy()
    pitch_df["opp_q"] = pd.qcut(pitch_df["opp_elo_centered"], 5, labels=False)
    q_stats_p = pitch_df.groupby("opp_q").agg(
        mean_pitch_rating=("pitching_rating", "mean"),
        median_pitch_rating=("pitching_rating", "median"),
        mean_opp_elo=("rolling_opp_elo", "mean"),
        count=("pitching_rating", "count"),
    )
    print(f"   {'Quintile':>8} {'Opp Elo':>8} {'Mean PitRat':>12} {'Median PitRat':>14} {'N':>8}")
    for q, row in q_stats_p.iterrows():
        label = ["Weakest", "Weak", "Average", "Strong", "Strongest"][q]
        print(f"   {label:>8} {row['mean_opp_elo']:8.0f} {row['mean_pitch_rating']:12.4f} {row['median_pitch_rating']:14.4f} {row['count']:8.0f}")

    spread_p = q_stats_p["mean_pitch_rating"].iloc[0] - q_stats_p["mean_pitch_rating"].iloc[-1]
    print(f"\n   Spread (weakest - strongest opp): {spread_p:+.4f}")

    # 5. Within-player analysis: does the SAME player's rating vary with opp quality?
    print(f"\n5. WITHIN-PLAYER ANALYSIS (controls for talent)")
    print(f"   For each player, correlate their game-to-game rating with opp Elo")

    within_corrs_bat = []
    within_corrs_pitch = []
    for pid, pdf in df.groupby("player_id"):
        if len(pdf) < 30:
            continue
        if pdf["batting_rating"].std() > 0.001 and pdf["opp_elo_centered"].std() > 0:
            r, _ = stats.pearsonr(pdf["opp_elo_centered"], pdf["batting_rating"])
            within_corrs_bat.append(r)
        if pdf["pitching_rating"].std() > 0.001 and pdf["opp_elo_centered"].std() > 0:
            r, _ = stats.pearsonr(pdf["opp_elo_centered"], pdf["pitching_rating"])
            within_corrs_pitch.append(r)

    if within_corrs_bat:
        mean_r = np.mean(within_corrs_bat)
        median_r = np.median(within_corrs_bat)
        pct_neg = np.mean(np.array(within_corrs_bat) < 0) * 100
        t_stat, t_p = stats.ttest_1samp(within_corrs_bat, 0)
        print(f"   Batting:  N={len(within_corrs_bat)} players, mean r={mean_r:.4f}, median r={median_r:.4f}")
        print(f"             {pct_neg:.0f}% negative (weak opp → higher rating)")
        print(f"             t-test vs 0: t={t_stat:.2f}, p={t_p:.2e}")

    if within_corrs_pitch:
        mean_r = np.mean(within_corrs_pitch)
        median_r = np.median(within_corrs_pitch)
        pct_neg = np.mean(np.array(within_corrs_pitch) < 0) * 100
        t_stat, t_p = stats.ttest_1samp(within_corrs_pitch, 0)
        print(f"   Pitching: N={len(within_corrs_pitch)} players, mean r={mean_r:.4f}, median r={median_r:.4f}")
        print(f"             {pct_neg:.0f}% negative (weak opp → higher rating)")
        print(f"             t-test vs 0: t={t_stat:.2f}, p={t_p:.2e}")

    # 6. Practical magnitude: how much does SOS bias matter in Elo-equivalent points?
    print(f"\n6. PRACTICAL MAGNITUDE")
    # A 100-point Elo difference ≈ 64% win probability
    # What's the RE rating spread across 1 SD of opponent Elo variation?
    opp_std = bat_df["opp_elo_centered"].std()
    bat_bias_per_100_elo = r_bat * bat_df["batting_rating"].std() / opp_std * 100
    print(f"   Opponent Elo SD: {opp_std:.0f} points")
    print(f"   Batting rating change per 100 Elo of opp quality: {bat_bias_per_100_elo:.4f}")
    print(f"   Batting rating SD: {bat_df['batting_rating'].std():.4f}")
    print(f"   SOS bias as % of batting rating SD: {abs(bat_bias_per_100_elo) / bat_df['batting_rating'].std() * 100:.1f}%")

    if within_corrs_pitch:
        pitch_bias_per_100 = r_pitch * pitch_df["pitching_rating"].std() / pitch_df["opp_elo_centered"].std() * 100
        print(f"   Pitching rating change per 100 Elo of opp quality: {pitch_bias_per_100:.4f}")
        print(f"   SOS bias as % of pitching rating SD: {abs(pitch_bias_per_100) / pitch_df['pitching_rating'].std() * 100:.1f}%")


if __name__ == "__main__":
    main()
