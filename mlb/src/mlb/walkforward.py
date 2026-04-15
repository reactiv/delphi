#!/usr/bin/env python3
"""Walk-forward evaluation for MLB game prediction.

Orchestrates the full pipeline: data loading, feature engineering,
base model training, OOF stacking, and evaluation.

MLB port of compare_walkforward.py.

Usage:
    uv run mlb/walkforward.py
    uv run mlb/walkforward.py --test-season 2024
"""
from __future__ import annotations

import sys, argparse, warnings, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from mlb import config
from mlb.run_expectancy import (
    train_run_expectancy, score_plate_appearances,
    compute_half_inning_runs, prepare_pa_features,
)
from mlb.run_value import compute_run_values, assign_credit, aggregate_player_game
from mlb.player_ratings import compute_player_ratings, compute_statcast_ratings
from mlb.game_predict import add_starter_ids, compute_elo, compute_bullpen_game_scores, compute_rest_days, compute_park_factors, compute_venue_hfa, compute_game_features, evaluate
from mlb.features import (
    compute_team_game_stats, compute_rolling_features,
    get_rolling_feature_columns,
)
from mlb.skill import compute_skill_features, get_skill_feature_columns
from mlb.starting_pitcher import compute_sp_rolling_features, compute_sp_velocity_features, get_sp_feature_columns
from mlb.roster_projection import build_projected_team_assignments, build_actual_team_assignments
from mlb.player_skill import compute_player_skill_features, get_player_skill_columns
from mlb.platoon import compute_platoon_features, get_platoon_columns
from mlb.bullpen import compute_bullpen_features, get_bullpen_columns
from mlb.statcast_features import compute_statcast_features, get_statcast_feature_columns
from mlb.stuff_model import compute_stuff_features, get_stuff_feature_columns
from mlb.xwoba_model import compute_xwoba_features, get_xwoba_feature_columns
from mlb.pitch_command import compute_command_features, get_command_feature_columns
from mlb.pitch_sequence import compute_sequence_features, get_sequence_feature_columns
from mlb.hierarchical_bayes import compute_hierarchical_features, get_hierarchical_feature_columns


# ── Data Loading ──

def load_games() -> pd.DataFrame:
    path = config.PARSED_DIR / "games.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No games data at {path}. Run parse_raw.py first.")
    df = pd.read_parquet(path)
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df


def load_player_stats() -> pd.DataFrame:
    path = config.PARSED_DIR / "player_game_stats.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_plate_appearances() -> pd.DataFrame:
    path = config.PARSED_DIR / "plate_appearances.parquet"
    if path.exists():
        return pd.read_parquet(path)
    # Try per-season files
    files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    if files:
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return pd.DataFrame()


def load_pitches() -> pd.DataFrame:
    path = config.PARSED_DIR / "pitches.parquet"
    if path.exists():
        return pd.read_parquet(path)
    # Try per-season files
    files = sorted(config.PARSED_DIR.glob("pitches_*.parquet"))
    if files:
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return pd.DataFrame()


def load_odds() -> pd.DataFrame:
    path = config.PARSED_DIR / "odds.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_sportsbook_odds() -> pd.DataFrame:
    """Load historical sportsbook closing odds (median implied probability).

    Returns DataFrame with game_date, home_team_name, away_team_name, market_prob.
    """
    path = config.PROJECT_ROOT / "sportsbook_odds_all.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["market_prob"])

    return df[["date", "home_team_full", "away_team_full", "market_prob"]].rename(
        columns={"date": "game_date", "home_team_full": "home_team_name",
                 "away_team_full": "away_team_name"}
    )


# ── VAEP-equivalent pipeline ──

def compute_re_features(games: pd.DataFrame,
                         pa: pd.DataFrame,
                         pitches: pd.DataFrame,
                         test_season: int,
                         player_stats: pd.DataFrame | None = None,
                         actual_lineups: bool = True,
                         ) -> tuple[pd.DataFrame, list[str]]:
    """Run the full RE → run value → player ratings → team features pipeline.

    Walk-forward safe: RE model trained only on pre-test seasons.
    Uses projected rosters (not actual PA data) for team assignment.
    """
    if len(pa) == 0:
        print("  No plate appearance data — skipping RE pipeline")
        return games, []

    # Train RE model on pre-test seasons
    train_games = games[games["season"] < test_season]
    train_gids = set(train_games["game_id"])

    print(f"  Training RE model on seasons < {test_season} ({len(train_gids)} games)...")
    cache_path = config.MODELS_DIR / f"re_model_huber_ens_{test_season}.cbm"
    re_model = train_run_expectancy(pa, train_gids, games=games, cache_path=cache_path, n_seeds=3)

    # Score all PAs
    print(f"  Scoring {len(pa)} plate appearances...")
    scored_pa = score_plate_appearances(pa, re_model)

    # Add proper runs_on_pa from result heuristics (HR + singles/doubles scoring runners)
    from mlb.run_expectancy import enrich_pa_with_scores
    enriched_pa = enrich_pa_with_scores(pa, games)
    scored_pa["runs_on_pa"] = enriched_pa["runs_on_pa"].values

    # Compute run values
    print(f"  Computing run values...")
    pa_with_rv = compute_run_values(scored_pa)

    # Credit assignment
    print(f"  Assigning credit...")
    credits = assign_credit(pa_with_rv)

    # Aggregate to player-game
    print(f"  Aggregating to player-game...")
    player_game = aggregate_player_game(credits)

    # Player ratings (EWMA, shifted by 1)
    print(f"  Computing player ratings...")
    game_dates = games[["game_id", "game_date"]].drop_duplicates()
    ratings = compute_player_ratings(player_game, game_dates)

    # Count-skill ratings (wOBA-delta per pitch, captures count management)
    if len(pitches) > 0:
        from mlb.count_value import compute_count_woba_matrix, compute_count_skill_per_game, compute_count_ratings
        print(f"  Computing count-skill ratings (wOBA-delta per pitch)...")
        count_woba = compute_count_woba_matrix(pitches, pa, train_gids)
        if count_woba:
            count_skill = compute_count_skill_per_game(pitches, pa, count_woba)
            count_ratings_df = compute_count_ratings(count_skill, game_dates, halflife=50)
            if len(count_ratings_df) > 0:
                ratings = ratings.merge(
                    count_ratings_df[["game_id", "player_id", "count_bat_rating", "count_pitch_rating"]],
                    on=["game_id", "player_id"], how="left"
                )
                ratings["count_bat_rating"] = ratings["count_bat_rating"].fillna(0)
                ratings["count_pitch_rating"] = ratings["count_pitch_rating"].fillna(0)
                print(f"    Count wOBA matrix: {len(count_woba)} states, {len(count_ratings_df)} player-game ratings")

    # Statcast ratings
    sc_ratings = None
    if len(pitches) > 0:
        print(f"  Computing Statcast ratings...")
        sc_ratings = compute_statcast_ratings(pitches, game_dates)

    # Rosters for team assignment
    projected = None
    if actual_lineups:
        print(f"  Using actual rosters...")
        projected = build_actual_team_assignments(pa, games)
    elif player_stats is not None:
        print(f"  Building projected rosters...")
        projected = build_projected_team_assignments(player_stats, games)

    # Team features
    print(f"  Computing team features from projected rosters...")
    games_with_feats = compute_game_features(
        games, ratings, player_game, projected, sc_ratings
    )

    # Use fixed RE column list (not subtraction) so re-runs per fold work
    # Pure state-value-delta features only — no Statcast (that's the statcast model's job)
    RE_FEATURE_COLS = [
        "home_bat_mean", "away_bat_mean", "bat_diff",
        "home_bat_max", "away_bat_max", "bat_max_diff",
        "home_bat_top3", "away_bat_top3", "bat_top3_diff",
        "home_bat_std", "away_bat_std",
        "home_sp_rating", "away_sp_rating", "sp_diff",
        "home_bp_mean", "away_bp_mean", "bp_diff",
        "home_total_mean", "away_total_mean", "total_diff",
        "home_count_bat", "away_count_bat", "count_bat_diff",
        "home_count_bat_max", "away_count_bat_max", "count_bat_max_diff",
        "home_count_bat_top3", "away_count_bat_top3", "count_bat_top3_diff",
        "home_sp_count_skill", "away_sp_count_skill", "sp_count_diff",
        "home_bp_count_skill", "away_bp_count_skill", "bp_count_diff",
        "month",
    ]
    re_cols = [c for c in RE_FEATURE_COLS if c in games_with_feats.columns]
    return games_with_feats, re_cols


# ── Base model training ──

def train_lgb(X_train, y_train, X_test, params=None, X_val=None, y_val=None,
              sample_weight=None):
    """Train LightGBM with optional early stopping and return test predictions."""
    if params is None:
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "n_estimators": 500,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "min_child_samples": 30,
            "verbose": -1,
            "random_state": 42,
        }

    model = lgb.LGBMClassifier(**params)
    fit_params = {}
    if X_val is not None and y_val is not None:
        fit_params["eval_set"] = [(X_val, y_val)]
        fit_params["callbacks"] = [lgb.early_stopping(30, verbose=False)]
    if sample_weight is not None:
        fit_params["sample_weight"] = sample_weight
    model.fit(X_train, y_train, **fit_params)
    return model.predict_proba(X_test)[:, 1], model


# ── Main Walk-Forward ──

def run_walkforward(test_seasons: list[int] | None = None, actual_lineups: bool = True,
                    only_models: set[str] | None = None,
                    fixed_train_cutoff: int | None = None):
    """Run full walk-forward evaluation.

    Args:
        only_models: If set, only train these base models (e.g. {"re_model"}).
            Skips feature engineering for unused models. The ensemble still runs
            but only over the requested models.
        fixed_train_cutoff: If set, train RE model once on seasons < cutoff
            (e.g. 2021) and reuse for all test folds. Much faster for multi-season
            evaluation where game state values don't change much between years.
    """
    print("=" * 70)
    label = f"MLB Walk-Forward Evaluation{' (ACTUAL LINEUPS)' if actual_lineups else ''}"
    if only_models:
        label += f" [only: {', '.join(sorted(only_models))}]"
    print(label)
    print("=" * 70)

    # Load data
    print("\nLoading data...")
    games = load_games()
    player_stats = load_player_stats()
    pa = load_plate_appearances()
    pitches = load_pitches()
    odds = load_odds()

    print(f"  Games: {len(games)}")
    print(f"  Player stats: {len(player_stats)}")
    print(f"  Plate appearances: {len(pa)}")
    print(f"  Pitches: {len(pitches)}")
    print(f"  Odds: {len(odds)}")
    print(f"  Seasons: {sorted(games['season'].unique())}")

    test_seasons = test_seasons or config.TEST_SEASONS
    # Filter to seasons we actually have
    available = set(games["season"].unique())
    test_seasons = [s for s in test_seasons if s in available]

    if not test_seasons:
        print("No test seasons available!")
        return

    # ── Model dependency map (which feature engineering each model needs) ──
    # Used to skip expensive computation when only_models is set
    _MODEL_DEPS = {
        "elo":      {"elo", "rest", "park", "platoon", "bullpen", "calendar", "streaks"},
        "tskill":   {"skill"},
        "baseline": {"rolling"},
        "advanced": {"rolling", "xwoba"},  # xwoba computed per-fold below
        "sp_model": {"sp", "stuff", "command", "sequence"},  # stuff/xwoba per-fold
        "pskill":   {"pskill"},  # per-fold
        "re_model": {"re", "hb"},  # re + hb per-fold
        "statcast": {"statcast"},
        "matchup":  {"elo", "re", "sp", "park"},
    }

    # Determine which feature groups to compute
    if only_models:
        needed_deps: set[str] = set()
        for m in only_models:
            needed_deps |= _MODEL_DEPS.get(m, set())
        # Rosters are needed by many — always build if any player-level model is requested
        need_rosters = bool(needed_deps & {"re", "hb", "sp", "stuff", "pskill", "statcast",
                                            "command", "sequence", "platoon", "xwoba"})
    else:
        needed_deps = None  # compute everything
        need_rosters = True

    def _need(dep: str) -> bool:
        return needed_deps is None or dep in needed_deps

    # ── Feature Engineering (computed once across all seasons) ──
    print("\n--- Feature Engineering ---")

    # Elo (also needed by matchup)
    elo_cols = []
    if _need("elo"):
        print("Adding starter IDs...")
        games = add_starter_ids(games, pa)
        print("Computing bullpen game scores (for Elo overlay)...")
        games = compute_bullpen_game_scores(games, pa)
        print("Computing Elo ratings (538-tuned: K=6, SP+BP overlays)...")
        games = compute_elo(games)
        elo_cols = ["elo_home", "elo_away", "elo_diff", "elo_prob",
                    "sp_adj_home", "sp_adj_away", "sp_adj_diff", "bp_adj_diff",
                    "elo_velocity_home", "elo_velocity_away", "elo_velocity_diff",
                    "elo_volatility_home", "elo_volatility_away", "elo_volatility_diff"]

    # Rest days
    rest_cols = []
    if _need("rest"):
        print("Computing rest days...")
        games = compute_rest_days(games)
        rest_cols = ["home_rest", "away_rest", "home_b2b", "away_b2b", "rest_diff", "series_game"]

    # Park factors
    park_cols = []
    if _need("park"):
        print("Computing park factors...")
        games = compute_park_factors(games)
        park_cols = ["park_factor"]

    # OpenSkill team ratings
    skill_cols = []
    if _need("skill"):
        print("Computing OpenSkill team ratings...")
        games = compute_skill_features(games)
        skill_cols = get_skill_feature_columns(games)

    # Rolling box score features
    rolling_cols = []
    if _need("rolling"):
        print("Computing rolling features...")
        team_stats = compute_team_game_stats(player_stats, games) if len(player_stats) > 0 else None
        games = compute_rolling_features(games, team_stats)
        rolling_cols = get_rolling_feature_columns(games)

    # Rosters (built once, used by all downstream models)
    projected = None
    if need_rosters:
        if actual_lineups and len(pa) > 0:
            print("Building ACTUAL rosters from lineup data...")
            projected = build_actual_team_assignments(pa, games)
        elif len(player_stats) > 0:
            print("Building projected rosters...")
            projected = build_projected_team_assignments(player_stats, games)

    # Starting pitcher features
    sp_cols = []
    if _need("sp"):
        print("Computing SP rolling features...")
        if len(player_stats) > 0:
            games = compute_sp_rolling_features(games, player_stats,
                                                 roster_assignments=projected)
        if len(pitches) > 0 and len(player_stats) > 0:
            print("Computing SP velocity features...")
            games = compute_sp_velocity_features(games, pitches, player_stats,
                                                  roster_assignments=projected)
        sp_cols = get_sp_feature_columns(games)

    # Platoon advantage
    platoon_cols = []
    if _need("platoon"):
        if len(pa) > 0 and len(player_stats) > 0:
            print("Computing platoon features...")
            games = compute_platoon_features(games, player_stats, pa, projected)
        platoon_cols = get_platoon_columns(games)

    # Bullpen availability
    bullpen_cols = []
    if _need("bullpen"):
        if len(player_stats) > 0:
            print("Computing bullpen availability...")
            games = compute_bullpen_features(games, player_stats)
        bullpen_cols = get_bullpen_columns(games)

    # Statcast pitch-level features
    statcast_cols = []
    if _need("statcast"):
        if len(pitches) > 0 and len(pa) > 0:
            print("Computing Statcast pitch-level features...")
            games, _ = compute_statcast_features(games, pitches, pa, player_stats,
                                                      roster_assignments=projected)
        statcast_cols = get_statcast_feature_columns(games)

    # Pitch command features
    command_cols = []
    if _need("command"):
        if len(pitches) > 0 and len(pa) > 0:
            print("Computing pitch command features...")
            games, _ = compute_command_features(games, pitches, pa, projected)
        command_cols = get_command_feature_columns(games)

    # Pitch sequence features
    sequence_cols = []
    if _need("sequence"):
        if len(pitches) > 0 and len(pa) > 0:
            print("Computing pitch sequence features...")
            games, _ = compute_sequence_features(games, pitches, pa, projected)
        sequence_cols = get_sequence_feature_columns(games)

    # Calendar features
    if _need("calendar"):
        games["day_of_week"] = pd.to_datetime(games["game_date"]).dt.dayofweek
        games["month"] = pd.to_datetime(games["game_date"]).dt.month
        games["is_weekend"] = (games["day_of_week"] >= 5).astype(int)

    # Win/loss streaks
    if _need("streaks"):
        games_sorted = games.sort_values("game_date").copy()
        for side, team_col, result_col in [("home", "home_team_name", "home_win"),
                                             ("away", "away_team_name", "home_win")]:
            streaks = []
            team_streak = {}
            team_season = {}
            for _, row in games_sorted.iterrows():
                team = row[team_col]
                season = row["season"]
                if team_season.get(team) != season:
                    team_streak[team] = 0
                    team_season[team] = season
                streaks.append(team_streak.get(team, 0))
                won = row[result_col] if side == "home" else (1 - row[result_col]) if pd.notna(row[result_col]) else None
                if won is not None and not pd.isna(won):
                    cur = team_streak.get(team, 0)
                    if won == 1:
                        team_streak[team] = max(cur, 0) + 1
                    else:
                        team_streak[team] = min(cur, 0) - 1
            games_sorted[f"{side}_streak"] = streaks
        games["home_streak"] = games_sorted["home_streak"].values
        games["away_streak"] = games_sorted["away_streak"].values
        games["streak_diff"] = games["home_streak"] - games["away_streak"]

    # Filter to regular season for prediction
    games = games[games["season_type"] == "regular"].copy()

    # ── Sportsbook closing line as feature ──
    market_cols = []
    sb_odds = load_sportsbook_odds()
    if len(sb_odds) > 0:
        # Normalize Cleveland Indians → Guardians for pre-2022 matching
        home_norm = games["home_team_name"].replace("Cleveland Indians", "Cleveland Guardians")
        away_norm = games["away_team_name"].replace("Cleveland Indians", "Cleveland Guardians")
        game_dates = pd.to_datetime(games["game_date"])

        # Build lookup keyed on (date, home, away) → market_prob
        # Use first match for doubleheaders (same odds for both games)
        sb_deduped = sb_odds.drop_duplicates(
            subset=["game_date", "home_team_name", "away_team_name"], keep="first"
        )
        lookup = sb_deduped.set_index(["game_date", "home_team_name", "away_team_name"])["market_prob"]
        lookup_key = list(zip(game_dates, home_norm, away_norm))
        games["market_prob"] = [
            lookup[k] if k in lookup.index else np.nan
            for k in lookup_key
        ]

        n_matched = games["market_prob"].notna().sum()
        print(f"  Sportsbook odds matched: {n_matched}/{len(games)} ({n_matched/len(games)*100:.1f}%)")
        market_cols = ["market_prob"]
    else:
        print("  No sportsbook odds file found — skipping market_prob feature")

    # Compute temporal features early (before RE feature computation)
    games["month"] = pd.to_datetime(games["game_date"]).dt.month

    # ── Pre-compute RE + HB features once if using fixed training cutoff ──
    re_cols_fixed = []
    if fixed_train_cutoff and _need("re"):
        print(f"\n--- Fixed-train RE: training on seasons < {fixed_train_cutoff} ---")
        games_re, re_cols_fixed = compute_re_features(
            games, pa, pitches, fixed_train_cutoff,
            player_stats=player_stats, actual_lineups=actual_lineups)
        for col in re_cols_fixed:
            if col in games_re.columns:
                games[col] = games_re[col]

    if fixed_train_cutoff and _need("hb"):
        print(f"  Computing fixed-train HB features (cutoff={fixed_train_cutoff})...")
        # Rosters needed for HB
        if projected is None and actual_lineups and len(pa) > 0:
            projected = build_actual_team_assignments(pa, games)
        games, _ = compute_hierarchical_features(games, pa, fixed_train_cutoff, projected)

    # ── Walk-Forward Loop ──
    print(f"\n--- Walk-Forward Evaluation ({len(test_seasons)} folds) ---")
    all_results = []

    for test_season in test_seasons:
        print(f"\n{'='*50}")
        print(f"Test Season: {test_season}")
        print(f"{'='*50}")

        # RE pipeline: skip if already computed with fixed cutoff
        re_cols = re_cols_fixed
        if not fixed_train_cutoff and _need("re"):
            re_existing = [c for c in games.columns if c in {
                "home_bat_mean", "away_bat_mean", "bat_diff",
                "home_bat_max", "away_bat_max", "bat_max_diff",
                "home_bat_top3", "away_bat_top3", "bat_top3_diff",
                "home_bat_std", "away_bat_std",
                "home_sp_rating", "away_sp_rating", "sp_diff",
                "home_bp_mean", "away_bp_mean", "bp_diff",
                "home_total_mean", "away_total_mean", "total_diff",
                "home_sc_exit_velo", "away_sc_exit_velo",
                "home_sc_whiff_rate", "away_sc_whiff_rate",
            }]
            if re_existing:
                games = games.drop(columns=re_existing)

            games_re, re_cols = compute_re_features(games, pa, pitches, test_season,
                                                           player_stats=player_stats,
                                                           actual_lineups=actual_lineups)
            for col in re_cols:
                if col in games_re.columns:
                    games[col] = games_re[col].values

        # Stuff+ model (walk-forward safe: trained on seasons < test_season)
        stuff_cols = []
        if _need("stuff"):
            if len(pitches) > 0 and len(pa) > 0:
                print("  Computing Stuff+ features...")
                stuff_existing = [c for c in games.columns if "stuff_plus" in c]
                if stuff_existing:
                    games = games.drop(columns=stuff_existing)
                games, stuff_cols_fold = compute_stuff_features(games, pitches, pa, test_season, projected)
            stuff_cols = get_stuff_feature_columns(games)

        # xwOBA model (walk-forward safe: trained on seasons < test_season)
        xwoba_cols = []
        if _need("xwoba"):
            if len(pitches) > 0 and len(pa) > 0:
                print("  Computing xwOBA features...")
                xwoba_existing = [c for c in games.columns if "xwoba" in c.lower()]
                if xwoba_existing:
                    games = games.drop(columns=xwoba_existing)
                games, xwoba_cols_fold = compute_xwoba_features(games, pitches, pa, test_season, projected)
            xwoba_cols = get_xwoba_feature_columns(games)

        # Hierarchical Bayes shrunk player ratings (walk-forward safe)
        # Skip if already computed with fixed cutoff
        hb_cols = []
        if _need("hb"):
            hb_existing_cols = get_hierarchical_feature_columns(games)
            if fixed_train_cutoff and hb_existing_cols:
                hb_cols = hb_existing_cols  # reuse from fixed pre-computation
            elif len(pa) > 0:
                print("  Computing hierarchical Bayes features...")
                hb_existing = [c for c in games.columns if "hb_" in c]
                if hb_existing:
                    games = games.drop(columns=hb_existing)
                hb_season = fixed_train_cutoff or test_season
                games, hb_cols_fold = compute_hierarchical_features(games, pa, hb_season, projected)
                hb_cols = get_hierarchical_feature_columns(games)

        # PSkill (walk-forward safe internally: PScore trained on seasons < test)
        pskill_cols = []
        if _need("pskill"):
            print("  Computing player skill features...")
            if len(player_stats) > 0:
                games = compute_player_skill_features(games, player_stats, test_season,
                                                           actual_assignments=projected)
            pskill_cols = get_player_skill_columns(games)

        # Train/test split
        train = games[games["season"] < test_season].dropna(subset=["home_win"])
        test = games[games["season"] == test_season].dropna(subset=["home_win"])


        if len(train) < 100 or len(test) < 50:
            print(f"  Insufficient data: {len(train)} train, {len(test)} test — skipping")
            continue

        y_train = train["home_win"].values
        y_test = test["home_win"].values

        # Temporal sample weights: exponential decay, halflife = 2 seasons (~4860 games)
        # Recent games count more than old ones
        train_dates = pd.to_datetime(train["game_date"])
        max_date = train_dates.max()
        days_ago = (max_date - train_dates).dt.days.values.astype(float)
        halflife_days = 1 * 365  # 1 season
        sample_weights = np.exp(-np.log(2) * days_ago / halflife_days)

        print(f"  Train: {len(train)} games, Test: {len(test)} games")
        print(f"  Home win rate: train={y_train.mean():.3f}, test={y_test.mean():.3f}")

        # ── Simple Ensemble: market + Elo at fixed weights ──
        # Validated in scripts/ensemble_experiment.py: no pipeline model adds
        # statistically significant signal over this 2-signal blend.
        # See ELO_538_BASELINE.md for Elo ceiling analysis.

        w_mkt = config.ENSEMBLE_MARKET_WEIGHT
        w_elo = config.ENSEMBLE_ELO_WEIGHT

        elo_prob = test["elo_prob"].values
        elo_auc = roc_auc_score(y_test, elo_prob)
        elo_ll = log_loss(y_test, elo_prob.clip(0.01, 0.99))
        print(f"  {'Elo538':>12s}: LL={elo_ll:.4f}  AUC={elo_auc:.4f}")

        has_market = "market_prob" in test.columns and test["market_prob"].notna().sum() > 50
        if has_market:
            mkt_valid = test["market_prob"].notna()
            mkt_prob = test.loc[mkt_valid, "market_prob"].values
            mkt_auc = roc_auc_score(test.loc[mkt_valid, "home_win"].values, mkt_prob)
            mkt_ll = log_loss(test.loc[mkt_valid, "home_win"].values, mkt_prob.clip(0.01, 0.99))
            print(f"  {'Market':>12s}: LL={mkt_ll:.4f}  AUC={mkt_auc:.4f}  "
                  f"({mkt_valid.sum()}/{len(test)} games)")

            # Blend: use market+elo where market available, elo alone otherwise
            final_pred = np.where(
                test["market_prob"].notna(),
                w_mkt * test["market_prob"].values + w_elo * elo_prob,
                elo_prob,
            )
        else:
            print(f"  No market odds — using Elo alone")
            final_pred = elo_prob

        final_ll = log_loss(y_test, final_pred.clip(0.01, 0.99))
        final_auc = roc_auc_score(y_test, final_pred)

        print(f"\n  BLEND ({w_mkt:.0%} mkt + {w_elo:.0%} elo): "
              f"LL={final_ll:.4f}  AUC={final_auc:.4f}")

        # Naive baseline
        naive_prob = y_train.mean()
        naive_ll = log_loss(y_test, np.full(len(y_test), naive_prob))
        print(f"  Naive (home={naive_prob:.3f}): LL={naive_ll:.4f}")

        all_results.append({
            "test_season": test_season,
            "n_train": len(train),
            "n_test": len(test),
            "log_loss": final_ll,
            "auc": final_auc,
            "naive_ll": naive_ll,
        })

        # Save per-game predictions
        pred_df = test[["game_id"]].copy()
        pred_df["elo_prob"] = elo_prob
        if has_market:
            pred_df["market_prob"] = test["market_prob"].values
        pred_df["model_prob"] = final_pred
        pred_df["home_win"] = y_test
        pred_df["test_season"] = test_season
        pred_path = config.PROJECT_ROOT / f"predictions_{test_season}.csv"
        pred_df.to_csv(pred_path, index=False)

    # ── Summary ──
    if all_results:
        print(f"\n{'='*70}")
        print("SUMMARY")
        print(f"{'='*70}")
        results_df = pd.DataFrame(all_results)
        for _, row in results_df.iterrows():
            print(f"  {int(row['test_season'])}: LL={row['log_loss']:.4f}  "
                  f"AUC={row['auc']:.4f}  (n={int(row['n_test'])})")

        # Weighted mean
        weights = results_df["n_test"].values
        mean_ll = np.average(results_df["log_loss"], weights=weights)
        mean_auc = np.average(results_df["auc"], weights=weights)
        print(f"\n  Weighted Mean: LL={mean_ll:.4f}  AUC={mean_auc:.4f}")

        # Save results
        out_path = config.PROJECT_ROOT / "results_walkforward.csv"
        results_df.to_csv(out_path, index=False)
        print(f"  Saved to {out_path}")


def _moneyline_to_prob(odds: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame | None:
    """Convert American moneyline odds to implied probabilities."""
    if "moneyline_home_odds" not in odds.columns:
        return None

    # Take the most recent odds per game (closest to game time)
    recent = odds.sort_values("updated_at").groupby("game_id").last().reset_index()

    ml_home = pd.to_numeric(recent["moneyline_home_odds"], errors="coerce")
    ml_away = pd.to_numeric(recent["moneyline_away_odds"], errors="coerce")

    valid = ml_home.notna() & ml_away.notna() & (ml_home != 0) & (ml_away != 0)
    recent = recent[valid].copy()
    ml_home = ml_home[valid]
    ml_away = ml_away[valid]

    # American odds to implied probability
    home_prob = np.where(
        ml_home > 0,
        100 / (ml_home + 100),
        -ml_home / (-ml_home + 100),
    )
    away_prob = np.where(
        ml_away > 0,
        100 / (ml_away + 100),
        -ml_away / (-ml_away + 100),
    )

    # Remove vig (normalize to sum to 1)
    total = home_prob + away_prob
    home_prob = home_prob / total

    recent["market_prob"] = home_prob

    # Merge with game results
    result = recent[["game_id", "market_prob"]].merge(
        games[["game_id", "home_win"]], on="game_id"
    )

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MLB walk-forward evaluation")
    parser.add_argument("--test-season", type=int, default=None,
                        help="Run only this test season")
    parser.add_argument("--actual-lineups", action="store_true",
                        help="Use actual lineups instead of projected rosters")
    parser.add_argument("--only-models", type=str, default=None,
                        help="Comma-separated list of base models to run (e.g. 're_model,matchup')")
    args = parser.parse_args()

    only = set(args.only_models.split(",")) if args.only_models else None
    seasons = [args.test_season] if args.test_season else None
    run_walkforward(seasons, actual_lineups=args.actual_lineups, only_models=only)
