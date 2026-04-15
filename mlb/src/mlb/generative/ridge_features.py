"""Walk-forward Ridge player coefficients, cached for arbitrary aggregation.

Monthly rolling: for each month of each test season, train Ridge on all
pitch data before that month (with exponential decay weights), then store
per-player coefficients.

Cache:
  data/features/ridge_batter_coefs.parquet  — (player_id, period) → 5 coefs
  data/features/ridge_pitcher_coefs.parquet — (player_id, period) → 5 coefs
  data/features/ridge_game_period.parquet   — game_id → period (which coefs to use)

Downstream code looks up the period for a game, then retrieves coefficients
for each player in the lineup and aggregates however it wants.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, MaxAbsScaler

from src.mlb import config
from src.mlb.game_predict import compute_park_factors

# Labels
LABEL_NAMES = [
    "is_strike", "is_ball", "is_in_zone", "is_chase",
    "is_contact", "is_barrel", "is_hard_hit", "is_quality_contact",
    "is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr",
    "is_fastball", "is_breaking", "is_offspeed", "is_high_velo",
]
# PA-outcome labels: train on last-pitch rows only
PA_LABELS = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]
# Pitch-quality labels: train on all pitches
QUALITY_LABELS = ["is_barrel", "is_hard_hit", "is_quality_contact", "is_strike", "is_chase"]
# All signal labels
ALL_SIGNAL_LABELS = PA_LABELS + QUALITY_LABELS
COEF_COLS = [
    "coef_K", "coef_BB", "coef_H", "coef_XBH", "coef_HR",
    "coef_barrel", "coef_hard_hit", "coef_quality_contact", "coef_strike", "coef_chase",
]
TEAM_COEF_COLS = [
    "team_coef_K", "team_coef_BB", "team_coef_H", "team_coef_XBH", "team_coef_HR",
    "team_coef_barrel", "team_coef_hard_hit", "team_coef_quality_contact",
    "team_coef_strike", "team_coef_chase",
]
_LABEL_TO_COL = dict(zip(ALL_SIGNAL_LABELS, COEF_COLS))
PA_LABEL_SET = set(PA_LABELS)

# Hyperparameters
RIDGE_C = 8.0
DECAY_HALFLIFE_DAYS = 1000

_WALK_RESULTS = {"walk", "intent walk", "hit by pitch", "catcher interference"}
_HIT_RESULTS = {"single", "double", "triple", "home run"}
_XBH_RESULTS = {"double", "triple", "home run"}
_HR_RESULTS = {"home run"}
_K_RESULTS = {"strikeout"}
_FASTBALL_TYPES = {"FF", "SI", "FC"}
_BREAKING_TYPES = {"SL", "CU", "KC", "ST", "SV", "CS"}
_OFFSPEED_TYPES = {"CH", "FS"}


def _load_and_label(season: int, games: pd.DataFrame,
                    bat_ratings: pd.DataFrame, pit_ratings: pd.DataFrame,
                    park_map: dict) -> pd.DataFrame:
    """Load pitches for a season, merge context, compute labels."""
    pitches = pd.read_parquet(config.PARSED_DIR / f"pitches_{season}.parquet")
    pa = pd.read_parquet(config.PARSED_DIR / f"plate_appearances_{season}.parquet")

    pa_cols = ["game_id", "pa_number", "outs", "batter_side", "pitcher_hand", "result"]
    df = pitches.merge(pa[pa_cols], on=["game_id", "pa_number"], how="left",
                       suffixes=("", "_pa"))
    if "batter_side_pa" in df.columns:
        df["batter_side"] = df["batter_side_pa"]
    if "pitcher_hand_pa" in df.columns:
        df["pitcher_hand"] = df["pitcher_hand_pa"]

    df = df.merge(bat_ratings[["game_id", "batter_id", "bat_rv_rate"]],
                  on=["game_id", "batter_id"], how="left")
    df = df.merge(pit_ratings[["game_id", "pitcher_id", "pit_rv_rate"]],
                  on=["game_id", "pitcher_id"], how="left")

    df["park_factor"] = df["game_id"].map(park_map).fillna(1.0)

    game_cols = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]]
    df = df.merge(game_cols, on="game_id", how="left")
    # Drop pitches from games not in games table (e.g. all-star, spring training)
    df = df.dropna(subset=["home_team_id", "away_team_id"])

    is_top = df["half_inning"] == "top"
    df["pitcher_team_id"] = np.where(is_top, df["home_team_id"], df["away_team_id"])
    df["batter_team_id"] = np.where(is_top, df["away_team_id"], df["home_team_id"])
    df["is_home"] = (~is_top).astype(int)

    df = df.sort_values(["game_id", "pa_number", "pitch_number"])
    df["is_last_pitch"] = ~df.duplicated(subset=["game_id", "pa_number"], keep="last")

    result_lower = df["result"].fillna("").str.strip().str.lower()

    # Pitch-quality labels (use correct column names from parsed data)
    df["is_strike"] = (df["pitch_call"] == "S").astype(np.float32)
    df["is_ball"] = (df["pitch_call"] == "B").astype(np.float32)
    df["is_in_zone"] = (df["strike_zone"].fillna(14) <= 9).astype(np.float32)
    df["is_chase"] = ((df["strike_zone"].fillna(14) > 9) & (df["pitch_call"] == "S")).astype(np.float32)
    df["is_contact"] = (df["pitch_call"] == "X").astype(np.float32)
    df["is_barrel"] = (df["is_barrel"].astype(str).str.lower() == "true").astype(np.float32)
    df["is_hard_hit"] = ((df["exit_velocity"] > 95) & (df["pitch_call"] == "X")).astype(np.float32)
    df["is_quality_contact"] = ((df["expected_batting_average"] > 0.5) & (df["pitch_call"] == "X")).astype(np.float32)

    # PA-outcome labels
    df["is_strikeout"] = result_lower.isin(_K_RESULTS).astype(np.float32)
    df["is_walk"] = result_lower.isin(_WALK_RESULTS).astype(np.float32)
    df["is_hit"] = result_lower.isin(_HIT_RESULTS).astype(np.float32)
    df["is_xbh"] = result_lower.isin(_XBH_RESULTS).astype(np.float32)
    df["is_hr"] = result_lower.isin(_HR_RESULTS).astype(np.float32)

    # Pitch-type labels
    ptc = df.get("pitch_type_code", pd.Series("", index=df.index)).fillna("")
    df["is_fastball"] = ptc.isin(_FASTBALL_TYPES).astype(np.float32)
    df["is_breaking"] = ptc.isin(_BREAKING_TYPES).astype(np.float32)
    df["is_offspeed"] = ptc.isin(_OFFSPEED_TYPES).astype(np.float32)
    df["is_high_velo"] = (df.get("release_speed", pd.Series(0, index=df.index)).fillna(0) >= 95).astype(np.float32)

    return df


def _build_features(df):
    """Build sparse feature matrix for Ridge training. Returns X, Y, encoders."""
    # Teams must never be null — unknown players are fine (rookies get zero vector)
    for col in ("batter_team_id", "pitcher_team_id"):
        nulls = df[col].isna().sum()
        if nulls > 0:
            raise ValueError(f"{col} has {nulls} null values — data integrity error")

    cat_cols = {
        "batter_id": np.array(df["batter_id"].tolist()).reshape(-1, 1),
        "pitcher_id": np.array(df["pitcher_id"].tolist()).reshape(-1, 1),
        "batter_team_id": np.array(df["batter_team_id"].tolist()).reshape(-1, 1),
        "pitcher_team_id": np.array(df["pitcher_team_id"].tolist()).reshape(-1, 1),
        "venue": np.array(df.get("venue", pd.Series("UNK", index=df.index)).fillna("UNK").tolist()).reshape(-1, 1),
        "batter_side": np.array(df["batter_side"].fillna("R").tolist()).reshape(-1, 1),
        "pitcher_hand": np.array(df["pitcher_hand"].fillna("R").tolist()).reshape(-1, 1),
    }
    encoders = {}
    sparse_parts = []
    for name, vals in cat_cols.items():
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        enc.fit(vals)
        encoders[name] = enc
        sparse_parts.append(enc.transform(vals))

    numeric = np.column_stack([
        df["balls"].values, df["strikes"].values,
        df["pitch_number"].values, df["pitcher_pitch_count"].values,
        df["outs"].fillna(1).values, df["inning"].values,
        df["is_home"].values, df["park_factor"].values,
    ]).astype(np.float32)

    n_cat = sum(len(enc.categories_[0]) for enc in encoders.values())
    X = sparse.hstack(sparse_parts + [sparse.csr_matrix(numeric)], format="csr")
    Y = df[LABEL_NAMES].values.astype(np.float32)
    scaler = MaxAbsScaler()
    X_num = scaler.fit_transform(X[:, n_cat:].toarray())
    X = sparse.hstack([X[:, :n_cat], sparse.csr_matrix(X_num)], format="csr")
    return X, Y, encoders


_LABEL_TO_TEAM_COL = dict(zip(ALL_SIGNAL_LABELS, TEAM_COEF_COLS))


def _extract_coefs(models, encoders):
    """Extract batter, pitcher, and team coefficient DataFrames from trained models."""
    bat_ids = encoders["batter_id"].categories_[0]
    pit_ids = encoders["pitcher_id"].categories_[0]
    bat_team_ids = encoders["batter_team_id"].categories_[0]
    bat_end = len(bat_ids)
    pit_start = bat_end
    pit_end = pit_start + len(pit_ids)
    bat_team_start = pit_end
    bat_team_end = bat_team_start + len(bat_team_ids)

    bat_coefs = pd.DataFrame({"player_id": bat_ids})
    pit_coefs = pd.DataFrame({"player_id": pit_ids})
    team_coefs = pd.DataFrame({"team_id": bat_team_ids})

    for lbl in ALL_SIGNAL_LABELS:
        col = _LABEL_TO_COL[lbl]
        tcol = _LABEL_TO_TEAM_COL[lbl]
        if models.get(lbl) is None:
            bat_coefs[col] = 0.0
            pit_coefs[col] = 0.0
            team_coefs[tcol] = 0.0
        else:
            w = models[lbl].coef_[0]
            bat_coefs[col] = w[:bat_end]
            pit_coefs[col] = w[pit_start:pit_end]
            team_coefs[tcol] = w[bat_team_start:bat_team_end]

    return bat_coefs, pit_coefs, team_coefs


def compute_ridge_coefs(games: pd.DataFrame,
                        force_recompute: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute walk-forward Ridge coefficients for all test-season months.

    Returns (batter_coefs, pitcher_coefs, team_coefs, game_period_map).
    Caches to data/features/ridge_*.parquet.
    """
    bat_path = config.FEATURES_DIR / "ridge_batter_coefs.parquet"
    pit_path = config.FEATURES_DIR / "ridge_pitcher_coefs.parquet"
    team_path = config.FEATURES_DIR / "ridge_team_coefs.parquet"
    gp_path = config.FEATURES_DIR / "ridge_game_period.parquet"

    if bat_path.exists() and pit_path.exists() and team_path.exists() and gp_path.exists() and not force_recompute:
        print("  Loading cached Ridge coefficients...")
        return (pd.read_parquet(bat_path),
                pd.read_parquet(pit_path),
                pd.read_parquet(team_path),
                pd.read_parquet(gp_path))

    t_total = time.time()
    print("  Computing Ridge walk-forward coefficients (monthly rolling)...")

    bat_ratings = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_batter.parquet")
    pit_ratings = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_pitcher.parquet")
    park_map = dict(zip(games["game_id"], games.get("park_factor", 1.0)))
    gid_to_date = games.set_index("game_id")["game_date"].to_dict()

    # Load all pitch data
    all_pitch_data = {}
    for season in config.SEASONS:
        try:
            pdf = _load_and_label(season, games, bat_ratings, pit_ratings, park_map)
            pdf["game_date"] = pdf["game_id"].map(gid_to_date)
            pdf["game_date"] = pd.to_datetime(pdf["game_date"])
            all_pitch_data[season] = pdf
        except FileNotFoundError:
            continue

    all_bat_coefs = []
    all_pit_coefs = []
    all_team_coefs = []
    all_game_periods = []

    for test_season in config.TEST_SEASONS:
        t_season = time.time()
        test_games_season = games[
            (games["season"] == test_season) &
            (games["home_win"].notna())
        ].sort_values("game_date").copy()

        if len(test_games_season) == 0:
            continue

        test_games_season["month"] = test_games_season["game_date"].dt.to_period("M")
        months = sorted(test_games_season["month"].unique())

        for month in months:
            month_games = test_games_season[test_games_season["month"] == month]
            month_start = month_games["game_date"].min()
            period_str = str(month)

            # Collect training data: all pitches before this month
            train_chunks = []
            for s, pdf in all_pitch_data.items():
                if s < test_season:
                    train_chunks.append(pdf)
                elif s == test_season:
                    before = pdf[pdf["game_date"] < month_start]
                    if len(before) > 0:
                        train_chunks.append(before)

            if len(train_chunks) == 0:
                continue
            train_df = pd.concat(train_chunks, ignore_index=True)

            # Build features
            X_tr, Y_tr, encoders = _build_features(train_df)
            mask_last = train_df["is_last_pitch"].values.astype(bool)

            # Decay weights (normalized separately for all-pitch and last-pitch)
            td = train_df["game_id"].map(gid_to_date)
            td = pd.to_datetime(td).fillna(pd.to_datetime(td.dropna().min()))
            days_ago = (td.max() - td).dt.days.values.astype(float)
            raw_weights = np.exp(-np.log(2) * days_ago / DECAY_HALFLIFE_DAYS)

            w_all = raw_weights.copy()
            w_all *= len(w_all) / w_all.sum()
            w_last = raw_weights[mask_last].copy()
            w_last *= len(w_last) / w_last.sum()

            # Train 10 models: PA labels on last-pitch, quality labels on all pitches
            models = {}
            for lbl in ALL_SIGNAL_LABELS:
                idx = LABEL_NAMES.index(lbl)
                is_pa = lbl in PA_LABEL_SET
                X_fit = X_tr[mask_last] if is_pa else X_tr
                y_fit = Y_tr[mask_last, idx] if is_pa else Y_tr[:, idx]
                w_fit = w_last if is_pa else w_all
                # Drop NaN rows (some quality labels missing for pitches without tracking)
                valid = ~np.isnan(y_fit)
                if not valid.all():
                    X_fit = X_fit[valid]
                    y_fit = y_fit[valid]
                    w_fit = w_fit[valid]
                # Skip if label has no positive class (e.g. barrel in early seasons)
                if y_fit.sum() < 10 or (1 - y_fit).sum() < 10:
                    models[lbl] = None
                    continue
                model = LogisticRegression(C=RIDGE_C, solver="lbfgs",
                                           max_iter=2000, random_state=42)
                model.fit(X_fit, y_fit, sample_weight=w_fit)
                models[lbl] = model

            bat_c, pit_c, team_c = _extract_coefs(models, encoders)
            bat_c["period"] = period_str
            pit_c["period"] = period_str
            team_c["period"] = period_str
            all_bat_coefs.append(bat_c)
            all_pit_coefs.append(pit_c)
            all_team_coefs.append(team_c)

            # Map games to this period
            gp = month_games[["game_id"]].copy()
            gp["period"] = period_str
            all_game_periods.append(gp)

            n_bat = len(bat_c)
            n_pit = len(pit_c)
            print(f"    {period_str}: {len(month_games):>4} games, "
                  f"{len(train_df):>10,} pitches, {n_bat} bat, {n_pit} pit")

        print(f"    {test_season} done ({time.time()-t_season:.0f}s)")

    bat_df = pd.concat(all_bat_coefs, ignore_index=True)
    pit_df = pd.concat(all_pit_coefs, ignore_index=True)
    team_df = pd.concat(all_team_coefs, ignore_index=True)
    assert (team_df["team_id"] != "").all(), "Empty team_id found — data integrity error"
    gp_df = pd.concat(all_game_periods, ignore_index=True)

    bat_df.to_parquet(bat_path, index=False)
    pit_df.to_parquet(pit_path, index=False)
    team_df.to_parquet(team_path, index=False)
    gp_df.to_parquet(gp_path, index=False)

    print(f"  Cached: {len(bat_df)} batter rows, {len(pit_df)} pitcher rows, "
          f"{len(team_df)} team rows, {len(gp_df)} game mappings ({time.time()-t_total:.0f}s)")
    return bat_df, pit_df, team_df, gp_df


if __name__ == "__main__":
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)

    bat, pit, team, gp = compute_ridge_coefs(games, force_recompute=True)

    print(f"\nBatter coefs: {bat.shape}")
    print(bat.head())
    print(f"\nPitcher coefs: {pit.shape}")
    print(pit.head())
    print(f"\nTeam coefs: {team.shape}")
    print(team.head())
    print(f"\nGame-period map: {gp.shape}")
    print(gp.head())
    print(f"\nPeriods: {sorted(gp['period'].unique())}")
