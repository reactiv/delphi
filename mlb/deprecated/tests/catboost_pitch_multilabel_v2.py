"""Pitch-level multilabel CatBoost v2 — identity + context features.

Pitch characteristics (speed, spin, location, movement) are TARGETS not
features, forcing player_id to carry pitcher quality signal. But we add
park_factor and EWMA ratings to give the model a head start on player quality.

Train: 2023 pitches. Val/Eval: 2024.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.generative.data import (
    extract_lineup, extract_starting_pitcher,
)

# ── Label definitions (18 binary targets) ────────────────────────────────────

LABEL_NAMES = [
    # Pitch difficulty (pitcher quality)
    "is_strike", "is_ball", "is_in_zone", "is_chase",
    # Contact quality (batter quality, 0 for non-contact)
    "is_contact", "is_barrel", "is_hard_hit", "is_quality_contact",
    # PA outcomes (last pitch only)
    "is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr",
    # Pitch characteristics as targets (pitcher signature)
    "is_fastball", "is_breaking", "is_offspeed", "is_high_velo",
]

_WALK_RESULTS = {"walk", "intent walk", "hit by pitch", "catcher interference"}
_HIT_RESULTS = {"single", "double", "triple", "home run"}
_XBH_RESULTS = {"double", "triple", "home run"}
_HR_RESULTS = {"home run"}
_K_RESULTS = {"strikeout"}

_FASTBALL_TYPES = {"FF", "SI", "FC"}
_BREAKING_TYPES = {"SL", "CU", "KC", "ST", "SV", "CS"}
_OFFSPEED_TYPES = {"CH", "FS"}

# ── Feature definitions (identity + context only) ────────────────────────────

FEATURE_COLS = [
    # Player identity (categorical)
    "batter_id", "pitcher_id",
    # Team/park identity (categorical)
    "pitcher_team_id", "venue_id",
    # Handedness (categorical)
    "batter_side", "pitcher_hand",
    # EWMA ratings (numeric, player quality priors)
    "bat_ewma", "pit_ewma",
    # Count/sequence (numeric)
    "balls", "strikes", "pitch_number", "pitcher_pitch_count",
    # Game context (numeric)
    "outs", "inning", "is_home",
    # Park (numeric)
    "park_factor",
]

CAT_FEATURES = ["batter_id", "pitcher_id", "pitcher_team_id", "venue_id",
                "batter_side", "pitcher_hand"]


# ── Data loading ─────────────────────────────────────────────────────────────

def load_and_merge(season: int, bat_ratings: pd.DataFrame, pit_ratings: pd.DataFrame,
                   park_map: dict, games: pd.DataFrame) -> pd.DataFrame:
    """Load pitches, merge with PA data for context + results + ratings, compute labels."""
    pitches = pd.read_parquet(config.PARSED_DIR / f"pitches_{season}.parquet")
    pa = pd.read_parquet(config.PARSED_DIR / f"plate_appearances_{season}.parquet")

    pa_cols = ["game_id", "pa_number", "outs", "batter_side", "pitcher_hand", "result"]
    df = pitches.merge(pa[pa_cols], on=["game_id", "pa_number"], how="left",
                       suffixes=("", "_pa"))

    # Merge EWMA ratings
    df = df.merge(bat_ratings[["game_id", "batter_id", "bat_rv_rate"]],
                  on=["game_id", "batter_id"], how="left")
    df = df.merge(pit_ratings[["game_id", "pitcher_id", "pit_rv_rate"]],
                  on=["game_id", "pitcher_id"], how="left")
    df["bat_ewma"] = df["bat_rv_rate"].fillna(0.0)
    df["pit_ewma"] = df["pit_rv_rate"].fillna(0.0)

    # Park factor
    df["park_factor"] = df["game_id"].map(park_map).fillna(1.0)

    # Team/venue/home-away from games table (vectorized)
    game_cols = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]]
    df = df.merge(game_cols, on="game_id", how="left")

    venue_set = sorted(games["venue"].dropna().unique())
    venue_to_id = {v: i for i, v in enumerate(venue_set)}
    df["venue_id"] = df["venue"].map(venue_to_id).fillna(0).astype(int)

    is_top = df["half_inning"] == "top"
    # Pitcher's team: top → home team fields; bottom → away team fields
    df["pitcher_team_id"] = np.where(is_top, df["home_team_id"], df["away_team_id"]).astype(int)
    df["is_home"] = (~is_top).astype(int)  # batter is home in bottom half

    df.drop(columns=["home_team_id", "away_team_id", "venue"], inplace=True, errors="ignore")

    if "batter_side_pa" in df.columns:
        df["batter_side"] = df["batter_side_pa"]
    if "pitcher_hand_pa" in df.columns:
        df["pitcher_hand"] = df["pitcher_hand_pa"]

    df = df.sort_values(["game_id", "pa_number", "pitch_number"])
    df["is_last_pitch"] = ~df.duplicated(subset=["game_id", "pa_number"], keep="last")

    result_lower = df["result"].str.strip().str.lower()

    # ── Pitch difficulty labels ──
    df["is_strike"] = (df["pitch_call"] == "S").astype(np.int8)
    df["is_ball"] = (df["pitch_call"] == "B").astype(np.int8)
    df["is_in_zone"] = (df["strike_zone"].fillna(14) <= 9).astype(np.int8)
    df["is_chase"] = ((df["strike_zone"].fillna(14) > 9) & (df["pitch_call"] == "S")).astype(np.int8)

    # ── Contact quality labels ──
    df["is_contact"] = (df["pitch_call"] == "X").astype(np.int8)
    df["is_barrel"] = (df["is_barrel"].astype(str).str.lower() == "true").astype(np.int8)
    df["is_hard_hit"] = ((df["exit_velocity"] > 95) & (df["pitch_call"] == "X")).astype(np.int8)
    df["is_quality_contact"] = ((df["expected_batting_average"] > 0.5) & (df["pitch_call"] == "X")).astype(np.int8)

    # ── PA outcome labels (last pitch only) ──
    is_last = df["is_last_pitch"]
    df["is_strikeout"] = (is_last & result_lower.isin(_K_RESULTS)).astype(np.int8)
    df["is_walk"] = (is_last & result_lower.isin(_WALK_RESULTS)).astype(np.int8)
    df["is_hit"] = (is_last & result_lower.isin(_HIT_RESULTS)).astype(np.int8)
    df["is_xbh"] = (is_last & result_lower.isin(_XBH_RESULTS)).astype(np.int8)
    df["is_hr"] = (is_last & result_lower.isin(_HR_RESULTS)).astype(np.int8)

    # ── Pitch characteristic targets (pitcher signature) ──
    ptc = df["pitch_type_code"].fillna("")
    df["is_fastball"] = ptc.isin(_FASTBALL_TYPES).astype(np.int8)
    df["is_breaking"] = ptc.isin(_BREAKING_TYPES).astype(np.int8)
    df["is_offspeed"] = ptc.isin(_OFFSPEED_TYPES).astype(np.int8)
    df["is_high_velo"] = (df["release_speed"].fillna(0) > 95).astype(np.int8)

    return df


def build_matrices(df: pd.DataFrame, subsample: float = 1.0):
    """Build feature matrix X and label matrix Y."""
    if subsample < 1.0:
        df = df.sample(frac=subsample, random_state=42)

    N = len(df)
    X = np.zeros((N, len(FEATURE_COLS)), dtype=np.float32)

    hand_map = {"L": 0.0, "R": 1.0, "S": 2.0}

    X[:, 0] = df["batter_id"].values.astype(np.float32)
    X[:, 1] = df["pitcher_id"].values.astype(np.float32)
    X[:, 2] = df["pitcher_team_id"].values.astype(np.float32)
    X[:, 3] = df["venue_id"].values.astype(np.float32)
    X[:, 4] = df["batter_side"].map(hand_map).fillna(1.0).values.astype(np.float32)
    X[:, 5] = df["pitcher_hand"].map(hand_map).fillna(1.0).values.astype(np.float32)
    X[:, 6] = df["bat_ewma"].values.astype(np.float32)
    X[:, 7] = df["pit_ewma"].values.astype(np.float32)
    X[:, 8] = df["balls"].values.astype(np.float32)
    X[:, 9] = df["strikes"].values.astype(np.float32)
    X[:, 10] = df["pitch_number"].values.astype(np.float32)
    X[:, 11] = df["pitcher_pitch_count"].values.astype(np.float32)
    X[:, 12] = df["outs"].fillna(1).values.astype(np.float32)
    X[:, 13] = df["inning"].values.astype(np.float32)
    X[:, 14] = df["is_home"].values.astype(np.float32)
    X[:, 15] = df["park_factor"].values.astype(np.float32)

    Y = df[LABEL_NAMES].values.astype(np.float32)
    return X, Y


def to_pool(X, Y=None):
    """CatBoost Pool with categorical handling."""
    df = pd.DataFrame(X, columns=FEATURE_COLS)
    for col in CAT_FEATURES:
        df[col] = df[col].astype(int).astype(str)
    return Pool(df, label=Y, cat_features=CAT_FEATURES)


# ── Main ─────────────────────────────────────────────────────────────────────

def run(subsample: float = 0.2):
    t_total = time.time()

    print("Loading games...", flush=True)
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)
    games = compute_elo(games)

    # Load EWMA ratings
    bat_ratings = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_batter.parquet")
    pit_ratings = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_pitcher.parquet")
    park_map = dict(zip(games["game_id"], games.get("park_factor", 1.0)))

    print("Loading pitch data...", flush=True)
    train_df = load_and_merge(2023, bat_ratings, pit_ratings, park_map, games)
    val_df = load_and_merge(2024, bat_ratings, pit_ratings, park_map, games)
    print(f"  Train: {len(train_df):,} pitches, Val: {len(val_df):,} pitches")

    # Label distributions
    print(f"\nLabel distributions (train):")
    for lbl in LABEL_NAMES:
        print(f"  {lbl:<22s}: {train_df[lbl].mean():.4f}")

    # Build matrices
    print(f"\nBuilding matrices (subsample={subsample})...", flush=True)
    X_tr, Y_tr = build_matrices(train_df, subsample=subsample)
    X_val, Y_val = build_matrices(val_df, subsample=1.0)
    print(f"  Train: {X_tr.shape}, Val: {X_val.shape}")
    print(f"  Features: {FEATURE_COLS}")

    # Train
    print(f"\nTraining MultiLogloss CatBoost (identity-only features)...", flush=True)
    t0 = time.time()

    n_es = max(1000, int(len(X_tr) * 0.05))
    train_pool = to_pool(X_tr[:-n_es], Y_tr[:-n_es])
    es_pool = to_pool(X_tr[-n_es:], Y_tr[-n_es:])

    model = CatBoostClassifier(
        iterations=800,
        depth=4,
        learning_rate=0.05,
        loss_function="MultiLogloss",
        eval_metric="MultiLogloss",
        random_seed=42,
        verbose=50,
        early_stopping_rounds=50,
    )
    model.fit(train_pool, eval_set=es_pool)

    train_time = time.time() - t0
    best_iter = getattr(model, "best_iteration_", 800)
    print(f"  {best_iter} iters, {train_time:.0f}s", flush=True)

    # Pitch-level validation
    print("\n── Pitch-level validation AUC ──")
    val_pool = to_pool(X_val)
    val_preds = model.predict_proba(val_pool)
    if isinstance(val_preds, list):
        val_preds = np.column_stack(val_preds)

    for i, lbl in enumerate(LABEL_NAMES):
        y_true = Y_val[:, i]
        if y_true.sum() > 10 and (1 - y_true).sum() > 10:
            auc = roc_auc_score(y_true, val_preds[:, i])
            print(f"  {lbl:<22s}: AUC={auc:.4f}  (rate={y_true.mean():.4f})")

    # ── Game-level diagnostic ──
    # No pitcher profiles needed — predict directly from identity + neutral context
    print("\n── Game-level diagnostic ──", flush=True)
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

    # Build handedness lookups
    all_df = pd.concat([train_df, val_df])
    batter_sides = dict(zip(
        all_df.groupby("batter_id")["batter_side"].agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "R").index,
        all_df.groupby("batter_id")["batter_side"].agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "R").values,
    ))
    pitcher_hands = dict(zip(
        all_df.groupby("pitcher_id")["pitcher_hand"].agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "R").index,
        all_df.groupby("pitcher_id")["pitcher_hand"].agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "R").values,
    ))

    # Build EWMA lookup: (player_id, game_id) -> rate
    # For the diagnostic, use the most recent rating before the game
    bat_ewma_lookup = dict(zip(
        zip(bat_ratings["batter_id"], bat_ratings["game_id"]),
        bat_ratings["bat_rv_rate"].fillna(0.0),
    ))
    pit_ewma_lookup = dict(zip(
        zip(pit_ratings["pitcher_id"], pit_ratings["game_id"]),
        pit_ratings["pit_rv_rate"].fillna(0.0),
    ))

    hand_map = {"L": 0.0, "R": 1.0, "S": 2.0}

    t0 = time.time()
    rows = []
    skipped = 0

    for _, row in test_games.iterrows():
        gid = row["game_id"]
        game_pas = val_pa[val_pa["game_id"] == gid]
        if len(game_pas) < 10:
            skipped += 1
            continue

        home_lineup = extract_lineup(game_pas, "bottom")[:9]
        away_lineup = extract_lineup(game_pas, "top")[:9]
        while len(home_lineup) < 9: home_lineup.append(0)
        while len(away_lineup) < 9: away_lineup.append(0)
        home_sp = extract_starting_pitcher(game_pas, "bottom")
        away_sp = extract_starting_pitcher(game_pas, "top")

        pf = park_map.get(gid, 1.0)
        game_info = games.set_index("game_id").loc[gid] if gid in games["game_id"].values else None
        venue_set = sorted(games["venue"].dropna().unique())
        venue_to_id = {v: i for i, v in enumerate(venue_set)}

        def get_team_quality(lineup, sp_id, is_home):
            """Predict quality for each batter vs SP at neutral state."""
            n = len(lineup)
            X = np.zeros((n, len(FEATURE_COLS)), dtype=np.float32)
            sp_hand = hand_map.get(pitcher_hands.get(sp_id, "R"), 1.0)
            sp_ewma = pit_ewma_lookup.get((sp_id, gid), 0.0)
            # Pitcher's team: if batter is_home, pitcher is away team
            if game_info is not None:
                pit_team = int(game_info["away_team_id"]) if is_home else int(game_info["home_team_id"])
                vid = venue_to_id.get(game_info.get("venue", ""), 0)
            else:
                pit_team = 0
                vid = 0

            for i, bid in enumerate(lineup):
                bat_side = hand_map.get(batter_sides.get(bid, "R"), 1.0)
                bat_ewma = bat_ewma_lookup.get((bid, gid), 0.0)
                X[i, 0] = bid           # batter_id
                X[i, 1] = sp_id         # pitcher_id
                X[i, 2] = pit_team      # pitcher_team_id
                X[i, 3] = vid           # venue_id
                X[i, 4] = bat_side      # batter_side
                X[i, 5] = sp_hand       # pitcher_hand
                X[i, 6] = bat_ewma      # bat_ewma
                X[i, 7] = sp_ewma       # pit_ewma
                X[i, 8] = 1             # balls (neutral 1-1)
                X[i, 9] = 1             # strikes
                X[i, 10] = 3            # pitch_number (mid-PA)
                X[i, 11] = 40 + i * 4   # pitcher_pitch_count
                X[i, 12] = 1            # outs
                X[i, 13] = 1 + i // 3   # inning
                X[i, 14] = 1 if is_home else 0  # is_home
                X[i, 15] = pf           # park_factor

            pool = to_pool(X)
            preds = model.predict_proba(pool)
            if isinstance(preds, list):
                preds = np.column_stack(preds)
            return preds.mean(axis=0)  # average across lineup

        home_q = get_team_quality(home_lineup, away_sp, True)
        away_q = get_team_quality(away_lineup, home_sp, False)

        elo_prob = 1.0 / (1.0 + 10 ** (
            -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
              + config.ELO_HOME_ADV) / 400
        )) if "elo_home" in row.index else 0.5

        r = {"game_id": gid, "home_win": int(row["home_win"]), "elo_prob": elo_prob}
        for i, lbl in enumerate(LABEL_NAMES):
            r[f"{lbl}_diff"] = home_q[i] - away_q[i]
        rows.append(r)

    diag_time = time.time() - t0
    df = pd.DataFrame(rows)
    y = df["home_win"].values
    print(f"  {len(df)} games, {skipped} skipped, {diag_time:.1f}s", flush=True)

    # AUC per signal
    print(f"\n{'='*60}")
    print("PITCH-LEVEL v2: IDENTITY-ONLY FEATURES")
    print(f"{'='*60}\n")
    print(f"{'Signal':<28} {'AUC':>8} {'ΔAUC vs Elo':>12}")
    print("-" * 51)

    elo_auc = roc_auc_score(y, df["elo_prob"].values)
    print(f"{'Elo (reference)':<28} {elo_auc:>8.4f} {'—':>12}")

    for lbl in LABEL_NAMES:
        col = f"{lbl}_diff"
        auc = roc_auc_score(y, df[col].values)
        delta = auc - elo_auc
        print(f"{col:<28} {auc:>8.4f} {delta:>+12.4f}")

    # ── Cross-validated logistic blends (fixes in-sample inflation) ──
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    print(f"\n── Logistic regression blends (5-fold CV) ──\n")
    qual_cols = [f"{lbl}_diff" for lbl in LABEL_NAMES]
    pitch_diff_cols = [f"{l}_diff" for l in LABEL_NAMES[:4]]
    contact_cols = [f"{l}_diff" for l in LABEL_NAMES[4:8]]
    pa_outcome_cols = [f"{l}_diff" for l in LABEL_NAMES[8:13]]
    pitch_char_cols = [f"{l}_diff" for l in LABEL_NAMES[13:]]

    combos = [
        ("Elo only", ["elo_prob"]),
        ("Pitch difficulty only", pitch_diff_cols),
        ("Contact quality only", contact_cols),
        ("PA outcomes only", pa_outcome_cols),
        ("Pitch char targets only", pitch_char_cols),
        ("All quality (no Elo)", qual_cols),
        ("Elo + pitch difficulty", ["elo_prob"] + pitch_diff_cols),
        ("Elo + contact quality", ["elo_prob"] + contact_cols),
        ("Elo + PA outcomes", ["elo_prob"] + pa_outcome_cols),
        ("Elo + pitch char targets", ["elo_prob"] + pitch_char_cols),
        ("Elo + all quality", ["elo_prob"] + qual_cols),
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print(f"{'Combo':<30} {'CV AUC':>8} {'ΔAUC vs Elo':>12} {'(in-sample)':>12}")
    print("-" * 65)
    for label, cols in combos:
        scaler = StandardScaler()
        X_lr = scaler.fit_transform(df[cols].values)
        lr = LogisticRegression(random_state=42, max_iter=1000)

        # Cross-validated predictions (honest estimate)
        cv_probs = cross_val_predict(lr, X_lr, y, cv=cv, method="predict_proba")[:, 1]
        cv_auc = roc_auc_score(y, cv_probs)

        # In-sample for comparison
        lr.fit(X_lr, y)
        is_probs = lr.predict_proba(X_lr)[:, 1]
        is_auc = roc_auc_score(y, is_probs)

        delta = cv_auc - elo_auc
        print(f"{label:<30} {cv_auc:>8.4f} {delta:>+12.4f} {is_auc:>12.4f}")

    # ── Noise baseline: how much AUC does fitting random features give? ──
    print(f"\n── Noise baseline (17 random features + Elo, 5-fold CV) ──")
    rng = np.random.RandomState(42)
    noise_aucs = []
    for trial in range(10):
        X_noise = np.column_stack([
            df["elo_prob"].values.reshape(-1, 1),
            rng.randn(len(y), 17)
        ])
        lr_noise = LogisticRegression(random_state=42, max_iter=1000)
        cv_noise = cross_val_predict(lr_noise, X_noise, y, cv=cv, method="predict_proba")[:, 1]
        noise_aucs.append(roc_auc_score(y, cv_noise))
    print(f"  Elo + 17 noise features (CV): {np.mean(noise_aucs):.4f} ± {np.std(noise_aucs):.4f}")
    print(f"  vs Elo only: {elo_auc:.4f}")

    # Feature importance
    print(f"\n── Feature importance ──")
    imp = model.get_feature_importance()
    for name, importance in sorted(zip(FEATURE_COLS, imp), key=lambda x: -x[1]):
        print(f"  {name:<25} {importance:>6.1f}")

    total_time = time.time() - t_total
    print(f"\nTotal: {total_time:.0f}s (train: {train_time:.0f}s, diag: {diag_time:.1f}s)")
    print(f"Subsample: {subsample}, Train pitches: {len(X_tr):,}")


def run_multi_seed(seeds: list[int] = [42, 123, 456, 789, 1024]):
    """Test stability across different subsample seeds."""
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    print(f"\n{'='*60}")
    print(f"MULTI-SEED STABILITY TEST (20% subsample, {len(seeds)} seeds)")
    print(f"{'='*60}\n")

    print("Loading data...", flush=True)
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)
    games = compute_elo(games)

    bat_ratings = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_batter.parquet")
    pit_ratings = pd.read_parquet(config.FEATURES_DIR / "ewma_shift1" / "rv_pitcher.parquet")
    park_map = dict(zip(games["game_id"], games.get("park_factor", 1.0)))

    train_df = load_and_merge(2023, bat_ratings, pit_ratings, park_map, games)
    val_df = load_and_merge(2024, bat_ratings, pit_ratings, park_map, games)

    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

    # Handedness + EWMA lookups (shared across seeds)
    all_df = pd.concat([train_df, val_df])
    batter_sides = dict(zip(
        all_df.groupby("batter_id")["batter_side"].agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "R").index,
        all_df.groupby("batter_id")["batter_side"].agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "R").values,
    ))
    pitcher_hands = dict(zip(
        all_df.groupby("pitcher_id")["pitcher_hand"].agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "R").index,
        all_df.groupby("pitcher_id")["pitcher_hand"].agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "R").values,
    ))
    bat_ewma_lookup = dict(zip(
        zip(bat_ratings["batter_id"], bat_ratings["game_id"]),
        bat_ratings["bat_rv_rate"].fillna(0.0),
    ))
    pit_ewma_lookup = dict(zip(
        zip(pit_ratings["pitcher_id"], pit_ratings["game_id"]),
        pit_ratings["pit_rv_rate"].fillna(0.0),
    ))

    venue_set = sorted(games["venue"].dropna().unique())
    venue_to_id = {v: i for i, v in enumerate(venue_set)}
    game_info_lookup = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

    hand_map = {"L": 0.0, "R": 1.0, "S": 2.0}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = []

    for seed in seeds:
        print(f"\n── Seed {seed} ──", flush=True)

        # Subsample with this seed
        sub_df = train_df.sample(frac=0.2, random_state=seed)
        X_tr, Y_tr = build_matrices(sub_df, subsample=1.0)
        print(f"  Train: {len(X_tr):,} pitches")

        # Train
        n_es = max(1000, int(len(X_tr) * 0.05))
        model = CatBoostClassifier(
            iterations=800, depth=4, learning_rate=0.05,
            loss_function="MultiLogloss", eval_metric="MultiLogloss",
            random_seed=seed, verbose=0, early_stopping_rounds=50,
        )
        model.fit(to_pool(X_tr[:-n_es], Y_tr[:-n_es]),
                  eval_set=to_pool(X_tr[-n_es:], Y_tr[-n_es:]))
        best_iter = getattr(model, "best_iteration_", 800)

        # Game-level diagnostic
        rows = []
        for _, row in test_games.iterrows():
            gid = row["game_id"]
            game_pas = val_pa[val_pa["game_id"] == gid]
            if len(game_pas) < 10:
                continue

            home_lineup = extract_lineup(game_pas, "bottom")[:9]
            away_lineup = extract_lineup(game_pas, "top")[:9]
            while len(home_lineup) < 9: home_lineup.append(0)
            while len(away_lineup) < 9: away_lineup.append(0)
            home_sp = extract_starting_pitcher(game_pas, "bottom")
            away_sp = extract_starting_pitcher(game_pas, "top")
            pf = park_map.get(gid, 1.0)
            gi = game_info_lookup.get(gid, {})
            vid = venue_to_id.get(gi.get("venue", ""), 0)

            def get_q(lineup, sp_id, is_home):
                n = len(lineup)
                X = np.zeros((n, len(FEATURE_COLS)), dtype=np.float32)
                sp_hand = hand_map.get(pitcher_hands.get(sp_id, "R"), 1.0)
                sp_ewma = pit_ewma_lookup.get((sp_id, gid), 0.0)
                pit_team = int(gi.get("away_team_id", 0)) if is_home else int(gi.get("home_team_id", 0))
                for i, bid in enumerate(lineup):
                    X[i, 0] = bid
                    X[i, 1] = sp_id
                    X[i, 2] = pit_team
                    X[i, 3] = vid
                    X[i, 4] = hand_map.get(batter_sides.get(bid, "R"), 1.0)
                    X[i, 5] = sp_hand
                    X[i, 6] = bat_ewma_lookup.get((bid, gid), 0.0)
                    X[i, 7] = sp_ewma
                    X[i, 8] = 1; X[i, 9] = 1; X[i, 10] = 3
                    X[i, 11] = 40 + i * 4; X[i, 12] = 1; X[i, 13] = 1 + i // 3
                    X[i, 14] = 1 if is_home else 0
                    X[i, 15] = pf
                pool = to_pool(X)
                preds = model.predict_proba(pool)
                if isinstance(preds, list):
                    preds = np.column_stack(preds)
                return preds.mean(axis=0)

            home_q = get_q(home_lineup, away_sp, True)
            away_q = get_q(away_lineup, home_sp, False)
            elo_prob = 1.0 / (1.0 + 10 ** (
                -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
                  + config.ELO_HOME_ADV) / 400
            )) if "elo_home" in row.index else 0.5

            r = {"home_win": int(row["home_win"]), "elo_prob": elo_prob}
            for i, lbl in enumerate(LABEL_NAMES):
                r[f"{lbl}_diff"] = home_q[i] - away_q[i]
            rows.append(r)

        df_seed = pd.DataFrame(rows)
        y_seed = df_seed["home_win"].values
        elo_auc = roc_auc_score(y_seed, df_seed["elo_prob"].values)

        # Key metrics: standalone quality AUC + CV blend
        qual_cols = [f"{lbl}_diff" for lbl in LABEL_NAMES]
        X_qual = StandardScaler().fit_transform(df_seed[qual_cols].values)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        qual_cv = cross_val_predict(lr, X_qual, y_seed, cv=cv, method="predict_proba")[:, 1]
        qual_auc = roc_auc_score(y_seed, qual_cv)

        X_all = StandardScaler().fit_transform(df_seed[["elo_prob"] + qual_cols].values)
        lr2 = LogisticRegression(random_state=42, max_iter=1000)
        all_cv = cross_val_predict(lr2, X_all, y_seed, cv=cv, method="predict_proba")[:, 1]
        all_auc = roc_auc_score(y_seed, all_cv)

        results.append({
            "seed": seed, "iters": best_iter,
            "elo_auc": elo_auc,
            "qual_only_cv": qual_auc,
            "elo_plus_all_cv": all_auc,
            "delta": all_auc - elo_auc,
        })

        print(f"  iters={best_iter}, Elo={elo_auc:.4f}, "
              f"Qual(CV)={qual_auc:.4f}, Elo+All(CV)={all_auc:.4f}, "
              f"Δ={all_auc - elo_auc:+.4f}")

    # Summary
    print(f"\n{'='*60}")
    print("MULTI-SEED SUMMARY")
    print(f"{'='*60}")
    deltas = [r["delta"] for r in results]
    qual_aucs = [r["qual_only_cv"] for r in results]
    print(f"  ΔAUC (Elo+All CV): mean={np.mean(deltas):+.4f}, "
          f"std={np.std(deltas):.4f}, range=[{min(deltas):+.4f}, {max(deltas):+.4f}]")
    print(f"  Qual-only (CV):    mean={np.mean(qual_aucs):.4f}, "
          f"std={np.std(qual_aucs):.4f}")
    print(f"  Elo baseline:      {results[0]['elo_auc']:.4f}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "stability":
        run_multi_seed()
    else:
        subsample = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
        run(subsample=subsample)
