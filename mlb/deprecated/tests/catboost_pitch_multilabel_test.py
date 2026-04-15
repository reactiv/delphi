"""Pitch-level multilabel CatBoost — player quality embeddings via shared trees.

CatBoost MultiLogloss builds shared trees across all labels, learning
cross-label structure (barrel → HR, chase → strikeout). Train on pitch-level
data with 13 binary targets spanning pitch difficulty, contact quality,
and PA outcomes. Use predictions as matchup-aware quality features.

Train: 2023 pitches (~720K). Val/Eval: 2024 pitches + games.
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
    PAOutcome, classify_result, extract_lineup, extract_starting_pitcher,
)

# ── Label definitions ────────────────────────────────────────────────────────

LABEL_NAMES = [
    # Pitch difficulty
    "is_strike", "is_ball", "is_in_zone", "is_chase",
    # Contact quality
    "is_contact", "is_barrel", "is_hard_hit", "is_quality_contact",
    # PA outcomes (last pitch only)
    "is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr",
]

# PA result classification for outcome labels
_WALK_RESULTS = {"walk", "intent walk", "hit by pitch", "catcher interference"}
_HIT_RESULTS = {"single", "double", "triple", "home run"}
_XBH_RESULTS = {"double", "triple", "home run"}
_HR_RESULTS = {"home run"}
_K_RESULTS = {"strikeout"}

# ── Feature definitions ──────────────────────────────────────────────────────

FEATURE_COLS = [
    # Categorical
    "batter_id", "pitcher_id", "pitch_type_code", "batter_side", "pitcher_hand",
    # Pitch characteristics
    "release_speed", "spin_rate", "plate_x", "plate_z",
    "horizontal_movement", "vertical_movement", "release_extension",
    # Count/sequence
    "balls", "strikes", "pitch_number", "pitcher_pitch_count",
    # Game context
    "outs", "inning",
]

CAT_FEATURES = ["batter_id", "pitcher_id", "pitch_type_code", "batter_side", "pitcher_hand"]
CAT_INDICES = [FEATURE_COLS.index(c) for c in CAT_FEATURES]


# ── Data loading ─────────────────────────────────────────────────────────────

def load_and_merge(season: int) -> pd.DataFrame:
    """Load pitches, merge with PA data for context + results, compute labels."""
    pitches = pd.read_parquet(config.PARSED_DIR / f"pitches_{season}.parquet")
    pa = pd.read_parquet(config.PARSED_DIR / f"plate_appearances_{season}.parquet")

    # Merge PA context
    pa_cols = ["game_id", "pa_number", "outs", "batter_side", "pitcher_hand", "result"]
    df = pitches.merge(pa[pa_cols], on=["game_id", "pa_number"], how="left",
                       suffixes=("", "_pa"))

    # Use PA-level batter_side/pitcher_hand (more reliable)
    if "batter_side_pa" in df.columns:
        df["batter_side"] = df["batter_side_pa"]
    if "pitcher_hand_pa" in df.columns:
        df["pitcher_hand"] = df["pitcher_hand_pa"]

    # Mark last pitch of each PA
    df = df.sort_values(["game_id", "pa_number", "pitch_number"])
    df["is_last_pitch"] = ~df.duplicated(subset=["game_id", "pa_number"], keep="last")

    # Classify PA result
    result_lower = df["result"].str.strip().str.lower()

    # ── Compute labels ──
    df["is_strike"] = (df["pitch_call"] == "S").astype(np.int8)
    df["is_ball"] = (df["pitch_call"] == "B").astype(np.int8)
    df["is_in_zone"] = (df["strike_zone"].fillna(14) <= 9).astype(np.int8)
    df["is_chase"] = ((df["strike_zone"].fillna(14) > 9) & (df["pitch_call"] == "S")).astype(np.int8)

    df["is_contact"] = (df["pitch_call"] == "X").astype(np.int8)
    df["is_barrel"] = (df["is_barrel"].astype(str).str.lower() == "true").astype(np.int8)
    df["is_hard_hit"] = ((df["exit_velocity"] > 95) & (df["pitch_call"] == "X")).astype(np.int8)
    df["is_quality_contact"] = ((df["expected_batting_average"] > 0.5) & (df["pitch_call"] == "X")).astype(np.int8)

    # PA outcome labels — only on last pitch
    is_last = df["is_last_pitch"]
    df["is_strikeout"] = (is_last & result_lower.isin(_K_RESULTS)).astype(np.int8)
    df["is_walk"] = (is_last & result_lower.isin(_WALK_RESULTS)).astype(np.int8)
    df["is_hit"] = (is_last & result_lower.isin(_HIT_RESULTS)).astype(np.int8)
    df["is_xbh"] = (is_last & result_lower.isin(_XBH_RESULTS)).astype(np.int8)
    df["is_hr"] = (is_last & result_lower.isin(_HR_RESULTS)).astype(np.int8)

    return df


def build_feature_and_label_matrices(df: pd.DataFrame, subsample: float = 1.0):
    """Build X (features) and Y (multilabel targets) from merged pitch data."""
    if subsample < 1.0:
        df = df.sample(frac=subsample, random_state=42)

    N = len(df)
    X = np.zeros((N, len(FEATURE_COLS)), dtype=np.float32)

    # Categorical features (store as float, will convert to str for Pool)
    X[:, 0] = df["batter_id"].values.astype(np.float32)
    X[:, 1] = df["pitcher_id"].values.astype(np.float32)
    # Encode string categoricals as integers
    ptc_map = {v: i for i, v in enumerate(df["pitch_type_code"].dropna().unique())}
    X[:, 2] = df["pitch_type_code"].map(ptc_map).fillna(-1).values.astype(np.float32)
    hand_map = {"L": 0.0, "R": 1.0, "S": 2.0}
    X[:, 3] = df["batter_side"].map(hand_map).fillna(1.0).values.astype(np.float32)
    X[:, 4] = df["pitcher_hand"].map(hand_map).fillna(1.0).values.astype(np.float32)

    # Pitch characteristics
    X[:, 5] = df["release_speed"].fillna(90.0).values
    X[:, 6] = df["spin_rate"].fillna(2200.0).values
    X[:, 7] = df["plate_x"].fillna(0.0).values
    X[:, 8] = df["plate_z"].fillna(2.5).values
    X[:, 9] = df["horizontal_movement"].fillna(0.0).values
    X[:, 10] = df["vertical_movement"].fillna(0.0).values
    X[:, 11] = df["release_extension"].fillna(6.0).values

    # Count/sequence
    X[:, 12] = df["balls"].values.astype(np.float32)
    X[:, 13] = df["strikes"].values.astype(np.float32)
    X[:, 14] = df["pitch_number"].values.astype(np.float32)
    X[:, 15] = df["pitcher_pitch_count"].values.astype(np.float32)

    # Game context
    X[:, 16] = df["outs"].fillna(1).values.astype(np.float32)
    X[:, 17] = df["inning"].values.astype(np.float32)

    # Label matrix
    Y = df[LABEL_NAMES].values.astype(np.float32)

    return X, Y, ptc_map


def to_multilabel_pool(X, Y=None):
    """Build CatBoost Pool for multilabel classification."""
    df = pd.DataFrame(X, columns=FEATURE_COLS)
    for col in CAT_FEATURES:
        df[col] = df[col].astype(int).astype(str)
    return Pool(df, label=Y, cat_features=CAT_FEATURES)


# ── Pitcher profiles for inference ───────────────────────────────────────────

def build_pitcher_profiles(df: pd.DataFrame) -> dict:
    """Build mean pitch characteristics per (pitcher_id, pitch_type_code).

    Returns dict: pitcher_id -> list of (pitch_type_code, mix_weight, mean_features)
    """
    agg = df.groupby(["pitcher_id", "pitch_type_code"]).agg(
        n=("release_speed", "size"),
        mean_speed=("release_speed", "mean"),
        mean_spin=("spin_rate", "mean"),
        mean_px=("plate_x", "mean"),
        mean_pz=("plate_z", "mean"),
        mean_hmov=("horizontal_movement", "mean"),
        mean_vmov=("vertical_movement", "mean"),
        mean_ext=("release_extension", "mean"),
    ).reset_index()

    # Mix weights per pitcher
    total = agg.groupby("pitcher_id")["n"].transform("sum")
    agg["mix_weight"] = agg["n"] / total

    profiles = {}
    for pid, group in agg.groupby("pitcher_id"):
        profiles[pid] = [
            (row["pitch_type_code"], row["mix_weight"], {
                "release_speed": row["mean_speed"],
                "spin_rate": row["mean_spin"],
                "plate_x": row["mean_px"],
                "plate_z": row["mean_pz"],
                "horizontal_movement": row["mean_hmov"],
                "vertical_movement": row["mean_vmov"],
                "release_extension": row["mean_ext"],
            })
            for _, row in group.iterrows()
        ]
    return profiles


def build_synthetic_rows(
    lineup: list[int],
    sp_id: int,
    sp_profile: list,
    batter_sides: dict,
    pitcher_hands: dict,
    ptc_map: dict,
    is_home: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic pitch rows for a lineup vs SP.

    Returns (X [n_rows, n_feat], mix_weights [n_rows]).
    """
    rows = []
    weights = []

    sp_hand = pitcher_hands.get(sp_id, "R")
    hand_map = {"L": 0.0, "R": 1.0, "S": 2.0}

    for pos, bid in enumerate(lineup):
        bat_side = batter_sides.get(bid, "R")

        for ptc, mix_w, chars in sp_profile:
            x = np.zeros(len(FEATURE_COLS), dtype=np.float32)
            x[0] = bid                                          # batter_id
            x[1] = sp_id                                        # pitcher_id
            x[2] = ptc_map.get(ptc, -1)                        # pitch_type_code
            x[3] = hand_map.get(bat_side, 1.0)                 # batter_side
            x[4] = hand_map.get(sp_hand, 1.0)                  # pitcher_hand
            x[5] = chars["release_speed"]                       # release_speed
            x[6] = chars["spin_rate"]                           # spin_rate
            x[7] = chars["plate_x"]                             # plate_x
            x[8] = chars["plate_z"]                             # plate_z
            x[9] = chars["horizontal_movement"]                 # horizontal_movement
            x[10] = chars["vertical_movement"]                  # vertical_movement
            x[11] = chars["release_extension"]                  # release_extension
            x[12] = 1                                           # balls (neutral: 1-1)
            x[13] = 1                                           # strikes
            x[14] = 3                                           # pitch_number (mid-PA)
            x[15] = 40 + pos * 4                                # pitcher_pitch_count (~mid-game)
            x[16] = 1                                           # outs
            x[17] = 1 + pos // 3                                # inning (spread across early innings)
            rows.append(x)
            weights.append(mix_w)

    return np.array(rows, dtype=np.float32), np.array(weights, dtype=np.float32)


# ── Main ─────────────────────────────────────────────────────────────────────

def run(subsample: float = 0.2):
    t_total = time.time()

    # Load games for Elo + eval
    print("Loading games...", flush=True)
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)
    games = compute_elo(games)

    # Load and merge pitch data
    print("Loading pitch data...", flush=True)
    train_df = load_and_merge(2023)
    val_df = load_and_merge(2024)
    print(f"  Train: {len(train_df):,} pitches, Val: {len(val_df):,} pitches")

    # Label distributions
    print(f"\nLabel distributions (train, all pitches):")
    for lbl in LABEL_NAMES:
        rate = train_df[lbl].mean()
        print(f"  {lbl:<22s}: {rate:.4f}")

    last_pitch_train = train_df[train_df["is_last_pitch"]]
    print(f"\nPA outcome rates (last pitch only, n={len(last_pitch_train):,}):")
    for lbl in LABEL_NAMES[8:]:
        rate = last_pitch_train[lbl].mean()
        print(f"  {lbl:<22s}: {rate:.4f}")

    # Build feature/label matrices
    print(f"\nBuilding matrices (subsample={subsample})...", flush=True)
    X_tr, Y_tr, ptc_map = build_feature_and_label_matrices(train_df, subsample=subsample)
    X_val, Y_val, _ = build_feature_and_label_matrices(val_df, subsample=1.0)  # full val
    print(f"  Train: {X_tr.shape}, Val: {X_val.shape}")

    # Train multilabel CatBoost
    print(f"\nTraining MultiLogloss CatBoost...", flush=True)
    t0 = time.time()

    n_es = max(1000, int(len(X_tr) * 0.05))
    train_pool = to_multilabel_pool(X_tr[:-n_es], Y_tr[:-n_es])
    es_pool = to_multilabel_pool(X_tr[-n_es:], Y_tr[-n_es:])

    model = CatBoostClassifier(
        iterations=500,
        depth=4,
        learning_rate=0.05,
        loss_function="MultiLogloss",
        eval_metric="MultiLogloss",
        random_seed=42,
        verbose=50,
        early_stopping_rounds=30,
    )
    model.fit(train_pool, eval_set=es_pool)

    train_time = time.time() - t0
    best_iter = getattr(model, "best_iteration_", 500)
    print(f"  {best_iter} iters, {train_time:.0f}s", flush=True)

    # Pitch-level validation metrics
    print("\n── Pitch-level validation AUC ──")
    val_pool = to_multilabel_pool(X_val)
    val_preds = model.predict_proba(val_pool)
    # MultiLogloss predict_proba returns [N, n_labels] of probabilities

    if isinstance(val_preds, list):
        # Some CatBoost versions return list of arrays
        val_preds = np.column_stack(val_preds)

    for i, lbl in enumerate(LABEL_NAMES):
        y_true = Y_val[:, i]
        if y_true.sum() > 10 and (1 - y_true).sum() > 10:
            auc = roc_auc_score(y_true, val_preds[:, i])
            print(f"  {lbl:<22s}: AUC={auc:.4f}  (rate={y_true.mean():.4f})")
        else:
            print(f"  {lbl:<22s}: insufficient positives")

    # ── Game-level diagnostic ──
    print("\n── Building pitcher profiles ──", flush=True)
    profiles = build_pitcher_profiles(train_df)
    print(f"  {len(profiles)} pitcher profiles")

    # Build handedness lookups
    batter_sides = dict(zip(
        train_df.groupby("batter_id")["batter_side"].agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "R").index,
        train_df.groupby("batter_id")["batter_side"].agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "R").values,
    ))
    pitcher_hands = dict(zip(
        train_df.groupby("pitcher_id")["pitcher_hand"].agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "R").index,
        train_df.groupby("pitcher_id")["pitcher_hand"].agg(lambda x: x.mode().iloc[0] if len(x) > 0 else "R").values,
    ))
    # Add 2024 players not in training
    for bid in val_df["batter_id"].unique():
        if bid not in batter_sides:
            mode = val_df[val_df["batter_id"] == bid]["batter_side"].mode()
            batter_sides[bid] = mode.iloc[0] if len(mode) > 0 else "R"
    for pid in val_df["pitcher_id"].unique():
        if pid not in pitcher_hands:
            mode = val_df[val_df["pitcher_id"] == pid]["pitcher_hand"].mode()
            pitcher_hands[pid] = mode.iloc[0] if len(mode) > 0 else "R"

    # Default profile for unknown pitchers
    default_profile = [("FF", 0.5, {
        "release_speed": 93.0, "spin_rate": 2300.0, "plate_x": 0.0,
        "plate_z": 2.5, "horizontal_movement": -5.0, "vertical_movement": 10.0,
        "release_extension": 6.3,
    }), ("SL", 0.3, {
        "release_speed": 84.0, "spin_rate": 2500.0, "plate_x": 0.5,
        "plate_z": 2.0, "horizontal_movement": 3.0, "vertical_movement": 0.0,
        "release_extension": 6.1,
    }), ("CH", 0.2, {
        "release_speed": 85.0, "spin_rate": 1800.0, "plate_x": -0.3,
        "plate_z": 2.0, "horizontal_movement": -8.0, "vertical_movement": -5.0,
        "release_extension": 6.2,
    })]

    print("\n── Game-level diagnostic ──", flush=True)
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    val_pa = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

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

        def get_team_quality(lineup, sp_id, is_home):
            sp_prof = profiles.get(sp_id, default_profile)
            X_syn, mix_w = build_synthetic_rows(
                lineup, sp_id, sp_prof, batter_sides, pitcher_hands,
                ptc_map, is_home,
            )
            pool = to_multilabel_pool(X_syn)
            preds = model.predict_proba(pool)
            if isinstance(preds, list):
                preds = np.column_stack(preds)

            # Weighted average per batter (group by batter position)
            n_types = len(sp_prof)
            quality = np.zeros(len(LABEL_NAMES))
            for b_idx in range(len(lineup)):
                start = b_idx * n_types
                end = start + n_types
                w = mix_w[start:end]
                w = w / w.sum()  # normalize
                batter_pred = (preds[start:end] * w[:, None]).sum(axis=0)
                quality += batter_pred
            quality /= len(lineup)
            return quality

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

    # AUC for each quality signal
    print(f"\n{'='*60}")
    print("PITCH-LEVEL QUALITY SIGNALS AS GAME PREDICTORS")
    print(f"{'='*60}\n")
    print(f"{'Signal':<28} {'AUC':>8} {'ΔAUC vs Elo':>12}")
    print("-" * 51)

    elo_auc = roc_auc_score(y, df["elo_prob"].values)
    print(f"{'Elo (reference)':<28} {elo_auc:>8.4f} {'—':>12}")

    for lbl in LABEL_NAMES:
        col = f"{lbl}_diff"
        try:
            auc = roc_auc_score(y, df[col].values)
            delta = auc - elo_auc
            print(f"{col:<28} {auc:>8.4f} {delta:>+12.4f}")
        except Exception as e:
            print(f"{col:<28} ERROR: {e}")

    # Logistic blend with Elo
    print(f"\n── Logistic regression: Elo + pitch quality → P(home_win) ──\n")
    scaler = StandardScaler()
    qual_cols = [f"{lbl}_diff" for lbl in LABEL_NAMES]

    # Group labels by category for cleaner blends
    pitch_diff_cols = [f"{l}_diff" for l in LABEL_NAMES[:4]]
    contact_cols = [f"{l}_diff" for l in LABEL_NAMES[4:8]]
    pa_outcome_cols = [f"{l}_diff" for l in LABEL_NAMES[8:]]

    combos = [
        ("Elo only", ["elo_prob"]),
        ("Pitch difficulty only", pitch_diff_cols),
        ("Contact quality only", contact_cols),
        ("PA outcomes only", pa_outcome_cols),
        ("All quality (no Elo)", qual_cols),
        ("Elo + pitch difficulty", ["elo_prob"] + pitch_diff_cols),
        ("Elo + contact quality", ["elo_prob"] + contact_cols),
        ("Elo + PA outcomes", ["elo_prob"] + pa_outcome_cols),
        ("Elo + all quality", ["elo_prob"] + qual_cols),
    ]

    print(f"{'Combo':<30} {'AUC':>8} {'ΔAUC vs Elo':>12}")
    print("-" * 53)
    for label, cols in combos:
        X_lr = scaler.fit_transform(df[cols].values)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        lr.fit(X_lr, y)
        prob = lr.predict_proba(X_lr)[:, 1]
        auc = roc_auc_score(y, prob)
        delta = auc - elo_auc
        print(f"{label:<30} {auc:>8.4f} {delta:>+12.4f}")

    total_time = time.time() - t_total
    print(f"\nTotal time: {total_time:.0f}s (train: {train_time:.0f}s, diag: {diag_time:.1f}s)")
    print(f"Subsample: {subsample}, Train pitches used: {len(X_tr):,}")


if __name__ == "__main__":
    import sys
    subsample = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
    run(subsample=subsample)
