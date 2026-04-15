"""Apples-to-apples comparison: NPMR vs Ridge on 2024 game prediction.

Both models:
- Train on 2023 data (single season)
- Predict per-batter outcome probabilities for each 2024 game
- Aggregate to game level (mean of lineup predictions → diff)
- Blend with Elo via 5-fold CV logistic regression
- Report CV AUC and ΔAUC vs Elo

NPMR: 9-class joint multinomial, nuclear-norm regularisation, PA-level
Ridge: 17 independent binary logistic, L2 regularisation, pitch-level (PA outcomes on last-pitch only)
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from src.mlb.generative.data import extract_lineup, extract_starting_pitcher
from src.mlb.npmr import NPMR, RESULT_MAP, OUTCOME_CATEGORIES

# ── wOBA weights for converting NPMR 9-class probs to scalar quality ──
WOBA_WEIGHTS = np.array([0.0, 0.0, 0.0, 0.69, 0.72, 0.88, 1.24, 1.56, 2.07])
# Outcome vectors for specific rates
K_VEC = np.array([1,0,0,0,0,0,0,0,0], dtype=np.float64)
BB_VEC = np.array([0,0,0,1,1,0,0,0,0], dtype=np.float64)
HIT_VEC = np.array([0,0,0,0,0,1,1,1,1], dtype=np.float64)
XBH_VEC = np.array([0,0,0,0,0,0,1,1,1], dtype=np.float64)
HR_VEC = np.array([0,0,0,0,0,0,0,0,1], dtype=np.float64)


def train_npmr(pa_df: pd.DataFrame, lam: float = 0.001) -> NPMR:
    """Train NPMR on PA data."""
    # Filter to mappable outcomes
    pa_df = pa_df[pa_df["result"].isin(RESULT_MAP)].copy()
    pa_df["outcome"] = pa_df["result"].map(RESULT_MAP)

    # Determine handedness
    hand_map = {"L": 0, "R": 1, "S": 2}
    pa_df["batter_hand_num"] = pa_df["batter_side"].map(hand_map).fillna(1)
    pa_df["pitcher_hand_num"] = pa_df["pitcher_hand"].map(hand_map).fillna(1)
    pa_df["is_home"] = (pa_df["half_inning"] == "bottom").astype(float)
    pa_df["is_opposite_hand"] = (pa_df["batter_hand_num"] != pa_df["pitcher_hand_num"]).astype(float)

    model = NPMR(
        lam_batter=lam, lam_pitcher=lam, lam_stadium=lam,
        max_iter=500, tol=1e-6, verbose=True,
    )
    model.fit(
        pa_df["batter_id"].values, pa_df["pitcher_id"].values,
        pa_df["venue"].values, pa_df["is_home"].values,
        pa_df["is_opposite_hand"].values, pa_df["outcome"].values,
        min_pa_batter=50, min_pa_pitcher=30,
    )
    return model


def npmr_game_features(model: NPMR, test_games: pd.DataFrame,
                       val_pa: pd.DataFrame, all_pa: pd.DataFrame,
                       games: pd.DataFrame) -> pd.DataFrame:
    """Compute game-level features from NPMR predictions.

    Uses the same lineup extraction as the ridge diagnostic for fairness.
    """
    # Build handedness lookups
    hand_map = {"L": 0, "R": 1, "S": 2}
    batter_hands = all_pa.groupby("batter_id")["batter_side"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R"
    ).map(hand_map).to_dict()
    pitcher_hands = all_pa.groupby("pitcher_id")["pitcher_hand"].agg(
        lambda x: x.mode().iloc[0] if len(x) > 0 else "R"
    ).map(hand_map).to_dict()

    game_info = games.set_index("game_id")[["home_team_id", "away_team_id", "venue"]].to_dict("index")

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

        gi = game_info.get(gid, {})
        venue = gi.get("venue", "")

        elo_prob = 1.0 / (1.0 + 10 ** (
            -(row.get("elo_home", 1500) - row.get("elo_away", 1500)
              + config.ELO_HOME_ADV) / 400
        )) if "elo_home" in row.index else 0.5

        r = {"game_id": gid, "home_win": int(row["home_win"]), "elo_prob": elo_prob}

        # Predict each side's quality
        for side, lineup, sp_id, is_home_val in [
            ("home", home_lineup, away_sp, 1.0),
            ("away", away_lineup, home_sp, 0.0),
        ]:
            n_b = len(lineup)
            p_hand = pitcher_hands.get(sp_id, 1)
            b_hands = np.array([batter_hands.get(b, 1) for b in lineup])
            is_opp = (b_hands != p_hand).astype(float)

            probs = model.predict_proba(
                np.array(lineup), np.array([sp_id] * n_b),
                np.array([venue] * n_b), np.full(n_b, is_home_val), is_opp,
            )  # (n_b, 9)

            r[f"{side}_xwoba"] = (probs @ WOBA_WEIGHTS).mean()
            r[f"{side}_k_rate"] = (probs @ K_VEC).mean()
            r[f"{side}_bb_rate"] = (probs @ BB_VEC).mean()
            r[f"{side}_hit_rate"] = (probs @ HIT_VEC).mean()
            r[f"{side}_xbh_rate"] = (probs @ XBH_VEC).mean()
            r[f"{side}_hr_rate"] = (probs @ HR_VEC).mean()

        # Diffs
        for feat in ["xwoba", "k_rate", "bb_rate", "hit_rate", "xbh_rate", "hr_rate"]:
            r[f"{feat}_diff"] = r[f"home_{feat}"] - r[f"away_{feat}"]

        rows.append(r)

    print(f"  {len(rows)} games, {skipped} skipped")
    return pd.DataFrame(rows)


def run():
    t_total = time.time()

    # ── Load shared data ──
    print("Loading data...", flush=True)
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games = games[games["status"] == "STATUS_FINAL"].copy()
    games = games.sort_values("game_date").reset_index(drop=True)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = compute_park_factors(games)
    games = compute_elo(games)

    # PA data
    pa_2023 = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2023.parquet")
    pa_2024 = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")

    # Merge game info for NPMR
    game_cols = games[["game_id", "venue", "home_team_id", "away_team_id"]].copy()
    pa_2023 = pa_2023.merge(game_cols, on="game_id", how="left")
    pa_2024 = pa_2024.merge(game_cols, on="game_id", how="left")
    all_pa = pd.concat([pa_2023, pa_2024])

    # ── Train NPMR ──
    print(f"\n{'='*60}")
    print("TRAINING NPMR (2023 PAs)")
    print(f"{'='*60}")
    t0 = time.time()
    npmr_model = train_npmr(pa_2023, lam=0.001)
    npmr_train_time = time.time() - t0
    print(f"  Train time: {npmr_train_time:.1f}s")

    # Report latent structure
    bat_skills = npmr_model.get_batter_skills()
    pit_skills = npmr_model.get_pitcher_skills()
    print(f"  Batter rank: {len(bat_skills['singular_values'])}, "
          f"SV: {bat_skills['singular_values'][:5].round(2)}")
    print(f"  Pitcher rank: {len(pit_skills['singular_values'])}, "
          f"SV: {pit_skills['singular_values'][:5].round(2)}")
    print(f"  Batters: {npmr_model.n_batters_}, Pitchers: {npmr_model.n_pitchers_}")

    # ── Compute game features ──
    print(f"\nComputing NPMR game features for 2024...", flush=True)
    test_games = games[games["season"] == 2024].dropna(subset=["home_win"]).copy()
    t0 = time.time()
    npmr_df = npmr_game_features(npmr_model, test_games, pa_2024, all_pa, games)
    npmr_diag_time = time.time() - t0
    print(f"  Diagnostic time: {npmr_diag_time:.1f}s")

    # ── Evaluate ──
    y = npmr_df["home_win"].values
    elo_auc = roc_auc_score(y, npmr_df["elo_prob"].values)

    print(f"\n{'='*60}")
    print("NPMR — GAME-LEVEL RESULTS")
    print(f"{'='*60}\n")

    # Raw signal AUCs
    diff_cols = [c for c in npmr_df.columns if c.endswith("_diff")]
    print(f"{'Signal':<24} {'AUC':>8} {'ΔAUC vs Elo':>12}")
    print("-" * 47)
    print(f"{'Elo (reference)':<24} {elo_auc:>8.4f} {'—':>12}")
    for col in diff_cols:
        auc = roc_auc_score(y, npmr_df[col].values)
        delta = auc - elo_auc
        print(f"{col:<24} {auc:>8.4f} {delta:>+12.4f}")

    # CV blends
    print(f"\n── Logistic blends (5-fold CV) ──\n")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    pa_outcome_cols = ["k_rate_diff", "bb_rate_diff", "hit_rate_diff", "xbh_rate_diff", "hr_rate_diff"]
    all_quality_cols = diff_cols

    combos = [
        ("Elo only", ["elo_prob"]),
        ("xwOBA diff only", ["xwoba_diff"]),
        ("All NPMR (no Elo)", list(all_quality_cols)),
        ("Elo + xwOBA diff", ["elo_prob", "xwoba_diff"]),
        ("Elo + PA outcomes", ["elo_prob"] + pa_outcome_cols),
        ("Elo + all NPMR", ["elo_prob"] + list(all_quality_cols)),
    ]

    print(f"{'Combo':<30} {'CV AUC':>8} {'ΔAUC vs Elo':>12}")
    print("-" * 53)
    for label, cols in combos:
        scaler = StandardScaler()
        X_lr = scaler.fit_transform(npmr_df[cols].values)
        lr = LogisticRegression(random_state=42, max_iter=1000)
        cv_probs = cross_val_predict(lr, X_lr, y, cv=cv, method="predict_proba")[:, 1]
        cv_auc = roc_auc_score(y, cv_probs)
        delta = cv_auc - elo_auc
        print(f"{label:<30} {cv_auc:>8.4f} {delta:>+12.4f}")

    # ── Ridge comparison (from last run) ──
    print(f"\n{'='*60}")
    print("COMPARISON (Ridge results from ridge_pitch_multilabel.py)")
    print(f"{'='*60}")
    print(f"  Ridge Elo + PA outcomes:  0.5969 (+0.0093)")
    print(f"  Ridge Elo + all quality:  0.5952 (+0.0075)")
    print(f"  Ridge All quality (no E): 0.5868 (-0.0008)")

    total = time.time() - t_total
    print(f"\nTotal: {total:.0f}s (train: {npmr_train_time:.1f}s, diag: {npmr_diag_time:.1f}s)")


if __name__ == "__main__":
    run()
