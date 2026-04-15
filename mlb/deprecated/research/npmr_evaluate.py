"""
NPMR vs CatBoost Baseline: Walk-forward comparison.

Implements the Powers/Hastie/Tibshirani (2017) NPMR model, converts
PA-level outcome probabilities to game-level win predictions, and
evaluates against the existing CatBoost ensemble baseline using the
same walk-forward protocol (train on pre-test seasons, test 2021-2025).

Game-level prediction strategy:
  1. NPMR predicts P(outcome | batter, pitcher, stadium, context) for 9 PA outcomes
  2. Convert outcome probs to expected wOBA per PA (weighted sum of positive outcomes)
  3. Aggregate: team batting strength = mean wOBA of projected lineup vs opposing pitcher
  4. Home win prob = logistic(home_batting - away_batting + home_advantage)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.linear_model import LogisticRegression
from collections import Counter
import time
import warnings
warnings.filterwarnings("ignore")

from src.mlb.npmr import NPMR, RESULT_MAP, OUTCOME_CATEGORIES, K


# ── wOBA weights (standard linear weights for run value) ──────────────
# Maps outcome category → linear run weight
WOBA_WEIGHTS = {
    "K": 0.0,    # strikeout
    "G": 0.0,    # groundout
    "F": 0.0,    # flyout
    "BB": 0.69,  # walk
    "HBP": 0.72, # hit by pitch
    "1B": 0.88,  # single
    "2B": 1.24,  # double
    "3B": 1.56,  # triple
    "HR": 2.07,  # home run
}
WOBA_VECTOR = np.array([WOBA_WEIGHTS[c] for c in OUTCOME_CATEGORIES])

# OBP weights (for alternative aggregation)
OBP_WEIGHTS = {
    "K": 0.0, "G": 0.0, "F": 0.0,
    "BB": 1.0, "HBP": 1.0,
    "1B": 1.0, "2B": 1.0, "3B": 1.0, "HR": 1.0,
}
OBP_VECTOR = np.array([OBP_WEIGHTS[c] for c in OUTCOME_CATEGORIES])

# SLG weights
SLG_WEIGHTS = {
    "K": 0.0, "G": 0.0, "F": 0.0,
    "BB": 0.0, "HBP": 0.0,
    "1B": 1.0, "2B": 2.0, "3B": 3.0, "HR": 4.0,
}
SLG_VECTOR = np.array([SLG_WEIGHTS[c] for c in OUTCOME_CATEGORIES])

# K rate vector
K_VECTOR = np.array([1.0 if c == "K" else 0.0 for c in OUTCOME_CATEGORIES])
# HR rate vector
HR_VECTOR = np.array([1.0 if c == "HR" else 0.0 for c in OUTCOME_CATEGORIES])


def load_pa_data(seasons: list[int]) -> pd.DataFrame:
    """Load plate appearance data for given seasons, joined with game info."""
    pa_frames = []
    for s in seasons:
        try:
            pa = pd.read_parquet(f"data/parsed/plate_appearances_{s}.parquet")
            pa_frames.append(pa)
        except FileNotFoundError:
            print(f"  Warning: no PA data for {s}")
    pa_all = pd.concat(pa_frames, ignore_index=True)

    games = pd.read_parquet("data/parsed/games.parquet")
    games = games[["game_id", "venue", "home_team_id", "away_team_id",
                    "game_date", "home_win", "home_runs", "away_runs"]]

    pa_all = pa_all.merge(games, on="game_id", how="inner")
    pa_all["game_date"] = pd.to_datetime(pa_all["game_date"])
    return pa_all


def prepare_npmr_data(pa_df: pd.DataFrame):
    """Convert raw PA dataframe to NPMR input arrays."""
    # Filter to mappable outcomes only
    pa_df = pa_df[pa_df["result"].isin(RESULT_MAP)].copy()
    pa_df["outcome"] = pa_df["result"].map(RESULT_MAP)

    # Drop rows with missing venue
    pa_df = pa_df.dropna(subset=["venue"])

    # Determine if batter is on home team
    # half_inning == "bottom" means home team is batting
    pa_df["is_home"] = (pa_df["half_inning"] == "bottom").astype(float)

    # Opposite handedness
    hand_map = {"L": 0, "R": 1, "S": 2}
    pa_df["batter_hand_num"] = pa_df["batter_side"].map(hand_map).fillna(1)
    pa_df["pitcher_hand_num"] = pa_df["pitcher_hand"].map(hand_map).fillna(1)
    # Opposite = different hands (switch hitters count as opposite to RHP)
    pa_df["is_opposite_hand"] = (
        pa_df["batter_hand_num"] != pa_df["pitcher_hand_num"]
    ).astype(float)

    return pa_df


def build_roster_and_hand_cache(pa_df: pd.DataFrame):
    """Pre-compute handedness lookup and per-team roster history."""
    # Handedness: mode hand per player
    batter_hand = pa_df.groupby("batter_id")["batter_hand_num"].agg(
        lambda x: x.mode().iloc[0]
    ).to_dict()
    pitcher_hand = pa_df.groupby("pitcher_id")["pitcher_hand_num"].agg(
        lambda x: x.mode().iloc[0]
    ).to_dict()
    return batter_hand, pitcher_hand


def compute_all_game_features(model: NPMR, pa_df: pd.DataFrame,
                              test_games: pd.DataFrame) -> pd.DataFrame:
    """Vectorised game feature computation for all test games.

    For lineup/starter projection, uses a 200-day lookback (spans offseason)
    and falls back to season-level data if needed.
    """
    pa_df = pa_df.sort_values("game_date").reset_index(drop=True)
    batter_hand_map, pitcher_hand_map = build_roster_and_hand_cache(pa_df)

    # Pre-identify which team each batter/pitcher belongs to per game
    # Build team batting PAs with team_id
    pa_df["batting_team_id"] = np.where(
        pa_df["half_inning"] == "bottom",
        pa_df["home_team_id"],
        pa_df["away_team_id"],
    )
    pa_df["pitching_team_id"] = np.where(
        pa_df["half_inning"] == "top",
        pa_df["home_team_id"],
        pa_df["away_team_id"],
    )

    results = []

    for _, g in test_games.iterrows():
        game_date = g["game_date"]
        home_id = g["home_team_id"]
        away_id = g["away_team_id"]
        venue = g["venue"]

        # Lookback: 200 days to span offseason (~5 months)
        prior = pa_df[
            (pa_df["game_date"] < game_date) &
            (pa_df["game_date"] >= game_date - pd.Timedelta(days=200))
        ]

        if len(prior) == 0:
            continue

        # ── Lineup projection ──
        def get_lineup(team_id, n=9):
            team_bat = prior[prior["batting_team_id"] == team_id]
            if len(team_bat) == 0:
                return []
            return team_bat["batter_id"].value_counts().head(n).index.tolist()

        # ── Starter projection ──
        def get_starter(team_id):
            team_pitch = prior[prior["pitching_team_id"] == team_id]
            if len(team_pitch) == 0:
                return None
            inn1 = team_pitch[team_pitch["inning"] == 1]
            if len(inn1) == 0:
                return None
            # Find starter of each game (pitcher with most 1st-inning PAs)
            game_starters = inn1.groupby("game_id").agg(
                pitcher=("pitcher_id", lambda x: x.value_counts().index[0]),
                date=("game_date", "first"),
            ).sort_values("date")
            if len(game_starters) == 0:
                return None
            # Return the most recent starter
            return game_starters["pitcher"].iloc[-1]

        home_lineup = get_lineup(home_id)
        away_lineup = get_lineup(away_id)
        # home_pitcher = pitcher who plays FOR the home team (faces away batters)
        # away_pitcher = pitcher who plays FOR the away team (faces home batters)
        home_pitcher = get_starter(home_id)
        away_pitcher = get_starter(away_id)

        if not home_lineup or not away_lineup:
            continue
        if away_pitcher is None or home_pitcher is None:
            continue

        features = {"game_id": g["game_id"], "home_win": g["home_win"]}

        # ── Predict matchup outcomes for each side ──
        # Key insight: pitcher quality has ~2x more variance than lineup average.
        # So we compute BOTH lineup-averaged AND pitcher-centric features.
        for side, lineup, opp_pitcher, is_home_val in [
            ("home", home_lineup, away_pitcher, 1.0),  # home batters vs away pitcher
            ("away", away_lineup, home_pitcher, 0.0),   # away batters vs home pitcher
        ]:
            n_b = len(lineup)
            batter_ids = np.array(lineup)
            pitcher_ids = np.array([opp_pitcher] * n_b)
            stadium_ids = np.array([venue] * n_b)
            is_home = np.full(n_b, is_home_val)

            p_hand = pitcher_hand_map.get(opp_pitcher, 1)
            b_hands = np.array([batter_hand_map.get(b, 1) for b in lineup])
            is_opp = (b_hands != p_hand).astype(float)

            # Full matchup predictions: (n_batters, 9)
            probs = model.predict_proba(batter_ids, pitcher_ids, stadium_ids,
                                        is_home, is_opp)

            xwoba = probs @ WOBA_VECTOR
            xobp = probs @ OBP_VECTOR
            xslg = probs @ SLG_VECTOR
            xk_rate = probs @ K_VECTOR
            xhr_rate = probs @ HR_VECTOR

            # Lineup-averaged features
            features[f"{side}_xwoba_mean"] = xwoba.mean()
            features[f"{side}_xwoba_top3"] = (
                np.sort(xwoba)[-3:].mean() if n_b >= 3 else xwoba.mean()
            )
            features[f"{side}_xobp_mean"] = xobp.mean()
            features[f"{side}_xslg_mean"] = xslg.mean()
            features[f"{side}_xk_rate"] = xk_rate.mean()
            features[f"{side}_xhr_rate"] = xhr_rate.mean()

        # ── Pitcher-centric features ──
        # Extract pitcher quality directly from model coefficients.
        # This avoids the lineup-averaging problem: a single pitcher's
        # coefficient captures their full quality without dilution.
        from scipy.special import softmax as _softmax

        def pitcher_quality(pid):
            """Expected wOBA allowed by a pitcher (vs average batter)."""
            pid_str = str(pid)
            key = pid_str if pid_str in model.pitcher_idx_ else "REPL_PITCHER"
            pidx = model.pitcher_idx_.get(key)
            if pidx is None:
                return _softmax(model.alpha_) @ WOBA_VECTOR
            eta = model.alpha_ + model.B_pitcher_[pidx]
            return _softmax(eta) @ WOBA_VECTOR

        def batter_quality(bid):
            """Expected wOBA produced by a batter (vs average pitcher)."""
            bid_str = str(bid)
            key = bid_str if bid_str in model.batter_idx_ else "REPL_BATTER"
            bidx = model.batter_idx_.get(key)
            if bidx is None:
                return _softmax(model.alpha_) @ WOBA_VECTOR
            eta = model.alpha_ + model.B_batter_[bidx]
            return _softmax(eta) @ WOBA_VECTOR

        # Pitcher xwOBA allowed (lower = better pitcher)
        features["home_sp_xwoba"] = pitcher_quality(home_pitcher)  # home pitcher quality
        features["away_sp_xwoba"] = pitcher_quality(away_pitcher)  # away pitcher quality

        # Best lineup batter quality (captures lineup ceiling)
        home_batter_quals = [batter_quality(b) for b in home_lineup]
        away_batter_quals = [batter_quality(b) for b in away_lineup]
        features["home_bat_best"] = max(home_batter_quals) if home_batter_quals else 0.3
        features["away_bat_best"] = max(away_batter_quals) if away_batter_quals else 0.3
        features["home_bat_mean"] = np.mean(home_batter_quals) if home_batter_quals else 0.3
        features["away_bat_mean"] = np.mean(away_batter_quals) if away_batter_quals else 0.3

        # ── Differentials ──
        # Matchup-based diffs (lineup vs pitcher)
        features["xwoba_diff"] = features["home_xwoba_mean"] - features["away_xwoba_mean"]
        features["xobp_diff"] = features["home_xobp_mean"] - features["away_xobp_mean"]
        features["xslg_diff"] = features["home_xslg_mean"] - features["away_xslg_mean"]
        features["xk_diff"] = features["home_xk_rate"] - features["away_xk_rate"]
        features["xhr_diff"] = features["home_xhr_rate"] - features["away_xhr_rate"]
        features["xwoba_top3_diff"] = (
            features["home_xwoba_top3"] - features["away_xwoba_top3"]
        )

        # Pitcher quality diffs (more variance than lineup diffs)
        # Home team BENEFITS from a BAD away pitcher → sign: away - home
        features["sp_xwoba_diff"] = features["away_sp_xwoba"] - features["home_sp_xwoba"]
        # Batter quality diffs
        features["bat_best_diff"] = features["home_bat_best"] - features["away_bat_best"]
        features["bat_mean_diff"] = features["home_bat_mean"] - features["away_bat_mean"]

        # Combined: home advantage = good home batting + bad opposing (away) pitcher
        features["home_attack"] = features["home_bat_mean"] - features["away_sp_xwoba"]
        features["away_attack"] = features["away_bat_mean"] - features["home_sp_xwoba"]
        features["attack_diff"] = features["home_attack"] - features["away_attack"]

        results.append(features)

    return pd.DataFrame(results)


def cross_validate_lambda(pa_train: pd.DataFrame, n_folds: int = 5,
                          lambdas: list[float] = None) -> float:
    """Cross-validate NPMR lambda using multinomial deviance."""
    if lambdas is None:
        lambdas = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05]

    pa_train = pa_train.sample(frac=1, random_state=42).reset_index(drop=True)
    fold_size = len(pa_train) // n_folds

    best_lam = lambdas[0]
    best_dev = float("inf")

    print(f"  CV over {len(lambdas)} lambda values, {n_folds} folds...")

    for lam in lambdas:
        deviances = []
        for fold in range(n_folds):
            val_start = fold * fold_size
            val_end = (fold + 1) * fold_size if fold < n_folds - 1 else len(pa_train)

            val = pa_train.iloc[val_start:val_end]
            train = pd.concat([pa_train.iloc[:val_start], pa_train.iloc[val_end:]])

            model = NPMR(
                lam_batter=lam, lam_pitcher=lam, lam_stadium=lam,
                max_iter=200, tol=1e-5, verbose=False,
            )
            model.fit(
                train["batter_id"].values, train["pitcher_id"].values,
                train["venue"].values, train["is_home"].values,
                train["is_opposite_hand"].values, train["outcome"].values,
                min_pa_batter=50, min_pa_pitcher=30,
            )

            dev = model.deviance(
                val["batter_id"].values, val["pitcher_id"].values,
                val["venue"].values, val["is_home"].values,
                val["is_opposite_hand"].values, val["outcome"].values,
            )
            deviances.append(dev / len(val))  # per-PA deviance

        mean_dev = np.mean(deviances)
        print(f"    lambda={lam:.4f} → deviance={mean_dev:.4f}")

        if mean_dev < best_dev:
            best_dev = mean_dev
            best_lam = lam

    print(f"  Best lambda: {best_lam:.4f} (deviance={best_dev:.4f})")
    return best_lam


def run_walkforward():
    """Run full walk-forward evaluation comparing NPMR vs baseline."""
    test_seasons = [2021, 2022, 2023, 2024, 2025]
    all_seasons = list(range(2019, 2026))

    games = pd.read_parquet("data/parsed/games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])

    # Load baseline results for comparison
    try:
        baseline = pd.read_csv("results_walkforward.csv")
        print("Baseline results loaded:")
        print(baseline.to_string(index=False))
        print()
    except FileNotFoundError:
        baseline = None
        print("No baseline results found.\n")

    results = []

    for test_season in test_seasons:
        print(f"\n{'='*60}")
        print(f"TEST SEASON: {test_season}")
        print(f"{'='*60}")

        train_seasons = [s for s in all_seasons if s < test_season]
        t0 = time.time()

        # Load PA data
        print(f"Loading PA data for seasons {train_seasons} + [{test_season}]...")
        pa_train_raw = load_pa_data(train_seasons)
        pa_test_raw = load_pa_data([test_season])
        pa_all = pd.concat([pa_train_raw, pa_test_raw], ignore_index=True)

        # Prepare NPMR features
        pa_train = prepare_npmr_data(pa_train_raw)
        print(f"  Train PAs: {len(pa_train):,} ({train_seasons[0]}-{train_seasons[-1]})")

        # Cross-validate lambda (use subsample for speed)
        cv_sample = pa_train.sample(n=min(100_000, len(pa_train)), random_state=42)
        best_lam = cross_validate_lambda(cv_sample, n_folds=3,
                                         lambdas=[0.00001, 0.00005, 0.0001, 0.0005, 0.001])

        # Train final NPMR model on all training data
        print(f"\nTraining NPMR (lambda={best_lam:.4f}) on {len(pa_train):,} PAs...")
        model = NPMR(
            lam_batter=best_lam, lam_pitcher=best_lam, lam_stadium=best_lam,
            max_iter=500, tol=1e-6, verbose=True,
        )
        model.fit(
            pa_train["batter_id"].values, pa_train["pitcher_id"].values,
            pa_train["venue"].values, pa_train["is_home"].values,
            pa_train["is_opposite_hand"].values, pa_train["outcome"].values,
        )

        # Report latent structure
        batter_skills = model.get_batter_skills()
        pitcher_skills = model.get_pitcher_skills()
        print(f"\n  Batter latent rank: {len(batter_skills['singular_values'])}")
        print(f"  Batter singular values: {batter_skills['singular_values'][:5]}")
        print(f"  Pitcher latent rank: {len(pitcher_skills['singular_values'])}")
        print(f"  Pitcher singular values: {pitcher_skills['singular_values'][:5]}")

        # PA-level deviance on test data
        pa_test = prepare_npmr_data(pa_test_raw)
        test_dev = model.deviance(
            pa_test["batter_id"].values, pa_test["pitcher_id"].values,
            pa_test["venue"].values, pa_test["is_home"].values,
            pa_test["is_opposite_hand"].values, pa_test["outcome"].values,
        )
        null_dev = model.null_deviance(pa_test["outcome"].values)
        pct_dev_explained = (null_dev - test_dev) / null_dev * 100
        print(f"\n  PA-level: {pct_dev_explained:.2f}% deviance explained")

        # ── Game-level predictions ────────────────────────────────────
        print(f"\nComputing game-level features for {test_season}...")
        test_games = games[games["season"] == test_season].copy()
        pa_all_prepped = prepare_npmr_data(pa_all)

        gf_df = compute_all_game_features(model, pa_all_prepped, test_games)
        print(f"  Games with features: {len(gf_df)}/{len(test_games)}")

        if len(gf_df) < 100:
            print("  Too few games, skipping season")
            continue

        # Use only differential features to avoid multicollinearity
        # (raw home/away features are exact components of the diffs)
        feature_cols = [c for c in gf_df.columns
                        if c not in ("game_id", "home_win") and "_diff" in c]
        X = gf_df[feature_cols].values
        y = gf_df["home_win"].values

        # ── Calibrate on training games (honest evaluation) ──
        print("  Calibrating on training games...")
        train_games_df = games[games["season"].isin(train_seasons)]
        train_sample = train_games_df.tail(2000)
        pa_train_prepped = prepare_npmr_data(pa_train_raw)
        tgf_df = compute_all_game_features(model, pa_train_prepped, train_sample)

        if len(tgf_df) >= 200:
            X_train = tgf_df[feature_cols].values
            y_train = tgf_df["home_win"].values

            lr_cal = LogisticRegression(C=0.1, max_iter=1000)
            lr_cal.fit(X_train, y_train)
            probs_honest = lr_cal.predict_proba(X)[:, 1]
        else:
            # Fallback: simple sigmoid on xwoba_diff
            xwoba_diff = gf_df["xwoba_diff"].values
            probs_honest = 1.0 / (1.0 + np.exp(-10.0 * xwoba_diff))

        # Also compute fitted (in-sample) for diagnostic comparison
        lr = LogisticRegression(C=0.1, max_iter=1000)
        lr.fit(X, y)
        probs_fitted = lr.predict_proba(X)[:, 1]

        # Evaluate
        auc_fitted = roc_auc_score(y, probs_fitted)
        ll_fitted = log_loss(y, probs_fitted)
        auc_honest = roc_auc_score(y, probs_honest)
        ll_honest = log_loss(y, probs_honest)

        elapsed = time.time() - t0

        print(f"\n  Results for {test_season} ({len(gf_df)} games):")
        print(f"    NPMR (fitted):  AUC={auc_fitted:.4f}  LL={ll_fitted:.4f}")
        print(f"    NPMR (honest):  AUC={auc_honest:.4f}  LL={ll_honest:.4f}")
        if baseline is not None:
            bl_row = baseline[baseline["test_season"] == test_season]
            if len(bl_row) > 0:
                bl_auc = bl_row["auc"].values[0]
                bl_ll = bl_row["log_loss"].values[0]
                print(f"    Baseline:       AUC={bl_auc:.4f}  LL={bl_ll:.4f}")
                print(f"    ΔAUC (honest):  {auc_honest - bl_auc:+.4f}")
        print(f"    Time: {elapsed:.0f}s")

        results.append({
            "test_season": test_season,
            "n_test_games": len(gf_df),
            "auc_fitted": auc_fitted,
            "ll_fitted": ll_fitted,
            "auc_honest": auc_honest,
            "ll_honest": ll_honest,
            "pct_dev_explained_pa": pct_dev_explained,
            "batter_rank": len(batter_skills["singular_values"]),
            "pitcher_rank": len(pitcher_skills["singular_values"]),
            "best_lambda": best_lam,
            "elapsed_s": elapsed,
        })

    # ── Summary ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("SUMMARY: NPMR vs Baseline")
    print(f"{'='*60}")

    res_df = pd.DataFrame(results)
    res_df.to_csv("npmr_results_walkforward.csv", index=False)

    print(f"\n{'Season':<8} {'NPMR AUC':>10} {'Base AUC':>10} {'ΔAUC':>8} "
          f"{'NPMR LL':>9} {'Base LL':>9} {'%Dev PA':>8} {'Rank B':>7} {'Rank P':>7}")
    print("-" * 80)

    for _, r in res_df.iterrows():
        bl_auc = bl_ll = ""
        delta = ""
        if baseline is not None:
            bl_row = baseline[baseline["test_season"] == r["test_season"]]
            if len(bl_row) > 0:
                bl_auc = f"{bl_row['auc'].values[0]:.4f}"
                bl_ll = f"{bl_row['log_loss'].values[0]:.4f}"
                delta = f"{r['auc_honest'] - bl_row['auc'].values[0]:+.4f}"
        print(f"{int(r['test_season']):<8} {r['auc_honest']:>10.4f} {bl_auc:>10} {delta:>8} "
              f"{r['ll_honest']:>9.4f} {bl_ll:>9} {r['pct_dev_explained_pa']:>7.2f}% "
              f"{int(r['batter_rank']):>7} {int(r['pitcher_rank']):>7}")

    avg_auc = res_df["auc_honest"].mean()
    print(f"\n  NPMR avg AUC: {avg_auc:.4f}")
    if baseline is not None:
        bl_avg = baseline["auc"].mean()
        print(f"  Baseline avg AUC: {bl_avg:.4f}")
        print(f"  ΔAUC: {avg_auc - bl_avg:+.4f}")


if __name__ == "__main__":
    run_walkforward()
