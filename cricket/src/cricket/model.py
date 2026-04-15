"""Walk-forward T20 cricket match prediction model.

Train on all data before season Y, predict season Y. Repeat for each test season.
Supports LightGBM and Logistic Regression with configurable feature sets.

Per-league calibration: after generating raw predictions, shrink toward 0.5 by a
league-specific alpha fitted on prior seasons' OOF predictions. This corrects for
the model being overconfident in high-parity leagues (IPL, SA20) where training is
dominated by wider-spread leagues (T20 Blast, Syed Mushtaq Ali).
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, log_loss
from pathlib import Path

PARSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "parsed"

# Full feature set (47 features — original + venue/toss/home)
FEATURE_COLS_FULL = [
    # Elo
    "team1_elo", "team2_elo", "elo_diff", "elo_prob",
    # Venue
    "venue_avg_score", "venue_bat_first_pct", "venue_chase_win_pct", "venue_matches",
    # Toss & home
    "toss_winner_bat_first",
    "toss_venue_advantage",
    "team1_home",
    # Rolling form (window 5)
    "team1_win_pct_5", "team2_win_pct_5",
    "team1_nrr_5", "team2_nrr_5",
    "team1_bat_sr_5", "team2_bat_sr_5",
    "team1_bowl_econ_5", "team2_bowl_econ_5",
    # Rolling form (window 10)
    "team1_win_pct_10", "team2_win_pct_10",
    "team1_nrr_10", "team2_nrr_10",
    "team1_bat_sr_10", "team2_bat_sr_10",
    "team1_bowl_econ_10", "team2_bowl_econ_10",
    # Rolling form (window 20)
    "team1_win_pct_20", "team2_win_pct_20",
    "team1_nrr_20", "team2_nrr_20",
    "team1_bat_sr_20", "team2_bat_sr_20",
    "team1_bowl_econ_20", "team2_bowl_econ_20",
    # Player ratings (mean of XI, unknown players = league avg)
    "team1_bat_rating", "team2_bat_rating",
    "team1_bowl_rating", "team2_bowl_rating",
    "bat_rating_diff", "bowl_rating_diff",
    # Best player in XI
    "team1_bat_best", "team2_bat_best",
    "team1_bowl_best", "team2_bowl_best",
    "bat_best_diff", "bowl_best_diff",
]

# Lean feature set: 8 strong, low-noise features (differences where possible)
# venue_avg_score dropped: anti-predictive in BBL (AUC 0.476), redundant with
# ball-Elo venue par. venue_bat_first_pct replaced by league_bat_first_rate:
# expanding-window venue stats lag structural meta shifts (BBL bat-first rate
# dropped from 58% to 35% but the feature averages 50%). Rolling 30-game
# league-level window adapts within a single season.
# toss_venue_advantage replaced by toss_league_advantage: league-level toss
# interaction captures whether the toss winner made the meta-optimal choice
# for the current league era. BBL +0.007, IPL +0.005, PSL +0.003.
FEATURE_COLS_LEAN = [
    "elo_prob",
    "league_bat_first_rate",
    "toss_league_advantage",
    "team1_home",
    "bat_elo_diff",       # ball-Elo mean of XI
    "bowl_elo_diff",      # ball-Elo mean of XI
    "win_pct_diff_10",
    "nrr_diff_10",
]

TARGET = "team1_won"

# Minimum OOF games per league before fitting league-specific shrinkage
_MIN_LEAGUE_OOF = 30


def _get_league(event):
    """Map event name to league identifier."""
    if pd.isna(event):
        return "Other"
    e = event.lower()
    if "indian premier" in e:
        return "IPL"
    if "big bash" in e:
        return "BBL"
    if "blast" in e or "vitality" in e:
        return "T20 Blast"
    if "caribbean" in e:
        return "CPL"
    if "pakistan super" in e:
        return "PSL"
    if "sa20" in e:
        return "SA20"
    if "hundred" in e:
        return "The Hundred"
    if "super smash" in e:
        return "Super Smash"
    if "bangladesh premier" in e or "bpl" in e:
        return "BPL"
    if "lanka premier" in e:
        return "LPL"
    if "mushtaq ali" in e:
        return "Syed Mushtaq Ali"
    if "major league cricket" in e:
        return "MLC"
    if "ilt20" in e:
        return "ILT20"
    return "Other"


def _fit_league_shrinkage(oof_preds):
    """Fit optimal shrinkage alpha per league on accumulated OOF predictions.

    For each league with >= _MIN_LEAGUE_OOF out-of-fold predictions, find the
    alpha in [0.1, 1.0] that minimises log loss on those predictions:
        calibrated = alpha * raw_prob + (1 - alpha) * 0.5

    Returns dict mapping league -> alpha.  Missing leagues get alpha=1.0 (no shrinkage).
    """
    alphas = {}
    for league, group in oof_preds.groupby("league"):
        if len(group) < _MIN_LEAGUE_OOF:
            continue
        y = group[TARGET].astype(int).values
        if y.sum() == 0 or y.sum() == len(y):
            continue
        raw = group["model_prob"].values
        best_alpha, best_ll = 1.0, np.inf
        for alpha in np.arange(0.10, 1.01, 0.05):
            shrunk = alpha * raw + (1 - alpha) * 0.5
            ll = log_loss(y, shrunk.clip(0.01, 0.99))
            if ll < best_ll:
                best_ll = ll
                best_alpha = round(alpha, 2)
        alphas[league] = best_alpha
    return alphas


def _apply_league_shrinkage(probs, leagues, alphas):
    """Apply per-league shrinkage to raw probabilities."""
    calibrated = np.empty_like(probs)
    for i, (p, lg) in enumerate(zip(probs, leagues)):
        alpha = alphas.get(lg, 1.0)
        calibrated[i] = alpha * p + (1 - alpha) * 0.5
    return calibrated


def _add_diff_features(df):
    """Add difference features for the lean model."""
    df = df.copy()
    df["win_pct_diff_10"] = df["team1_win_pct_10"] - df["team2_win_pct_10"]
    df["nrr_diff_10"] = df["team1_nrr_10"] - df["team2_nrr_10"]
    return df


def walkforward_evaluate(min_train_season=2012, test_seasons=None,
                         model_type="both", eval_filter="franchise"):
    """Walk-forward evaluation: train on <season, predict season.

    model_type: "lgbm", "lr", or "both" (default)
    eval_filter: "franchise" (default), "international", or "all"
        Controls which matches are in the TEST set. Training always uses all
        data (Elo ratings etc. are computed on everything).
    """
    feat = pd.read_parquet(PARSED_DIR / "features.parquet")
    feat = _add_diff_features(feat)

    if test_seasons is None:
        test_seasons = sorted(feat[feat["season"] >= 2018]["season"].unique())

    configs = []
    if model_type in ("lgbm", "both"):
        configs.append(("LightGBM-full", FEATURE_COLS_FULL, "lgbm"))
    if model_type in ("lr", "both"):
        configs.append(("LR-lean", FEATURE_COLS_LEAN, "lr"))

    for name, feature_cols, mtype in configs:
        print(f"\n{'='*70}")
        print(f"MODEL: {name} ({len(feature_cols)} features)  [eval: {eval_filter}]")
        print(f"Test seasons: {test_seasons}")
        print()

        all_preds = []
        results = []
        # Accumulate OOF predictions across seasons for league calibration.
        # Each entry has league, model_prob, and the target — fitted alphas
        # use ONLY completed prior seasons' OOF preds (never the current one).
        oof_history = []

        for season in test_seasons:
            train = feat[(feat["season"] >= min_train_season) & (feat["season"] < season)].copy()
            test = feat[feat["season"] == season].copy()

            # Filter test set (train on all data for richer signal)
            if eval_filter == "franchise":
                test = test[test["team_type"] == "club"]
            elif eval_filter == "international":
                test = test[test["team_type"] == "international"]

            if len(test) == 0:
                continue

            train = train.dropna(subset=[TARGET])
            test = test.dropna(subset=[TARGET])

            X_train = train[feature_cols]
            y_train = train[TARGET].astype(int)
            X_test = test[feature_cols]
            y_test = test[TARGET].astype(int)

            if mtype == "lgbm":
                model = lgb.LGBMClassifier(
                    n_estimators=300,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    min_child_samples=30,
                    random_state=42,
                    verbose=-1,
                )
                model.fit(X_train, y_train)
                probs = model.predict_proba(X_test)[:, 1]
            else:
                # Logistic regression with imputation + scaling
                pipeline = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("lr", LogisticRegression(
                        C=1.0, penalty="l1", solver="saga",
                        max_iter=5000, random_state=42,
                    )),
                ])
                pipeline.fit(X_train, y_train)
                probs = pipeline.predict_proba(X_test)[:, 1]

            # Per-league calibration: fit shrinkage on prior seasons' OOF preds
            test_leagues = test["event"].map(_get_league).values
            if oof_history:
                oof_df = pd.concat(oof_history, ignore_index=True)
                league_alphas = _fit_league_shrinkage(oof_df)
            else:
                league_alphas = {}
            cal_probs = _apply_league_shrinkage(probs, test_leagues, league_alphas)

            # Accumulate this season's OOF preds for future calibration
            oof_entry = test[["match_id", "event", TARGET]].copy()
            oof_entry["model_prob"] = probs
            oof_entry["league"] = test_leagues
            oof_history.append(oof_entry)

            # Baselines
            elo_probs = test["elo_prob"].values
            naive_prob = y_train.mean()

            auc = roc_auc_score(y_test, probs)
            cal_auc = roc_auc_score(y_test, cal_probs)
            ll = log_loss(y_test, probs)
            cal_ll = log_loss(y_test, cal_probs)
            elo_auc = roc_auc_score(y_test, elo_probs)
            elo_ll = log_loss(y_test, elo_probs.clip(0.05, 0.95))
            naive_ll = log_loss(y_test, np.full(len(y_test), naive_prob))

            results.append({
                "season": season,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "model_auc": auc,
                "model_ll": ll,
                "cal_auc": cal_auc,
                "cal_ll": cal_ll,
                "elo_auc": elo_auc,
                "elo_ll": elo_ll,
                "naive_ll": naive_ll,
            })

            preds_df = test[["match_id", "date", "team1", "team2", TARGET]].copy()
            preds_df["model_prob"] = probs
            preds_df["model_prob_calibrated"] = cal_probs
            preds_df["elo_prob"] = elo_probs
            preds_df["season"] = season
            all_preds.append(preds_df)

            # Show alphas for notable leagues in this fold
            notable = {k: v for k, v in league_alphas.items()
                       if k in ("IPL", "BBL", "T20 Blast", "SA20", "CPL", "PSL")}
            alpha_str = "  ".join(f"{k}={v:.2f}" for k, v in sorted(notable.items()))
            print(f"Season {season}: n={len(X_test):>5}  "
                  f"AUC={auc:.4f} (cal={cal_auc:.4f}, Elo={elo_auc:.4f})  "
                  f"LL={ll:.4f} (cal={cal_ll:.4f}, Elo={elo_ll:.4f})  "
                  f"α: {alpha_str}")

        results_df = pd.DataFrame(results)
        total_test = results_df["n_test"].sum()
        w_auc = (results_df["model_auc"] * results_df["n_test"]).sum() / total_test
        w_ll = (results_df["model_ll"] * results_df["n_test"]).sum() / total_test
        w_cal_auc = (results_df["cal_auc"] * results_df["n_test"]).sum() / total_test
        w_cal_ll = (results_df["cal_ll"] * results_df["n_test"]).sum() / total_test
        w_elo_auc = (results_df["elo_auc"] * results_df["n_test"]).sum() / total_test
        w_elo_ll = (results_df["elo_ll"] * results_df["n_test"]).sum() / total_test
        w_naive_ll = (results_df["naive_ll"] * results_df["n_test"]).sum() / total_test

        print(f"\n{name} WEIGHTED RESULTS (n={total_test})")
        print(f"  Model:      AUC={w_auc:.4f}  LL={w_ll:.4f}")
        print(f"  Calibrated: AUC={w_cal_auc:.4f}  LL={w_cal_ll:.4f}")
        print(f"  Elo:        AUC={w_elo_auc:.4f}  LL={w_elo_ll:.4f}")
        print(f"  Naive:      AUC=0.5000  LL={w_naive_ll:.4f}")
        print(f"  ΔAUC over Elo: {w_auc - w_elo_auc:+.4f}  (cal: {w_cal_auc - w_elo_auc:+.4f})")
        print(f"  ΔLL over Elo:  {w_ll - w_elo_ll:+.4f}  (cal: {w_cal_ll - w_elo_ll:+.4f})")

        if mtype == "lgbm":
            print(f"\nTop 15 features (last fold):")
            imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
            for feat_name, val in imp.head(15).items():
                print(f"  {feat_name:30s} {val:>6}")
        else:
            # Print LR coefficients (handle imputer dropping all-NaN features)
            lr_model = pipeline.named_steps["lr"]
            imputer = pipeline.named_steps["imputer"]
            used_features = [f for f, mask in zip(feature_cols, imputer.statistics_ == imputer.statistics_)
                             if mask] if hasattr(imputer, 'statistics_') else feature_cols
            n_coefs = lr_model.coef_.shape[1]
            if n_coefs == len(feature_cols):
                used_features = feature_cols
            elif n_coefs < len(feature_cols):
                # Some features were dropped by imputer — use non-NaN features
                used_features = [f for f, s in zip(feature_cols, imputer.statistics_)
                                 if not pd.isna(s)]
            coefs = pd.Series(lr_model.coef_[0], index=used_features[:n_coefs]).sort_values(key=abs, ascending=False)
            print(f"\nLR coefficients:")
            for feat_name, val in coefs.items():
                print(f"  {feat_name:30s} {val:+.4f}")

        # Save predictions (use LR-lean as the primary model if both)
        if mtype == "lr" or (mtype == "lgbm" and model_type == "lgbm"):
            all_preds_df = pd.concat(all_preds, ignore_index=True)
            all_preds_df.to_parquet(PARSED_DIR / "predictions.parquet", index=False)
            print(f"\nPredictions saved to {PARSED_DIR / 'predictions.parquet'}")

    # Save final model for live predictions: train LR on ALL franchise data
    # and save alongside the accumulated league calibration alphas.
    if model_type in ("lr", "both"):
        import pickle

        all_feat = _add_diff_features(feat)
        train_all = all_feat[all_feat["team_type"] == "club"].dropna(subset=[TARGET])
        X_all = train_all[FEATURE_COLS_LEAN]
        y_all = train_all[TARGET].astype(int)

        final_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(
                C=1.0, penalty="l1", solver="saga",
                max_iter=5000, random_state=42,
            )),
        ])
        final_pipeline.fit(X_all, y_all)

        # Final league alphas from all OOF predictions
        if oof_history:
            oof_all = pd.concat(oof_history, ignore_index=True)
            final_alphas = _fit_league_shrinkage(oof_all)
        else:
            final_alphas = {}

        model_state = {
            "pipeline": final_pipeline,
            "feature_cols": FEATURE_COLS_LEAN,
            "league_alphas": final_alphas,
            "n_train": len(train_all),
            "target": TARGET,
        }
        model_path = PARSED_DIR / "cricket_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model_state, f)
        print(f"\nLive model saved to {model_path} (trained on {len(train_all)} games)")
        print(f"  League alphas: {final_alphas}")

    return results_df, all_preds_df


if __name__ == "__main__":
    walkforward_evaluate()
