"""
Calibration test for Elo baseline predictions.

Tests whether isotonic regression or Platt scaling changes AUC (it shouldn't,
since AUC is rank-invariant under monotonic transforms) and reports log-loss
before and after calibration. Uses proper walk-forward: calibrator is trained
on all years < test year.
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from mlb import config

# ── Load predictions ──
pred_path = config.PROJECT_ROOT / "elo_538_predictions.csv"
df = pd.read_csv(pred_path)
print(f"Loaded {len(df):,} games, columns: {list(df.columns)}")
print(f"Seasons: {sorted(df['season'].unique())}")
print()

# Raw Elo probability column
PROB_COL = "elo_prob"      # post-SP-adjusted probability
TARGET   = "home_win"

# Sanity check
assert df[PROB_COL].between(0, 1).all(), "Probabilities out of [0,1]"
assert df[TARGET].isin([0, 1]).all(), "Target not binary"

# ── Walk-forward calibration ──
# For each test season, fit calibrator on all prior seasons.
seasons = sorted(df["season"].unique())
test_seasons = [s for s in seasons if s > seasons[0]]   # need at least 1 train year

rows = []
for test_year in test_seasons:
    train_mask = df["season"] < test_year
    test_mask  = df["season"] == test_year

    X_train = df.loc[train_mask, PROB_COL].values
    y_train = df.loc[train_mask, TARGET].values
    X_test  = df.loc[test_mask,  PROB_COL].values
    y_test  = df.loc[test_mask,  TARGET].values

    if train_mask.sum() < 50:
        continue

    # ── Raw (uncalibrated) ──
    raw_auc  = roc_auc_score(y_test, X_test)
    raw_loss = log_loss(y_test, X_test)

    # ── Isotonic regression ──
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(X_train, y_train)
    p_iso = iso.predict(X_test)
    # Clip tiny numerical errors
    p_iso = np.clip(p_iso, 1e-7, 1 - 1e-7)
    iso_auc  = roc_auc_score(y_test, p_iso)
    iso_loss = log_loss(y_test, p_iso)

    # ── Platt scaling (logistic regression on logit of raw prob) ──
    logit_train = np.log(X_train / (1 - X_train + 1e-9))
    logit_test  = np.log(X_test  / (1 - X_test  + 1e-9))
    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    platt.fit(logit_train.reshape(-1, 1), y_train)
    p_platt = platt.predict_proba(logit_test.reshape(-1, 1))[:, 1]
    platt_auc  = roc_auc_score(y_test, p_platt)
    platt_loss = log_loss(y_test, p_platt)

    rows.append(dict(
        season=test_year,
        n_test=int(test_mask.sum()),
        n_train=int(train_mask.sum()),
        # AUC
        raw_auc=raw_auc,
        iso_auc=iso_auc,
        platt_auc=platt_auc,
        delta_iso_auc=iso_auc - raw_auc,
        delta_platt_auc=platt_auc - raw_auc,
        # Log-loss
        raw_logloss=raw_loss,
        iso_logloss=iso_loss,
        platt_logloss=platt_loss,
        delta_iso_logloss=iso_loss - raw_loss,
        delta_platt_logloss=platt_loss - raw_loss,
    ))

results = pd.DataFrame(rows)

# ── Print per-year results ──
print("=" * 80)
print("PER-YEAR RESULTS")
print("=" * 80)

auc_cols  = ["season", "n_test", "raw_auc", "iso_auc", "platt_auc",
             "delta_iso_auc", "delta_platt_auc"]
loss_cols = ["season", "raw_logloss", "iso_logloss", "platt_logloss",
             "delta_iso_logloss", "delta_platt_logloss"]

pd.set_option("display.float_format", "{:.6f}".format)
pd.set_option("display.width", 120)

print("\nAUC (rank-invariant under monotonic transform — expect ~0 deltas):")
print(results[auc_cols].to_string(index=False))

print("\nLog-loss (calibration-sensitive — expect improvement after calibration):")
print(results[loss_cols].to_string(index=False))

# ── Pooled summary ──
print("\n" + "=" * 80)
print("POOLED SUMMARY (all test seasons combined)")
print("=" * 80)

all_test = df[df["season"].isin(test_seasons)].copy()

# Collect calibrated probs across all walk-forward folds
iso_probs   = np.empty(len(all_test))
platt_probs = np.empty(len(all_test))

for test_year in test_seasons:
    train_mask = df["season"] < test_year
    test_mask  = df["season"] == test_year
    if train_mask.sum() < 50:
        continue

    X_train = df.loc[train_mask, PROB_COL].values
    y_train = df.loc[train_mask, TARGET].values
    X_test  = df.loc[test_mask,  PROB_COL].values

    iso2 = IsotonicRegression(out_of_bounds="clip")
    iso2.fit(X_train, y_train)
    iso_probs[all_test["season"] == test_year] = np.clip(iso2.predict(X_test), 1e-7, 1 - 1e-7)

    logit_tr = np.log(X_train / (1 - X_train + 1e-9))
    logit_te = np.log(X_test  / (1 - X_test  + 1e-9))
    platt2 = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    platt2.fit(logit_tr.reshape(-1, 1), y_train)
    platt_probs[all_test["season"] == test_year] = platt2.predict_proba(logit_te.reshape(-1, 1))[:, 1]

y_all   = all_test[TARGET].values
p_raw   = all_test[PROB_COL].values

pool_summary = {
    "Method":   ["Raw", "Isotonic", "Platt"],
    "AUC":      [roc_auc_score(y_all, p_raw),
                 roc_auc_score(y_all, iso_probs),
                 roc_auc_score(y_all, platt_probs)],
    "Log-loss": [log_loss(y_all, p_raw),
                 log_loss(y_all, iso_probs),
                 log_loss(y_all, platt_probs)],
}
summary_df = pd.DataFrame(pool_summary)
summary_df["ΔAUC"]      = summary_df["AUC"]      - summary_df.loc[0, "AUC"]
summary_df["ΔLog-loss"] = summary_df["Log-loss"] - summary_df.loc[0, "Log-loss"]
print(summary_df.to_string(index=False))

print("\nConclusion:")
max_auc_delta = results[["delta_iso_auc", "delta_platt_auc"]].abs().max().max()
print(f"  Max |ΔAUC| across all folds: {max_auc_delta:.6f}  "
      f"({'<0.0001 — confirmed rank-invariant' if max_auc_delta < 1e-4 else 'non-trivial — investigate'})")

mean_iso_ll_delta   = results["delta_iso_logloss"].mean()
mean_platt_ll_delta = results["delta_platt_logloss"].mean()
print(f"  Mean Δlog-loss  isotonic: {mean_iso_ll_delta:+.6f}")
print(f"  Mean Δlog-loss  Platt:    {mean_platt_ll_delta:+.6f}")
print("  (negative = improvement; positive = worse)")

# ── Calibration curve spot-check ──
print("\n" + "=" * 80)
print("CALIBRATION SPOT-CHECK: mean predicted vs actual win rate by decile (pooled)")
print("=" * 80)

all_test = all_test.copy()
all_test["raw_prob"]   = p_raw
all_test["iso_prob"]   = iso_probs
all_test["platt_prob"] = platt_probs

all_test["decile"] = pd.qcut(all_test["raw_prob"], q=10, labels=False, duplicates="drop")
cal_check = all_test.groupby("decile").agg(
    actual_rate=(TARGET, "mean"),
    raw_mean=("raw_prob", "mean"),
    iso_mean=("iso_prob", "mean"),
    platt_mean=("platt_prob", "mean"),
    n=(TARGET, "count"),
).reset_index()
print(cal_check.to_string(index=False))
