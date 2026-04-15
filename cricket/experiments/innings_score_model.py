#!/usr/bin/env python3
"""Learn expected end-of-innings score from game state using CatBoost.

Train on first innings only (setting). For each legal delivery, predict the
final innings total given (balls_bowled, wickets_lost, runs_so_far, ...).

Ball value = predicted_score(state_after) - predicted_score(state_before).
Compare this to DLS expected values to see if a data-driven model captures
patterns that DLS misses (death-over scoring rates, modern T20 trends, etc.).
"""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cricket.features import _dls_resource

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "parsed"


def build_innings_dataset(deliveries, games):
    """Build training rows: one per legal delivery in first innings.

    Features are the game state BEFORE the ball is bowled.
    Target is the final innings total.
    """
    games_idx = games.set_index("match_id")
    del_sorted = deliveries.sort_values(["match_id", "innings", "over", "ball"])

    # Only first innings
    del_inn1 = del_sorted[del_sorted["innings"] == 1]
    grouped = del_inn1.groupby("match_id")

    rows = []
    for mid, grp in grouped:
        if mid not in games_idx.index:
            continue
        game = games_idx.loc[mid]
        final_score = game["inn1_runs"]
        season = game["season"]
        event = game.get("event", "")
        date = game["date"]

        if pd.isna(final_score) or final_score <= 0:
            continue

        legal_balls = 0
        wickets = 0
        runs = 0

        for _, dl in grp.iterrows():
            # Record state BEFORE this ball (only for legal deliveries)
            if dl["is_legal"]:
                overs_completed = legal_balls / 6
                balls_remaining = 120 - legal_balls
                wickets_remaining = 10 - wickets

                # Run rate so far (avoid division by zero)
                run_rate = runs / overs_completed if overs_completed > 0 else 0.0

                # Recent scoring: we'll compute this from cumulative
                rows.append({
                    "match_id": mid,
                    "season": season,
                    "event": event,
                    "date": date,
                    # ── State features (BEFORE this ball) ──
                    "legal_balls": legal_balls,
                    "overs": overs_completed,
                    "balls_remaining": balls_remaining,
                    "wickets_lost": wickets,
                    "wickets_remaining": wickets_remaining,
                    "runs": runs,
                    "run_rate": run_rate,
                    # ── Ball outcome (for computing delta after) ──
                    "ball_runs": dl["total_runs"],
                    "batter_runs": dl["batter_runs"],
                    "is_wicket": dl["is_wicket"],
                    "is_boundary": dl["is_boundary"],
                    "is_six": dl["is_six"],
                    # ── Target ──
                    "final_score": final_score,
                })

                # Update state AFTER this ball
                legal_balls += 1
                runs += dl["total_runs"]
                if dl["is_wicket"]:
                    wickets += 1
            else:
                # Illegal delivery (wide/no-ball): runs count but no ball consumed
                runs += dl["total_runs"]

    return pd.DataFrame(rows)


def add_state_after_features(df):
    """Add columns for the state AFTER the ball (for delta computation)."""
    df = df.copy()
    df["legal_balls_after"] = df["legal_balls"] + 1
    df["overs_after"] = df["legal_balls_after"] / 6
    df["balls_remaining_after"] = 120 - df["legal_balls_after"]
    df["wickets_lost_after"] = df["wickets_lost"] + df["is_wicket"].astype(int)
    df["wickets_remaining_after"] = 10 - df["wickets_lost_after"]
    df["runs_after"] = df["runs"] + df["ball_runs"]
    df["run_rate_after"] = np.where(
        df["overs_after"] > 0,
        df["runs_after"] / df["overs_after"],
        0.0,
    )
    return df


STATE_FEATURES = [
    "legal_balls", "balls_remaining", "wickets_lost", "wickets_remaining",
    "runs", "run_rate",
]


def train_catboost(train_df, val_df=None):
    """Train CatBoost to predict final innings score from game state."""
    X_train = train_df[STATE_FEATURES]
    y_train = train_df["final_score"]

    model = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=3,
        random_seed=42,
        verbose=0,
    )

    if val_df is not None:
        X_val = val_df[STATE_FEATURES]
        y_val = val_df["final_score"]
        model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)
    else:
        model.fit(X_train, y_train)

    return model


def predict_ball_values(model, df):
    """Compute ball value = predicted_score(after) - predicted_score(before)."""
    df = add_state_after_features(df)

    # Predict score from state BEFORE ball
    X_before = df[STATE_FEATURES]
    pred_before = model.predict(X_before)

    # Predict score from state AFTER ball
    # Build after-state feature matrix
    after_features = {
        "legal_balls": df["legal_balls_after"],
        "balls_remaining": df["balls_remaining_after"],
        "wickets_lost": df["wickets_lost_after"],
        "wickets_remaining": df["wickets_remaining_after"],
        "runs": df["runs_after"],
        "run_rate": df["run_rate_after"],
    }
    X_after = pd.DataFrame(after_features)
    pred_after = model.predict(X_after)

    df["pred_before"] = pred_before
    df["pred_after"] = pred_after
    df["ball_value_cb"] = pred_after - pred_before

    return df


def compute_dls_values(df, par=160):
    """Compute DLS expected value for each ball (for comparison)."""
    values = []
    for _, row in df.iterrows():
        ov_rem = (120 - row["legal_balls"]) / 6
        res_before = _dls_resource(ov_rem, int(row["wickets_lost"]))

        ov_rem_after = (120 - row["legal_balls"] - 1) / 6
        wkts_after = int(row["wickets_lost"] + (1 if row["is_wicket"] else 0))
        res_after = _dls_resource(ov_rem_after, wkts_after)

        dls_consumed = res_before - res_after
        dls_expected = dls_consumed * par / 100

        # DLS ball-only resource (no wicket)
        res_after_no_wkt = _dls_resource(ov_rem_after, int(row["wickets_lost"]))
        dls_ball_only = (res_before - res_after_no_wkt) * par / 100

        values.append({
            "dls_expected": dls_expected,
            "dls_ball_only": dls_ball_only,
            "dls_wkt_value": (dls_expected - dls_ball_only),
        })
    return pd.DataFrame(values, index=df.index)


def main():
    print("Loading data...")
    games = pd.read_parquet(DATA_DIR / "games.parquet")
    deliveries = pd.read_parquet(DATA_DIR / "deliveries.parquet")

    print("Building innings dataset...")
    df = build_innings_dataset(deliveries, games)
    print(f"  Total rows: {len(df):,} ({df['match_id'].nunique()} matches)")

    # Walk-forward: train on <2022, test on 2022+
    train = df[df["season"] < 2022]
    test = df[df["season"] >= 2022]
    print(f"  Train: {len(train):,} rows ({train['match_id'].nunique()} matches, seasons < 2022)")
    print(f"  Test:  {len(test):,} rows ({test['match_id'].nunique()} matches, seasons >= 2022)")

    # ── Train CatBoost ────────────────────────────────────────────────────
    print("\nTraining CatBoost...")
    # Use 2021 as validation for early stopping
    train_fit = train[train["season"] < 2021]
    val_fit = train[train["season"] == 2021]
    model = train_catboost(train_fit, val_fit)

    # Feature importance
    imp = pd.Series(model.feature_importances_, index=STATE_FEATURES).sort_values(ascending=False)
    print("\nFeature importance:")
    for f, v in imp.items():
        print(f"  {f:25s} {v:.1f}")

    # ── Predict on test set ───────────────────────────────────────────────
    print("\nPredicting ball values on test set...")
    test = predict_ball_values(model, test)

    # Model accuracy: how well does it predict final score?
    from sklearn.metrics import mean_absolute_error, r2_score
    mae = mean_absolute_error(test["final_score"], test["pred_before"])
    r2 = r2_score(test["final_score"], test["pred_before"])
    print(f"\n  Score prediction: MAE={mae:.1f} runs, R²={r2:.3f}")

    # Check calibration at specific game states
    print("\n  Predicted score at key states (test set avg):")
    for balls, wkts in [(0, 0), (30, 1), (60, 2), (60, 4), (90, 3), (90, 6), (108, 4), (108, 7)]:
        mask = (test["legal_balls"] == balls) & (test["wickets_lost"] == wkts)
        if mask.sum() >= 10:
            pred = test.loc[mask, "pred_before"].mean()
            actual = test.loc[mask, "final_score"].mean()
            n = mask.sum()
            print(f"    {balls:3d} balls, {wkts} wkts: predicted={pred:.1f}, actual={actual:.1f} (n={n})")

    # ── Compute DLS values for comparison ─────────────────────────────────
    print("\nComputing DLS values (this takes a moment)...")
    # Sample for DLS computation (it's slow per-row)
    test_sample = test.sample(n=min(200_000, len(test)), random_state=42).copy()
    dls_vals = compute_dls_values(test_sample)
    test_sample = pd.concat([test_sample, dls_vals], axis=1)

    # ── Compare CatBoost vs DLS ball values ───────────────────────────────
    print("\n" + "=" * 70)
    print("CATBOOST vs DLS BALL VALUES")
    print("=" * 70)

    # Actual ball value = batter_runs (what was scored off the bat)
    # CatBoost ball value = predicted delta
    # DLS expected = what DLS says "should" have been scored

    # 1. Mean ball values by outcome type
    print("\nMean ball value by outcome type:")
    print(f"  {'Outcome':<20s}  {'CatBoost':>10s}  {'DLS expected':>12s}  {'Actual':>8s}  {'n':>8s}")
    print(f"  {'─'*65}")

    for name, mask in [
        ("Dot (no wicket)", (test_sample["batter_runs"] == 0) & (~test_sample["is_wicket"])),
        ("Single", test_sample["batter_runs"] == 1),
        ("Two", test_sample["batter_runs"] == 2),
        ("Four", test_sample["is_boundary"]),
        ("Six", test_sample["is_six"]),
        ("Wicket (0 runs)", (test_sample["is_wicket"]) & (test_sample["batter_runs"] == 0)),
    ]:
        if mask.sum() > 0:
            cb = test_sample.loc[mask, "ball_value_cb"].mean()
            dls = test_sample.loc[mask, "dls_expected"].mean()
            actual = test_sample.loc[mask, "batter_runs"].mean()
            n = mask.sum()
            print(f"  {name:<20s}  {cb:>+10.3f}  {dls:>12.3f}  {actual:>8.2f}  {n:>8,}")

    # 2. Compare by phase (powerplay, middle, death)
    print("\nMean ball value by phase:")
    print(f"  {'Phase':<20s}  {'CatBoost':>10s}  {'DLS ball':>10s}  {'Actual RPB':>10s}")
    print(f"  {'─'*55}")
    for name, lo, hi in [("Powerplay (0-5)", 0, 36), ("Middle (6-14)", 36, 90), ("Death (15-19)", 90, 120)]:
        mask = (test_sample["legal_balls"] >= lo) & (test_sample["legal_balls"] < hi)
        if mask.sum() > 0:
            cb = test_sample.loc[mask, "ball_value_cb"].mean()
            dls = test_sample.loc[mask, "dls_ball_only"].mean()
            actual = test_sample.loc[mask, "batter_runs"].mean()
            print(f"  {name:<20s}  {cb:>+10.3f}  {dls:>10.3f}  {actual:>10.3f}")

    # 3. Compare by wickets lost
    print("\nMean ball value by wickets lost (non-wicket balls only):")
    non_wkt = test_sample[~test_sample["is_wicket"]]
    print(f"  {'Wickets':<10s}  {'CatBoost':>10s}  {'DLS ball':>10s}  {'Actual RPB':>10s}  {'n':>8s}")
    print(f"  {'─'*50}")
    for w in range(8):
        mask = non_wkt["wickets_lost"] == w
        if mask.sum() > 50:
            cb = non_wkt.loc[mask, "ball_value_cb"].mean()
            dls = non_wkt.loc[mask, "dls_ball_only"].mean()
            actual = non_wkt.loc[mask, "batter_runs"].mean()
            print(f"  {w:<10d}  {cb:>+10.3f}  {dls:>10.3f}  {actual:>10.3f}  {mask.sum():>8,}")

    # 4. Wicket values: CatBoost vs DLS
    print("\nWicket value (score drop from dismissal) by phase:")
    wkt_balls = test_sample[test_sample["is_wicket"]]
    print(f"  {'Phase':<20s}  {'CB wkt value':>12s}  {'DLS wkt value':>13s}  {'n':>6s}")
    print(f"  {'─'*55}")
    for name, lo, hi in [("Powerplay (0-5)", 0, 36), ("Middle (6-14)", 36, 90), ("Death (15-19)", 90, 120)]:
        mask = (wkt_balls["legal_balls"] >= lo) & (wkt_balls["legal_balls"] < hi)
        if mask.sum() > 0:
            # CatBoost wicket value = ball_value on wicket balls (negative = score drop)
            cb_wkt = wkt_balls.loc[mask, "ball_value_cb"].mean()
            dls_wkt = wkt_balls.loc[mask, "dls_wkt_value"].mean()
            n = mask.sum()
            print(f"  {name:<20s}  {cb_wkt:>+12.2f}  {dls_wkt:>13.2f}  {n:>6,}")

    # 5. Death-over detail: CatBoost vs DLS per over
    print("\nDeath-over detail (per over, non-wicket balls):")
    death = non_wkt[non_wkt["legal_balls"] >= 90]
    print(f"  {'Over':<8s}  {'CB value':>10s}  {'DLS value':>10s}  {'Actual RPB':>10s}  {'n':>6s}")
    print(f"  {'─'*50}")
    for ov in range(15, 20):
        mask = (death["legal_balls"] >= ov * 6) & (death["legal_balls"] < (ov + 1) * 6)
        if mask.sum() > 0:
            cb = death.loc[mask, "ball_value_cb"].mean()
            dls = death.loc[mask, "dls_ball_only"].mean()
            actual = death.loc[mask, "batter_runs"].mean()
            print(f"  {ov:<8d}  {cb:>+10.3f}  {dls:>10.3f}  {actual:>10.3f}  {mask.sum():>6,}")

    # 6. Correlation: which better predicts actual runs?
    print("\nCorrelation with actual batter_runs (non-wicket balls):")
    corr_cb = non_wkt["ball_value_cb"].corr(non_wkt["batter_runs"])
    corr_dls = non_wkt["dls_ball_only"].corr(non_wkt["batter_runs"])
    print(f"  CatBoost ball_value:  r = {corr_cb:.4f}")
    print(f"  DLS expected:         r = {corr_dls:.4f}")

    # 7. Score prediction accuracy at different points
    print("\nScore prediction MAE by overs completed:")
    for ov in [0, 3, 6, 10, 15, 18]:
        mask = test["legal_balls"] == ov * 6
        if mask.sum() >= 50:
            mae = mean_absolute_error(test.loc[mask, "final_score"], test.loc[mask, "pred_before"])
            remaining = test.loc[mask, "final_score"].mean() - test.loc[mask, "runs"].mean()
            dls_pred = test.loc[mask, "runs"].mean() + _dls_resource(20 - ov, 0) * 160 / 100
            # Approximate DLS prediction (assuming 0 wickets for simplicity)
            print(f"  After {ov:2d} overs: MAE={mae:.1f}  avg remaining={remaining:.1f}")


if __name__ == "__main__":
    main()
