"""Compare Ridge coefficient quality: baseline vs enriched.

Tests:
1. Year-over-year stability (train 2022 & 2023, correlate batter/pitcher coefs)
2. Correlation with known quality metrics (actual wOBA, K%, HR%)
3. Coefficient variance (signal strength)

If enriched features produce cleaner residualized player coefficients,
they should have higher YoY stability and better correlation with true talent.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, MaxAbsScaler

from src.mlb import config
from src.mlb.game_predict import compute_elo, compute_park_factors
from ridge_pitch_multilabel import LABEL_NAMES, PA_OUTCOME_LABELS, load_and_label


# ── Baseline feature builder (no EWMA, continuous numerics) ─────────────

def build_baseline(df, encoders=None, fit=True):
    cat_cols = {
        "batter_id": np.array(df["batter_id"].tolist()).reshape(-1, 1),
        "pitcher_id": np.array(df["pitcher_id"].tolist()).reshape(-1, 1),
        "pitcher_team_id": np.array(df["pitcher_team_id"].tolist()).reshape(-1, 1),
        "venue": np.array(df.get("venue", pd.Series("", index=df.index)).fillna("").tolist()).reshape(-1, 1),
        "batter_side": np.array(df["batter_side"].fillna("R").tolist()).reshape(-1, 1),
        "pitcher_hand": np.array(df["pitcher_hand"].fillna("R").tolist()).reshape(-1, 1),
    }
    if encoders is None:
        encoders = {}
    sparse_parts = []
    for name, vals in cat_cols.items():
        if fit:
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
            enc.fit(vals)
            encoders[name] = enc
        sparse_parts.append(encoders[name].transform(vals))

    numeric = np.column_stack([
        df["balls"].values, df["strikes"].values,
        df["pitch_number"].values, df["pitcher_pitch_count"].values,
        df["outs"].fillna(1).values, df["inning"].values,
        df["is_home"].values, df["park_factor"].values,
    ]).astype(np.float32)

    X = sparse.hstack(sparse_parts + [sparse.csr_matrix(numeric)], format="csr")
    Y = df[LABEL_NAMES].values.astype(np.float32)
    n_cat = sum(len(enc.categories_[0]) for enc in encoders.values())

    scaler = MaxAbsScaler()
    X_num = scaler.fit_transform(X[:, n_cat:].toarray())
    X = sparse.hstack([X[:, :n_cat], sparse.csr_matrix(X_num)], format="csr")
    return X, Y, encoders


# ── Enriched feature builder (one-hot count/outs/platoon) ───────────────

def _count_state(balls, strikes):
    return [f"{int(b)}-{int(s)}" for b, s in zip(balls, strikes)]

def _inning_bucket(innings):
    return np.where(innings <= 3, "early", np.where(innings <= 6, "mid", "late"))

def _fatigue_bucket(pc):
    return np.where(pc < 40, "fresh", np.where(pc < 80, "mid", "tired"))

def _platoon(bs, ph):
    return [f"{b}_vs_{p}" for b, p in zip(bs, ph)]


def build_enriched(df, encoders=None, fit=True):
    batter_side = np.array(df["batter_side"].fillna("R").tolist())
    pitcher_hand = np.array(df["pitcher_hand"].fillna("R").tolist())

    cat_cols = {
        "batter_id": np.array(df["batter_id"].tolist()).reshape(-1, 1),
        "pitcher_id": np.array(df["pitcher_id"].tolist()).reshape(-1, 1),
        "pitcher_team_id": np.array(df["pitcher_team_id"].tolist()).reshape(-1, 1),
        "venue": np.array(df.get("venue", pd.Series("", index=df.index)).fillna("").tolist()).reshape(-1, 1),
        "batter_side": batter_side.reshape(-1, 1),
        "pitcher_hand": pitcher_hand.reshape(-1, 1),
        "platoon": np.array(_platoon(batter_side, pitcher_hand)).reshape(-1, 1),
        "count_state": np.array(_count_state(df["balls"].values, df["strikes"].values)).reshape(-1, 1),
        "outs": np.array(df["outs"].fillna(1).astype(int).astype(str).tolist()).reshape(-1, 1),
        "inning_bucket": _inning_bucket(np.array(df["inning"].tolist())).reshape(-1, 1),
        "fatigue": _fatigue_bucket(np.array(df["pitcher_pitch_count"].tolist())).reshape(-1, 1),
    }
    if encoders is None:
        encoders = {}
    sparse_parts = []
    for name, vals in cat_cols.items():
        if fit:
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
            enc.fit(vals)
            encoders[name] = enc
        sparse_parts.append(encoders[name].transform(vals))

    numeric = np.column_stack([
        df["pitch_number"].values / 10.0,
        df["is_home"].values,
        df["park_factor"].values,
    ]).astype(np.float32)

    X = sparse.hstack(sparse_parts + [sparse.csr_matrix(numeric)], format="csr")
    Y = df[LABEL_NAMES].values.astype(np.float32)
    n_cat = sum(len(enc.categories_[0]) for enc in encoders.values())

    scaler = MaxAbsScaler()
    X_num = scaler.fit_transform(X[:, n_cat:].toarray())
    X = sparse.hstack([X[:, :n_cat], sparse.csr_matrix(X_num)], format="csr")
    return X, Y, encoders


# ── Train and extract coefficients ──────────────────────────────────────

def train_and_extract(X, Y, mask_last, encoders, label_subset=None):
    """Train Ridge models, return batter and pitcher coefficient dicts."""
    if label_subset is None:
        label_subset = LABEL_NAMES

    bat_enc = encoders["batter_id"]
    pit_enc = encoders["pitcher_id"]
    bat_ids = bat_enc.categories_[0]
    pit_ids = pit_enc.categories_[0]
    bat_start = 0
    bat_end = len(bat_ids)
    pit_start = bat_end
    pit_end = pit_start + len(pit_ids)

    bat_coefs = {}  # {batter_id: {label: coef}}
    pit_coefs = {}  # {pitcher_id: {label: coef}}

    for lbl in label_subset:
        idx = LABEL_NAMES.index(lbl)
        is_pa = lbl in PA_OUTCOME_LABELS
        X_fit = X[mask_last] if is_pa else X
        y_fit = Y[mask_last, idx] if is_pa else Y[:, idx]

        model = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs",
                                   max_iter=2000, random_state=42)
        model.fit(X_fit, y_fit)

        coefs = model.coef_[0]
        for i, bid in enumerate(bat_ids):
            bat_coefs.setdefault(bid, {})[lbl] = coefs[bat_start + i]
        for i, pid in enumerate(pit_ids):
            pit_coefs.setdefault(pid, {})[lbl] = coefs[pit_start + i]

    return bat_coefs, pit_coefs


def coefs_to_df(coef_dict, labels):
    """Convert {id: {label: coef}} to DataFrame."""
    rows = []
    for pid, lbl_map in coef_dict.items():
        row = {"id": pid}
        for lbl in labels:
            row[lbl] = lbl_map.get(lbl, 0.0)
        rows.append(row)
    return pd.DataFrame(rows).set_index("id")


# ── Actual outcome rates from PA data ───────────────────────────────────

def compute_actual_rates(pa_df):
    """Compute actual K%, BB%, hit%, XBH%, HR% per batter and pitcher."""
    result_lower = pa_df["result"].str.strip().str.lower()

    pa_df = pa_df.copy()
    pa_df["is_k"] = result_lower.isin({"strikeout"}).astype(int)
    pa_df["is_bb"] = result_lower.isin({"walk", "intent walk", "hit by pitch"}).astype(int)
    pa_df["is_hit"] = result_lower.isin({"single", "double", "triple", "home run"}).astype(int)
    pa_df["is_xbh"] = result_lower.isin({"double", "triple", "home run"}).astype(int)
    pa_df["is_hr"] = result_lower.isin({"home run"}).astype(int)

    rate_cols = ["is_k", "is_bb", "is_hit", "is_xbh", "is_hr"]

    bat_rates = pa_df.groupby("batter_id")[rate_cols].mean()
    bat_counts = pa_df.groupby("batter_id").size()
    bat_rates["n_pa"] = bat_counts

    pit_rates = pa_df.groupby("pitcher_id")[rate_cols].mean()
    pit_counts = pa_df.groupby("pitcher_id").size()
    pit_rates["n_pa"] = pit_counts

    return bat_rates, pit_rates


def run():
    t_total = time.time()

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

    # Focus on PA-outcome labels (the ones that matter for game prediction)
    focus_labels = ["is_strikeout", "is_walk", "is_hit", "is_xbh", "is_hr"]

    # ── Train on 2022 and 2023 separately ──
    results = {}

    for variant_name, builder_fn in [("baseline", build_baseline), ("enriched", build_enriched)]:
        print(f"\n{'='*60}")
        print(f"VARIANT: {variant_name}")
        print(f"{'='*60}")

        for season in [2022, 2023]:
            print(f"\n  Training on {season}...", flush=True)
            t0 = time.time()
            df = load_and_label(season, games, bat_ratings, pit_ratings, park_map)
            X, Y, encoders = builder_fn(df, fit=True)
            mask_last = df["is_last_pitch"].values.astype(bool)

            bat_coefs, pit_coefs = train_and_extract(X, Y, mask_last, encoders, focus_labels)
            results[(variant_name, season, "bat")] = coefs_to_df(bat_coefs, focus_labels)
            results[(variant_name, season, "pit")] = coefs_to_df(pit_coefs, focus_labels)
            print(f"    {len(bat_coefs)} batters, {len(pit_coefs)} pitchers, {time.time()-t0:.1f}s")

    # ── Test 1: Year-over-year stability ──
    print(f"\n{'='*60}")
    print("TEST 1: YEAR-OVER-YEAR COEFFICIENT STABILITY (r)")
    print(f"{'='*60}\n")

    print(f"{'Label':<16} {'Entity':<10} {'Baseline r':>12} {'Enriched r':>12} {'Δr':>8} {'N':>6}")
    print("-" * 68)

    for entity in ["bat", "pit"]:
        for lbl in focus_labels:
            for variant in ["baseline", "enriched"]:
                df_22 = results[(variant, 2022, entity)]
                df_23 = results[(variant, 2023, entity)]
                common = df_22.index.intersection(df_23.index)
                if variant == "baseline":
                    r_base = stats.pearsonr(df_22.loc[common, lbl], df_23.loc[common, lbl])[0]
                    n_common = len(common)
                else:
                    r_enr = stats.pearsonr(df_22.loc[common, lbl], df_23.loc[common, lbl])[0]

            delta = r_enr - r_base
            entity_label = "batter" if entity == "bat" else "pitcher"
            print(f"{lbl:<16} {entity_label:<10} {r_base:>12.4f} {r_enr:>12.4f} {delta:>+8.4f} {n_common:>6}")

    # ── Test 2: Correlation with actual 2024 outcomes ──
    print(f"\n{'='*60}")
    print("TEST 2: CORRELATION WITH ACTUAL 2024 RATES (Spearman ρ)")
    print(f"{'='*60}\n")

    pa_2024 = pd.read_parquet(config.PARSED_DIR / "plate_appearances_2024.parquet")
    bat_actual, pit_actual = compute_actual_rates(pa_2024)

    # Use 2023 model to predict 2024 outcomes
    coef_to_actual = {
        "is_strikeout": "is_k", "is_walk": "is_bb",
        "is_hit": "is_hit", "is_xbh": "is_xbh", "is_hr": "is_hr",
    }

    print(f"{'Label':<16} {'Entity':<10} {'Baseline ρ':>12} {'Enriched ρ':>12} {'Δρ':>8} {'N':>6}")
    print("-" * 68)

    for entity, actual_df in [("bat", bat_actual), ("pit", pit_actual)]:
        # Filter to players with >= 100 PA in 2024
        actual_filt = actual_df[actual_df["n_pa"] >= 100]

        for lbl in focus_labels:
            actual_col = coef_to_actual[lbl]
            for variant in ["baseline", "enriched"]:
                coef_df = results[(variant, 2023, entity)]
                common = coef_df.index.intersection(actual_filt.index)
                if len(common) < 20:
                    continue
                rho = stats.spearmanr(coef_df.loc[common, lbl], actual_filt.loc[common, actual_col])[0]
                if variant == "baseline":
                    rho_base = rho
                    n = len(common)
                else:
                    rho_enr = rho

            delta = rho_enr - rho_base
            entity_label = "batter" if entity == "bat" else "pitcher"
            print(f"{lbl:<16} {entity_label:<10} {rho_base:>12.4f} {rho_enr:>12.4f} {delta:>+8.4f} {n:>6}")

    # ── Test 3: Coefficient variance ──
    print(f"\n{'='*60}")
    print("TEST 3: COEFFICIENT SPREAD (std of 2023 batter coefficients)")
    print(f"{'='*60}\n")

    print(f"{'Label':<16} {'Baseline std':>14} {'Enriched std':>14} {'Ratio':>8}")
    print("-" * 55)

    for lbl in focus_labels:
        std_base = results[("baseline", 2023, "bat")][lbl].std()
        std_enr = results[("enriched", 2023, "bat")][lbl].std()
        ratio = std_enr / std_base if std_base > 0 else 0
        print(f"{lbl:<16} {std_base:>14.4f} {std_enr:>14.4f} {ratio:>8.2f}x")

    print(f"\nTotal: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    run()
