#!/usr/bin/env python3
"""Diagnostic: can we denoise the strongest features using pitch duel skill estimates?

The core idea:
- EWMA'd wOBA is the strongest predictor (r≈0.12) but very noisy
  (~75% noise in a 15-game EWMA window with 4 PA/game)
- Pitch duel skill estimates (Damage+, Decision+) are stable but weaker (r≈0.07-0.09)
- Optimal estimate should blend both, weighting by effective precision

Three denoising approaches tested:
1. Bayesian shrinkage: shrink observed wOBA toward pitch-duel-implied wOBA
   instead of toward the league mean
2. Residual decomposition: separate wOBA into skill component (slow EWMA)
   and luck component (fast EWMA decay)
3. Multi-signal regression: predict next-game run production from a vector
   of [wOBA, Damage+, Decision+, Stuff+_faced] using Ridge

Usage:
    cd /Users/james/mlb
    uv run scripts/diagnostic_denoising.py
    uv run scripts/diagnostic_denoising.py --test-season 2024
"""
from __future__ import annotations

import sys, argparse, warnings, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from mlb import config
from mlb.pitch_duel import PitchDuelPipeline
from mlb.pitch_duel.data_prep import WOBA_WEIGHTS
from diagnostic_feature_quality import (
    ewma_smooth, get_starting_lineup, get_starting_pitchers,
    aggregate_to_team_diff,
)


# ── Approach 1: Bayesian shrinkage toward skill-based prior ──

def bayesian_shrink_woba(
    observed_woba_ewma: pd.DataFrame,
    skill_implied_woba: pd.DataFrame,
    effective_pa: pd.DataFrame,
    prior_weight_pa: float = 80.0,
) -> pd.DataFrame:
    """Shrink observed wOBA toward pitch-duel-implied wOBA.

    Instead of shrinking toward the league mean (what standard HB does),
    shrink toward a personalized prior based on skill decomposition.

    blended = (n_eff * observed + prior_weight * skill_implied) / (n_eff + prior_weight)

    prior_weight_pa controls how many PA of observed data it takes to
    override the skill prior. At 80 PA (~20 games), it's 50/50.
    """
    merged = observed_woba_ewma.merge(
        skill_implied_woba, on=["game_id", "batter_id"], how="inner", suffixes=("", "_skill")
    )
    if "n_pa_eff" in effective_pa.columns:
        merged = merged.merge(
            effective_pa[["game_id", "batter_id", "n_pa_eff"]],
            on=["game_id", "batter_id"], how="left"
        )
    else:
        merged["n_pa_eff"] = 60.0  # default effective PA for ~15 game EWMA

    obs = merged["woba_mean"].values
    skill = merged["woba_implied"].values
    n_eff = merged["n_pa_eff"].values

    # Bayesian blend
    w_obs = n_eff / (n_eff + prior_weight_pa)
    w_skill = prior_weight_pa / (n_eff + prior_weight_pa)

    # Handle NaNs
    blended = np.where(
        np.isnan(obs) & np.isnan(skill), np.nan,
        np.where(np.isnan(obs), skill,
        np.where(np.isnan(skill), obs,
        w_obs * obs + w_skill * skill))
    )

    merged["woba_denoised"] = blended
    return merged[["game_id", "batter_id", "woba_mean", "woba_implied", "woba_denoised"]]


# ── Approach 2: Skill + luck decomposition ──

def decompose_skill_luck(
    batter_game_woba: pd.DataFrame,
    batter_game_skill: pd.DataFrame,
    game_dates: pd.DataFrame,
) -> pd.DataFrame:
    """Decompose wOBA into skill (slow decay) and luck (fast decay) components.

    observed_woba = skill_component + luck_residual
    skill_component = EWMA(pitch_duel_implied_woba, halflife=20 games)  [slow]
    luck_residual = EWMA(observed - skill, halflife=5 games)  [fast decay — luck dissipates]
    denoised = skill_component + luck_residual
    """
    # Merge observed and skill
    merged = batter_game_woba.merge(
        batter_game_skill[["game_id", "batter_id", "woba_implied"]],
        on=["game_id", "batter_id"], how="inner"
    )

    # Compute per-game residual (luck component)
    merged["luck_residual"] = merged["woba_mean"] - merged["woba_implied"]

    # EWMA the skill component slowly
    skill_ewma = ewma_smooth(
        merged, "batter_id", ["woba_implied"], game_dates,
        halflife=20,  # slow — true talent changes slowly
    )
    skill_ewma = skill_ewma.rename(columns={"woba_implied": "skill_ewma"})

    # EWMA the luck residual quickly
    luck_ewma = ewma_smooth(
        merged, "batter_id", ["luck_residual"], game_dates,
        halflife=5,  # fast — luck dissipates quickly
    )
    luck_ewma = luck_ewma.rename(columns={"luck_residual": "luck_ewma"})

    # Combine
    result = skill_ewma.merge(luck_ewma, on=["game_id", "batter_id"], how="inner")
    result["woba_decomposed"] = result["skill_ewma"] + result["luck_ewma"]

    return result


# ── Approach 3: Multi-signal Ridge regression ──

def multi_signal_predict(
    batter_features: pd.DataFrame,
    pitcher_features: pd.DataFrame,
    games: pd.DataFrame,
    starting_lineup: pd.DataFrame,
    starting_pitchers: pd.DataFrame,
    train_game_ids: set[int],
    test_game_ids: set[int],
) -> pd.DataFrame:
    """Predict run_diff from multiple EWMA'd signals using Ridge.

    Features per team: [woba, damage+, decision+, contact+, sp_stuff+, sp_command+]
    Target: run_diff

    Ridge naturally weights signals by their precision, giving us the
    optimal linear combination.
    """
    # Aggregate batters to team
    bat_rated = batter_features.merge(starting_lineup, on=["game_id", "batter_id"], how="inner")
    bat_cols = [c for c in batter_features.columns if c not in ("game_id", "batter_id")]

    team_bat = []
    for is_home in [0, 1]:
        side = bat_rated[bat_rated["is_home"] == is_home]
        agg = side.groupby("game_id")[bat_cols].mean().reset_index()
        prefix = "home" if is_home == 1 else "away"
        rename = {c: f"{prefix}_bat_{c}" for c in bat_cols}
        agg = agg.rename(columns=rename)
        team_bat.append(agg)
    bat_team = team_bat[0].merge(team_bat[1], on="game_id", how="outer")

    # Aggregate SP
    pit_rated = pitcher_features.merge(starting_pitchers, on=["game_id", "pitcher_id"], how="inner")
    pit_cols = [c for c in pitcher_features.columns if c not in ("game_id", "pitcher_id")]

    team_pit = []
    for is_home in [0, 1]:
        side = pit_rated[pit_rated["is_home"] == is_home]
        agg = side.groupby("game_id")[pit_cols].first().reset_index()
        prefix = "home" if is_home == 1 else "away"
        rename = {c: f"{prefix}_sp_{c}" for c in pit_cols}
        agg = agg.rename(columns=rename)
        team_pit.append(agg)
    pit_team = team_pit[0].merge(team_pit[1], on="game_id", how="outer")

    # Merge everything
    df = games[["game_id", "run_diff", "home_win"]].merge(bat_team, on="game_id", how="inner")
    df = df.merge(pit_team, on="game_id", how="left")

    # Build differential features
    feat_cols = []
    for bc in bat_cols:
        h, a = f"home_bat_{bc}", f"away_bat_{bc}"
        if h in df.columns and a in df.columns:
            diff_col = f"bat_{bc}_diff"
            df[diff_col] = df[h] - df[a]
            feat_cols.append(diff_col)
    for pc in pit_cols:
        h, a = f"home_sp_{pc}", f"away_sp_{pc}"
        if h in df.columns and a in df.columns:
            diff_col = f"sp_{pc}_diff"
            df[diff_col] = df[h] - df[a]
            feat_cols.append(diff_col)

    # Train/test
    train = df[df["game_id"].isin(train_game_ids)].dropna(subset=feat_cols + ["run_diff"])
    test = df[df["game_id"].isin(test_game_ids)].dropna(subset=feat_cols + ["run_diff"])

    if len(train) < 100 or len(test) < 50:
        return pd.DataFrame()

    X_train = train[feat_cols].fillna(0).values
    y_train = train["run_diff"].values
    X_test = test[feat_cols].fillna(0).values

    model = Ridge(alpha=10.0)
    model.fit(X_train, y_train)
    test = test.copy()
    test["ridge_pred"] = model.predict(X_test)

    # Print coefficients
    print(f"\n    Ridge coefficients (multi-signal blend):")
    for col, coef in sorted(zip(feat_cols, model.coef_), key=lambda x: -abs(x[1])):
        print(f"      {col:>30s}: {coef:+.3f}")

    return test[["game_id", "run_diff", "home_win", "ridge_pred"] + feat_cols]


# ── Compute pitch-duel implied wOBA ──

def compute_implied_woba(pipeline: PitchDuelPipeline) -> pd.DataFrame:
    """Estimate a batter's 'true talent wOBA' from pitch duel decomposition.

    Uses the random effects: a batter's expected wOBA given their:
    - Discipline skill (Decision+ → optimal swing choices → fewer K, more BB)
    - Contact quality (Damage+ → harder contact → higher wOBA when ball in play)

    Implied wOBA = league_mean + batter_quality_effect + batter_discipline_effect * discipline_scaling
    """
    # Quality effects directly estimate batter's wOBA offset on BIP
    quality_bat = pipeline.quality_effects.get("batter_effects", {})
    # Discipline effects estimate swing rate offset — scale to wOBA impact
    disc_bat = pipeline.discipline_effects.get("batter_effects", {})

    # League average wOBA
    bip_mask = pipeline.pitches["is_bip"]
    league_woba = pipeline.pitches.loc[bip_mask, "pa_woba"].mean()

    # Discipline -> wOBA scaling: more disciplined batters (~0.02 lower swing rate)
    # get ~0.005 higher wOBA (more walks, fewer chases). Rough empirical scaling.
    # We'll use a small coefficient since Decision+ doesn't predict games well.
    disc_to_woba = -0.15  # negative because aggressive (positive disc) -> worse outcomes

    records = []
    batter_game = pipeline.batter_metrics.copy()
    for _, row in batter_game.iterrows():
        bid = row["batter_id"]
        q_eff = quality_bat.get(bid, 0.0)
        d_eff = disc_bat.get(bid, 0.0)
        implied = league_woba + q_eff + d_eff * disc_to_woba
        records.append({
            "game_id": row["game_id"],
            "batter_id": bid,
            "season": row["season"],
            "woba_implied": np.clip(implied, 0.05, 0.60),
        })

    return pd.DataFrame(records)


def run_denoising_diagnostic(test_seasons: list[int] | None = None):
    print("=" * 78)
    print("Denoising Diagnostic: blending outcomes with pitch duel skill estimates")
    print("=" * 78)

    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    games = games[games["season_type"] == "regular"].copy()
    game_dates = games[["game_id", "game_date", "season"]].drop_duplicates()

    pa_frames = [pd.read_parquet(config.PARSED_DIR / f"plate_appearances_{yr}.parquet")
                 for yr in config.SEASONS
                 if (config.PARSED_DIR / f"plate_appearances_{yr}.parquet").exists()]
    pa = pd.concat(pa_frames, ignore_index=True)

    starting_lineup = get_starting_lineup(pa)
    starting_pitchers = get_starting_pitchers(pa)

    test_seasons = test_seasons or [2024, 2025]
    available = set(games["season"].unique())
    test_seasons = [s for s in test_seasons if s in available]

    # ── Observed wOBA per batter per game ──
    pa_with_woba = pa.copy()
    pa_with_woba["pa_woba"] = pa_with_woba["result"].map(WOBA_WEIGHTS).fillna(0.0)
    bat_woba_game = pa_with_woba.groupby(["game_id", "batter_id", "season"]).agg(
        woba_mean=("pa_woba", "mean"),
        n_pa=("pa_woba", "count"),
    ).reset_index()

    # Standard EWMA wOBA (baseline)
    woba_ewma = ewma_smooth(bat_woba_game, "batter_id", ["woba_mean"], game_dates, halflife=15)

    # Also compute effective PA for Bayesian shrinkage
    pa_count_ewma = ewma_smooth(bat_woba_game, "batter_id", ["n_pa"], game_dates, halflife=15)
    pa_count_ewma = pa_count_ewma.rename(columns={"n_pa": "n_pa_eff"})
    # Scale: EWMA of n_pa with halflife=15 is roughly sum of weighted PA
    pa_count_ewma["n_pa_eff"] = pa_count_ewma["n_pa_eff"] * 15  # approximate effective sample

    for test_season in test_seasons:
        print(f"\n{'='*78}")
        print(f"Test Season: {test_season}")
        print(f"{'='*78}")

        test_gids = set(games[games["season"] == test_season]["game_id"])
        train_gids = set(games[games["season"] < test_season]["game_id"])

        # ── Run pitch duel pipeline ──
        t0 = time.time()
        print(f"\n  Running Pitch Duel pipeline (train < {test_season})...")
        pipeline = PitchDuelPipeline(test_season=test_season, verbose=False)
        pipeline.load_data().train().score().compute_metrics()
        print(f"  Completed in {time.time()-t0:.0f}s")

        # ── Compute implied wOBA from pitch duel ──
        implied_woba = compute_implied_woba(pipeline)
        implied_ewma = ewma_smooth(implied_woba, "batter_id", ["woba_implied"], game_dates, halflife=20)

        # ── Approach 1: Bayesian shrinkage ──
        print(f"\n  --- Approach 1: Bayesian shrinkage toward skill prior ---")
        denoised_bayes = bayesian_shrink_woba(
            woba_ewma, implied_ewma, pa_count_ewma, prior_weight_pa=80
        )
        # Also try different prior weights
        for pw in [40, 80, 120, 200]:
            dn = bayesian_shrink_woba(woba_ewma, implied_ewma, pa_count_ewma, prior_weight_pa=pw)
            dn_team = aggregate_to_team_diff(dn, "batter_id", ["woba_denoised"], starting_lineup, "mean")
            test_df = games[games["game_id"].isin(test_gids)][["game_id", "run_diff"]]
            merged = test_df.merge(dn_team, on="game_id", how="inner")
            valid = merged[["woba_denoised_diff", "run_diff"]].dropna()
            if len(valid) > 50:
                r, p = stats.spearmanr(valid["woba_denoised_diff"], valid["run_diff"])
                print(f"    prior_weight={pw:3d}:  Spearman r={r:+.4f}  (n={len(valid)})")

        # ── Baseline: raw EWMA wOBA ──
        woba_team = aggregate_to_team_diff(woba_ewma, "batter_id", ["woba_mean"], starting_lineup, "mean")
        test_df = games[games["game_id"].isin(test_gids)][["game_id", "run_diff"]]
        merged = test_df.merge(woba_team, on="game_id", how="inner")
        valid = merged[["woba_mean_diff", "run_diff"]].dropna()
        r_base, _ = stats.spearmanr(valid["woba_mean_diff"], valid["run_diff"])
        print(f"    RAW EWMA wOBA baseline:  Spearman r={r_base:+.4f}  (n={len(valid)})")

        # Implied wOBA alone
        impl_team = aggregate_to_team_diff(implied_ewma, "batter_id", ["woba_implied"], starting_lineup, "mean")
        merged_i = test_df.merge(impl_team, on="game_id", how="inner")
        valid_i = merged_i[["woba_implied_diff", "run_diff"]].dropna()
        r_impl, _ = stats.spearmanr(valid_i["woba_implied_diff"], valid_i["run_diff"])
        print(f"    Skill-implied wOBA only:  Spearman r={r_impl:+.4f}  (n={len(valid_i)})")

        # ── Approach 2: Skill + luck decomposition ──
        print(f"\n  --- Approach 2: Skill + luck decomposition ---")
        decomp = decompose_skill_luck(bat_woba_game, implied_woba, game_dates)
        decomp_team = aggregate_to_team_diff(
            decomp, "batter_id", ["woba_decomposed", "skill_ewma", "luck_ewma"],
            starting_lineup, "mean"
        )
        merged_d = test_df.merge(decomp_team, on="game_id", how="inner")

        for col in ["woba_decomposed_diff", "skill_ewma_diff", "luck_ewma_diff"]:
            if col in merged_d.columns:
                valid_d = merged_d[[col, "run_diff"]].dropna()
                if len(valid_d) > 50:
                    r, _ = stats.spearmanr(valid_d[col], valid_d["run_diff"])
                    label = col.replace("_diff", "")
                    print(f"    {label:>25s}:  Spearman r={r:+.4f}  (n={len(valid_d)})")
        print(f"    {'RAW EWMA wOBA baseline':>25s}:  Spearman r={r_base:+.4f}")

        # ── Approach 3: Multi-signal Ridge ──
        print(f"\n  --- Approach 3: Multi-signal Ridge (predict run_diff) ---")

        # Build batter feature matrix: woba + all pitch duel metrics
        pd_bat = pipeline.batter_metrics.copy()
        pd_bat_metrics = ["decision_plus_avg", "contact_plus_avg", "damage_plus_avg"]
        pd_bat_ewma = ewma_smooth(pd_bat, "batter_id", pd_bat_metrics, game_dates, halflife=12)

        # Merge observed wOBA with pitch duel metrics
        bat_multi = woba_ewma.merge(pd_bat_ewma, on=["game_id", "batter_id"], how="inner")

        # Build pitcher features
        pd_pit = pipeline.pitcher_metrics.copy()
        pd_pit_metrics = ["stuff_plus_avg", "command_plus_avg"]
        pd_pit_ewma = ewma_smooth(
            pd_pit, "pitcher_id", pd_pit_metrics, game_dates, halflife=8,
            neutral_values={"stuff_plus_avg": 100, "command_plus_avg": 100},
        )

        ridge_result = multi_signal_predict(
            bat_multi, pd_pit_ewma,
            games, starting_lineup, starting_pitchers,
            train_gids, test_gids,
        )

        if len(ridge_result) > 50:
            # Ridge prediction vs run_diff
            r_ridge, _ = stats.spearmanr(ridge_result["ridge_pred"], ridge_result["run_diff"])
            print(f"\n    Ridge blended prediction:  Spearman r={r_ridge:+.4f}  (n={len(ridge_result)})")
            print(f"    RAW EWMA wOBA baseline:   Spearman r={r_base:+.4f}")

            # Also check individual diff features in the ridge df
            for col in [c for c in ridge_result.columns if c.endswith("_diff") and col != "run_diff"]:
                valid = ridge_result[[col, "run_diff"]].dropna()
                if len(valid) > 50:
                    rv = np.corrcoef(
                        stats.rankdata(valid[col].values),
                        stats.rankdata(valid["run_diff"].values),
                    )[0, 1]
                    print(f"    {col:>30s}:  r={rv:+.4f}")

        # ── Summary ──
        print(f"\n  === Summary for {test_season} ===")
        print(f"    Raw EWMA wOBA:                    r={r_base:+.4f}")
        print(f"    Skill-implied wOBA only:           r={r_impl:+.4f}")
        best_bayes = bayesian_shrink_woba(woba_ewma, implied_ewma, pa_count_ewma, prior_weight_pa=80)
        bt = aggregate_to_team_diff(best_bayes, "batter_id", ["woba_denoised"], starting_lineup, "mean")
        m = test_df.merge(bt, on="game_id", how="inner")
        v = m[["woba_denoised_diff", "run_diff"]].dropna()
        r_best_bayes, _ = stats.spearmanr(v["woba_denoised_diff"], v["run_diff"])
        print(f"    Bayesian blend (prior=80):         r={r_best_bayes:+.4f}")

        m2 = test_df.merge(decomp_team, on="game_id", how="inner")
        v2 = m2[["woba_decomposed_diff", "run_diff"]].dropna()
        r_decomp, _ = stats.spearmanr(v2["woba_decomposed_diff"], v2["run_diff"])
        print(f"    Skill+luck decomposition:          r={r_decomp:+.4f}")
        if len(ridge_result) > 50:
            print(f"    Multi-signal Ridge:                r={r_ridge:+.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-season", type=int, default=None)
    args = parser.parse_args()

    if args.test_season:
        run_denoising_diagnostic([args.test_season])
    else:
        run_denoising_diagnostic()
