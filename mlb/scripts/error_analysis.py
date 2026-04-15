#!/usr/bin/env python3
"""Error analysis: model vs market, broken down by team, season, and situation.

Joins consolidated Elo predictions with sportsbook closing odds to identify:
  - Which teams we over/underprice relative to actual outcomes
  - Which teams we over/underprice relative to market
  - Where model and market disagree most
  - Calibration by probability bucket

Usage:
    uv run scripts/error_analysis.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mlb import config
from elo_538_baseline import compute_sp_game_scores, compute_bullpen_features
from elo_consolidated import (
    run_elo_consolidated, compute_sp_outs, compute_pitcher_handedness,
    extract_starting_lineups, precompute_lineup_overlays, compute_venue_offsets,
    run_elo_538, eval_per_season, TEST_SEASONS,
)

# ── Abbreviation mapping (odds → games) ──
ABBR_MAP = {
    "WAS": "WSH",
    "AZ": "ARI",
    "ATH": "OAK",  # Athletics rebrand
}


def load_and_join(games_elo: pd.DataFrame) -> pd.DataFrame:
    """Join Elo predictions with sportsbook odds via date + team abbreviations."""
    odds = pd.read_csv(config.PROJECT_ROOT / "sportsbook_odds_all.csv")
    odds["date"] = pd.to_datetime(odds["date"])
    odds["home_abbr"] = odds["home_abbr"].replace(ABBR_MAP)
    odds["away_abbr"] = odds["away_abbr"].replace(ABBR_MAP)

    games_elo["game_date"] = pd.to_datetime(games_elo["game_date"])

    merged = games_elo.merge(
        odds[["date", "home_abbr", "away_abbr", "market_prob", "open_market_prob"]],
        left_on=["game_date", "home_team_abbr", "away_team_abbr"],
        right_on=["date", "home_abbr", "away_abbr"],
        how="inner",
    )
    return merged


def team_error_table(df: pd.DataFrame, prob_col: str, label: str) -> pd.DataFrame:
    """Compute per-team error metrics for a given probability column.

    For each team, considers all games (as home + as away).
    Returns: mean_error (predicted - actual win%), AUC, log_loss, n_games.
    """
    rows = []
    all_teams = sorted(set(df["home_team_abbr"]) | set(df["away_team_abbr"]))

    for team in all_teams:
        # Games where this team is home
        home = df[df["home_team_abbr"] == team].copy()
        # Games where this team is away
        away = df[df["away_team_abbr"] == team].copy()

        # For away games, flip probabilities and outcomes
        team_probs = np.concatenate([
            home[prob_col].values,
            1 - away[prob_col].values,
        ])
        team_wins = np.concatenate([
            home["home_win"].values,
            1 - away["home_win"].values,
        ])

        n = len(team_probs)
        if n < 30:
            continue

        mean_pred = team_probs.mean()
        actual_wr = team_wins.mean()
        mean_error = mean_pred - actual_wr  # positive = overpriced this team

        # Brier score
        brier = ((team_probs - team_wins) ** 2).mean()

        rows.append({
            "team": team,
            "n": n,
            "actual_wr": actual_wr,
            f"{label}_pred_wr": mean_pred,
            f"{label}_error": mean_error,
            f"{label}_brier": brier,
        })

    return pd.DataFrame(rows)


def calibration_table(df: pd.DataFrame, prob_col: str, label: str,
                      n_bins: int = 10) -> pd.DataFrame:
    """Calibration by probability bucket."""
    df = df.copy()
    df["bin"] = pd.cut(df[prob_col], bins=n_bins, labels=False)
    rows = []
    for b, grp in df.groupby("bin"):
        rows.append({
            "bin": b,
            "pred_mean": grp[prob_col].mean(),
            "actual_mean": grp["home_win"].mean(),
            "n": len(grp),
            "gap": grp[prob_col].mean() - grp["home_win"].mean(),
        })
    return pd.DataFrame(rows)


def per_season_team_errors(df: pd.DataFrame, prob_col: str) -> pd.DataFrame:
    """Per team × season error for heatmap-style output."""
    rows = []
    for yr in sorted(df["season"].unique()):
        sdf = df[df["season"] == yr]
        teams = sorted(set(sdf["home_team_abbr"]) | set(sdf["away_team_abbr"]))
        for team in teams:
            home = sdf[sdf["home_team_abbr"] == team]
            away = sdf[sdf["away_team_abbr"] == team]
            probs = np.concatenate([home[prob_col].values, 1 - away[prob_col].values])
            wins = np.concatenate([home["home_win"].values, 1 - away["home_win"].values])
            if len(probs) < 10:
                continue
            rows.append({
                "season": yr,
                "team": team,
                "n": len(probs),
                "actual_wr": wins.mean(),
                "pred_wr": probs.mean(),
                "error": probs.mean() - wins.mean(),
            })
    return pd.DataFrame(rows)


def fit_shrinkage_walkforward(df: pd.DataFrame, prob_col: str = "elo_prob",
                               metric: str = "brier") -> pd.DataFrame:
    """Walk-forward shrinkage: fit s on seasons < yr, apply to yr.

    p_adj = 0.5 + s * (p - 0.5), s ∈ [0.5, 1.0].
    Returns df with new column '{prob_col}_shrunk'.
    """
    from scipy.optimize import minimize_scalar

    out_col = f"{prob_col}_shrunk"
    df = df.copy()
    df[out_col] = df[prob_col]  # default: no shrinkage

    seasons = sorted(df["season"].unique())

    for yr in seasons:
        train = df[df["season"] < yr]
        test_mask = df["season"] == yr

        if len(train) < 200:
            # Not enough history — use s=1 (no shrinkage)
            continue

        y_train = train["home_win"].values
        p_train = train[prob_col].values

        def objective(s):
            p_adj = np.clip(0.5 + s * (p_train - 0.5), 0.01, 0.99)
            if metric == "brier":
                return ((p_adj - y_train) ** 2).mean()
            else:
                return log_loss(y_train, p_adj)

        result = minimize_scalar(objective, bounds=(0.5, 1.0), method="bounded")
        s_opt = result.x

        p_test = df.loc[test_mask, prob_col].values
        df.loc[test_mask, out_col] = np.clip(0.5 + s_opt * (p_test - 0.5), 0.01, 0.99)
        n_test = test_mask.sum()
        print(f"    {yr}: s={s_opt:.4f} (trained on {len(train)} games, applying to {n_test})")

    return df


def main():
    print("Loading data...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    print("Computing features...")
    games = compute_sp_game_scores(games, pa)
    games = compute_bullpen_features(games, pa)
    sp_outs_map = compute_sp_outs(games, pa)
    pitcher_hand = compute_pitcher_handedness(pa)
    lineups = extract_starting_lineups(pa)
    lineup_overlays = precompute_lineup_overlays(games, lineups, pa)

    # Need basic Elo for venue offsets
    games_basic = run_elo_538(games.copy(), use_sp=True, use_bullpen=True)
    games_v = games.merge(
        games_basic[["game_id", "elo_prob"]], on="game_id", how="left",
    )
    venue_offsets = compute_venue_offsets(games_v, prior_n=150)

    print("Running consolidated Elo...")
    result = run_elo_consolidated(
        games,
        pitcher_hand=pitcher_hand,
        sp_outs_map=sp_outs_map,
        venue_offsets=venue_offsets,
        lineup_overlays=lineup_overlays,
        credit_split=1.0, hand_weight=0.20,
        ip_weight_rgs=True, use_venue=True, lineup_coeff=2.0,
    )

    # Filter to test seasons, regular season
    result = result[
        result["season"].isin(TEST_SEASONS)
        & (result["season_type"] == "regular")
        & result["home_win"].notna()
    ].copy()

    print("Joining with sportsbook odds...")
    df = load_and_join(result)
    print(f"  Matched {len(df)} games ({len(result)} model predictions)")

    # Drop games with missing odds
    df = df[df["market_prob"].notna() & df["open_market_prob"].notna()].copy()
    print(f"  With valid odds: {len(df)} games")

    # ═══════════════════════════════════════════════════════════
    # 1. Overall comparison
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("OVERALL COMPARISON (matched games)")
    print("=" * 80)

    y = df["home_win"].values
    for col, label in [("elo_prob", "Model"), ("market_prob", "Market (close)"),
                        ("open_market_prob", "Market (open)")]:
        p = df[col].clip(0.01, 0.99).values
        auc = roc_auc_score(y, p)
        ll = log_loss(y, p)
        brier = ((p - y) ** 2).mean()
        print(f"  {label:<20s}  AUC={auc:.4f}  LL={ll:.4f}  Brier={brier:.4f}")

    # Per-season breakdown
    print("\n  Per-season AUC:")
    print(f"  {'Season':<8s} {'Model':>8s} {'Market':>8s} {'Open':>8s} {'Model-Mkt':>10s}")
    for yr in TEST_SEASONS:
        sdf = df[df["season"] == yr]
        if len(sdf) < 100:
            continue
        sy = sdf["home_win"].values
        m_auc = roc_auc_score(sy, sdf["elo_prob"].clip(0.01, 0.99))
        c_auc = roc_auc_score(sy, sdf["market_prob"].clip(0.01, 0.99))
        o_auc = roc_auc_score(sy, sdf["open_market_prob"].clip(0.01, 0.99))
        print(f"  {yr:<8d} {m_auc:8.4f} {c_auc:8.4f} {o_auc:8.4f} {m_auc - c_auc:+10.4f}")

    # ═══════════════════════════════════════════════════════════
    # 2. Per-team errors (aggregated across all seasons)
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("PER-TEAM ERRORS (all seasons pooled)")
    print("=" * 80)

    model_errs = team_error_table(df, "elo_prob", "model")
    market_errs = team_error_table(df, "market_prob", "market")

    combined = model_errs.merge(market_errs[["team", "market_pred_wr", "market_error", "market_brier"]],
                                 on="team")
    combined["model_vs_market"] = combined["model_error"] - combined["market_error"]
    combined = combined.sort_values("model_vs_market")

    print(f"\n  {'Team':<5s} {'N':>4s} {'ActWR':>6s} │ {'ModPr':>6s} {'ModErr':>7s} {'MktPr':>6s} {'MktErr':>7s} │ {'Mod-Mkt':>8s}")
    print("  " + "─" * 72)
    for _, r in combined.iterrows():
        flag = " ◀" if abs(r["model_vs_market"]) > 0.015 else ""
        print(f"  {r['team']:<5s} {r['n']:4.0f} {r['actual_wr']:6.3f} │ "
              f"{r['model_pred_wr']:6.3f} {r['model_error']:+7.3f} "
              f"{r['market_pred_wr']:6.3f} {r['market_error']:+7.3f} │ "
              f"{r['model_vs_market']:+8.3f}{flag}")

    # Biggest model overprices (model thinks team is better than they are)
    print("\n  Model overprices most (vs actual):")
    top_over = combined.nlargest(5, "model_error")
    for _, r in top_over.iterrows():
        print(f"    {r['team']}: model={r['model_pred_wr']:.3f} actual={r['actual_wr']:.3f} "
              f"err={r['model_error']:+.3f}  (market err={r['market_error']:+.3f})")

    print("\n  Model underprices most (vs actual):")
    top_under = combined.nsmallest(5, "model_error")
    for _, r in top_under.iterrows():
        print(f"    {r['team']}: model={r['model_pred_wr']:.3f} actual={r['actual_wr']:.3f} "
              f"err={r['model_error']:+.3f}  (market err={r['market_error']:+.3f})")

    # ═══════════════════════════════════════════════════════════
    # 3. Where model disagrees with market most
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("MODEL vs MARKET DISAGREEMENT (per team)")
    print("=" * 80)

    # Per-team: average (model_prob - market_prob) across all games
    disagree_rows = []
    all_teams = sorted(set(df["home_team_abbr"]) | set(df["away_team_abbr"]))
    for team in all_teams:
        home = df[df["home_team_abbr"] == team]
        away = df[df["away_team_abbr"] == team]
        model_p = np.concatenate([home["elo_prob"].values, 1 - away["elo_prob"].values])
        market_p = np.concatenate([home["market_prob"].values, 1 - away["market_prob"].values])
        wins = np.concatenate([home["home_win"].values, 1 - away["home_win"].values])
        if len(model_p) < 30:
            continue
        diff = model_p - market_p
        # When model > market and team wins, that's a profitable disagreement
        profitable = ((diff > 0) & (wins == 1)) | ((diff < 0) & (wins == 0))
        disagree_rows.append({
            "team": team,
            "n": len(model_p),
            "mean_diff": diff.mean(),
            "abs_diff": np.abs(diff).mean(),
            "model_higher_pct": (diff > 0).mean(),
            "profitable_pct": profitable.mean(),
            "actual_wr": wins.mean(),
        })
    disagree = pd.DataFrame(disagree_rows).sort_values("mean_diff", ascending=False)

    print(f"\n  Teams model rates HIGHER than market:")
    higher = disagree[disagree["mean_diff"] > 0.005]
    for _, r in higher.iterrows():
        print(f"    {r['team']}: model +{r['mean_diff']:.3f} vs market  "
              f"(actual WR={r['actual_wr']:.3f}, profitable={r['profitable_pct']:.1%})")

    print(f"\n  Teams model rates LOWER than market:")
    lower = disagree[disagree["mean_diff"] < -0.005]
    for _, r in lower.iterrows():
        print(f"    {r['team']}: model {r['mean_diff']:.3f} vs market  "
              f"(actual WR={r['actual_wr']:.3f}, profitable={r['profitable_pct']:.1%})")

    # ═══════════════════════════════════════════════════════════
    # 4. Calibration comparison
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("CALIBRATION (probability buckets)")
    print("=" * 80)

    model_cal = calibration_table(df, "elo_prob", "model")
    market_cal = calibration_table(df, "market_prob", "market")
    cal = model_cal.merge(market_cal[["bin", "pred_mean", "actual_mean", "gap"]],
                           on="bin", suffixes=("_model", "_market"))

    print(f"\n  {'Bucket':>8s} │ {'ModPred':>8s} {'MktPred':>8s} {'Actual':>8s} │ {'ModGap':>8s} {'MktGap':>8s} {'N':>5s}")
    print("  " + "─" * 62)
    for _, r in cal.iterrows():
        print(f"  {r['pred_mean_model']:8.3f} │ {r['pred_mean_model']:8.3f} {r['pred_mean_market']:8.3f} "
              f"{r['actual_mean_model']:8.3f} │ {r['gap_model']:+8.3f} {r['gap_market']:+8.3f} {r['n']:5.0f}")

    # ═══════════════════════════════════════════════════════════
    # 5. Per-season × team errors (model) — biggest movers
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("BIGGEST PER-SEASON TEAM MISPRICINGS (model)")
    print("=" * 80)

    season_errs = per_season_team_errors(df, "elo_prob")
    season_errs_mkt = per_season_team_errors(df, "market_prob")
    season_errs = season_errs.merge(
        season_errs_mkt[["season", "team", "error"]].rename(columns={"error": "mkt_error"}),
        on=["season", "team"],
    )

    print(f"\n  Model overprices (pred >> actual):")
    top = season_errs.nlargest(10, "error")
    for _, r in top.iterrows():
        print(f"    {r['season']:.0f} {r['team']:<4s}: pred={r['pred_wr']:.3f} actual={r['actual_wr']:.3f} "
              f"err={r['error']:+.3f}  (market err={r['mkt_error']:+.3f})")

    print(f"\n  Model underprices (pred << actual):")
    bot = season_errs.nsmallest(10, "error")
    for _, r in bot.iterrows():
        print(f"    {r['season']:.0f} {r['team']:<4s}: pred={r['pred_wr']:.3f} actual={r['actual_wr']:.3f} "
              f"err={r['error']:+.3f}  (market err={r['mkt_error']:+.3f})")

    # ═══════════════════════════════════════════════════════════
    # 6. Systematic biases: Elo regression speed
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("REGRESSION SPEED ANALYSIS")
    print("=" * 80)

    # Split season into months; does model err more in early vs late season?
    df["month"] = df["game_date"].dt.month
    for period, months in [("Apr-May", [3, 4, 5]), ("Jun-Jul", [6, 7]),
                            ("Aug-Sep", [8, 9, 10])]:
        sdf = df[df["month"].isin(months)]
        if len(sdf) < 200:
            continue
        sy = sdf["home_win"].values
        m_brier = ((sdf["elo_prob"].values - sy) ** 2).mean()
        c_brier = ((sdf["market_prob"].values - sy) ** 2).mean()
        m_auc = roc_auc_score(sy, sdf["elo_prob"].clip(0.01, 0.99))
        c_auc = roc_auc_score(sy, sdf["market_prob"].clip(0.01, 0.99))
        print(f"  {period:<10s}: n={len(sdf):>5d}  "
              f"Model AUC={m_auc:.4f} Brier={m_brier:.4f}  "
              f"Market AUC={c_auc:.4f} Brier={c_brier:.4f}  "
              f"ΔAUC={m_auc - c_auc:+.4f}")

    # ═══════════════════════════════════════════════════════════
    # 7. Favorite/underdog analysis
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("FAVORITE vs UNDERDOG")
    print("=" * 80)

    df["model_fav"] = df["elo_prob"] > 0.5
    df["market_fav"] = df["market_prob"] > 0.5
    df["confidence"] = (df["elo_prob"] - 0.5).abs()

    for label, mask in [("Big favorites (model>60%)", df["elo_prob"] > 0.60),
                         ("Slight favorites (52-60%)", (df["elo_prob"] > 0.52) & (df["elo_prob"] <= 0.60)),
                         ("Toss-ups (48-52%)", (df["elo_prob"] >= 0.48) & (df["elo_prob"] <= 0.52)),
                         ("Slight dogs (40-48%)", (df["elo_prob"] >= 0.40) & (df["elo_prob"] < 0.48)),
                         ("Big dogs (model<40%)", df["elo_prob"] < 0.40)]:
        sdf = df[mask]
        if len(sdf) < 50:
            continue
        sy = sdf["home_win"].values
        m_brier = ((sdf["elo_prob"].values - sy) ** 2).mean()
        c_brier = ((sdf["market_prob"].values - sy) ** 2).mean()
        actual_hw = sy.mean()
        pred_hw = sdf["elo_prob"].mean()
        mkt_hw = sdf["market_prob"].mean()
        print(f"  {label:<30s}: n={len(sdf):>4d}  pred={pred_hw:.3f} mkt={mkt_hw:.3f} "
              f"actual={actual_hw:.3f}  ModBrier={m_brier:.4f} MktBrier={c_brier:.4f}")

    # ═══════════════════════════════════════════════════════════
    # 8. Walk-forward probability shrinkage
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("WALK-FORWARD SHRINKAGE: p_adj = 0.5 + s*(p - 0.5)")
    print("=" * 80)

    print("\n  Fitting s per season (Brier-optimal on prior seasons):")
    df = fit_shrinkage_walkforward(df, "elo_prob", metric="brier")

    # Also try log-loss objective
    print("\n  Fitting s per season (log-loss-optimal on prior seasons):")
    df = fit_shrinkage_walkforward(df, "elo_prob", metric="logloss")
    df.rename(columns={"elo_prob_shrunk": "elo_prob_shrunk_ll"}, inplace=True)
    # The brier one is still in elo_prob_shrunk from the first call — re-run to get it back
    df_brier = fit_shrinkage_walkforward(df, "elo_prob", metric="brier")
    df["elo_prob_shrunk"] = df_brier["elo_prob_shrunk"]

    print(f"\n  {'Method':<25s} {'AUC':>7s} {'LL':>8s} {'Brier':>8s}")
    print("  " + "─" * 52)
    y = df["home_win"].values
    for col, label in [("elo_prob", "Model (raw)"),
                        ("elo_prob_shrunk", "Model (shrunk/brier)"),
                        ("elo_prob_shrunk_ll", "Model (shrunk/logloss)"),
                        ("market_prob", "Market (close)"),
                        ("open_market_prob", "Market (open)")]:
        p = df[col].clip(0.01, 0.99).values
        auc = roc_auc_score(y, p)
        ll = log_loss(y, p)
        brier = ((p - y) ** 2).mean()
        print(f"  {label:<25s} {auc:7.4f} {ll:8.4f} {brier:8.4f}")

    # Per-season shrunk results
    print(f"\n  Per-season AUC (shrunk/brier):")
    print(f"  {'Season':<8s} {'Raw':>8s} {'Shrunk':>8s} {'Market':>8s} {'Shrk-Mkt':>10s}")
    for yr in TEST_SEASONS:
        sdf = df[df["season"] == yr]
        if len(sdf) < 100:
            continue
        sy = sdf["home_win"].values
        raw_auc = roc_auc_score(sy, sdf["elo_prob"].clip(0.01, 0.99))
        shr_auc = roc_auc_score(sy, sdf["elo_prob_shrunk"].clip(0.01, 0.99))
        mkt_auc = roc_auc_score(sy, sdf["market_prob"].clip(0.01, 0.99))
        print(f"  {yr:<8d} {raw_auc:8.4f} {shr_auc:8.4f} {mkt_auc:8.4f} {shr_auc - mkt_auc:+10.4f}")

    # Calibration after shrinkage
    print(f"\n  Calibration after shrinkage:")
    shrunk_cal = calibration_table(df, "elo_prob_shrunk", "shrunk")
    raw_cal = calibration_table(df, "elo_prob", "raw")
    cal_cmp = raw_cal.merge(shrunk_cal[["bin", "pred_mean", "actual_mean", "gap"]],
                             on="bin", suffixes=("_raw", "_shrunk"))
    print(f"  {'RawPred':>8s} {'ShrPred':>8s} {'Actual':>8s} │ {'RawGap':>8s} {'ShrGap':>8s} {'N':>5s}")
    print("  " + "─" * 52)
    for _, r in cal_cmp.iterrows():
        print(f"  {r['pred_mean_raw']:8.3f} {r['pred_mean_shrunk']:8.3f} "
              f"{r['actual_mean_raw']:8.3f} │ {r['gap_raw']:+8.3f} {r['gap_shrunk']:+8.3f} {r['n']:5.0f}")

    # Favorite/underdog after shrinkage
    print(f"\n  Favorite/underdog after shrinkage:")
    for label, mask in [("Big fav (>60%)", df["elo_prob"] > 0.60),
                         ("Slight fav (52-60%)", (df["elo_prob"] > 0.52) & (df["elo_prob"] <= 0.60)),
                         ("Toss-up (48-52%)", (df["elo_prob"] >= 0.48) & (df["elo_prob"] <= 0.52)),
                         ("Slight dog (40-48%)", (df["elo_prob"] >= 0.40) & (df["elo_prob"] < 0.48)),
                         ("Big dog (<40%)", df["elo_prob"] < 0.40)]:
        sdf = df[mask]
        if len(sdf) < 50:
            continue
        sy = sdf["home_win"].values
        raw_brier = ((sdf["elo_prob"].values - sy) ** 2).mean()
        shr_brier = ((sdf["elo_prob_shrunk"].values - sy) ** 2).mean()
        mkt_brier = ((sdf["market_prob"].values - sy) ** 2).mean()
        print(f"  {label:<22s}: n={len(sdf):>4d}  "
              f"RawBrier={raw_brier:.4f}  ShrBrier={shr_brier:.4f}  MktBrier={mkt_brier:.4f}  "
              f"Δ={shr_brier - raw_brier:+.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
