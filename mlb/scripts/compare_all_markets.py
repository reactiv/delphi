#!/usr/bin/env python3
"""Compare consolidated Elo vs Polymarket (multiple horizons) and sportsbook odds.

Usage:
    uv run scripts/compare_all_markets.py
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
from elo_538_baseline import compute_sp_game_scores, compute_bullpen_features, run_elo_538
from elo_consolidated import (
    run_elo_consolidated, compute_sp_outs, compute_pitcher_handedness,
    extract_starting_lineups, precompute_lineup_overlays, compute_venue_offsets,
    compute_missing_regulars, compute_sp_career_starts,
    apply_platt_walkforward, TEST_SEASONS,
    MISSING_REG_COEFF, SP_MIN_STARTS,
)
from compare_to_market import _build_team_aliases, _match_team
from error_analysis import ABBR_MAP

POLY_PATH = Path.home() / "polybot/prediction-market-analysis/data/mlb_closing_lines.csv"

HORIZONS = [
    ("price_48h", "48h out"),
    ("price_24h", "24h out"),
    ("price_12h", "12h out"),
    ("price_6h", "6h out"),
    ("price_5m", "Close (5m)"),
]


def match_to_polymarket(preds: pd.DataFrame, poly: pd.DataFrame,
                         aliases: dict) -> pd.DataFrame:
    """Match model predictions to Polymarket, returning P(home_win) for each horizon."""
    winners = poly[poly["resolved"] == 1.0].copy()
    losers = poly[poly["resolved"] == 0.0].copy()

    price_cols = [h[0] for h in HORIZONS]
    mm = winners[["market_id", "outcome", "game_date"] + price_cols].merge(
        losers[["market_id", "outcome"]], on="market_id"
    ).rename(columns={"outcome_x": "winner", "outcome_y": "loser"})

    results = []
    for _, row in mm.iterrows():
        wn = _match_team(row["winner"], aliases)
        ln = _match_team(row["loser"], aliases)
        if wn is None or ln is None:
            continue

        poly_date = row["game_date"].date()
        best = None
        for offset in [0, -1, 1]:
            date = (pd.Timestamp(poly_date) + pd.Timedelta(days=offset)).date()
            g = preds[
                (preds["game_date"].dt.date == date)
                & (((preds["home_team_name"] == wn) & (preds["away_team_name"] == ln))
                   | ((preds["home_team_name"] == ln) & (preds["away_team_name"] == wn)))
            ]
            if len(g) >= 1:
                best = g.iloc[0]
                break
        if best is None:
            continue

        winner_is_home = best["home_team_name"] == wn
        record = {
            "game_id": best["game_id"],
            "game_date": best["game_date"],
            "home_team": best["home_team_name"],
            "away_team": best["away_team_name"],
            "model_prob": best["elo_prob_cal"],
            "model_prob_raw": best["elo_prob"],
            "home_win": best["home_win"],
            "tradeable": best.get("tradeable", True),
        }
        for col in price_cols:
            if pd.notna(row[col]):
                record[f"poly_{col}"] = row[col] if winner_is_home else (1 - row[col])
            else:
                record[f"poly_{col}"] = np.nan
        results.append(record)

    return pd.DataFrame(results).drop_duplicates("game_id")


def eval_comparison(matched: pd.DataFrame, model_col: str, label: str):
    """Print AUC/LL/Brier for model vs each Poly horizon."""
    y = matched["home_win"].values

    # Model
    mp = matched[model_col].clip(0.01, 0.99).values
    m_auc = roc_auc_score(y, mp)
    m_ll = log_loss(y, mp)
    m_brier = ((mp - y) ** 2).mean()

    print(f"\n  {label} (n={len(matched)}):")
    print(f"    {'Source':<20s} {'AUC':>7s} {'LL':>8s} {'Brier':>8s} {'ΔLL vs model':>13s}")
    print(f"    {'─'*60}")
    print(f"    {'Model':<20s} {m_auc:7.4f} {m_ll:8.4f} {m_brier:8.4f}")

    for col, horizon_label in HORIZONS:
        pcol = f"poly_{col}"
        valid = matched[matched[pcol].notna() & (matched[pcol] > 0.01) & (matched[pcol] < 0.99)]
        if len(valid) < 50:
            continue
        yv = valid["home_win"].values
        pp = valid[pcol].values
        mv = valid[model_col].clip(0.01, 0.99).values
        p_auc = roc_auc_score(yv, pp)
        p_ll = log_loss(yv, pp)
        p_brier = ((pp - yv) ** 2).mean()
        m_auc_v = roc_auc_score(yv, mv)
        m_ll_v = log_loss(yv, mv)
        delta_ll = m_ll_v - p_ll
        print(f"    {'Poly ' + horizon_label:<20s} {p_auc:7.4f} {p_ll:8.4f} {p_brier:8.4f} {delta_ll:+13.4f}")


def main():
    # ── Load and run model ──
    print("Loading data and running consolidated Elo...")
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])
    pa_files = sorted(config.PARSED_DIR.glob("plate_appearances_*.parquet"))
    pa = pd.concat([pd.read_parquet(f) for f in pa_files], ignore_index=True)

    games = compute_sp_game_scores(games, pa)
    games = compute_bullpen_features(games, pa)
    sp_outs_map = compute_sp_outs(games, pa)
    pitcher_hand = compute_pitcher_handedness(pa)
    lineups = extract_starting_lineups(pa)
    lineup_overlays = precompute_lineup_overlays(games, lineups, pa)
    games_basic = run_elo_538(games.copy(), use_sp=True, use_bullpen=True)
    games_v = games.merge(games_basic[["game_id", "elo_prob"]], on="game_id", how="left")
    venue_offsets = compute_venue_offsets(games_v, prior_n=100)
    missing_reg = compute_missing_regulars(games, lineups)
    sp_career = compute_sp_career_starts(games)

    result = run_elo_consolidated(
        games, pitcher_hand=pitcher_hand, sp_outs_map=sp_outs_map,
        venue_offsets=venue_offsets, lineup_overlays=lineup_overlays,
        missing_regulars=missing_reg, sp_career=sp_career,
        credit_split=1.0, hand_weight=0.20,
        ip_weight_rgs=True, use_venue=True, lineup_coeff=2.0,
        missing_reg_coeff=MISSING_REG_COEFF, sp_min_starts=SP_MIN_STARTS,
    )
    result = apply_platt_walkforward(result, "elo_prob", "elo_prob_cal")

    # ── Match with Polymarket ──
    print("Matching with Polymarket...")
    poly = pd.read_csv(POLY_PATH)
    poly = poly[poly["market_type"] == "moneyline"].copy()
    poly["game_date"] = pd.to_datetime(poly["game_start"]).dt.tz_localize(None)

    aliases = _build_team_aliases(games)

    preds = result[result["home_win"].notna()].copy()
    if "home_team_name" not in preds.columns:
        preds = preds.merge(
            games[["game_id", "home_team_name", "away_team_name"]],
            on="game_id", how="left",
        )

    matched = match_to_polymarket(preds, poly, aliases)
    print(f"Matched: {len(matched)} games")
    print(f"Date range: {matched['game_date'].min().date()} to {matched['game_date'].max().date()}")

    # ── Also join sportsbook odds ──
    odds = pd.read_csv(config.PROJECT_ROOT / "sportsbook_odds_all.csv")
    odds["date"] = pd.to_datetime(odds["date"])
    odds["home_abbr"] = odds["home_abbr"].replace(ABBR_MAP)
    odds["away_abbr"] = odds["away_abbr"].replace(ABBR_MAP)

    # Get team abbrs for matching
    team_name_to_abbr = dict(zip(games["home_team_name"], games["home_team_abbr"]))
    matched["home_abbr"] = matched["home_team"].map(team_name_to_abbr)
    matched["away_abbr"] = matched["away_team"].map(team_name_to_abbr)
    matched["game_date"] = pd.to_datetime(matched["game_date"])

    matched = matched.merge(
        odds[["date", "home_abbr", "away_abbr", "market_prob", "open_market_prob"]],
        left_on=["game_date", "home_abbr", "away_abbr"],
        right_on=["date", "home_abbr", "away_abbr"],
        how="left",
    )

    n_with_odds = matched["market_prob"].notna().sum()
    print(f"With sportsbook odds: {n_with_odds}")

    # ═══════════════════════════════════════════════════════════
    # 1. Overall comparison
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("MODEL vs POLYMARKET vs SPORTSBOOK")
    print("=" * 80)

    eval_comparison(matched, "model_prob", "All matched games")

    # Add sportsbook rows
    with_odds = matched[matched["market_prob"].notna()].copy()
    if len(with_odds) > 100:
        y = with_odds["home_win"].values
        for col, label in [("market_prob", "Sportsbook close"),
                            ("open_market_prob", "Sportsbook open")]:
            valid = with_odds[with_odds[col].notna()]
            if len(valid) > 50:
                yv = valid["home_win"].values
                pp = valid[col].clip(0.01, 0.99).values
                p_auc = roc_auc_score(yv, pp)
                p_ll = log_loss(yv, pp)
                mv = valid["model_prob"].clip(0.01, 0.99).values
                m_ll_v = log_loss(yv, mv)
                print(f"    {label:<20s} {p_auc:7.4f} {p_ll:8.4f} "
                      f"{((pp-yv)**2).mean():8.4f} {m_ll_v - p_ll:+13.4f}")

    # ═══════════════════════════════════════════════════════════
    # 2. Tradeable games only
    # ═══════════════════════════════════════════════════════════
    if "tradeable" in matched.columns:
        tradeable = matched[matched["tradeable"] == True]
        if len(tradeable) > 100:
            print("\n" + "=" * 80)
            print("TRADEABLE GAMES ONLY")
            print("=" * 80)
            eval_comparison(tradeable, "model_prob", "Tradeable games")

    # ═══════════════════════════════════════════════════════════
    # 3. Where model beats Poly at each horizon
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("PER-GAME EDGE: Model vs Poly at each horizon")
    print("=" * 80)

    for col, horizon_label in HORIZONS:
        pcol = f"poly_{col}"
        valid = matched[matched[pcol].notna() & (matched[pcol] > 0.01) & (matched[pcol] < 0.99)].copy()
        if len(valid) < 50:
            continue

        y = valid["home_win"].values
        mp = valid["model_prob"].clip(0.01, 0.99).values
        pp = valid[pcol].values

        # Per-game Brier: model better when (model-y)^2 < (poly-y)^2
        model_brier = (mp - y) ** 2
        poly_brier = (pp - y) ** 2
        model_wins = (model_brier < poly_brier).mean()

        # By disagreement magnitude
        disagree = np.abs(mp - pp)
        q25, q50, q75 = np.percentile(disagree, [25, 50, 75])

        print(f"\n  vs Poly {horizon_label} (n={len(valid)}):")
        print(f"    Model wins {model_wins:.1%} of games on Brier")
        print(f"    Disagreement: p25={q25:.3f} p50={q50:.3f} p75={q75:.3f}")

        # Split by disagreement size
        for label, lo, hi in [("Small (<3%)", 0, 0.03), ("Medium (3-7%)", 0.03, 0.07),
                               ("Large (>7%)", 0.07, 1.0)]:
            mask = (disagree >= lo) & (disagree < hi)
            if mask.sum() < 30:
                continue
            mb = model_brier[mask].mean()
            pb = poly_brier[mask].mean()
            mw = (model_brier[mask] < poly_brier[mask]).mean()
            print(f"      {label:<18s}: n={mask.sum():>4d}  ModBrier={mb:.4f}  PolyBrier={pb:.4f}  "
                  f"Model wins={mw:.1%}")

    # ═══════════════════════════════════════════════════════════
    # 4. Poly as information: can we blend?
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("BLEND TEST: Model + Poly")
    print("=" * 80)

    for col, horizon_label in HORIZONS:
        pcol = f"poly_{col}"
        valid = matched[matched[pcol].notna() & (matched[pcol] > 0.01) & (matched[pcol] < 0.99)].copy()
        if len(valid) < 200:
            continue

        y = valid["home_win"].values
        mp = valid["model_prob"].clip(0.01, 0.99).values
        pp = valid[pcol].values

        print(f"\n  Blending with Poly {horizon_label} (n={len(valid)}):")
        print(f"    {'Weight':>8s} {'AUC':>7s} {'LL':>8s} {'Brier':>8s}")
        for w_model in [1.0, 0.8, 0.6, 0.5, 0.4, 0.2, 0.0]:
            blend = w_model * mp + (1 - w_model) * pp
            blend = np.clip(blend, 0.01, 0.99)
            b_auc = roc_auc_score(y, blend)
            b_ll = log_loss(y, blend)
            b_brier = ((blend - y) ** 2).mean()
            label = "model" if w_model == 1.0 else "poly" if w_model == 0.0 else f"{w_model:.0%}/{1-w_model:.0%}"
            print(f"    {label:>8s} {b_auc:7.4f} {b_ll:8.4f} {b_brier:8.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
