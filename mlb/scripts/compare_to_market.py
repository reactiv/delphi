#!/usr/bin/env python3
"""Compare model predictions to Polymarket closing lines.

Matches our walkforward predictions to Polymarket MLB moneyline markets
and evaluates at multiple time horizons (24h, 12h, 6h, 5min before game).

Usage:
    uv run scripts/compare_to_market.py
    uv run scripts/compare_to_market.py --poly-path /path/to/closing_lines.csv

Requires:
    - predictions_{year}.csv files from walkforward (in project root)
    - Polymarket closing lines CSV with columns:
      market_id, token_id, game_start, question, outcome, league,
      market_type, resolved, price_5m, price_6h, price_12h, price_24h, price_48h
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from mlb import config

# Default path to Polymarket data
DEFAULT_POLY_PATH = Path.home() / "polybot/prediction-market-analysis/data/mlb_closing_lines.csv"

# ── Team name normalization ──

def _build_team_aliases(games: pd.DataFrame) -> dict[str, str]:
    """Build lowercase alias -> canonical name mapping from game data."""
    aliases: dict[str, str] = {}
    all_names = set(games["home_team_name"]) | set(games["away_team_name"])

    for name in all_names:
        aliases[name.lower()] = name
        parts = name.split()
        aliases[parts[-1].lower()] = name
        if len(parts) >= 2:
            aliases[" ".join(parts[-2:]).lower()] = name

    # Manual overrides for Polymarket naming quirks
    aliases["philies"] = "Philadelphia Phillies"

    return aliases


def _match_team(name: str, aliases: dict[str, str]) -> str | None:
    key = name.strip().lower()
    if key in aliases:
        return aliases[key]
    last = key.split()[-1]
    if last in aliases:
        return aliases[last]
    return None


# ── Matching ──

def match_predictions_to_market(
    preds: pd.DataFrame,
    poly: pd.DataFrame,
    aliases: dict[str, str],
) -> pd.DataFrame:
    """Match model predictions to Polymarket markets.

    Uses exact team name matching with +/- 1 day tolerance for timezone
    differences (Polymarket uses UTC game_start, our data uses local date).

    Returns one row per matched game with model_prob and poly prices
    expressed as P(home_win).
    """
    price_cols = ["price_5m", "price_6h", "price_12h", "price_24h", "price_48h"]

    winners = poly[poly["resolved"] == 1.0].copy()
    losers = poly[poly["resolved"] == 0.0].copy()

    mm = winners[["market_id", "outcome", "game_date"] + price_cols].merge(
        losers[["market_id", "outcome"]], on="market_id"
    ).rename(columns={"outcome_x": "winner", "outcome_y": "loser"})

    # Only markets within our prediction date range
    our_max = preds["game_date"].max().date()
    mm = mm[mm["game_date"].dt.date <= our_max]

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
                & (
                    ((preds["home_team_name"] == wn) & (preds["away_team_name"] == ln))
                    | ((preds["home_team_name"] == ln) & (preds["away_team_name"] == wn))
                )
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
            "model_prob": best["model_prob"],
            "home_win": best["home_win"],
        }
        for col in price_cols:
            if pd.notna(row[col]):
                record[f"poly_{col}"] = row[col] if winner_is_home else (1 - row[col])
            else:
                record[f"poly_{col}"] = np.nan

        results.append(record)

    df = pd.DataFrame(results).drop_duplicates("game_id")
    return df


# ── Evaluation ──

HORIZONS = [
    ("poly_price_24h", "24h out"),
    ("poly_price_12h", "12h out"),
    ("poly_price_6h", "6h out"),
    ("poly_price_5m", "Close (5m)"),
]


def evaluate_vs_market(matched: pd.DataFrame) -> pd.DataFrame:
    """Evaluate model vs Polymarket at each time horizon."""
    rows = []

    for col, label in HORIZONS:
        valid = matched[matched[col].notna() & (matched[col] > 0.01) & (matched[col] < 0.99)]
        if len(valid) < 50:
            continue

        y = valid["home_win"].values
        poly_p = valid[col].values
        model_p = valid["model_prob"].clip(0.01, 0.99).values

        rows.append({
            "horizon": label,
            "n": len(valid),
            "poly_ll": log_loss(y, poly_p),
            "poly_auc": roc_auc_score(y, poly_p),
            "model_ll": log_loss(y, model_p),
            "model_auc": roc_auc_score(y, model_p),
            "ll_edge": log_loss(y, model_p) - log_loss(y, poly_p),
            "auc_edge": roc_auc_score(y, model_p) - roc_auc_score(y, poly_p),
        })

    return pd.DataFrame(rows)


# ── Main ──

def main():
    parser = argparse.ArgumentParser(description="Compare model predictions to Polymarket")
    parser.add_argument("--poly-path", type=Path, default=DEFAULT_POLY_PATH,
                        help="Path to Polymarket closing lines CSV")
    args = parser.parse_args()

    if not args.poly_path.exists():
        print(f"Polymarket data not found at {args.poly_path}")
        return

    # Load data
    games = pd.read_parquet(config.PARSED_DIR / "games.parquet")
    games["game_date"] = pd.to_datetime(games["game_date"])

    pred_files = sorted(config.PROJECT_ROOT.glob("predictions_*.csv"))
    if not pred_files:
        print("No predictions_*.csv files found. Run walkforward first.")
        return

    preds = pd.concat([pd.read_csv(f) for f in pred_files])
    preds = preds.merge(
        games[["game_id", "game_date", "home_team_name", "away_team_name"]],
        on="game_id",
    )

    poly = pd.read_csv(args.poly_path)
    poly = poly[poly["market_type"] == "moneyline"].copy()
    poly["game_date"] = pd.to_datetime(poly["game_start"]).dt.tz_localize(None)

    print(f"Model predictions: {len(preds)} games")
    print(f"Polymarket moneyline markets: {len(poly[poly['resolved'] == 1.0])}")
    print()

    # Match
    aliases = _build_team_aliases(games)
    matched = match_predictions_to_market(preds, poly, aliases)
    print(f"Matched: {len(matched)} games")
    print(f"Date range: {matched['game_date'].min().date()} to {matched['game_date'].max().date()}")

    # Sanity check
    for col, _ in HORIZONS:
        valid = matched[matched[col].notna()]
        if len(valid) > 100:
            corr = valid[col].corr(valid["home_win"])
            print(f"  {col} corr(home_win): {corr:.3f}")
    print()

    # Evaluate
    results = evaluate_vs_market(matched)

    print(f"{'Horizon':12s} {'n':>5s}  {'Poly LL':>8s} {'Poly AUC':>9s}  {'Model LL':>9s} {'Model AUC':>10s}  {'LL Edge':>8s} {'AUC Edge':>9s}")
    print("-" * 85)
    for _, r in results.iterrows():
        print(
            f"{r['horizon']:12s} {r['n']:5.0f}  {r['poly_ll']:8.4f} {r['poly_auc']:9.4f}  "
            f"{r['model_ll']:9.4f} {r['model_auc']:10.4f}  {r['ll_edge']:+8.4f} {r['auc_edge']:+9.4f}"
        )

    # Save matched data
    out_path = config.PROJECT_ROOT / "market_comparison.csv"
    matched.to_csv(out_path, index=False)
    print(f"\nSaved matched data to {out_path}")


if __name__ == "__main__":
    main()
