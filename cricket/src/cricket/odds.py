"""Match betting odds data to Cricsheet games and benchmark model performance."""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, log_loss
from pathlib import Path

PARSED_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "parsed"
ODDS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "odds"


def load_bbl_odds():
    """Load BBL closing odds from AusSportsBetting Excel file.

    Returns DataFrame with match_id, market_prob (implied probability for team1).
    """
    bbl = pd.read_excel(ODDS_DIR / "bbl_odds.xlsx", header=1)
    bbl.columns = [c.replace("\n", "_") for c in bbl.columns]

    # Only matches with closing odds
    bbl = bbl[bbl["Home Odds Close"].notna()].copy()
    bbl["Date"] = pd.to_datetime(bbl["Date"])

    # Load games to match
    games = pd.read_parquet(PARSED_DIR / "games.parquet")
    bbl_games = games[games["event"].str.contains("Big Bash", case=False, na=False)].copy()

    # Match on date + teams (BBL has exact team name match with Cricsheet)
    matched = []
    for _, odds_row in bbl.iterrows():
        date = odds_row["Date"]
        home = odds_row["Home Team (H)"]
        away = odds_row["Away Team (A)"]
        home_close = odds_row["Home Odds Close"]
        away_close = odds_row["Away Odds Close"]

        # Find matching Cricsheet game
        mask = (
            (bbl_games["date"] == date) &
            (
                ((bbl_games["team1"] == home) & (bbl_games["team2"] == away)) |
                ((bbl_games["team1"] == away) & (bbl_games["team2"] == home))
            )
        )
        matches = bbl_games[mask]
        if len(matches) == 0:
            continue

        game = matches.iloc[0]
        mid = game["match_id"]

        # Convert decimal odds to implied probability
        # Remove overround by normalising
        home_prob = 1.0 / home_close
        away_prob = 1.0 / away_close
        total = home_prob + away_prob
        home_prob /= total
        away_prob /= total

        # Determine probability for team1 (batting first in Cricsheet)
        if game["team1"] == home:
            market_prob = home_prob
        else:
            market_prob = away_prob

        matched.append({
            "match_id": mid,
            "market_prob": market_prob,
            "home_odds_close": home_close,
            "away_odds_close": away_close,
        })

    return pd.DataFrame(matched)


def benchmark_vs_market():
    """Compare model, Elo, and market odds on BBL matches."""
    odds = load_bbl_odds()
    preds = pd.read_parquet(PARSED_DIR / "predictions.parquet")

    # Merge
    merged = preds.merge(odds, on="match_id", how="inner")
    merged = merged.dropna(subset=["team1_won", "model_prob", "market_prob"])
    y = merged["team1_won"].astype(int)

    print(f"BBL matches with odds + predictions: {len(merged)}")
    print(f"Date range: {merged['date'].min()} to {merged['date'].max()}")
    print()

    # Metrics
    model_auc = roc_auc_score(y, merged["model_prob"])
    model_ll = log_loss(y, merged["model_prob"])
    elo_auc = roc_auc_score(y, merged["elo_prob"])
    elo_ll = log_loss(y, merged["elo_prob"].clip(0.05, 0.95))
    market_auc = roc_auc_score(y, merged["market_prob"])
    market_ll = log_loss(y, merged["market_prob"].clip(0.05, 0.95))

    print(f"{'Metric':<12} {'Model':>10} {'Elo':>10} {'Market':>10}")
    print(f"{'AUC':<12} {model_auc:>10.4f} {elo_auc:>10.4f} {market_auc:>10.4f}")
    print(f"{'Log Loss':<12} {model_ll:>10.4f} {elo_ll:>10.4f} {market_ll:>10.4f}")
    print()

    # Per-season breakdown
    merged["season"] = merged["date"].dt.year
    # Adjust: BBL seasons span Dec-Jan, use the starting year
    merged.loc[merged["date"].dt.month >= 10, "season"] = merged["date"].dt.year
    merged.loc[merged["date"].dt.month <= 3, "season"] = merged["date"].dt.year - 1

    print(f"{'Season':<10} {'n':>5} {'Model AUC':>10} {'Elo AUC':>10} {'Market AUC':>10} {'Model LL':>10} {'Market LL':>10}")
    for season in sorted(merged["season"].unique()):
        sub = merged[merged["season"] == season]
        ys = sub["team1_won"].astype(int)
        if len(ys.unique()) < 2:
            continue
        m_auc = roc_auc_score(ys, sub["model_prob"])
        e_auc = roc_auc_score(ys, sub["elo_prob"])
        mk_auc = roc_auc_score(ys, sub["market_prob"])
        m_ll = log_loss(ys, sub["model_prob"])
        mk_ll = log_loss(ys, sub["market_prob"].clip(0.05, 0.95))
        print(f"{season:<10} {len(sub):>5} {m_auc:>10.4f} {e_auc:>10.4f} {mk_auc:>10.4f} {m_ll:>10.4f} {mk_ll:>10.4f}")

    return merged


if __name__ == "__main__":
    benchmark_vs_market()
