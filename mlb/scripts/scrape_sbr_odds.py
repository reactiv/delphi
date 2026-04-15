#!/usr/bin/env python3
"""Scrape MLB closing moneyline odds from SportsBookReview.

SBR embeds all odds data in a __NEXT_DATA__ JSON blob on each date page.
For each completed game, extracts closing moneylines from all available
sportsbooks, computes vig-free implied probabilities per book, and takes
the median across books.

This matches the methodology used to build sportsbook_odds_all.csv from
mlb_odds_dataset.json (ArnavSaraogi/mlb-odds-scraper):
  1. Convert each book's American moneyline → implied probability
  2. Remove vig per book (normalize home+away to sum to 1)
  3. Take median across books → market_prob

Usage:
    # Scrape a date range (default: current season to today)
    uv run scripts/scrape_sbr_odds.py --start 2026-03-26 --end 2026-04-11

    # Append to the master odds file
    uv run scripts/scrape_sbr_odds.py --start 2026-03-26 --end 2026-04-11 --append
"""
from __future__ import annotations

import argparse
import json
import re
import time
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ── Config ────────────────────────────────────────────────────────────────────

SBR_URL = "https://www.sportsbookreview.com/betting-odds/mlb-baseball/"

USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5; rv:128.0) Gecko/20100101 Firefox/128.0",
]

NEXT_DATA_RE = re.compile(
    r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>',
    re.DOTALL,
)

# SBR full names → standard abbreviations
TEAM_ABBR = {
    "Arizona Diamondbacks": "AZ", "Atlanta Braves": "ATL",
    "Baltimore Orioles": "BAL", "Boston Red Sox": "BOS",
    "Chicago Cubs": "CHC", "Chicago White Sox": "CHW",
    "Cincinnati Reds": "CIN", "Cleveland Guardians": "CLE",
    "Cleveland Indians": "CLE",
    "Colorado Rockies": "COL", "Detroit Tigers": "DET",
    "Houston Astros": "HOU", "Kansas City Royals": "KC",
    "Los Angeles Angels": "LAA", "Los Angeles Dodgers": "LAD",
    "Miami Marlins": "MIA", "Milwaukee Brewers": "MIL",
    "Minnesota Twins": "MIN", "New York Mets": "NYM",
    "New York Yankees": "NYY",
    "Oakland Athletics": "OAK", "Athletics Athletics": "OAK",
    "Philadelphia Phillies": "PHI", "Pittsburgh Pirates": "PIT",
    "San Diego Padres": "SD", "San Francisco Giants": "SF",
    "Seattle Mariners": "SEA", "St. Louis Cardinals": "STL",
    "Tampa Bay Rays": "TB", "Texas Rangers": "TEX",
    "Toronto Blue Jays": "TOR", "Washington Nationals": "WSH",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def american_to_prob(odds: int) -> float:
    """Convert American moneyline to implied probability."""
    if odds < 0:
        return -odds / (-odds + 100)
    else:
        return 100 / (odds + 100)


def fetch_date(date_str: str, session: requests.Session) -> list[dict]:
    """Fetch closing moneyline odds for all completed games on a date.

    Returns list of dicts with game info + per-book vig-free probs + median.
    """
    date_url = date_str.replace("-", "")
    url = f"{SBR_URL}?date={date_url}"

    headers = {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }

    resp = session.get(url, headers=headers, timeout=15)
    if resp.status_code != 200:
        print(f"  HTTP {resp.status_code} for {date_str}")
        return []

    match = NEXT_DATA_RE.search(resp.text)
    if not match:
        print(f"  No __NEXT_DATA__ found for {date_str}")
        return []

    data = json.loads(match.group(1))
    odds_tables = data.get("props", {}).get("pageProps", {}).get("oddsTables", [])
    if not odds_tables:
        return []

    game_rows = odds_tables[0].get("oddsTableModel", {}).get("gameRows", [])
    results = []

    for game in game_rows:
        gv = game.get("gameView", {})

        # Only completed games
        if "Final" not in gv.get("gameStatusText", ""):
            continue

        home_full = gv.get("homeTeam", {}).get("fullName", "")
        away_full = gv.get("awayTeam", {}).get("fullName", "")
        home_abbr = TEAM_ABBR.get(home_full, "")
        away_abbr = TEAM_ABBR.get(away_full, "")

        if not home_abbr:
            print(f"  WARNING: unrecognized team '{home_full}'")
        if not away_abbr:
            print(f"  WARNING: unrecognized team '{away_full}'")

        # Collect vig-free probs from each book
        book_probs = {}
        for ov in game.get("oddsViews", []):
            if ov is None:
                continue
            book = ov.get("sportsbook", "")
            current = ov.get("currentLine", {})
            h_ml = current.get("homeOdds")
            a_ml = current.get("awayOdds")
            if h_ml is None or a_ml is None:
                continue
            p_home = american_to_prob(h_ml)
            p_away = american_to_prob(a_ml)
            vig = p_home + p_away
            if vig < 0.9:
                continue
            book_probs[book] = p_home / vig

        if not book_probs:
            continue

        # Also get opening line from first available book
        open_market_prob = np.nan
        for ov in game.get("oddsViews", []):
            if ov is None:
                continue
            opening = ov.get("openingLine", {})
            oh = opening.get("homeOdds")
            oa = opening.get("awayOdds")
            if oh is not None and oa is not None:
                p_h = american_to_prob(oh)
                p_a = american_to_prob(oa)
                v = p_h + p_a
                if v >= 0.9:
                    open_market_prob = p_h / v
                    break

        results.append({
            "date": date_str,
            "home_team_full": home_full,
            "away_team_full": away_full,
            "home_abbr": home_abbr,
            "away_abbr": away_abbr,
            "home_score": gv.get("homeTeamScore"),
            "away_score": gv.get("awayTeamScore"),
            "venue": gv.get("venueName", ""),
            "status": gv.get("gameStatusText", ""),
            "game_type": gv.get("gameType", ""),
            "market_prob": np.median(list(book_probs.values())),
            "n_books": len(book_probs),
            "open_market_prob": open_market_prob,
        })

    return results


def scrape_range(start: str, end: str) -> pd.DataFrame:
    """Scrape SBR odds for a date range. Returns DataFrame."""
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")

    dates = []
    d = start_dt
    while d <= end_dt:
        dates.append(d.strftime("%Y-%m-%d"))
        d += timedelta(days=1)

    print(f"Scraping SBR odds for {len(dates)} dates: {start} to {end}")

    all_rows = []
    session = requests.Session()

    for i, date_str in enumerate(dates):
        games = fetch_date(date_str, session)
        if games:
            all_rows.extend(games)
            print(f"  {date_str}: {len(games)} games")
        else:
            print(f"  {date_str}: 0 games")

        if i < len(dates) - 1:
            time.sleep(1.0 + random.uniform(0, 1.0))

    if not all_rows:
        print("No games found!")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    print(f"\nScraped {len(df)} games")
    print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"  Median books/game: {df['n_books'].median():.0f}")
    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Scrape MLB closing odds from SBR")
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument("--output", default=None,
                        help="Output CSV path (default: mlb_odds_{start_year}.csv)")
    parser.add_argument("--append", action="store_true",
                        help="Append to sportsbook_odds_all.csv instead of writing new file")
    args = parser.parse_args()

    df = scrape_range(args.start, args.end)
    if len(df) == 0:
        return

    if args.append:
        master = Path("sportsbook_odds_all.csv")
        if master.exists():
            existing = pd.read_csv(master)
            # Drop any overlap dates
            new_dates = set(df["date"])
            existing = existing[~existing["date"].isin(new_dates)]
            combined = pd.concat([existing, df], ignore_index=True)
            combined.to_csv(master, index=False)
            print(f"Appended to {master} ({len(existing)} existing + {len(df)} new = {len(combined)} total)")
        else:
            df.to_csv(master, index=False)
            print(f"Created {master} with {len(df)} games")
    else:
        year = args.start[:4]
        out = args.output or f"mlb_odds_{year}.csv"
        df.to_csv(out, index=False)
        print(f"Saved to {out}")


if __name__ == "__main__":
    main()
