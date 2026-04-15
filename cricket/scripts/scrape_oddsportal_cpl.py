"""Scrape CPL closing odds from OddsPortal.

Requires: playwright (pip install playwright && playwright install chromium)

Usage:
    python scripts/scrape_oddsportal_cpl.py

Outputs: data/odds/oddsportal_cpl.csv
"""
import csv
import sys
from pathlib import Path

# Reuse the scraper machinery from the main script
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scrape_oddsportal import scrape_all, ODDS_DIR

CPL_LEAGUES = [
    ("west-indies/caribbean-premier-league", "CPL"),
    ("west-indies/caribbean-premier-league-2024", "CPL"),
    ("west-indies/caribbean-premier-league-2023", "CPL"),
    ("west-indies/caribbean-premier-league-2022", "CPL"),
    ("west-indies/caribbean-premier-league-2021", "CPL"),
    ("west-indies/caribbean-premier-league-2020", "CPL"),
    ("west-indies/caribbean-premier-league-2019", "CPL"),
    ("west-indies/caribbean-premier-league-2018", "CPL"),
    ("west-indies/caribbean-premier-league-2017", "CPL"),
    ("west-indies/caribbean-premier-league-2016", "CPL"),
    ("west-indies/caribbean-premier-league-2015", "CPL"),
    ("west-indies/caribbean-premier-league-2014", "CPL"),
]

if __name__ == "__main__":
    # Scrape — but override the output path
    from playwright.sync_api import sync_playwright
    import time

    ODDS_DIR.mkdir(parents=True, exist_ok=True)
    all_matches = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/131.0.0.0 Safari/537.36"
        )
        page = ctx.new_page()

        for slug, name in CPL_LEAGUES:
            print(f"\n[{name}] {slug}")
            try:
                from scrape_oddsportal import scrape_league
                matches = scrape_league(page, slug, name)
                print(f"  Total: {len(matches)} matches with odds")
                all_matches.extend(matches)
            except Exception as e:
                print(f"  ERROR: {e}")
            time.sleep(1)

        browser.close()

    # Save to separate file
    if all_matches:
        out_path = ODDS_DIR / "oddsportal_cpl.csv"
        fieldnames = ["date", "league", "team1", "team2", "score1", "score2",
                       "odds1", "odds2"]
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_matches)
        print(f"\nSaved {len(all_matches)} matches to {out_path}")
    else:
        print("\nNo matches found!")
