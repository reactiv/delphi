"""Scrape historical closing odds from OddsPortal for IPL (and other T20 leagues).

Requires: playwright (pip install playwright && playwright install chromium)

Usage:
    python scripts/scrape_oddsportal.py          # IPL only (default)
    python scripts/scrape_oddsportal.py --all     # All T20 leagues

Outputs: data/odds/oddsportal_cricket.csv
"""
import csv
import re
import sys
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

ODDS_DIR = Path(__file__).resolve().parent.parent / "data" / "odds"

# League configs: (url_slug, display_name)
# OddsPortal URL pattern: /cricket/{slug}/results/
IPL_LEAGUES = [
    ("india/ipl", "IPL"),
    ("india/ipl-2025", "IPL"),
    ("india/ipl-2024", "IPL"),
    ("india/ipl-2023", "IPL"),
    ("india/ipl-2022", "IPL"),
    ("india/ipl-2021", "IPL"),
    ("india/ipl-2020", "IPL"),
    ("india/ipl-2019", "IPL"),
    ("india/ipl-2018", "IPL"),
    ("india/ipl-2017", "IPL"),
    ("india/ipl-2016", "IPL"),
    ("india/ipl-2015", "IPL"),
    ("india/ipl-2014", "IPL"),
    ("india/ipl-2013", "IPL"),
    ("india/ipl-2012", "IPL"),
    ("india/ipl-2011", "IPL"),
    ("india/ipl-2010", "IPL"),
]

OTHER_LEAGUES = [
    ("australia/big-bash-league", "BBL"),
    ("australia/big-bash-league-2024-2025", "BBL"),
    ("australia/big-bash-league-2023-2024", "BBL"),
    ("australia/big-bash-league-2022-2023", "BBL"),
    ("australia/big-bash-league-2021-2022", "BBL"),
    ("australia/big-bash-league-2020-2021", "BBL"),
    ("australia/big-bash-league-2019-2020", "BBL"),
    ("australia/big-bash-league-2018-2019", "BBL"),
    ("pakistan/pakistan-super-league", "PSL"),
    ("pakistan/pakistan-super-league-2025", "PSL"),
    ("pakistan/pakistan-super-league-2024", "PSL"),
    ("pakistan/pakistan-super-league-2023", "PSL"),
    ("pakistan/pakistan-super-league-2022", "PSL"),
    ("west-indies/caribbean-premier-league", "CPL"),
    ("west-indies/caribbean-premier-league-2024", "CPL"),
    ("west-indies/caribbean-premier-league-2023", "CPL"),
    ("west-indies/caribbean-premier-league-2022", "CPL"),
    ("south-africa/sa20", "SA20"),
    ("south-africa/sa20-2025", "SA20"),
    ("south-africa/sa20-2024", "SA20"),
    ("england/t20-blast", "T20Blast"),
    ("england/t20-blast-2024", "T20Blast"),
    ("england/t20-blast-2023", "T20Blast"),
    ("world/icc-world-twenty20-2024", "T20WC"),
    ("world/icc-world-twenty20-2022", "T20WC"),
    ("world/icc-world-twenty20-2021", "T20WC"),
]


def frac_to_decimal(frac_str):
    """Convert fractional odds like '91/100' to decimal like 1.91."""
    frac_str = frac_str.strip()
    if "/" in frac_str:
        num, den = frac_str.split("/")
        return round(float(num) / float(den) + 1, 4)
    try:
        return float(frac_str)
    except ValueError:
        return None


def parse_event_row(text):
    """Parse a single eventRow text into a match dict.

    Expected text pattern (pipe = newline in original):
    'DD Mon YYYY[ - Phase] | 1 | 2 | | Finished | | Team1 | | score1 | – | score2 | | Team2 | | odds1 | | odds2'
    """
    parts = [p.strip() for p in text.split("\n") if p.strip()]

    # Skip abandoned/cancelled
    if "Abandoned" in parts or "Cancelled" in parts:
        return None
    if "Finished" not in parts:
        return None

    # Find "Finished" index — team names are after it
    try:
        fin_idx = parts.index("Finished")
    except ValueError:
        return None

    # After "Finished": Team1, [score1, –, score2], Team2, odds1, odds2
    after = parts[fin_idx + 1:]

    # Find the "–" separator between scores
    dash_indices = [i for i, p in enumerate(after) if p == "–"]
    if not dash_indices:
        return None
    dash_idx = dash_indices[0]

    team1 = after[0]
    # Score is between team1 and dash
    score1_str = after[dash_idx - 1] if dash_idx >= 2 else ""
    score2_str = after[dash_idx + 1] if dash_idx + 1 < len(after) else ""

    # Team2 is after score2
    team2_idx = dash_idx + 2
    if team2_idx >= len(after):
        return None
    team2 = after[team2_idx]

    # Odds are the last two fractional values
    odds1_str = after[team2_idx + 1] if team2_idx + 1 < len(after) else "-"
    odds2_str = after[team2_idx + 2] if team2_idx + 2 < len(after) else "-"

    if odds1_str == "-" or odds2_str == "-":
        return None

    odds1 = frac_to_decimal(odds1_str)
    odds2 = frac_to_decimal(odds2_str)
    if odds1 is None or odds2 is None:
        return None

    # Date: find the date in parts before "Finished"
    # It's typically the first part, possibly with " - Play Offs" suffix
    before = parts[:fin_idx]
    date_str = None
    for p in before:
        m = re.match(r"(\d{1,2}\s+\w+\s+\d{4})", p)
        if m:
            date_str = m.group(1)
            break

    # Parse scores
    try:
        score1 = int(score1_str) if score1_str.isdigit() else None
        score2 = int(score2_str) if score2_str.isdigit() else None
    except ValueError:
        score1 = score2 = None

    return {
        "date": date_str,
        "team1": team1,
        "team2": team2,
        "score1": score1,
        "score2": score2,
        "odds1": odds1,
        "odds2": odds2,
    }


def scrape_league(page, slug, league_name):
    """Scrape all results pages for a single league season."""
    url = f"https://www.oddsportal.com/cricket/{slug}/results/"
    print(f"  {url}")
    page.goto(url, wait_until="networkidle", timeout=30000)
    time.sleep(3)

    all_matches = []
    last_date = None

    for page_num in range(1, 11):  # up to 10 pages
        rows = page.query_selector_all("[class*='eventRow']")
        page_count = 0
        for row in rows:
            text = row.inner_text()
            match = parse_event_row(text)
            if match:
                if match["date"]:
                    last_date = match["date"]
                else:
                    match["date"] = last_date
                match["league"] = league_name
                all_matches.append(match)
                page_count += 1

        if page_num == 1:
            print(f"    p1: {page_count} matches")
        else:
            print(f"    p{page_num}: +{page_count} (total: {len(all_matches)})")

        if page_count == 0:
            break

        # Look for Next button and click it
        next_btn = page.query_selector("a.pagination-link:has-text('Next')")
        if not next_btn:
            break
        next_btn.click()
        time.sleep(3)
        try:
            page.wait_for_load_state("networkidle", timeout=10000)
        except Exception:
            pass

    return all_matches


def scrape_all(leagues):
    """Scrape all configured leagues."""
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

        for slug, name in leagues:
            print(f"\n[{name}] {slug}")
            try:
                matches = scrape_league(page, slug, name)
                print(f"  Total: {len(matches)} matches with odds")
                all_matches.extend(matches)
            except Exception as e:
                print(f"  ERROR: {e}")
            time.sleep(1)

        browser.close()

    # Save
    if all_matches:
        out_path = ODDS_DIR / "oddsportal_cricket.csv"
        fieldnames = ["date", "league", "team1", "team2", "score1", "score2",
                       "odds1", "odds2"]
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_matches)
        print(f"\nSaved {len(all_matches)} matches to {out_path}")
    else:
        print("\nNo matches found!")

    return all_matches


if __name__ == "__main__":
    if "--all" in sys.argv:
        leagues = IPL_LEAGUES + OTHER_LEAGUES
    else:
        leagues = IPL_LEAGUES
    scrape_all(leagues)
