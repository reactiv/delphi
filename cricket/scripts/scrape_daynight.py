"""Scrape day/night designation for T20 matches from ESPN Cricinfo API.

Public API, no authentication needed. Fetches ~27KB per match.
Outputs CSV: match_id, day_night, start_time_utc, venue, description

Usage: python scripts/scrape_daynight.py [league1 league2 ...]
  e.g. python scripts/scrape_daynight.py IPL PSL CPL BPL LPL
  No args = all dew-affected leagues (IPL, PSL, CPL, BPL, LPL)
"""
import json
import glob
import os
import sys
import time
import csv
import urllib.request
import urllib.error
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "odds" / "t20_daynight.csv"

API_URL = "https://site.web.api.espn.com/apis/site/v2/sports/cricket/8043/scoreboard/{match_id}"
DELAY = 0.5

LEAGUE_KEYWORDS = {
    "IPL": "indian premier",
    "PSL": "pakistan super",
    "CPL": "caribbean",
    "BPL": "bangladesh premier",
    "LPL": "lanka premier",
    "BBL": "big bash",
    "Blast": "blast",
    "SA20": "sa20",
    "SMAT": "mushtaq ali",
    "Hundred": "hundred",
}


def get_match_ids(leagues):
    """Get match IDs for specified leagues from raw Cricsheet JSON files."""
    ids = []
    for f in glob.glob(str(RAW_DIR / "*.json")):
        with open(f) as fh:
            d = json.load(fh)
        info = d.get("info", {})
        event = info.get("event", {})
        if not isinstance(event, dict):
            continue
        name = event.get("name", "").lower()
        for league in leagues:
            kw = LEAGUE_KEYWORDS.get(league, league.lower())
            if kw in name:
                mid = int(os.path.basename(f).replace(".json", ""))
                ids.append(mid)
                break
    return sorted(ids)


def fetch_match(match_id):
    """Fetch match data from ESPN API and extract day/night info."""
    url = API_URL.format(match_id=match_id)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, urllib.error.HTTPError) as e:
        return None, str(e)

    start_time = data.get("date", "")
    comps = data.get("competitions", [{}])
    comp = comps[0] if comps else {}
    desc = comp.get("shortDescription", "")

    if "(D/N)" in desc:
        day_night = "day_night"
    elif "(N)" in desc:
        day_night = "night"
    else:
        day_night = "day"

    venue_info = comp.get("venue", {})
    venue_name = venue_info.get("fullName", "")

    return {
        "match_id": match_id,
        "day_night": day_night,
        "start_time_utc": start_time,
        "venue": venue_name,
        "description": desc,
    }, None


def main():
    leagues = sys.argv[1:] if len(sys.argv) > 1 else ["IPL", "PSL", "CPL", "BPL", "LPL"]
    print(f"Scraping day/night for: {', '.join(leagues)}")

    # Load existing results to support resuming
    existing = set()
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing.add(int(row["match_id"]))

    match_ids = get_match_ids(leagues)
    remaining = [mid for mid in match_ids if mid not in existing]
    print(f"Matches: {len(match_ids)} total, {len(existing)} already fetched, {len(remaining)} remaining")

    if not remaining:
        print("All done!")
        return

    write_header = not OUT_PATH.exists() or len(existing) == 0
    with open(OUT_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["match_id", "day_night", "start_time_utc", "venue", "description"])
        if write_header:
            writer.writeheader()

        errors = 0
        for i, mid in enumerate(remaining):
            result, error = fetch_match(mid)
            if error:
                errors += 1
                if errors <= 5:
                    print(f"  [{i+1}/{len(remaining)}] {mid}: ERROR - {error}")
                continue

            writer.writerow(result)
            f.flush()

            if (i + 1) % 100 == 0 or i == 0:
                print(f"  [{i+1}/{len(remaining)}] {mid}: {result['day_night']} - {result['description']}")

            time.sleep(DELAY)

    print(f"Done! {len(remaining) - errors} fetched, {errors} errors. Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
