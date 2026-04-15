"""Scrape day/night designation for BBL matches from ESPN Cricinfo API.

Public API, no authentication needed. Fetches ~27KB per match.
Outputs CSV: match_id, day_night, start_time_utc, venue, description
"""
import json
import glob
import os
import time
import csv
import urllib.request
import urllib.error
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "odds" / "bbl_daynight.csv"

API_URL = "https://site.web.api.espn.com/apis/site/v2/sports/cricket/8043/scoreboard/{match_id}"
DELAY = 0.5  # seconds between requests


def get_bbl_match_ids():
    """Get all BBL match IDs from raw Cricsheet JSON files."""
    ids = []
    for f in glob.glob(str(RAW_DIR / "*.json")):
        with open(f) as fh:
            d = json.load(fh)
        info = d.get("info", {})
        event = info.get("event", {})
        if isinstance(event, dict) and "big bash" in event.get("name", "").lower():
            mid = int(os.path.basename(f).replace(".json", ""))
            ids.append(mid)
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

    # Parse day/night from description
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
    # Load existing results to support resuming
    existing = set()
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing.add(int(row["match_id"]))

    match_ids = get_bbl_match_ids()
    remaining = [mid for mid in match_ids if mid not in existing]
    print(f"BBL matches: {len(match_ids)} total, {len(existing)} already fetched, {len(remaining)} remaining")

    if not remaining:
        print("All done!")
        return

    # Open file for appending
    write_header = not OUT_PATH.exists() or len(existing) == 0
    with open(OUT_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["match_id", "day_night", "start_time_utc", "venue", "description"])
        if write_header:
            writer.writeheader()

        for i, mid in enumerate(remaining):
            result, error = fetch_match(mid)
            if error:
                print(f"  [{i+1}/{len(remaining)}] {mid}: ERROR - {error}")
                continue

            writer.writerow(result)
            f.flush()

            if (i + 1) % 50 == 0 or i == 0:
                print(f"  [{i+1}/{len(remaining)}] {mid}: {result['day_night']} - {result['description']}")

            time.sleep(DELAY)

    print(f"Done! Results saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
