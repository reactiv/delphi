"""Fast concurrent scraper for day/night data from ESPN Cricinfo API.

Uses ThreadPoolExecutor for 5x-10x speedup over sequential scraping.
Resumes from existing CSV — writes every 50 results so progress isn't lost.
Outputs to data/odds/t20_daynight.csv.

Usage: python scripts/scrape_daynight_fast.py [league1 league2 ...]
"""
import json
import glob
import os
import sys
import csv
import threading
import urllib.request
import urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "odds" / "t20_daynight.csv"

API_URL = "https://site.web.api.espn.com/apis/site/v2/sports/cricket/8043/scoreboard/{match_id}"
WORKERS = 5
FLUSH_EVERY = 50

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
    url = API_URL.format(match_id=match_id)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
    except Exception as e:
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

    return {
        "match_id": match_id,
        "day_night": day_night,
        "start_time_utc": start_time,
        "venue": comp.get("venue", {}).get("fullName", ""),
        "description": desc,
    }, None


def main():
    leagues = sys.argv[1:] if len(sys.argv) > 1 else ["IPL", "PSL", "CPL", "BPL", "LPL"]
    print(f"Scraping day/night for: {', '.join(leagues)} ({WORKERS} workers)", flush=True)

    existing = set()
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            for row in csv.DictReader(f):
                existing.add(int(row["match_id"]))

    match_ids = get_match_ids(leagues)
    remaining = [mid for mid in match_ids if mid not in existing]
    print(f"Matches: {len(match_ids)} total, {len(existing)} done, {len(remaining)} remaining", flush=True)

    if not remaining:
        print("All done!", flush=True)
        return

    write_header = not OUT_PATH.exists() or len(existing) == 0
    fieldnames = ["match_id", "day_night", "start_time_utc", "venue", "description"]

    # Open file for periodic flushing
    f = open(OUT_PATH, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
        f.flush()

    lock = threading.Lock()
    buffer = []
    errors = 0
    written = 0

    def flush_buffer():
        nonlocal written
        if buffer:
            for r in sorted(buffer, key=lambda x: x["match_id"]):
                writer.writerow(r)
            f.flush()
            written += len(buffer)
            buffer.clear()

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(fetch_match, mid): mid for mid in remaining}
        for i, future in enumerate(as_completed(futures)):
            result, error = future.result()
            if error:
                errors += 1
            else:
                with lock:
                    buffer.append(result)
                    if len(buffer) >= FLUSH_EVERY:
                        flush_buffer()

            if (i + 1) % 100 == 0:
                print(f"  [{i+1}/{len(remaining)}] written={written} buffered={len(buffer)} errors={errors}", flush=True)

    # Final flush
    with lock:
        flush_buffer()
    f.close()

    print(f"Done! {written} written, {errors} errors. Total in file: {len(existing) + written}", flush=True)


if __name__ == "__main__":
    main()
