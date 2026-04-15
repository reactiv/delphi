#!/usr/bin/env python3
"""Fetch raw data from BallDontLie MLB API. Saves JSON to disk.

Usage:
    uv run mlb/fetch_raw.py                          # fetch all endpoints, all seasons
    uv run mlb/fetch_raw.py --endpoint games --season 2024
    uv run mlb/fetch_raw.py --endpoint plate_appearances --season 2024
    uv run mlb/fetch_raw.py --endpoint teams
"""
from __future__ import annotations

import sys, time, json, argparse
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlb import config

SESSION = requests.Session()
SESSION.headers.update({"Authorization": config.BDL_API_KEY})

# Track request timing for rate limiting
_last_request_time = 0.0
_MIN_INTERVAL = 60.0 / config.BDL_RATE_LIMIT  # seconds between requests


def _get(endpoint: str, params: dict | None = None) -> dict:
    """Make a rate-limited GET request to the BDL MLB API."""
    global _last_request_time
    elapsed = time.time() - _last_request_time
    if elapsed < _MIN_INTERVAL:
        time.sleep(_MIN_INTERVAL - elapsed)

    url = f"{config.BDL_BASE_URL}/{endpoint}"
    resp = SESSION.get(url, params=params or {}, timeout=30)
    _last_request_time = time.time()

    if resp.status_code == 429:
        retry_after = int(resp.headers.get("Retry-After", 60))
        print(f"  Rate limited, waiting {retry_after}s...")
        time.sleep(retry_after)
        return _get(endpoint, params)

    resp.raise_for_status()
    return resp.json()


def _get_paginated(endpoint: str, params: dict | None = None,
                   max_pages: int = 500) -> list[dict]:
    """Fetch all pages of a paginated endpoint."""
    params = dict(params or {})
    params["per_page"] = config.BDL_PER_PAGE
    all_data = []
    page = 0

    while page < max_pages:
        data = _get(endpoint, params)
        items = data.get("data", [])
        all_data.extend(items)

        meta = data.get("meta", {})
        next_cursor = meta.get("next_cursor")
        if not next_cursor or len(items) == 0:
            break

        params["cursor"] = next_cursor
        page += 1

        if (page + 1) % 10 == 0:
            print(f"    Page {page + 1}, {len(all_data)} items so far...")

    return all_data


# ── Endpoint fetchers ──

def fetch_teams():
    """Fetch all MLB teams."""
    out_path = config.RAW_DIR / "teams.json"
    if out_path.exists():
        print(f"  teams.json already exists, skipping")
        return

    data = _get("teams")
    teams = data.get("data", data) if isinstance(data, dict) else data
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(teams, f, indent=2)
    count = len(teams) if isinstance(teams, list) else "?"
    print(f"  Saved {count} teams to {out_path}")


def fetch_players():
    """Fetch all active players."""
    out_path = config.RAW_DIR / "players_active.json"
    if out_path.exists():
        print(f"  players_active.json already exists, skipping")
        return

    data = _get_paginated("players/active")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Saved {len(data)} active players to {out_path}")


def fetch_games(season: int, force_current: bool = True):
    """Fetch all regular season + postseason games for a season.

    Args:
        force_current: If True (default), always re-fetch the current year's
            games since scores update as games complete.
    """
    from datetime import date as _date
    is_current = force_current and season >= _date.today().year

    out_dir = config.RAW_DIR / "games"
    out_dir.mkdir(parents=True, exist_ok=True)

    for season_type in ["regular", "postseason"]:
        out_path = out_dir / f"games_{season}_{season_type}.json"
        if out_path.exists() and not is_current:
            print(f"  {out_path.name} already exists, skipping")
            continue

        params = {"seasons[]": season, "season_type": season_type}
        data = _get_paginated("games", params)
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"  Saved {len(data)} {season_type} games ({season}) to {out_path.name}")


def fetch_stats(season: int):
    """Fetch per-game player stats for a season."""
    out_dir = config.RAW_DIR / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"stats_{season}.json"
    if out_path.exists():
        print(f"  {out_path.name} already exists, skipping")
        return

    params = {"seasons[]": season}
    data = _get_paginated("stats", params, max_pages=2000)
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Saved {len(data)} stat rows ({season}) to {out_path.name}")


def fetch_season_stats(season: int):
    """Fetch player season aggregate stats."""
    out_dir = config.RAW_DIR / "season_stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"season_stats_{season}.json"
    if out_path.exists():
        print(f"  {out_path.name} already exists, skipping")
        return

    data = _get_paginated("season_stats", {"season": season})
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Saved {len(data)} season stat rows ({season}) to {out_path.name}")


def fetch_team_season_stats(season: int):
    """Fetch team season aggregate stats."""
    out_dir = config.RAW_DIR / "team_season_stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"team_season_stats_{season}.json"
    if out_path.exists():
        print(f"  {out_path.name} already exists, skipping")
        return

    data = _get("teams/season_stats", {"season": season})
    items = data.get("data", data) if isinstance(data, dict) else data
    with open(out_path, "w") as f:
        json.dump(items, f, indent=2)
    count = len(items) if isinstance(items, list) else "?"
    print(f"  Saved {count} team season stats ({season}) to {out_path.name}")


def fetch_standings(season: int):
    """Fetch standings for a season."""
    out_dir = config.RAW_DIR / "standings"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"standings_{season}.json"
    if out_path.exists():
        print(f"  {out_path.name} already exists, skipping")
        return

    data = _get("standings", {"season": season})
    items = data.get("data", data) if isinstance(data, dict) else data
    with open(out_path, "w") as f:
        json.dump(items, f, indent=2)
    count = len(items) if isinstance(items, list) else "?"
    print(f"  Saved {count} standings rows ({season}) to {out_path.name}")


def fetch_odds(season: int):
    """Fetch betting odds for all games in a season.

    Requires game IDs, so games must be fetched first.
    """
    out_dir = config.RAW_DIR / "odds"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"odds_{season}.json"
    if out_path.exists():
        print(f"  {out_path.name} already exists, skipping")
        return

    # Load game IDs for this season
    games_path = config.RAW_DIR / "games" / f"games_{season}_regular.json"
    if not games_path.exists():
        print(f"  No games file for {season}, fetch games first")
        return

    with open(games_path) as f:
        games = json.load(f)
    game_ids = [g["id"] for g in games]

    # Fetch odds in batches of 25 game IDs
    all_odds = []
    batch_size = 25
    for i in range(0, len(game_ids), batch_size):
        batch = game_ids[i:i + batch_size]
        params = {"game_ids[]": batch}
        data = _get_paginated("odds", params)
        all_odds.extend(data)
        if (i // batch_size + 1) % 20 == 0:
            print(f"    {i + batch_size}/{len(game_ids)} games, {len(all_odds)} odds rows")

    with open(out_path, "w") as f:
        json.dump(all_odds, f, indent=2)
    print(f"  Saved {len(all_odds)} odds rows ({season}) to {out_path.name}")


def fetch_plate_appearances(season: int):
    """Fetch pitch-by-pitch plate appearance data for all games in a season.

    This is the richest data — Statcast-level. Requires GOAT tier.
    Games must be fetched first.
    """
    out_dir = config.RAW_DIR / "plate_appearances" / str(season)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load game IDs
    games_path = config.RAW_DIR / "games" / f"games_{season}_regular.json"
    if not games_path.exists():
        print(f"  No games file for {season}, fetch games first")
        return

    with open(games_path) as f:
        games = json.load(f)
    game_ids = [g["id"] for g in games]

    # Skip already fetched
    existing = {int(p.stem) for p in out_dir.glob("*.json")}
    to_fetch = [gid for gid in game_ids if gid not in existing]
    print(f"  Plate appearances {season}: {len(existing)} done, {len(to_fetch)} remaining")

    failed = 0
    for i, gid in enumerate(to_fetch):
        try:
            data = _get("plate_appearances", {"game_id": gid})
            items = data.get("data", data) if isinstance(data, dict) else data
            with open(out_dir / f"{gid}.json", "w") as f:
                json.dump(items, f)
        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"    Game {gid} failed: {e}")

        if (i + 1) % 100 == 0:
            print(f"    {i + 1}/{len(to_fetch)} fetched ({failed} failed)")

    total = len(existing) + len(to_fetch) - failed
    print(f"  Done: {total} games with PA data for {season}")


def fetch_plays(season: int):
    """Fetch play-by-play data for all games in a season. Requires GOAT tier."""
    out_dir = config.RAW_DIR / "plays" / str(season)
    out_dir.mkdir(parents=True, exist_ok=True)

    games_path = config.RAW_DIR / "games" / f"games_{season}_regular.json"
    if not games_path.exists():
        print(f"  No games file for {season}, fetch games first")
        return

    with open(games_path) as f:
        games = json.load(f)
    game_ids = [g["id"] for g in games]

    existing = {int(p.stem) for p in out_dir.glob("*.json")}
    to_fetch = [gid for gid in game_ids if gid not in existing]
    print(f"  Plays {season}: {len(existing)} done, {len(to_fetch)} remaining")

    failed = 0
    for i, gid in enumerate(to_fetch):
        try:
            data = _get_paginated("plays", {"game_id": gid})
            with open(out_dir / f"{gid}.json", "w") as f:
                json.dump(data, f)
        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"    Game {gid} failed: {e}")

        if (i + 1) % 100 == 0:
            print(f"    {i + 1}/{len(to_fetch)} fetched ({failed} failed)")

    total = len(existing) + len(to_fetch) - failed
    print(f"  Done: {total} games with play data for {season}")


def fetch_injuries():
    """Fetch current injury report."""
    out_path = config.RAW_DIR / "injuries.json"
    data = _get_paginated("player_injuries")
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Saved {len(data)} injury records to {out_path}")


# ── Main ──

ENDPOINTS = {
    "teams": lambda _: fetch_teams(),
    "players": lambda _: fetch_players(),
    "games": fetch_games,
    "stats": fetch_stats,
    "season_stats": fetch_season_stats,
    "team_season_stats": fetch_team_season_stats,
    "standings": fetch_standings,
    "odds": fetch_odds,
    "plate_appearances": fetch_plate_appearances,
    "plays": fetch_plays,
    "injuries": lambda _: fetch_injuries(),
}


def fetch_all(season: int | None = None):
    """Fetch all endpoints for specified season(s)."""
    seasons = [season] if season else config.SEASONS

    # Non-season endpoints
    print("Fetching teams...")
    fetch_teams()
    print("Fetching active players...")
    fetch_players()

    for s in seasons:
        print(f"\n{'='*60}")
        print(f"Season {s}")
        print(f"{'='*60}")

        print(f"Fetching games...")
        fetch_games(s)
        print(f"Fetching per-game stats...")
        fetch_stats(s)
        print(f"Fetching season stats...")
        fetch_season_stats(s)
        print(f"Fetching team season stats...")
        fetch_team_season_stats(s)
        print(f"Fetching standings...")
        fetch_standings(s)
        print(f"Fetching odds...")
        fetch_odds(s)
        print(f"Fetching plate appearances (Statcast)...")
        fetch_plate_appearances(s)
        print(f"Fetching plays...")
        fetch_plays(s)

    print(f"\nFetching injuries...")
    fetch_injuries()
    print("\nAll done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch MLB data from BallDontLie API")
    parser.add_argument("--season", type=int, default=None,
                        help="Season year (e.g. 2024). Omit for all seasons.")
    parser.add_argument("--endpoint", type=str, default=None,
                        choices=list(ENDPOINTS.keys()),
                        help="Fetch only this endpoint")
    args = parser.parse_args()

    if args.endpoint:
        fn = ENDPOINTS[args.endpoint]
        if args.endpoint in ("teams", "players", "injuries"):
            fn(None)
        else:
            seasons = [args.season] if args.season else config.SEASONS
            for s in seasons:
                print(f"Fetching {args.endpoint} for {s}...")
                fn(s)
    else:
        fetch_all(args.season)
