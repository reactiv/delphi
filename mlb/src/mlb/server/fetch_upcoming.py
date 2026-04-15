"""Fetch upcoming games and lineups from BallDontLie API."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

import requests

from mlb import config

SESSION = requests.Session()
SESSION.headers.update({"Authorization": config.BDL_API_KEY})

_last_request_time = 0.0
_MIN_INTERVAL = 60.0 / config.BDL_RATE_LIMIT


def _get(endpoint: str, params: dict | None = None) -> dict:
    global _last_request_time
    elapsed = time.time() - _last_request_time
    if elapsed < _MIN_INTERVAL:
        time.sleep(_MIN_INTERVAL - elapsed)

    url = f"{config.BDL_BASE_URL}/{endpoint}"
    resp = SESSION.get(url, params=params or {}, timeout=30)
    _last_request_time = time.time()

    if resp.status_code == 429:
        retry_after = int(resp.headers.get("Retry-After", 60))
        time.sleep(retry_after)
        return _get(endpoint, params)

    resp.raise_for_status()
    return resp.json()


def _get_paginated(endpoint: str, params: dict | None = None) -> list[dict]:
    params = dict(params or {})
    params["per_page"] = config.BDL_PER_PAGE
    all_data = []
    for _ in range(100):
        data = _get(endpoint, params)
        items = data.get("data", [])
        all_data.extend(items)
        next_cursor = data.get("meta", {}).get("next_cursor")
        if not next_cursor or not items:
            break
        params["cursor"] = next_cursor
    return all_data


@dataclass
class PlayerInfo:
    id: int
    name: str
    throws: str  # "L" or "R"
    bats: str


@dataclass
class ScheduledGame:
    game_id: int
    date: str  # ISO datetime
    home_team_id: int
    home_team_abbr: str
    home_team_name: str
    away_team_id: int
    away_team_abbr: str
    away_team_name: str
    venue: str
    status: str
    home_sp: PlayerInfo | None = None
    away_sp: PlayerInfo | None = None
    home_lineup: list[PlayerInfo] = field(default_factory=list)
    away_lineup: list[PlayerInfo] = field(default_factory=list)


def _parse_throws(bats_throws: str | None) -> str:
    """Extract throwing hand from 'Left/Right' or 'Right/Right' format."""
    if not bats_throws:
        return "R"
    parts = bats_throws.split("/")
    if len(parts) >= 2:
        return "L" if parts[1].strip().startswith("L") else "R"
    return "R"


def _parse_bats(bats_throws: str | None) -> str:
    if not bats_throws:
        return "R"
    parts = bats_throws.split("/")
    if parts:
        h = parts[0].strip()
        if h.startswith("L"):
            return "L"
        if h.startswith("B") or h.startswith("S"):
            return "S"
    return "R"


def _player_from_entry(entry: dict) -> PlayerInfo:
    player = entry.get("player", {})
    bt = player.get("bats_throws", "")
    return PlayerInfo(
        id=player.get("id", 0),
        name=player.get("full_name", "Unknown"),
        throws=_parse_throws(bt),
        bats=_parse_bats(bt),
    )


def fetch_games_for_date(target_date: date | None = None) -> list[ScheduledGame]:
    """Fetch all games for a given date. Returns scheduled + in-progress + final."""
    if target_date is None:
        target_date = date.today()

    season = target_date.year
    date_str = target_date.isoformat()

    data = _get("games", {"seasons[]": season, "dates[]": date_str})
    raw_games = data.get("data", [])

    games = []
    for g in raw_games:
        home = g.get("home_team", {})
        away = g.get("away_team", {})
        games.append(ScheduledGame(
            game_id=g["id"],
            date=g.get("date", ""),
            home_team_id=home.get("id", 0),
            home_team_abbr=home.get("abbreviation", ""),
            home_team_name=home.get("display_name", g.get("home_team_name", "")),
            away_team_id=away.get("id", 0),
            away_team_abbr=away.get("abbreviation", ""),
            away_team_name=away.get("display_name", g.get("away_team_name", "")),
            venue=g.get("venue", ""),
            status=g.get("status", ""),
        ))

    if not games:
        return games

    # Fetch lineups + probable pitchers for all games
    game_ids = [g.game_id for g in games]
    lineup_entries = _get_paginated("lineups", {"game_ids[]": game_ids})

    # Index by game_id
    game_map = {g.game_id: g for g in games}

    for entry in lineup_entries:
        gid = entry.get("game_id")
        game = game_map.get(gid)
        if not game:
            continue

        team_id = entry.get("team", {}).get("id")
        is_pitcher = entry.get("is_probable_pitcher", False)
        batting_order = entry.get("batting_order")
        player_info = _player_from_entry(entry)

        if is_pitcher:
            if team_id == game.home_team_id:
                game.home_sp = player_info
            elif team_id == game.away_team_id:
                game.away_sp = player_info
        elif batting_order is not None:
            if team_id == game.home_team_id:
                game.home_lineup.append((batting_order, player_info))
            elif team_id == game.away_team_id:
                game.away_lineup.append((batting_order, player_info))

    # Sort lineups by batting order and flatten
    for game in games:
        if game.home_lineup:
            game.home_lineup = [p for _, p in sorted(game.home_lineup, key=lambda x: x[0])]
        if game.away_lineup:
            game.away_lineup = [p for _, p in sorted(game.away_lineup, key=lambda x: x[0])]

    return games


@dataclass
class GameOdds:
    """Vig-free median sportsbook odds for a game."""

    game_id: int
    home_prob: float  # vig-free median P(home wins)
    away_prob: float
    home_ml: int = 0  # median raw moneyline
    away_ml: int = 0
    num_books: int = 0


def _ml_to_prob(ml: int) -> float:
    """Convert American moneyline to implied probability."""
    if ml > 0:
        return 100.0 / (ml + 100.0)
    else:
        return abs(ml) / (abs(ml) + 100.0)


def fetch_odds_for_games(game_ids: list[int]) -> dict[int, GameOdds]:
    """Fetch live sportsbook odds from BDL, return vig-free median per game."""
    if not game_ids:
        return {}

    raw = _get_paginated("odds", {"game_ids[]": game_ids})

    # Group by game_id
    by_game: dict[int, list[dict]] = {}
    for entry in raw:
        gid = entry.get("game_id")
        if gid:
            by_game.setdefault(gid, []).append(entry)

    result: dict[int, GameOdds] = {}
    for gid, entries in by_game.items():
        home_probs: list[float] = []
        home_mls: list[int] = []
        away_mls: list[int] = []
        for e in entries:
            h_ml = e.get("moneyline_home_odds")
            a_ml = e.get("moneyline_away_odds")
            if h_ml is None or a_ml is None:
                continue
            h_ml, a_ml = int(h_ml), int(a_ml)
            # Per-book vig removal
            p_home = _ml_to_prob(h_ml)
            p_away = _ml_to_prob(a_ml)
            total = p_home + p_away
            if total > 0:
                fair_home = p_home / total
                home_probs.append(fair_home)
                home_mls.append(h_ml)
                away_mls.append(a_ml)

        if home_probs:
            home_probs.sort()
            mid = len(home_probs) // 2
            median_prob = (
                home_probs[mid]
                if len(home_probs) % 2
                else (home_probs[mid - 1] + home_probs[mid]) / 2
            )
            home_mls.sort()
            away_mls.sort()
            result[gid] = GameOdds(
                game_id=gid,
                home_prob=round(median_prob, 4),
                away_prob=round(1 - median_prob, 4),
                home_ml=home_mls[len(home_mls) // 2],
                away_ml=away_mls[len(away_mls) // 2],
                num_books=len(home_probs),
            )

    return result
