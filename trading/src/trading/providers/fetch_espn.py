"""Fetch cricket fixtures and playing XI from ESPN Cricinfo API.

Public endpoints, no auth required. Playing XI available at toss time
(~30 min before match start).
"""
from __future__ import annotations

import json
import logging
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from datetime import date

logger = logging.getLogger(__name__)

SCOREBOARD_URL = "https://site.web.api.espn.com/apis/site/v2/sports/cricket/{league_id}/scoreboard"
SUMMARY_URL = "https://site.web.api.espn.com/apis/site/v2/sports/cricket/{league_id}/summary"

# ESPN league IDs
LEAGUE_IDS = {
    "IPL": 8048,
    "BBL": 8044,
    "PSL": 8679,
    "CPL": 8207,
    "SA20": 14492,
    "T20 Blast": 8053,
    "The Hundred": 14732,
}

# ESPN team name → Cricsheet team name (only where they differ)
_TEAM_NAME_MAP = {
    "Royal Challengers Bengaluru": "Royal Challengers Bangalore",
}


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())


@dataclass
class PlayerInfo:
    espn_id: str
    name: str
    role: str = ""  # "Batsman", "Bowler", "Allrounder", "WK-Batsman"


@dataclass
class CricketFixture:
    """A scheduled or completed cricket match from ESPN."""
    match_id: int
    date: str               # ISO datetime e.g. "2026-04-14T14:00Z"
    venue: str
    city: str
    team1_name: str         # home team / listed first
    team2_name: str
    team1_abbr: str
    team2_abbr: str
    team1_espn_id: str
    team2_espn_id: str
    status: str             # "scheduled", "in_progress", "completed"
    league: str
    description: str = ""
    result: str = ""        # e.g. "CSK won by 5 wickets"


@dataclass
class MatchDetail:
    """Match detail including toss and playing XI (post-toss)."""
    fixture: CricketFixture
    toss_winner: str | None = None
    toss_decision: str | None = None  # "bat" or "field"
    team1_xi: list[PlayerInfo] = field(default_factory=list)
    team2_xi: list[PlayerInfo] = field(default_factory=list)


def _map_team_name(espn_name: str) -> str:
    """Map ESPN team name to Cricsheet name."""
    return _TEAM_NAME_MAP.get(espn_name, espn_name)


def _parse_status(status_type: str, status_name: str) -> str:
    s = (status_type or "").lower()
    if "pre" in s or "scheduled" in s:
        return "scheduled"
    if "progress" in s or "live" in s or "in" in s:
        return "in_progress"
    return "completed"


def fetch_fixtures(target_date: date, league: str = "IPL") -> list[CricketFixture]:
    """Fetch all matches for a date from ESPN scoreboard API.

    Works for any league in LEAGUE_IDS. Defaults to IPL.
    """
    league_id = LEAGUE_IDS.get(league, 8048)
    date_str = target_date.strftime("%Y%m%d")
    url = f"{SCOREBOARD_URL.format(league_id=league_id)}?dates={date_str}"

    try:
        data = _fetch_json(url)
    except Exception as e:
        logger.error("ESPN scoreboard fetch failed: %s", e)
        return []

    fixtures = []
    for event in data.get("events", []):
        match_id = int(event.get("id", 0))
        comp = event.get("competitions", [{}])[0]

        # Teams: competitors[0] = home, competitors[1] = away
        competitors = comp.get("competitors", [])
        if len(competitors) < 2:
            continue

        home = competitors[0] if competitors[0].get("homeAway") == "home" else competitors[1]
        away = competitors[1] if competitors[0].get("homeAway") == "home" else competitors[0]

        home_team = home.get("team", {})
        away_team = away.get("team", {})

        venue_obj = comp.get("venue", {})
        venue = venue_obj.get("fullName", "")
        city = venue_obj.get("address", {}).get("city", "")

        status_obj = comp.get("status", event.get("status", {}))
        status_type_obj = status_obj.get("type", {})

        result = ""
        notes = comp.get("notes", [])
        if notes:
            result = notes[0].get("headline", "")
        if not result:
            status_detail = status_obj.get("type", {}).get("detail", "")
            if "won" in status_detail.lower():
                result = status_detail

        fixtures.append(CricketFixture(
            match_id=match_id,
            date=event.get("date", ""),
            venue=venue,
            city=city,
            team1_name=_map_team_name(home_team.get("displayName", "")),
            team2_name=_map_team_name(away_team.get("displayName", "")),
            team1_abbr=home_team.get("abbreviation", ""),
            team2_abbr=away_team.get("abbreviation", ""),
            team1_espn_id=str(home_team.get("id", "")),
            team2_espn_id=str(away_team.get("id", "")),
            status=_parse_status(
                status_type_obj.get("name", ""),
                status_type_obj.get("description", ""),
            ),
            league=league,
            description=comp.get("note", event.get("name", "")),
            result=result,
        ))

    return fixtures


def fetch_match_detail(match_id: int, league: str = "IPL") -> MatchDetail | None:
    """Fetch playing XI and toss result from ESPN summary API.

    Returns None if the API call fails. Playing XI is empty pre-toss.
    """
    league_id = LEAGUE_IDS.get(league, 8048)
    url = f"{SUMMARY_URL.format(league_id=league_id)}?event={match_id}"

    try:
        data = _fetch_json(url)
    except Exception as e:
        logger.error("ESPN summary fetch failed for %d: %s", match_id, e)
        return None

    # Parse header for fixture info
    header = data.get("header", {})
    comps = header.get("competitions", [{}])
    comp = comps[0] if comps else {}

    competitors = comp.get("competitors", [])
    if len(competitors) < 2:
        return None

    home = competitors[0] if competitors[0].get("homeAway") == "home" else competitors[1]
    away = competitors[1] if competitors[0].get("homeAway") == "home" else competitors[0]

    home_team = home.get("team", {})
    away_team = away.get("team", {})

    venue_obj = comp.get("venue", {}) if "venue" in comp else {}
    # Fall back to gameInfo for venue
    game_info = data.get("gameInfo", {})
    if not venue_obj:
        venue_obj = game_info.get("venue", {})

    status_obj = comp.get("status", {}).get("type", {})

    fixture = CricketFixture(
        match_id=match_id,
        date=header.get("competitions", [{}])[0].get("date", ""),
        venue=venue_obj.get("fullName", ""),
        city=venue_obj.get("address", {}).get("city", ""),
        team1_name=_map_team_name(home_team.get("displayName", "")),
        team2_name=_map_team_name(away_team.get("displayName", "")),
        team1_abbr=home_team.get("abbreviation", ""),
        team2_abbr=away_team.get("abbreviation", ""),
        team1_espn_id=str(home_team.get("id", "")),
        team2_espn_id=str(away_team.get("id", "")),
        status=_parse_status(status_obj.get("name", ""), status_obj.get("description", "")),
        league="IPL",
    )

    # Parse toss from notes (type="toss")
    toss_winner = None
    toss_decision = None
    for note in data.get("notes", []):
        if note.get("type") == "toss":
            toss_text = note.get("text", "").lower()
            if "elected to bat" in toss_text or "opt to bat" in toss_text:
                toss_decision = "bat"
            elif ("elected to field" in toss_text or "opt to field" in toss_text
                  or "elected to bowl" in toss_text or "opt to bowl" in toss_text):
                toss_decision = "field"
            for name in [fixture.team1_name, fixture.team2_name]:
                if name.lower() in toss_text:
                    toss_winner = name
                    break
            # Fallback: fuzzy match — check if most words of a team name appear
            if toss_winner is None:
                toss_prefix = toss_text.split("elected")[0].split("opt")[0].strip(" ,")
                for name in [fixture.team1_name, fixture.team2_name]:
                    words = name.lower().split()
                    if sum(1 for w in words if w in toss_prefix) >= len(words) - 1:
                        toss_winner = name
                        break
            break

    # Parse playing XI from rosters
    team1_xi = []
    team2_xi = []
    for roster_entry in data.get("rosters", []):
        home_away = roster_entry.get("homeAway", "")
        team_id = str(roster_entry.get("team", {}).get("id", ""))
        players = []
        for p in roster_entry.get("roster", []):
            if not p.get("starter", True):
                continue
            athlete = p.get("athlete", {})
            pos = p.get("position", {})
            players.append(PlayerInfo(
                espn_id=str(athlete.get("id", "")),
                name=athlete.get("displayName", athlete.get("battingName", "")),
                role=pos.get("name", ""),
            ))
        # Cap at 11 — IPL impact subs can push roster to 12
        players = players[:11]
        if team_id == fixture.team1_espn_id or home_away == "home":
            team1_xi = players
        else:
            team2_xi = players

    return MatchDetail(
        fixture=fixture,
        toss_winner=toss_winner,
        toss_decision=toss_decision,
        team1_xi=team1_xi,
        team2_xi=team2_xi,
    )


def fetch_fixtures_multi(target_date: date, leagues: list[str] | None = None) -> list[CricketFixture]:
    """Fetch fixtures across multiple leagues for a date."""
    if leagues is None:
        leagues = list(LEAGUE_IDS.keys())
    all_fixtures = []
    for league in leagues:
        all_fixtures.extend(fetch_fixtures(target_date, league))
    return all_fixtures
