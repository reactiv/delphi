"""Gamma API client for Polymarket market discovery.

Finds MLB game markets and maps them to our predictions.

Discovery strategy:
  1. Search Gamma events API for slugs matching 'mlb-{away}-{home}-{date}'
  2. For each event, the first market is the moneyline (game winner)
  3. Get token IDs from `clobTokenIds` field in Gamma response
  4. Resolve which token maps to which team via CLOB API /markets/{condition_id}
     (the CLOB response has tokens with outcome names like "Texas Rangers")
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any

import aiohttp

from mlb.polymarket.types import PolyMarket

logger = logging.getLogger(__name__)

# Team alias map: lowercase alias → BDL team_id
# Covers city names, full names, abbreviations, and common nicknames.
TEAM_ALIASES: dict[str, int] = {
    # Arizona Diamondbacks
    "arizona": 1, "diamondbacks": 1, "d-backs": 1, "ari": 1, "az": 1,
    # Atlanta Braves
    "atlanta": 2, "braves": 2, "atl": 2,
    # Baltimore Orioles
    "baltimore": 3, "orioles": 3, "bal": 3, "o's": 3,
    # Boston Red Sox
    "boston": 4, "red sox": 4, "bos": 4,
    # Chicago Cubs
    "cubs": 5, "chc": 5,
    # Chicago White Sox
    "white sox": 6, "chw": 6, "cws": 6,
    # Cincinnati Reds
    "cincinnati": 7, "reds": 7, "cin": 7,
    # Cleveland Guardians
    "cleveland": 8, "guardians": 8, "cle": 8,
    # Colorado Rockies
    "colorado": 9, "rockies": 9, "col": 9,
    # Detroit Tigers
    "detroit": 10, "tigers": 10, "det": 10,
    # Houston Astros
    "houston": 11, "astros": 11, "hou": 11,
    # Kansas City Royals
    "kansas city": 12, "royals": 12, "kc": 12, "kcr": 12,
    # Los Angeles Angels
    "angels": 13, "laa": 13, "anaheim": 13,
    # Los Angeles Dodgers
    "dodgers": 14, "lad": 14,
    # Miami Marlins
    "miami": 15, "marlins": 15, "mia": 15,
    # Milwaukee Brewers
    "milwaukee": 16, "brewers": 16, "mil": 16,
    # Minnesota Twins
    "minnesota": 17, "twins": 17, "min": 17,
    # New York Mets
    "mets": 18, "nym": 18,
    # New York Yankees
    "yankees": 19, "nyy": 19,
    # Oakland Athletics
    "oakland": 20, "athletics": 20, "a's": 20, "oak": 20,
    # Philadelphia Phillies
    "philadelphia": 21, "phillies": 21, "phi": 21, "philly": 21,
    # Pittsburgh Pirates
    "pittsburgh": 22, "pirates": 22, "pit": 22,
    # San Diego Padres
    "san diego": 23, "padres": 23, "sd": 23,
    # San Francisco Giants
    "san francisco": 24, "giants": 24, "sf": 24,
    # Seattle Mariners
    "seattle": 25, "mariners": 25, "sea": 25,
    # St. Louis Cardinals
    "st. louis": 26, "st louis": 26, "cardinals": 26, "stl": 26,
    # Tampa Bay Rays
    "tampa bay": 27, "rays": 27, "tb": 27, "tbr": 27,
    # Texas Rangers
    "texas": 28, "rangers": 28, "tex": 28,
    # Toronto Blue Jays
    "toronto": 29, "blue jays": 29, "tor": 29, "jays": 29,
    # Washington Nationals
    "washington": 30, "nationals": 30, "was": 30, "wsh": 30, "nats": 30,
}

# Polymarket slug abbreviations → BDL team_id
SLUG_ABBR: dict[str, int] = {
    "ari": 1, "atl": 2, "bal": 3, "bos": 4, "chc": 5, "chw": 6, "cws": 6,
    "cin": 7, "cle": 8, "col": 9, "det": 10, "hou": 11, "kc": 12, "kcr": 12,
    "laa": 13, "lad": 14, "mia": 15, "mil": 16, "min": 17, "nym": 18,
    "nyy": 19, "oak": 20, "phi": 21, "pit": 22, "sd": 23, "sf": 24,
    "sea": 25, "stl": 26, "tb": 27, "tbr": 27, "tex": 28, "tor": 29,
    "was": 30, "wsh": 30,
}


def _parse_decimal(value: Any, default: Decimal = Decimal("0.01")) -> Decimal:
    if value is None:
        return default
    return Decimal(str(value)) if not isinstance(value, Decimal) else value


def _get_first(d: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in d:
            return d[key]
    return None


def _extract_team_id(text: str) -> int | None:
    """Try to match text fragment to a team ID via aliases."""
    text_lower = text.strip().lower()
    for alias in sorted(TEAM_ALIASES.keys(), key=len, reverse=True):
        if alias in text_lower:
            return TEAM_ALIASES[alias]
    return None


def _parse_teams_from_question(question: str) -> tuple[int | None, int | None]:
    """Extract two team IDs from a Polymarket question string.

    Handles patterns like:
    - "Will the Yankees beat the Red Sox on April 12?"
    - "Yankees vs Red Sox - April 12"
    - "Texas Rangers vs. Los Angeles Dodgers"
    """
    for sep in [" vs. ", " vs ", " v ", " @ ", " beat ", " over ", " to win against "]:
        if sep in question.lower():
            parts = re.split(re.escape(sep), question, maxsplit=1, flags=re.IGNORECASE)
            if len(parts) == 2:
                team_a = _extract_team_id(parts[0])
                team_b = _extract_team_id(parts[1])
                if team_a and team_b and team_a != team_b:
                    return team_a, team_b

    # Fallback: find all team references
    found: list[int] = []
    q_lower = question.lower()
    used_positions: list[tuple[int, int]] = []
    for alias in sorted(TEAM_ALIASES.keys(), key=len, reverse=True):
        idx = q_lower.find(alias)
        if idx >= 0:
            end = idx + len(alias)
            if any(s <= idx < e or s < end <= e for s, e in used_positions):
                continue
            team_id = TEAM_ALIASES[alias]
            if team_id not in found:
                found.append(team_id)
                used_positions.append((idx, end))
            if len(found) == 2:
                return found[0], found[1]

    if len(found) == 2:
        return found[0], found[1]
    return (found[0] if found else None), None


def _parse_slug_teams(slug: str) -> tuple[int | None, int | None]:
    """Parse team IDs from Polymarket event slug like 'mlb-tex-lad-2026-04-10'."""
    match = re.match(r"mlb-([a-z]+)-([a-z]+)-\d{4}-\d{2}-\d{2}", slug)
    if not match:
        return None, None
    away_abbr = match.group(1)
    home_abbr = match.group(2)
    return SLUG_ABBR.get(away_abbr), SLUG_ABBR.get(home_abbr)


def _parse_slug_date(slug: str) -> date | None:
    """Extract game date from Polymarket slug like 'mlb-tex-lad-2026-04-10'."""
    match = re.search(r"(\d{4}-\d{2}-\d{2})", slug)
    if not match:
        return None
    try:
        return date.fromisoformat(match.group(1))
    except ValueError:
        return None


class GammaClient:
    """Client for the Polymarket Gamma API (market metadata)."""

    def __init__(self, base_url: str, clob_base_url: str = "https://clob.polymarket.com",
                 session: aiohttp.ClientSession | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.clob_base_url = clob_base_url.rstrip("/")
        self._session = session
        self._owns_session = session is None

    async def __aenter__(self) -> "GammaClient":
        if self._session is None:
            self._session = aiohttp.ClientSession()
            self._owns_session = True
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._owns_session and self._session is not None:
            await self._session.close()

    async def _get(self, path: str, params: dict[str, Any] | None = None,
                   base_url: str | None = None) -> Any:
        if self._session is None:
            raise RuntimeError("ClientSession not initialized — use async with")
        url = f"{base_url or self.base_url}{path}"
        async with self._session.get(url, params=params) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def get_events(self, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        data = await self._get("/events", params=params)
        if isinstance(data, dict) and "data" in data:
            return list(data["data"])
        if isinstance(data, list):
            return data
        raise ValueError("Unexpected Gamma events response")

    async def _get_clob_market(self, condition_id: str) -> dict[str, Any] | None:
        """Fetch market details from CLOB API to get token → outcome mapping."""
        try:
            return await self._get(
                f"/markets/{condition_id}",
                base_url=self.clob_base_url,
            )
        except Exception as exc:
            logger.debug("CLOB market lookup failed for %s: %s", condition_id[:20], exc)
            return None

    async def find_mlb_markets(self, target_date: date) -> list[PolyMarket]:
        """Find active Polymarket moneyline markets for MLB games on target_date.

        Strategy:
          1. Fetch all baseball events via tag_slug=baseball (same pattern as polybot)
          2. Filter for MLB game slugs matching target_date
          3. For each event, take the first market (moneyline / game winner)
          4. Get token IDs from clobTokenIds field
          5. Resolve outcome names via CLOB API to know which token = which team
        """
        date_str = target_date.isoformat()  # "2026-04-11"
        markets: list[PolyMarket] = []

        # Fetch all open baseball events (paginate with limit=500, same as polybot)
        all_events: list[dict[str, Any]] = []
        for offset in range(0, 2500, 500):
            try:
                events = await self.get_events(params={
                    "tag_slug": "baseball",
                    "closed": "false",
                    "limit": "500",
                    "offset": str(offset),
                })
                all_events.extend(events)
                if len(events) < 500:
                    break
            except Exception as exc:
                logger.warning("Gamma events fetch failed at offset %d: %s", offset, exc)
                break

        # Filter for MLB game events on target_date
        # Slug format: mlb-{away_abbr}-{home_abbr}-{YYYY-MM-DD}
        mlb_events = [
            ev for ev in all_events
            if ev.get("slug", "").startswith("mlb-")
            and date_str in ev.get("slug", "")
            and "world-series" not in ev.get("slug", "")
        ]

        logger.info(
            "Found %d MLB game events for %s (from %d baseball events)",
            len(mlb_events), date_str, len(all_events),
        )

        for ev in mlb_events:
            slug = ev.get("slug", "")
            title = ev.get("title", ev.get("question", ""))
            event_markets = ev.get("markets", [])
            if not event_markets:
                continue

            # Find the moneyline market: its slug matches the event slug exactly
            # (prop markets have suffixes like -nrfi, -spread-away-1pt5, -total-8pt5)
            ml_market = None
            for em in event_markets:
                em_slug = em.get("slug", em.get("market_slug", ""))
                if em_slug == slug:
                    ml_market = em
                    break
            if ml_market is None:
                # Fallback: pick market with no groupItemTitle (moneyline has none)
                for em in event_markets:
                    if not em.get("groupItemTitle"):
                        ml_market = em
                        break
            if ml_market is None:
                ml_market = event_markets[0]
            condition_id = ml_market.get("condition_id", ml_market.get("conditionId"))
            if not condition_id:
                continue

            # Get token IDs from clobTokenIds (may be a JSON string or list)
            import json as _json
            raw_ids = ml_market.get("clobTokenIds") or ml_market.get("clob_token_ids") or []
            if isinstance(raw_ids, str):
                try:
                    clob_token_ids = _json.loads(raw_ids)
                except (ValueError, TypeError):
                    clob_token_ids = []
            else:
                clob_token_ids = raw_ids
            if not clob_token_ids or len(clob_token_ids) < 2:
                logger.debug("No clobTokenIds for %s", slug)
                continue

            yes_token = str(clob_token_ids[0])
            no_token = str(clob_token_ids[1])

            # Parse teams and date from slug (most reliable)
            away_team_id, home_team_id = _parse_slug_teams(slug)
            slug_date = _parse_slug_date(slug)

            # Resolve which token maps to which team via CLOB API
            yes_team_id = away_team_id  # default: first team in slug = away = first token
            clob_data = await self._get_clob_market(condition_id)
            if clob_data:
                clob_tokens = clob_data.get("tokens", [])
                for ct in clob_tokens:
                    outcome = ct.get("outcome", "")
                    token_id = ct.get("token_id", "")
                    outcome_team_id = _extract_team_id(outcome)
                    if outcome_team_id and token_id:
                        if token_id == yes_token:
                            yes_team_id = outcome_team_id
                        elif token_id == no_token and outcome_team_id != yes_team_id:
                            pass  # no_token = the other team (implicit)

            # Fallback: parse from question text
            if not away_team_id or not home_team_id:
                away_team_id, home_team_id = _parse_teams_from_question(title)

            tick_size = _parse_decimal(
                ml_market.get("minimum_tick_size") or ml_market.get("tick_size"),
                default=Decimal("0.001"),
            )

            markets.append(
                PolyMarket(
                    condition_id=str(condition_id),
                    question=str(title),
                    yes_token=yes_token,
                    no_token=no_token,
                    tick_size=tick_size,
                    slug_date=slug_date,
                    yes_team_id=yes_team_id,
                    home_team_id=home_team_id,
                    away_team_id=away_team_id,
                )
            )

        logger.info("Resolved %d MLB moneyline markets for %s", len(markets), date_str)
        return markets
