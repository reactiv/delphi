"""Multi-sport prediction and trading server."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from trading.config import ACTIVE_SPORTS, FRONTEND_ORIGIN
from trading.polymarket import db as poly_db
from trading.polymarket.config import PolyConfig
from trading.polymarket.price_manager import PolyPriceManager
from trading.polymarket.types import PolyMarket
from trading.server import shared_state as state
from trading.server.routers import analysis, markets, predictions, settings_routes, trading_routes

logger = logging.getLogger(__name__)

SERVER_DIR = Path(__file__).resolve().parent


# ── Provider init ─────────────────────────────────────────────────────

def _init_providers():
    for slug in ACTIVE_SPORTS:
        try:
            if slug == "mlb":
                from trading.providers.mlb import MlbProvider
                provider = MlbProvider()
            elif slug == "cricket":
                from trading.providers.cricket import CricketProvider
                provider = CricketProvider()
            else:
                logger.warning("Unknown sport slug: %s", slug)
                continue
            provider.load()
            state.providers[slug] = provider
            state.refreshing[slug] = False
            logger.info("Loaded provider: %s (%s)", provider.sport_name,
                        "ready" if provider.is_loaded() else "no state")
        except Exception as e:
            logger.error("Failed to init provider %s: %s", slug, e)


# ── Polymarket startup ────────────────────────────────────────────────

async def _start_polymarket():
    """Discover Polymarket markets for all sports and start price streaming."""
    poly_config = PolyConfig.from_env()
    state.poly_manager = PolyPriceManager(poly_config)

    all_markets: list[PolyMarket] = []

    try:
        mlb = state.providers.get("mlb")
        if mlb and mlb.is_loaded():
            all_markets.extend(await _discover_mlb_markets(poly_config))
    except Exception as exc:
        logger.warning("MLB market discovery failed: %s", exc)

    try:
        cricket = state.providers.get("cricket")
        if cricket and cricket.is_loaded():
            all_markets.extend(await _discover_cricket_markets(poly_config))
    except Exception as exc:
        logger.warning("Cricket market discovery failed: %s", exc)

    if all_markets:
        logger.info("Mapped %d total Polymarket markets", len(all_markets))
        for m in all_markets:
            event_date = m.slug_date.isoformat() if m.slug_date else date.today().isoformat()
            poly_db.save_mapping(
                sport=m.sport, event_id=m.event_id, event_date=event_date,
                team1_name=m.team1_name, team2_name=m.team2_name,
                team1_abbr="", team2_abbr="",
                condition_id=m.condition_id, yes_token=m.yes_token,
                no_token=m.no_token, yes_team_name=m.yes_team_name,
                question=m.question,
            )
        state.poly_manager.set_markets(all_markets)
        await state.poly_manager.start()

        if poly_config.has_trading_creds:
            from trading.polymarket.trade_tracker import TradeTracker
            state.trade_tracker = TradeTracker(
                funder_address=poly_config.funder_address,
                gamma_base_url=poly_config.gamma_base_url,
            )
            await state.trade_tracker.start()
    else:
        logger.info("No Polymarket markets found for any sport")


async def _discover_mlb_markets(poly_config: PolyConfig) -> list[PolyMarket]:
    """Discover and match MLB Polymarket markets using mlb.polymarket.gamma."""
    from mlb.polymarket.gamma import GammaClient
    from mlb.server.fetch_upcoming import fetch_games_for_date

    today = date.today()
    tomorrow = today + timedelta(days=1)
    US_EASTERN = ZoneInfo("US/Eastern")

    def _bdl_to_us_date(iso_str, fallback):
        if not iso_str:
            return fallback
        try:
            dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(US_EASTERN).date()
        except (ValueError, TypeError):
            return fallback

    async with GammaClient(poly_config.gamma_base_url) as gamma:
        mlb_markets = await gamma.find_mlb_markets(today)
        mlb_markets += await gamma.find_mlb_markets(tomorrow)

    if not mlb_markets:
        return []

    game_by_teams_date = {}
    for d in [today, tomorrow]:
        for g in fetch_games_for_date(d):
            game_date = _bdl_to_us_date(g.date, d)
            key = (frozenset({g.home_team_id, g.away_team_id}), game_date)
            game_by_teams_date.setdefault(key, []).append({
                "game_id": g.game_id, "home_team_id": g.home_team_id,
                "away_team_id": g.away_team_id, "date": g.date,
                "home_name": g.home_team_name, "away_name": g.away_team_name,
            })

    result = []
    used_ids: set[int] = set()
    for m in mlb_markets:
        if not (m.yes_team_id and m.home_team_id):
            continue
        market_date = m.slug_date or today
        team_key = frozenset({m.yes_team_id, m.home_team_id})
        game_list = game_by_teams_date.get((team_key, market_date))
        if not game_list and m.away_team_id:
            team_key = frozenset({m.yes_team_id, m.away_team_id})
            game_list = game_by_teams_date.get((team_key, market_date))
        if not game_list:
            continue
        game_list.sort(key=lambda g: g["date"])
        gi = next((g for g in game_list if g["game_id"] not in used_ids), None)
        if not gi:
            continue
        used_ids.add(gi["game_id"])

        result.append(PolyMarket(
            condition_id=m.condition_id,
            question=m.question,
            yes_token=m.yes_token,
            no_token=m.no_token,
            tick_size=m.tick_size,
            end_date=m.end_date,
            slug_date=m.slug_date,
            sport="mlb",
            event_id=str(gi["game_id"]),
            team1_name=gi["home_name"],
            team2_name=gi["away_name"],
            yes_team_name=gi["home_name"] if m.yes_team_id == gi["home_team_id"] else gi["away_name"],
            game_id=gi["game_id"],
            yes_team_id=m.yes_team_id,
            home_team_id=gi["home_team_id"],
            away_team_id=gi["away_team_id"],
        ))

    return result


# Polymarket slug abbreviation -> Cricsheet team name
_CRICIPL_TEAMS = {
    "che": "Chennai Super Kings", "mum": "Mumbai Indians",
    "roy": "Royal Challengers Bengaluru", "kol": "Kolkata Knight Riders",
    "raj": "Rajasthan Royals", "sun": "Sunrisers Hyderabad",
    "del": "Delhi Capitals", "guj": "Gujarat Titans",
    "luc": "Lucknow Super Giants", "pun": "Punjab Kings",
}


async def _discover_cricket_markets(poly_config: PolyConfig) -> list[PolyMarket]:
    """Discover IPL match markets from Polymarket Gamma API."""
    import re
    import json as _json
    import aiohttp
    from decimal import Decimal

    all_events = []
    for offset in range(0, 2500, 500):
        try:
            url = f"{poly_config.gamma_base_url}/events"
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params={
                    "tag_slug": "cricket", "closed": "false",
                    "limit": "500", "offset": str(offset),
                }) as resp:
                    events = await resp.json()
            all_events.extend(events)
            if len(events) < 500:
                break
        except Exception as exc:
            logger.warning("Gamma cricket fetch failed at offset %d: %s", offset, exc)
            break

    ipl_events = [
        ev for ev in all_events
        if ev.get("slug", "").startswith("cricipl-")
        and re.match(r"cricipl-[a-z]+-[a-z]+-\d{4}-\d{2}-\d{2}$", ev.get("slug", ""))
    ]

    logger.info("Found %d IPL match events (from %d cricket events)",
                len(ipl_events), len(all_events))

    result = []
    for ev in ipl_events:
        slug = ev.get("slug", "")
        title = ev.get("title", ev.get("question", ""))
        markets_list = ev.get("markets", [])
        if not markets_list:
            continue

        ml_market = next((m for m in markets_list
                          if m.get("slug", m.get("market_slug", "")) == slug), markets_list[0])

        condition_id = ml_market.get("conditionId", ml_market.get("condition_id"))
        if not condition_id:
            continue

        raw_ids = ml_market.get("clobTokenIds") or ml_market.get("clob_token_ids") or []
        if isinstance(raw_ids, str):
            try:
                clob_token_ids = _json.loads(raw_ids)
            except (ValueError, TypeError):
                continue
        else:
            clob_token_ids = raw_ids
        if len(clob_token_ids) < 2:
            continue

        outcomes = ml_market.get("outcomes", "[]")
        if isinstance(outcomes, str):
            outcomes = _json.loads(outcomes)

        parts = slug.split("-")
        if len(parts) >= 5:
            team1_abbr = parts[1]
            team2_abbr = parts[2]
            slug_date_str = "-".join(parts[3:6])
        else:
            continue

        team1_name = _CRICIPL_TEAMS.get(team1_abbr, outcomes[0] if outcomes else "")
        team2_name = _CRICIPL_TEAMS.get(team2_abbr, outcomes[1] if len(outcomes) > 1 else "")
        yes_team_name = outcomes[0] if outcomes else team1_name

        try:
            slug_date = date.fromisoformat(slug_date_str)
        except ValueError:
            continue

        tick_size = Decimal("0.01")
        raw_tick = ml_market.get("minimum_tick_size") or ml_market.get("tick_size")
        if raw_tick:
            try:
                tick_size = Decimal(str(raw_tick))
            except Exception:
                pass

        result.append(PolyMarket(
            condition_id=str(condition_id),
            question=str(title),
            yes_token=str(clob_token_ids[0]),
            no_token=str(clob_token_ids[1]),
            tick_size=tick_size,
            slug_date=slug_date,
            sport="cricket",
            event_id=slug,
            team1_name=team1_name,
            team2_name=team2_name,
            yes_team_name=yes_team_name,
        ))

    return result


# ── Lifespan ──────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_providers()
    poly_db.init_db()

    poly_task = asyncio.create_task(_start_polymarket())
    yield

    if state.trade_tracker:
        await state.trade_tracker.shutdown()
    if state.poly_manager:
        await state.poly_manager.shutdown()
    poly_task.cancel()
    try:
        await poly_task
    except asyncio.CancelledError:
        pass


# ── App ───────────────────────────────────────────────────────────────

app = FastAPI(title="Delphi Trading Platform", lifespan=lifespan)

# CORS for frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_ORIGIN],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routers
app.include_router(predictions.router)
app.include_router(trading_routes.router)
app.include_router(markets.router)
app.include_router(analysis.router)
app.include_router(settings_routes.router)

# Serve frontend dist/ in production (when built)
FRONTEND_DIST = SERVER_DIR.parent.parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")


def run():
    import uvicorn
    uvicorn.run("trading.server.app:app", host="0.0.0.0", port=8002, reload=True)


if __name__ == "__main__":
    run()
