"""FastAPI server for MLB game predictions with live Polymarket prices."""
from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.websockets import WebSocket, WebSocketDisconnect

from mlb import config
from mlb.polymarket import db as poly_db
from mlb.polymarket.config import PolyConfig
from mlb.polymarket.gamma import GammaClient
from mlb.polymarket.price_manager import PolyPriceManager
from mlb.polymarket.trade_tracker import TradeTracker
from mlb.server import analysis as server_analysis
from mlb.server.fetch_upcoming import fetch_games_for_date, fetch_odds_for_games
from mlb.server import settings as server_settings
from mlb.server.state import DEFAULT_STATE_PATH, EloState
from mlb.server.sync import sync_season

logger = logging.getLogger(__name__)

SERVER_DIR = Path(__file__).resolve().parent

# Global state
_state: EloState | None = None
_teams: dict[int, dict] = {}
_players: dict[int, dict] = {}
_refreshing = False
_poly_manager: PolyPriceManager | None = None
_trade_tracker: TradeTracker | None = None


def _load_lookups():
    global _teams, _players
    teams_df = pd.read_parquet(config.PARSED_DIR / "teams.parquet")
    _teams = {
        int(r["team_id"]): {
            "abbr": r["abbreviation"],
            "name": r["display_name"],
            "short_name": r.get("short_name", r["abbreviation"]),
        }
        for _, r in teams_df.iterrows()
    }
    players_path = config.PARSED_DIR / "players.parquet"
    if players_path.exists():
        players_df = pd.read_parquet(players_path)
        _players = {
            int(r["player_id"]): {
                "name": r["full_name"],
                "position": r.get("position", ""),
                "throws": r.get("throws", "R"),
            }
            for _, r in players_df.iterrows()
        }


def _load_state():
    global _state
    if DEFAULT_STATE_PATH.exists():
        _state = EloState.load(DEFAULT_STATE_PATH)
        print(f"Loaded Elo state (built {_state.built_at})")
    else:
        print(f"No Elo state found at {DEFAULT_STATE_PATH}. POST /api/refresh to build.")


US_EASTERN = ZoneInfo("US/Eastern")


def _bdl_to_us_date(iso_str: str, fallback: date) -> date:
    """Convert BDL ISO datetime to US/Eastern calendar date."""
    if not iso_str:
        return fallback
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(US_EASTERN).date()
    except (ValueError, TypeError):
        return fallback


async def _discover_poly_markets(
    poly_config: PolyConfig,
    existing_game_ids: set[int] | None = None,
) -> list[PolyMarket]:
    """Discover and match Polymarket MLB markets for today + tomorrow.

    Returns mapped PolyMarket objects. If existing_game_ids is provided,
    skips markets for games already tracked.
    """
    existing_game_ids = existing_game_ids or set()
    today = date.today()
    tomorrow = today + timedelta(days=1)

    async with GammaClient(poly_config.gamma_base_url) as gamma:
        markets_today = await gamma.find_mlb_markets(today)
        markets_tomorrow = await gamma.find_mlb_markets(tomorrow)
    markets = markets_today + markets_tomorrow

    if not markets:
        return []

    # Build game lookup: (team pair, US-Eastern date) → games
    game_by_teams_date: dict[tuple[frozenset[int], date], list[dict]] = {}
    for d in [today, tomorrow]:
        for g in fetch_games_for_date(d):
            game_date = _bdl_to_us_date(g.date, d)
            key = (frozenset({g.home_team_id, g.away_team_id}), game_date)
            game_by_teams_date.setdefault(key, []).append({
                "game_id": g.game_id,
                "home_team_id": g.home_team_id,
                "away_team_id": g.away_team_id,
                "date": g.date,
                "game_date": game_date,
            })

    mapped_markets = []
    used_game_ids: set[int] = set(existing_game_ids)
    for m in markets:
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
        game_info = None
        for gi in game_list:
            if gi["game_id"] not in used_game_ids:
                game_info = gi
                break
        if not game_info:
            continue
        used_game_ids.add(game_info["game_id"])
        mapped_markets.append(PolyMarket(
            condition_id=m.condition_id,
            question=m.question,
            yes_token=m.yes_token,
            no_token=m.no_token,
            tick_size=m.tick_size,
            end_date=m.end_date,
            slug_date=m.slug_date,
            game_id=game_info["game_id"],
            yes_team_id=m.yes_team_id,
            home_team_id=game_info["home_team_id"],
            away_team_id=game_info["away_team_id"],
        ))

    return mapped_markets


def _save_market_mappings(markets: list[PolyMarket]) -> None:
    """Persist market mappings to DB."""
    today = date.today()
    for m in markets:
        game_date = (
            m.slug_date.isoformat() if m.slug_date
            else m.end_date[:10] if m.end_date
            else today.isoformat()
        )
        poly_db.save_mapping(
            game_id=m.game_id,
            game_date=game_date,
            home_team_id=m.home_team_id or 0,
            away_team_id=m.away_team_id or 0,
            home_abbr="",
            away_abbr="",
            poly_slug="",
            condition_id=m.condition_id,
            yes_token=m.yes_token,
            no_token=m.no_token,
            yes_team_id=m.yes_team_id,
            question=m.question,
        )


async def _start_polymarket():
    """Discover MLB markets on Polymarket and start streaming prices."""
    global _poly_manager
    poly_config = PolyConfig.from_env()
    _poly_manager = PolyPriceManager(poly_config)

    try:
        mapped_markets = await _discover_poly_markets(poly_config)

        if mapped_markets:
            logger.info("Mapped %d Polymarket markets to today's + tomorrow's games", len(mapped_markets))
            _save_market_mappings(mapped_markets)
            _poly_manager.set_markets(mapped_markets)
            await _poly_manager.start()

            # Start trade tracker if we have trading credentials
            if poly_config.has_trading_creds:
                global _trade_tracker
                _trade_tracker = TradeTracker(
                    funder_address=poly_config.funder_address,
                    gamma_base_url=poly_config.gamma_base_url,
                )
                await _trade_tracker.start()
        else:
            logger.info("No Polymarket markets matched today's games")

    except Exception as exc:
        logger.warning("Polymarket startup failed (non-fatal): %s", exc)


async def _refresh_poly_markets_loop(interval_s: float = 600.0):
    """Periodically check for new Polymarket markets and add them to the stream."""
    poly_config = PolyConfig.from_env()
    while True:
        await asyncio.sleep(interval_s)
        if not _poly_manager:
            continue
        try:
            existing_ids = {m.game_id for m in _poly_manager.markets}
            new_markets = await _discover_poly_markets(poly_config, existing_ids)
            if new_markets:
                _save_market_mappings(new_markets)
                added = await _poly_manager.add_markets(new_markets)
                if added:
                    logger.info("Market refresh: added %d new markets", added)
        except Exception as exc:
            logger.warning("Market refresh failed: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    poly_db.init_db()
    _load_lookups()
    _load_state()

    # Start Polymarket streaming (non-blocking, failures are non-fatal)
    poly_task = asyncio.create_task(_start_polymarket())
    # Periodic market refresh (picks up new markets every 10 min)
    refresh_task = asyncio.create_task(_refresh_poly_markets_loop(600.0))

    yield

    # Shutdown
    refresh_task.cancel()
    if _trade_tracker:
        await _trade_tracker.shutdown()
    if _poly_manager:
        await _poly_manager.shutdown()
    poly_task.cancel()
    for t in [poly_task, refresh_task]:
        try:
            await t
        except asyncio.CancelledError:
            pass


app = FastAPI(title="MLB Predictions", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=SERVER_DIR / "static"), name="static")
templates = Jinja2Templates(directory=SERVER_DIR / "templates")


def _parse_date(date_str: str | None) -> date | None:
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError:
        return None


# Need to import PolyMarket for type annotation in _start_polymarket
from mlb.polymarket.types import PolyMarket  # noqa: E402


def _build_predictions(target_date: date | None = None) -> dict:
    """Fetch games and run predictions."""
    if _state is None:
        return {"error": "Model state not loaded. POST /api/refresh to build.", "games": []}

    actual_date = target_date or date.today()
    games = fetch_games_for_date(actual_date)

    # Fetch live sportsbook odds
    game_ids = [g.game_id for g in games]
    try:
        odds_map = fetch_odds_for_games(game_ids)
    except Exception as exc:
        logger.warning("Odds fetch failed: %s", exc)
        odds_map = {}

    # Build mapping of game_id -> poly market for edge calculation
    poly_market_map: dict[int, PolyMarket] = {}
    if _poly_manager:
        for m in _poly_manager.markets:
            if m.game_id is not None:
                poly_market_map[m.game_id] = m

    predictions = []

    for g in games:
        home_sp_id = g.home_sp.id if g.home_sp else None
        away_sp_id = g.away_sp.id if g.away_sp else None
        home_lineup_ids = [p.id for p in g.home_lineup] if g.home_lineup else None
        away_lineup_ids = [p.id for p in g.away_lineup] if g.away_lineup else None

        game_season = actual_date.year

        pred = _state.predict_game(
            home_team_id=g.home_team_id,
            away_team_id=g.away_team_id,
            venue=g.venue,
            home_sp=home_sp_id,
            away_sp=away_sp_id,
            home_lineup=home_lineup_ids,
            away_lineup=away_lineup_ids,
            season=game_season,
        )

        home_elo = _state.elo.get(g.home_team_id, 1500.0)
        away_elo = _state.elo.get(g.away_team_id, 1500.0)

        home_sp_info = None
        if g.home_sp:
            home_sp_info = {
                "id": g.home_sp.id,
                "name": g.home_sp.name,
                "throws": g.home_sp.throws,
                "rgs": round(_state.pitcher_rgs.get(g.home_sp.id, 45.0), 1),
            }
        away_sp_info = None
        if g.away_sp:
            away_sp_info = {
                "id": g.away_sp.id,
                "name": g.away_sp.name,
                "throws": g.away_sp.throws,
                "rgs": round(_state.pitcher_rgs.get(g.away_sp.id, 45.0), 1),
            }

        # Enrich with Polymarket data
        poly_data = {"has_market": False, "bid": 0, "ask": 0, "mid": 0, "spread": 0, "edge": 0, "home_prob": 0}
        if _poly_manager:
            price = _poly_manager.get_price(g.game_id)
            market = poly_market_map.get(g.game_id)
            if price and market:
                # Convert poly midpoint to home win probability
                # yes_token price = P(yes_team wins)
                # If yes_team is the home team, poly_home_prob = midpoint
                # If yes_team is the away team, poly_home_prob = 1 - midpoint
                if market.yes_team_id == g.home_team_id:
                    poly_home_prob = price.midpoint
                else:
                    poly_home_prob = 1.0 - price.midpoint

                edge = round((pred.home_win_prob - poly_home_prob) * 100, 1)
                _poly_manager.set_model_prob(g.game_id, pred.home_win_prob)
                poly_data = {
                    "has_market": True,
                    "bid": round(price.best_bid, 4),
                    "ask": round(price.best_ask, 4),
                    "mid": round(price.midpoint, 4),
                    "spread": round(price.spread, 4),
                    "home_prob": round(poly_home_prob, 4),
                    "edge": edge,
                }

        # Enrich with sportsbook odds
        odds = odds_map.get(g.game_id)
        odds_data = {"has_odds": False, "home_prob": 0, "away_prob": 0, "home_ml": 0, "away_ml": 0, "num_books": 0, "edge": 0}
        if odds:
            odds_data = {
                "has_odds": True,
                "home_prob": odds.home_prob,
                "away_prob": odds.away_prob,
                "home_ml": odds.home_ml,
                "away_ml": odds.away_ml,
                "num_books": odds.num_books,
                "edge": round((pred.home_win_prob - odds.home_prob) * 100, 1),
            }

        predictions.append({
            "game_id": g.game_id,
            "date": g.date,
            "status": g.status,
            "venue": g.venue,
            "home": {
                "id": g.home_team_id,
                "abbr": g.home_team_abbr,
                "name": g.home_team_name,
                "elo": round(home_elo, 1),
            },
            "away": {
                "id": g.away_team_id,
                "abbr": g.away_team_abbr,
                "name": g.away_team_name,
                "elo": round(away_elo, 1),
            },
            "home_sp": home_sp_info,
            "away_sp": away_sp_info,
            "home_lineup_count": len(g.home_lineup),
            "away_lineup_count": len(g.away_lineup),
            "home_win_prob": pred.home_win_prob,
            "away_win_prob": pred.away_win_prob,
            "tradeable": pred.tradeable,
            "confidence": pred.confidence,
            "components": pred.components,
            "poly": poly_data,
            "odds": odds_data,
        })

    predictions.sort(key=lambda p: p["date"])

    # Enrich with trade/position data for game cards
    game_ids = [p["game_id"] for p in predictions]
    trades_by_game = poly_db.get_trades_by_game_ids(game_ids)
    positions_by_game = poly_db.get_positions_by_game_ids(game_ids)
    for p in predictions:
        gid = p["game_id"]
        game_trades = trades_by_game.get(gid, [])
        game_positions = positions_by_game.get(gid, [])
        p["trades"] = {
            "count": len(game_trades),
            "filled": len([t for t in game_trades if t["status"] in ("filled", "settled")]),
            "total_cost": round(sum(t.get("poly_cost_usd") or 0 for t in game_trades), 2),
            "realized_pnl": round(sum(t.get("realized_pnl") or 0 for t in game_trades if t.get("realized_pnl")), 2),
        }
        p["positions"] = {
            "count": len(game_positions),
            "total_size": round(sum(pos.get("size") or 0 for pos in game_positions), 2),
            "total_value": round(sum(pos.get("current_value") or 0 for pos in game_positions), 2),
            "pnl": round(sum(pos.get("pnl") or 0 for pos in game_positions), 2),
        }

    return {
        "date": actual_date.isoformat(),
        "state_built_at": _state.built_at if _state else None,
        "poly_active": _poly_manager is not None and len(_poly_manager.markets) > 0,
        "games": predictions,
    }


@app.get("/", response_class=HTMLResponse)
async def index(request: Request, dt: str = Query(default=None, alias="date")):
    target_date = _parse_date(dt)
    data = _build_predictions(target_date)
    actual = _parse_date(data["date"]) or date.today()
    data["prev_date"] = (actual - timedelta(days=1)).isoformat()
    data["next_date"] = (actual + timedelta(days=1)).isoformat()
    data["settings"] = server_settings.get()
    return templates.TemplateResponse(request, "index.html", data)


@app.get("/api/predictions")
async def api_predictions(dt: str = Query(default=None, alias="date")):
    target_date = _parse_date(dt)
    if dt and not target_date:
        return JSONResponse({"error": "Invalid date format. Use YYYY-MM-DD."}, 400)
    return _build_predictions(target_date)


@app.post("/api/refresh")
async def api_refresh(sync: bool = True):
    """Rebuild model state. If sync=true (default), fetch new data first."""
    global _state, _refreshing
    if _refreshing:
        return JSONResponse({"status": "already_refreshing"}, 409)

    _refreshing = True

    def _do_refresh():
        global _state, _refreshing
        try:
            if sync:
                new_state = sync_season()
            else:
                new_state = EloState.build_from_history()
                new_state.save()
            _state = new_state
            print(f"State rebuilt at {new_state.built_at}")
        except Exception as e:
            print(f"Refresh failed: {e}")
        finally:
            _refreshing = False

    thread = threading.Thread(target=_do_refresh, daemon=True)
    thread.start()

    action = "syncing + rebuilding" if sync else "rebuilding"
    return JSONResponse({"status": action}, 202)


@app.get("/api/state")
async def api_state():
    if _state is None:
        return {"loaded": False}
    return {
        "loaded": True,
        "built_at": _state.built_at,
        "current_season": _state.current_season,
        "num_teams": len(_state.elo),
        "num_pitchers": len(_state.pitcher_rgs),
        "num_batters": len(_state.batter_woba),
    }


@app.get("/api/markets")
async def api_markets():
    """Return current Polymarket market mappings (debug/info)."""
    if not _poly_manager:
        return {"markets": [], "prices": {}}
    return {
        "markets": [
            {
                "condition_id": m.condition_id,
                "question": m.question,
                "game_id": m.game_id,
                "yes_team_id": m.yes_team_id,
                "yes_token": m.yes_token[:12] + "...",
            }
            for m in _poly_manager.markets
        ],
        "prices": {
            str(gid): {
                "bid": round(p.best_bid, 4),
                "ask": round(p.best_ask, 4),
                "mid": round(p.midpoint, 4),
            }
            for gid, p in _poly_manager.get_all_prices().items()
        },
    }


@app.websocket("/ws/prices")
async def ws_prices(websocket: WebSocket):
    """Stream live Polymarket prices to browser clients."""
    if not _poly_manager:
        await websocket.close(code=1008, reason="Polymarket not active")
        return

    await websocket.accept()
    _poly_manager.subscribe(websocket)
    try:
        await _poly_manager.send_snapshot(websocket)
        while True:
            # Keep connection alive — client sends pings
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _poly_manager.unsubscribe(websocket)


@app.post("/api/trade")
async def api_trade(game_id: int, side: str, size_usd: float | None = None):
    """Place a trade on Polymarket for a game.

    Records signal context (model/market/book prices, edge) before execution,
    then reconciles with the fill result.
    """
    if size_usd is None:
        size_usd = server_settings.get()["bet_size_usd"]

    if not _poly_manager:
        return JSONResponse({"error": "Polymarket not active"}, 503)

    # Find the market for this game
    market = None
    for m in _poly_manager.markets:
        if m.game_id == game_id:
            market = m
            break
    if not market:
        return JSONResponse({"error": f"No Polymarket market for game {game_id}"}, 404)

    # Get current prices
    price = _poly_manager.get_price(game_id)
    if not price or price.midpoint <= 0:
        return JSONResponse({"error": "No price data available"}, 503)

    model_prob = _poly_manager._model_probs.get(game_id)
    if model_prob is None:
        return JSONResponse({"error": "No model prediction available"}, 503)

    # Compute market home_prob from poly midpoint
    if market.yes_team_id == market.home_team_id:
        poly_home_prob = price.midpoint
    else:
        poly_home_prob = 1.0 - price.midpoint

    edge = (model_prob - poly_home_prob) * 100
    min_edge = server_settings.get()["edge_threshold_pp"]
    if abs(edge) < min_edge:
        return JSONResponse(
            {"error": f"Edge too small ({abs(edge):.1f}pp < {min_edge}pp minimum)"}, 400
        )

    # Get sportsbook prob for signal recording
    try:
        odds_map = fetch_odds_for_games([game_id])
        book_prob = odds_map[game_id].home_prob if game_id in odds_map else 0
    except Exception:
        book_prob = 0

    # NegRisk market: each team has its own outcome token with a BUY order book.
    # clobTokenIds[0] ("yes_token") = one team, clobTokenIds[1] ("no_token") = other team.
    # To back either side, BUY the corresponding outcome token.
    if side not in ("home", "away"):
        return JSONResponse({"error": "side must be 'home' or 'away'"}, 400)

    trade_side = "buy"
    backing_yes_team = (
        (side == "home" and market.yes_team_id == market.home_team_id)
        or (side == "away" and market.yes_team_id == market.away_team_id)
    )
    token_id = market.yes_token if backing_yes_team else market.no_token

    # Determine dry_run from config
    poly_config = PolyConfig.from_env()

    # Get the actual book price for the token we're trading.
    # The price_manager streams the yes_token; for the other token, fetch via REST.
    if backing_yes_team:
        token_ask = price.best_ask
    else:
        # Fetch live ask for the other outcome token
        from mlb.polymarket.clob_rest import ClobRestClient
        try:
            async with ClobRestClient(base_url="https://clob.polymarket.com") as rest:
                book = await rest.get_book(token_id)
                token_ask = float(min(l.price for l in book.asks)) if book.asks else (1.0 - price.best_bid)
        except Exception as exc:
            logger.warning("Failed to fetch book for token %s: %s", token_id[:12], exc)
            token_ask = 1.0 - price.best_bid  # fallback: complement of yes_token bid

    limit = token_ask + 0.02

    # 1. Record trade intent with signal context
    trade_id = poly_db.insert_trade(
        game_id=game_id,
        condition_id=market.condition_id,
        token_id=token_id,
        question=market.question,
        side=trade_side,
        team_side=side,
        model_prob=round(model_prob, 4),
        market_prob=round(poly_home_prob, 4),
        book_prob=round(book_prob, 4),
        edge_pp=round(edge, 1),
        size_usd=size_usd,
        limit_price=round(limit, 4),
        dry_run=poly_config.dry_run,
    )
    try:
        from mlb.polymarket.executor import MlbTradeExecutor

        executor = MlbTradeExecutor.from_env()
        result = await executor.place_trade(
            token_id=token_id,
            side=trade_side,
            size_usd=size_usd,
            limit_price=limit,
        )

        # 3. Update trade record with fill details
        poly_db.update_trade_fill(
            trade_id=trade_id,
            status="filled" if result.success else "failed",
            poly_order_id=result.order_id,
            poly_size_matched=result.size_matched,
            poly_fill_price=result.avg_price,
            poly_cost_usd=round(result.size_matched * (result.avg_price or 0), 4),
            error=result.error if not result.success else None,
        )

        return {
            "trade_id": trade_id,
            "success": result.success,
            "order_id": result.order_id,
            "status": result.status,
            "size_matched": result.size_matched,
            "avg_price": result.avg_price,
            "edge_pp": round(edge, 1),
            "error": result.error,
        }
    except Exception as exc:
        poly_db.update_trade_fill(
            trade_id=trade_id, status="failed", error=str(exc),
        )
        return JSONResponse({"error": str(exc)}, 500)


@app.get("/trades", response_class=HTMLResponse)
async def trades_page(request: Request):
    """Trades & positions page (MLB only)."""
    trades = poly_db.get_trades(limit=100)
    positions = poly_db.get_positions(active_only=False)

    # Filter to MLB only — positions with a game_id were matched to MLB games
    positions = [p for p in positions if p.get("game_id") is not None]

    # Compute summary stats
    filled = [t for t in trades if t["status"] == "filled"]
    settled = [t for t in trades if t["status"] == "settled"]
    total_cost = sum(t.get("poly_cost_usd") or 0 for t in filled + settled)
    realized_pnl = sum(t.get("realized_pnl") or 0 for t in settled)
    active_positions = [p for p in positions if p.get("size", 0) > 0]
    unrealized_pnl = sum(p.get("pnl") or 0 for p in active_positions)

    summary = {
        "total_trades": len(trades),
        "filled": len(filled),
        "settled": len(settled),
        "pending": len([t for t in trades if t["status"] == "pending"]),
        "failed": len([t for t in trades if t["status"] == "failed"]),
        "total_cost": round(total_cost, 2),
        "realized_pnl": round(realized_pnl, 2),
        "unrealized_pnl": round(unrealized_pnl, 2),
        "active_positions": len(active_positions),
    }

    return templates.TemplateResponse(request, "trades.html", {
        "trades": trades,
        "positions": active_positions,
        "summary": summary,
    })


@app.get("/api/trades")
async def api_trades(limit: int = Query(default=50)):
    """Return recent trades from DB."""
    return poly_db.get_trades(limit=limit)


@app.get("/api/positions")
async def api_positions():
    """Return current positions (synced from Poly Data API)."""
    return poly_db.get_positions(active_only=False)


@app.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request):
    """Settings page."""
    return templates.TemplateResponse(request, "settings.html", {
        "settings": server_settings.get(),
        "saved": False,
    })


@app.post("/settings", response_class=HTMLResponse)
async def settings_save(request: Request):
    """Save settings."""
    form = await request.form()
    changes = {}
    if "bet_size_usd" in form:
        changes["bet_size_usd"] = float(form["bet_size_usd"])
    if "edge_threshold_pp" in form:
        changes["edge_threshold_pp"] = float(form["edge_threshold_pp"])
    updated = server_settings.update(changes)
    return templates.TemplateResponse(request, "settings.html", {
        "settings": updated,
        "saved": True,
    })


@app.get("/api/settings")
async def api_settings():
    return server_settings.get()


@app.get("/analysis", response_class=HTMLResponse)
async def analysis_page(request: Request, season: int | None = None):
    """Error analysis page: model vs market performance."""
    data = server_analysis.build_analysis(season=season)
    return templates.TemplateResponse(request, "analysis.html", data)


@app.post("/api/analysis/rebuild")
async def api_analysis_rebuild(season: int | None = None):
    """Force rebuild analysis cache for a season."""
    data = server_analysis.build_analysis(season=season, force=True)
    return {"season": data["season"], "n_games": data["summary"].get("n_games", 0)}


def run():
    import uvicorn
    uvicorn.run("mlb.server.app:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    run()
