"""Trade execution, trade history, and position routes."""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from trading.polymarket import db as poly_db
from trading.server import shared_state as state
from trading.server import settings as server_settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


@router.post("/sports/{sport}/trade")
async def api_trade(sport: str, event_id: str, side: str, size_usd: Optional[float] = None):
    if size_usd is None:
        size_usd = server_settings.get()["bet_size_usd"]
    if not state.poly_manager:
        return JSONResponse({"error": "Polymarket not active"}, 503)

    market = next((m for m in state.poly_manager.markets
                   if m.event_id == event_id and m.sport == sport), None)
    if not market:
        return JSONResponse({"error": f"No Polymarket market for {event_id}"}, 404)

    price = state.poly_manager.get_price(event_id)
    if not price or price.midpoint <= 0:
        return JSONResponse({"error": "No price data"}, 503)

    model_prob = state.poly_manager._model_probs.get(event_id)
    if model_prob is None:
        return JSONResponse({"error": "No model prediction"}, 503)

    if market.yes_team_name == market.team1_name:
        team1_prob = price.midpoint
    else:
        team1_prob = 1.0 - price.midpoint

    edge = (model_prob - team1_prob) * 100
    if abs(edge) < 3.0:
        return JSONResponse({"error": f"Edge too small ({abs(edge):.1f}pp)"}, 400)
    if side not in ("team1", "team2"):
        return JSONResponse({"error": "side must be 'team1' or 'team2'"}, 400)

    backing_yes = (
        (side == "team1" and market.yes_team_name == market.team1_name)
        or (side == "team2" and market.yes_team_name == market.team2_name)
    )
    token_id = market.yes_token if backing_yes else market.no_token

    from trading.polymarket.config import PolyConfig as _PC
    from trading.polymarket.executor import TradeExecutor
    from trading.polymarket.clob_rest import ClobRestClient

    poly_config = _PC.from_env()

    if backing_yes:
        token_ask = price.best_ask
    else:
        try:
            async with ClobRestClient(base_url="https://clob.polymarket.com") as rest:
                book = await rest.get_book(token_id)
                token_ask = float(min(l.price for l in book.asks)) if book.asks else (1.0 - price.best_bid)
        except Exception:
            token_ask = 1.0 - price.best_bid

    limit = token_ask + 0.02

    trade_id = poly_db.insert_trade(
        sport=sport, event_id=event_id, condition_id=market.condition_id,
        token_id=token_id, question=market.question, side="buy", team_side=side,
        model_prob=round(model_prob, 4), market_prob=round(team1_prob, 4),
        book_prob=0, edge_pp=round(edge, 1),
        size_usd=size_usd, limit_price=round(limit, 4), dry_run=poly_config.dry_run,
    )

    try:
        executor = TradeExecutor.from_env()
        result = await executor.place_trade(
            token_id=token_id, side="buy", size_usd=size_usd, limit_price=limit,
        )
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
            "trade_id": trade_id, "success": result.success,
            "order_id": result.order_id, "size_matched": result.size_matched,
            "avg_price": result.avg_price, "edge_pp": round(edge, 1),
            "error": result.error,
        }
    except Exception as exc:
        poly_db.update_trade_fill(trade_id=trade_id, status="failed", error=str(exc))
        return JSONResponse({"error": str(exc)}, 500)


@router.get("/trades")
async def api_trades(sport: str = Query(default=None), limit: int = Query(default=100)):
    trades = poly_db.get_trades(limit=limit, sport=sport)
    return trades


@router.get("/positions")
async def api_positions(active_only: bool = Query(default=True), sport: str = Query(default=None)):
    positions = poly_db.get_positions(active_only=active_only, sport=sport)
    return positions
