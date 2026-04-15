"""Prediction and sport registry API routes."""
from __future__ import annotations

import logging
import threading
from datetime import date, datetime, timedelta

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from trading.polymarket import db as poly_db
from trading.server import shared_state as state

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


def _parse_date(date_str: str | None) -> date | None:
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError:
        return None


def _enrich_with_poly(predictions: list, sport_slug: str) -> dict:
    """Add Polymarket price/edge data to predictions."""
    if not state.poly_manager:
        return {"poly_active": False}

    market_map = {m.event_id: m for m in state.poly_manager.markets
                  if m.sport == sport_slug and m.event_id}

    if not market_map:
        return {"poly_active": False}

    for p in predictions:
        eid = p["game_id"]
        price = state.poly_manager.get_price(eid)
        market = market_map.get(eid)
        if price and market:
            if market.yes_team_name == p["team1"]["name"]:
                team1_prob = price.midpoint
            else:
                team1_prob = 1.0 - price.midpoint
            edge = round((p["team1_win_prob"] - team1_prob) * 100, 1)
            state.poly_manager.set_model_prob(eid, p["team1_win_prob"])
            p["poly"] = {
                "has_market": True,
                "bid": round(price.best_bid, 4),
                "ask": round(price.best_ask, 4),
                "mid": round(price.midpoint, 4),
                "home_prob": round(team1_prob, 4),
                "edge": edge,
            }
        else:
            p["poly"] = {"has_market": False}

    return {"poly_active": len(market_map) > 0}


def _enrich_with_trades(predictions: list, sport_slug: str) -> None:
    """Add trade/position data to predictions."""
    event_ids = [p["game_id"] for p in predictions]
    trades_by_event = poly_db.get_trades_by_event_ids(event_ids)
    positions_by_event = poly_db.get_positions_by_event_ids(event_ids)
    for p in predictions:
        eid = p["game_id"]
        game_trades = trades_by_event.get(eid, [])
        game_positions = positions_by_event.get(eid, [])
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


def build_predictions(sport_slug: str, target_date: date | None = None) -> dict:
    provider = state.providers.get(sport_slug)
    if not provider:
        return {"error": f"Sport '{sport_slug}' not available", "games": []}
    if not provider.is_loaded():
        return {"error": f"{provider.sport_name} model not loaded", "games": []}

    actual_date = target_date or date.today()
    game_preds = provider.get_predictions(actual_date)

    if not game_preds and sport_slug == "cricket" and hasattr(provider, "get_nearest_date"):
        nearest = provider.get_nearest_date(actual_date)
        if nearest and nearest != actual_date:
            actual_date = nearest
            game_preds = provider.get_predictions(actual_date)

    predictions = []
    for g in game_preds:
        predictions.append({
            "game_id": g.game_id,
            "date": g.date,
            "status": g.status,
            "venue": g.venue,
            "team1": {"name": g.team1.name, "abbr": g.team1.abbr, "rating": g.team1.rating},
            "team2": {"name": g.team2.name, "abbr": g.team2.abbr, "rating": g.team2.rating},
            "team1_win_prob": g.team1_win_prob,
            "team2_win_prob": g.team2_win_prob,
            "components": [{"label": c.label, "value": c.value} for c in g.components],
            "confidence": g.confidence,
            "result": g.result,
            "extra": g.extra,
            "poly": {"has_market": False},
            "trades": {"count": 0, "filled": 0, "total_cost": 0, "realized_pnl": 0},
            "positions": {"count": 0, "total_size": 0, "total_value": 0, "pnl": 0},
        })

    poly_info = _enrich_with_poly(predictions, sport_slug)
    _enrich_with_trades(predictions, sport_slug)

    return {
        "sport": sport_slug,
        "sport_name": provider.sport_name,
        "team1_label": provider.team1_label,
        "team2_label": provider.team2_label,
        "date": actual_date.isoformat(),
        "state_info": provider.state_info(),
        "poly_active": poly_info.get("poly_active", False),
        "games": predictions,
    }


# ── Routes ────────────────────────────────────────────────────────────


@router.get("/sports")
async def api_sports():
    return [
        {
            "slug": slug,
            "name": p.sport_name,
            "loaded": p.is_loaded(),
            "team1_label": p.team1_label,
            "team2_label": p.team2_label,
            "state_info": p.state_info(),
        }
        for slug, p in state.providers.items()
    ]


@router.get("/sports/{sport}/predictions")
async def api_predictions(sport: str, dt: str = Query(default=None, alias="date")):
    if sport not in state.providers:
        return JSONResponse({"error": f"Unknown sport: {sport}"}, 404)
    target_date = _parse_date(dt)
    if dt and not target_date:
        return JSONResponse({"error": "Invalid date. Use YYYY-MM-DD."}, 400)
    return build_predictions(sport, target_date)


@router.get("/sports/{sport}/state")
async def api_state(sport: str):
    provider = state.providers.get(sport)
    if not provider:
        return JSONResponse({"error": f"Unknown sport: {sport}"}, 404)
    return provider.state_info()


@router.post("/sports/{sport}/refresh")
async def api_refresh(sport: str):
    provider = state.providers.get(sport)
    if not provider:
        return JSONResponse({"error": f"Unknown sport: {sport}"}, 404)
    if state.refreshing.get(sport):
        return JSONResponse({"status": "already_refreshing"}, 409)
    state.refreshing[sport] = True

    def _do_refresh():
        try:
            provider.refresh()
        except Exception as e:
            logger.error("%s refresh failed: %s", provider.sport_name, e)
        finally:
            state.refreshing[sport] = False

    threading.Thread(target=_do_refresh, daemon=True).start()
    return JSONResponse({"status": "rebuilding"}, 202)
