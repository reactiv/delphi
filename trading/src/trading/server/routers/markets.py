"""Polymarket market data and WebSocket price streaming routes."""
from __future__ import annotations

from fastapi import APIRouter
from starlette.websockets import WebSocket, WebSocketDisconnect

from trading.server import shared_state as state

router = APIRouter()


@router.get("/api/markets")
async def api_markets():
    if not state.poly_manager:
        return {"markets": [], "prices": {}}
    return {
        "markets": [
            {"condition_id": m.condition_id, "question": m.question,
             "sport": m.sport, "event_id": m.event_id, "yes_team": m.yes_team_name}
            for m in state.poly_manager.markets
        ],
        "prices": {
            eid: {"bid": round(p.best_bid, 4), "ask": round(p.best_ask, 4), "mid": round(p.midpoint, 4)}
            for eid, p in state.poly_manager.get_all_prices().items()
        },
    }


@router.websocket("/ws/prices")
async def ws_prices(websocket: WebSocket):
    if not state.poly_manager:
        await websocket.close(code=1008, reason="Polymarket not active")
        return
    await websocket.accept()
    state.poly_manager.subscribe(websocket)
    try:
        await state.poly_manager.send_snapshot(websocket)
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        state.poly_manager.unsubscribe(websocket)
