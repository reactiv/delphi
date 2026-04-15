"""Settings API routes."""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from trading.server import settings as server_settings

router = APIRouter(prefix="/api")


@router.get("/settings")
async def api_settings_get():
    return server_settings.get()


@router.patch("/settings")
async def api_settings_patch(request: Request):
    body = await request.json()
    changes = {}
    if "bet_size_usd" in body:
        changes["bet_size_usd"] = body["bet_size_usd"]
    if "edge_threshold_pp" in body:
        changes["edge_threshold_pp"] = body["edge_threshold_pp"]
    if not changes:
        return JSONResponse({"error": "No valid fields to update"}, 400)
    updated = server_settings.update(changes)
    return updated
