"""Model analysis API routes."""
from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from trading.server import shared_state as state

router = APIRouter(prefix="/api")


@router.get("/sports/{sport}/analysis")
async def api_analysis(sport: str):
    provider = state.providers.get(sport)
    if not provider:
        return JSONResponse({"error": f"Unknown sport: {sport}"}, 404)
    if not provider.is_loaded():
        return JSONResponse({"error": f"{provider.sport_name} model not loaded"}, 503)

    analysis = provider.get_analysis()
    if analysis is None:
        return JSONResponse({"error": "Analysis data not available"}, 404)

    return asdict(analysis)
