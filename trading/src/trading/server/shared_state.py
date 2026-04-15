"""Shared mutable state for the trading server.

Populated during app lifespan, accessed by router modules.
"""
from __future__ import annotations

providers: dict[str, object] = {}
refreshing: dict[str, bool] = {}
poly_manager = None  # PolyPriceManager | None
trade_tracker = None
