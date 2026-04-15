"""WebSocket client for Polymarket CLOB streaming data.

Connects to the Polymarket CLOB WebSocket feed, subscribes to
market asset IDs, and yields book snapshots + price change events.
Auto-reconnects on disconnect.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, AsyncIterator

import websockets

logger = logging.getLogger(__name__)


@dataclass
class MarketWsConfig:
    wss_url: str
    subscribe_channel: str = "market"
    asset_ids_key: str = "assets_ids"
    reconnect_delay: float = 2.0


class MarketWsClient:
    def __init__(self, config: MarketWsConfig) -> None:
        self.config = config

    def _market_url(self) -> str:
        base = self.config.wss_url.rstrip("/")
        if base.endswith("/market"):
            return base
        if base.endswith("/ws"):
            return f"{base}/market"
        return f"{base}/ws/market"

    async def _subscribe(
        self, websocket: websockets.WebSocketClientProtocol, asset_ids: list[str]
    ) -> None:
        payload = {
            self.config.asset_ids_key: asset_ids,
            "type": self.config.subscribe_channel,
        }
        await websocket.send(json.dumps(payload))

    async def stream(self, asset_ids: list[str]) -> AsyncIterator[dict[str, Any]]:
        url = self._market_url()
        logger.info("Connecting to Polymarket WS: %s (%d assets)", url, len(asset_ids))
        async with websockets.connect(url, ping_interval=20) as websocket:
            await self._subscribe(websocket, asset_ids)
            logger.info("Subscribed to %d assets", len(asset_ids))
            async for message in websocket:
                yield json.loads(message)

    async def stream_forever(self, asset_ids: list[str]) -> AsyncIterator[dict[str, Any]]:
        """Stream with auto-reconnect on failure."""
        while True:
            try:
                async for message in self.stream(asset_ids):
                    yield message
            except Exception as exc:
                logger.warning(
                    "Polymarket WS disconnected: %s — reconnecting in %.1fs",
                    exc,
                    self.config.reconnect_delay,
                )
                await asyncio.sleep(self.config.reconnect_delay)
