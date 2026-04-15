"""CLOB REST client for Polymarket price queries.

Used for initial price fetch and periodic reconciliation alongside
the WebSocket streaming feed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Iterable

import aiohttp

from trading.polymarket.types import Level, OrderBook


def _parse_decimal(value: Any) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _parse_levels(raw_levels: Iterable[Any]) -> list[Level]:
    levels: list[Level] = []
    for entry in raw_levels:
        if isinstance(entry, dict):
            price = entry.get("price")
            size = entry.get("size")
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            price, size = entry[0], entry[1]
        else:
            continue
        if price is None or size is None:
            continue
        levels.append(Level(price=_parse_decimal(price), size=_parse_decimal(size)))
    return levels


@dataclass
class ClobRestClient:
    base_url: str
    _session: aiohttp.ClientSession | None = None
    _owns_session: bool = False

    async def __aenter__(self) -> "ClobRestClient":
        if self._session is None:
            self._session = aiohttp.ClientSession()
            self._owns_session = True
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._owns_session and self._session is not None:
            await self._session.close()

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        if self._session is None:
            raise RuntimeError("ClientSession not initialized — use async with")
        url = f"{self.base_url.rstrip('/')}{path}"
        async with self._session.get(url, params=params) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def get_book(self, token_id: str) -> OrderBook:
        data = await self._get("/book", params={"token_id": token_id})
        if isinstance(data, dict) and "data" in data:
            data = data["data"]
        if not isinstance(data, dict):
            raise ValueError("Unexpected CLOB book response")

        bids = _parse_levels(data.get("bids", []))
        asks = _parse_levels(data.get("asks", []))
        market_id = data.get("market_id") or data.get("condition_id") or "unknown"
        ts_raw = data.get("ts") or data.get("timestamp")
        if ts_raw is None:
            ts = datetime.now(timezone.utc)
        else:
            try:
                # CLOB returns millisecond epoch timestamps as strings
                ts_num = float(ts_raw)
                if ts_num > 1e12:
                    ts_num /= 1000  # ms → s
                ts = datetime.fromtimestamp(ts_num, tz=timezone.utc)
            except (ValueError, TypeError, OSError):
                try:
                    ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                except ValueError:
                    ts = datetime.now(timezone.utc)

        return OrderBook(
            market_id=str(market_id),
            token_id=token_id,
            ts=ts,
            bids=bids,
            asks=asks,
            book_hash=data.get("hash") or data.get("book_hash"),
            tick_size=_parse_decimal(data["tick_size"]) if data.get("tick_size") else None,
        )

    async def get_price(self, token_id: str, side: str) -> Decimal:
        data = await self._get("/price", params={"token_id": token_id, "side": side})
        if isinstance(data, dict) and "price" in data:
            return _parse_decimal(data["price"])
        raise ValueError("Unexpected price response")

    async def get_midpoint(self, token_id: str) -> Decimal:
        data = await self._get("/midpoint", params={"token_id": token_id})
        if isinstance(data, dict):
            if "mid" in data:
                return _parse_decimal(data["mid"])
            if "midpoint" in data:
                return _parse_decimal(data["midpoint"])
        raise ValueError("Unexpected midpoint response")
