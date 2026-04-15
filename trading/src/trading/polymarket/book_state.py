"""Order book state management for Polymarket tokens.

Maintains bid/ask levels per token, supports full snapshots and
incremental price_change updates from the CLOB WebSocket feed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from trading.polymarket.types import Level, OrderBook


def _parse_decimal(value: Any) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _levels_from_any(raw_levels: Any) -> list[Level]:
    if not raw_levels:
        return []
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


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        if value > 1e12:
            value = value / 1000
        return datetime.fromtimestamp(value, tz=timezone.utc)
    s = str(value)
    if s.isdigit():
        ts = int(s)
        if ts > 1e12:
            ts = ts / 1000
        return datetime.fromtimestamp(ts, tz=timezone.utc)
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


@dataclass
class BookState:
    market_id: str
    token_id: str
    bids: dict[Decimal, Decimal] = field(default_factory=dict)
    asks: dict[Decimal, Decimal] = field(default_factory=dict)
    book_hash: str | None = None
    tick_size: Decimal | None = None
    ts: datetime | None = None

    def apply_snapshot(self, msg: dict[str, Any]) -> None:
        bids = _levels_from_any(msg.get("bids", []))
        asks = _levels_from_any(msg.get("asks", []))
        self.bids = {level.price: level.size for level in bids}
        self.asks = {level.price: level.size for level in asks}
        self.book_hash = msg.get("hash") or msg.get("book_hash")
        if msg.get("tick_size") is not None:
            self.tick_size = _parse_decimal(msg["tick_size"])
        ts_raw = msg.get("ts") or msg.get("timestamp")
        if ts_raw is not None:
            self.ts = _parse_timestamp(ts_raw)

    def apply_price_change(self, change: dict[str, Any]) -> None:
        side_raw = change.get("side") or change.get("type") or change.get("action")
        side = str(side_raw).lower() if side_raw is not None else ""
        price = change.get("price") or change.get("price_level")
        size = change.get("size") or change.get("quantity")
        if price is None or size is None:
            return
        price_dec = _parse_decimal(price)
        size_dec = _parse_decimal(size)
        book = self.bids if side in {"bid", "buy", "bids"} else self.asks
        if size_dec <= 0:
            book.pop(price_dec, None)
        else:
            book[price_dec] = size_dec

    def apply_tick_size(self, tick_size: Any) -> None:
        self.tick_size = _parse_decimal(tick_size)

    @property
    def best_bid(self) -> float:
        return float(max(self.bids.keys())) if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return float(min(self.asks.keys())) if self.asks else 0.0

    @property
    def midpoint(self) -> float:
        if self.bids and self.asks:
            return (self.best_bid + self.best_ask) / 2
        return self.best_bid or self.best_ask

    def to_order_book(self, ts: datetime | None = None) -> OrderBook:
        bids = [Level(price=p, size=s) for p, s in self.bids.items()]
        asks = [Level(price=p, size=s) for p, s in self.asks.items()]
        bids.sort(key=lambda l: l.price, reverse=True)
        asks.sort(key=lambda l: l.price)
        return OrderBook(
            market_id=self.market_id,
            token_id=self.token_id,
            ts=ts or self.ts or datetime.now(timezone.utc),
            bids=bids,
            asks=asks,
            book_hash=self.book_hash,
            tick_size=self.tick_size,
        )

    def fingerprint(self, depth: int = 5) -> tuple[tuple[str, str, str], ...]:
        bids = sorted(self.bids.items(), key=lambda item: item[0], reverse=True)[:depth]
        asks = sorted(self.asks.items(), key=lambda item: item[0])[:depth]
        parts: list[tuple[str, str, str]] = []
        for price, size in bids:
            parts.append(("bid", str(price), str(size)))
        for price, size in asks:
            parts.append(("ask", str(price), str(size)))
        return tuple(parts)
