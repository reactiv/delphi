"""Polymarket data types for MLB integration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class Level:
    price: Decimal
    size: Decimal


@dataclass(frozen=True)
class OrderBook:
    market_id: str
    token_id: str
    ts: datetime
    bids: list[Level]
    asks: list[Level]
    book_hash: str | None = None
    tick_size: Decimal | None = None


@dataclass(frozen=True)
class PolyMarket:
    """A Polymarket market mapped to an MLB game."""

    condition_id: str
    question: str
    yes_token: str
    no_token: str
    tick_size: Decimal
    end_date: datetime | None = None
    slug_date: date | None = None  # game date from Polymarket slug (US local)

    # MLB mapping
    game_id: int | None = None
    yes_team_id: int | None = None  # which team "yes" corresponds to
    home_team_id: int | None = None
    away_team_id: int | None = None


@dataclass
class LivePrice:
    """Current price state for a game's Polymarket market."""

    game_id: int
    token_id: str
    best_bid: float = 0.0
    best_ask: float = 0.0
    midpoint: float = 0.0
    updated_at: datetime | None = None

    @property
    def spread(self) -> float:
        return self.best_ask - self.best_bid


@dataclass(frozen=True)
class TradeResult:
    success: bool
    order_id: str = ""
    status: str = ""
    size_matched: float = 0.0
    avg_price: float | None = None
    error: str = ""
