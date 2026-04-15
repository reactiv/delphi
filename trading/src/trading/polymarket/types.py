"""Polymarket data types — sport-agnostic."""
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
    """A Polymarket market mapped to a sporting event."""
    condition_id: str
    question: str
    yes_token: str
    no_token: str
    tick_size: Decimal
    end_date: datetime | None = None
    slug_date: date | None = None

    # Sport-generic mapping
    sport: str = ""            # "mlb", "cricket"
    event_id: str = ""         # game/match identifier (string for cross-sport compat)
    team1_name: str = ""       # home / bat-first
    team2_name: str = ""       # away / chase
    yes_team_name: str = ""    # which team "yes" token corresponds to

    # Legacy MLB int IDs (kept for compatibility with mlb.polymarket imports)
    game_id: int | None = None
    yes_team_id: int | None = None
    home_team_id: int | None = None
    away_team_id: int | None = None


@dataclass
class LivePrice:
    """Current price state for an event's Polymarket market."""
    event_id: str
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
