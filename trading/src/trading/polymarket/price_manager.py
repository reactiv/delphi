"""Central price manager: streams Polymarket prices and broadcasts to frontend clients.

Architecture:
  Polymarket CLOB WS → MarketWsClient → BookState updates → PolyPriceManager
      ↓
  Browser WebSocket clients ← JSON broadcast { event_id: {bid, ask, mid, edge} }
      ↓
  REST reconciliation loop (every 120s) keeps book state in sync
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any

from starlette.websockets import WebSocket

from trading.polymarket.book_state import BookState
from trading.polymarket.clob_rest import ClobRestClient
from trading.polymarket.config import PolyConfig
from trading.polymarket.types import LivePrice, PolyMarket
from trading.polymarket.ws_client import MarketWsClient, MarketWsConfig

logger = logging.getLogger(__name__)


class PolyPriceManager:
    """Streams Polymarket prices and fans out updates to browser clients."""

    def __init__(self, config: PolyConfig) -> None:
        self._config = config
        self._ws_client = MarketWsClient(MarketWsConfig(wss_url=config.clob_wss_url))
        self._clob_rest = ClobRestClient(base_url=config.clob_base_url)
        self._books: dict[str, BookState] = {}  # token_id → BookState
        self._prices: dict[str, LivePrice] = {}  # event_id → LivePrice
        self._markets: list[PolyMarket] = []
        self._token_to_game: dict[str, int] = {}  # token_id → event_id
        self._token_to_market: dict[str, PolyMarket] = {}  # token_id → PolyMarket
        self._game_to_market: dict[str, PolyMarket] = {}  # event_id → PolyMarket
        self._subscribers: set[WebSocket] = set()
        self._model_probs: dict[str, float] = {}  # event_id → model home_win_prob
        self._tasks: list[asyncio.Task[Any]] = []

    @property
    def markets(self) -> list[PolyMarket]:
        return list(self._markets)

    def set_markets(self, markets: list[PolyMarket]) -> None:
        """Set the markets to stream prices for."""
        self._markets = markets
        self._token_to_game.clear()
        self._token_to_market.clear()
        self._game_to_market.clear()
        for m in markets:
            if m.event_id is not None:
                self._token_to_game[m.yes_token] = m.event_id
                self._token_to_game[m.no_token] = m.event_id
                self._token_to_market[m.yes_token] = m
                self._token_to_market[m.no_token] = m
                self._game_to_market[m.event_id] = m

    def set_model_prob(self, event_id: int, home_win_prob: float) -> None:
        """Update model probability for edge calculation."""
        self._model_probs[event_id] = home_win_prob

    def get_price(self, event_id: int) -> LivePrice | None:
        """Get current price for a game."""
        return self._prices.get(event_id)

    def get_all_prices(self) -> dict[str, LivePrice]:
        return dict(self._prices)

    # ── WebSocket subscriber management ─────────────────────────────────

    def subscribe(self, ws: WebSocket) -> None:
        self._subscribers.add(ws)
        logger.info("Client subscribed (%d total)", len(self._subscribers))

    def unsubscribe(self, ws: WebSocket) -> None:
        self._subscribers.discard(ws)
        logger.info("Client unsubscribed (%d total)", len(self._subscribers))

    async def send_snapshot(self, ws: WebSocket) -> None:
        """Send current prices to a newly connected client."""
        payload = self._build_broadcast_payload()
        if payload["games"]:
            await ws.send_json(payload)

    # ── Lifecycle ───────────────────────────────────────────────────────

    def _get_asset_ids(self) -> list[str]:
        """Get all token IDs to subscribe to."""
        asset_ids = []
        for m in self._markets:
            if m.event_id is not None:
                asset_ids.append(m.yes_token)
                if m.no_token and m.no_token != m.yes_token:
                    asset_ids.append(m.no_token)
        return asset_ids

    async def add_markets(self, new_markets: list[PolyMarket]) -> int:
        """Add new markets to the running manager. Restarts streams to include new tokens.

        Returns number of newly added markets.
        """
        existing_event_ids = {m.event_id for m in self._markets}
        added = [m for m in new_markets if m.event_id not in existing_event_ids]
        if not added:
            return 0

        # Update market list and mappings
        self._markets.extend(added)
        for m in added:
            if m.event_id is not None:
                self._token_to_game[m.yes_token] = m.event_id
                self._token_to_game[m.no_token] = m.event_id
                self._token_to_market[m.yes_token] = m
                self._token_to_market[m.no_token] = m
                self._game_to_market[m.event_id] = m

        # Restart streams with full token list
        await self._stop_tasks()
        asset_ids = self._get_asset_ids()

        # Fetch initial prices for new tokens
        new_asset_ids = []
        for m in added:
            if m.event_id is not None:
                new_asset_ids.append(m.yes_token)
                if m.no_token and m.no_token != m.yes_token:
                    new_asset_ids.append(m.no_token)
        await self._fetch_initial_prices(new_asset_ids)

        self._tasks.append(asyncio.create_task(self._stream_loop(asset_ids)))
        self._tasks.append(asyncio.create_task(self._reconcile_loop(asset_ids)))

        logger.info("Added %d new markets (%d total), restarted streams", len(added), len(self._markets))
        return len(added)

    async def _stop_tasks(self) -> None:
        """Cancel running stream/reconcile tasks."""
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks.clear()

    async def start(self) -> None:
        """Start streaming prices. Call after set_markets()."""
        if not self._markets:
            logger.warning("No Polymarket markets to stream")
            return

        asset_ids = self._get_asset_ids()
        if not asset_ids:
            logger.warning("No token IDs to subscribe to")
            return

        logger.info("Starting Polymarket price stream for %d tokens", len(asset_ids))

        # Initialize REST client session
        await self._clob_rest.__aenter__()

        # Fetch initial prices via REST
        await self._fetch_initial_prices(asset_ids)

        # Start background tasks
        self._tasks.append(asyncio.create_task(self._stream_loop(asset_ids)))
        self._tasks.append(asyncio.create_task(self._reconcile_loop(asset_ids)))

    async def shutdown(self) -> None:
        """Stop all background tasks and clean up."""
        await self._stop_tasks()
        try:
            await self._clob_rest.__aexit__(None, None, None)
        except Exception:
            pass

    # ── Internal ────────────────────────────────────────────────────────

    async def _fetch_initial_prices(self, asset_ids: list[str]) -> None:
        """Fetch initial midpoints via REST for all tokens."""
        for token_id in asset_ids:
            event_id = self._token_to_game.get(token_id)
            if event_id is None:
                continue
            # Only YES token drives canonical price
            market = self._token_to_market.get(token_id)
            if market is None or token_id != market.yes_token:
                continue
            try:
                mid = await self._clob_rest.get_midpoint(token_id)
                self._prices[event_id] = LivePrice(
                    event_id=event_id,
                    token_id=token_id,
                    midpoint=float(mid),
                    best_bid=float(mid),
                    best_ask=float(mid),
                    updated_at=datetime.now(timezone.utc),
                )
            except Exception as exc:
                logger.debug("Initial price fetch failed for %s: %s", token_id[:12], exc)

    async def _stream_loop(self, asset_ids: list[str]) -> None:
        """Main WebSocket streaming loop."""
        async for msg in self._ws_client.stream_forever(asset_ids):
            event_type = self._event_type(msg)
            payload = msg.get("data") if isinstance(msg.get("data"), dict) else msg

            updated_tokens = self._update_books(event_type, payload)

            if updated_tokens:
                self._refresh_prices(updated_tokens)
                await self._broadcast()

    async def _reconcile_loop(self, asset_ids: list[str], interval_s: float = 120.0) -> None:
        """Periodically sync prices via REST midpoint endpoint."""
        while True:
            await asyncio.sleep(interval_s)
            updated = False
            for token_id in asset_ids:
                event_id = self._token_to_game.get(token_id)
                if event_id is None:
                    continue
                # Only reconcile YES tokens (canonical price source)
                market = self._token_to_market.get(token_id)
                if market is None or token_id != market.yes_token:
                    continue
                try:
                    mid = await self._clob_rest.get_midpoint(token_id)
                    mid_f = float(mid)
                except Exception:
                    continue

                prev = self._prices.get(event_id)
                if prev is None or abs(prev.midpoint - mid_f) > 0.001:
                    self._prices[event_id] = LivePrice(
                        event_id=event_id,
                        token_id=token_id,
                        midpoint=mid_f,
                        best_bid=mid_f,
                        best_ask=mid_f,
                        updated_at=datetime.now(timezone.utc),
                    )
                    updated = True

            if updated:
                await self._broadcast()

    def _event_type(self, msg: dict[str, Any]) -> str:
        if msg.get("event_type") or msg.get("eventType"):
            return str(msg.get("event_type") or msg.get("eventType"))
        if isinstance(msg.get("data"), dict):
            data = msg["data"]
            if data.get("event_type") or data.get("eventType"):
                return str(data.get("event_type") or data.get("eventType"))
        return str(msg.get("type") or "")

    def _token_id_from_payload(self, payload: dict[str, Any]) -> str | None:
        return (
            payload.get("token_id")
            or payload.get("asset_id")
            or payload.get("assetId")
            or payload.get("tokenId")
        )

    def _update_books(self, event_type: str, payload: dict[str, Any]) -> set[str]:
        """Update book state from WS event. Returns set of updated token IDs."""
        updated: set[str] = set()

        event_ts = None
        ts_raw = payload.get("ts") or payload.get("timestamp")
        if ts_raw is not None:
            try:
                from trading.polymarket.book_state import _parse_decimal
                if isinstance(ts_raw, (int, float)):
                    if ts_raw > 1e12:
                        ts_raw = ts_raw / 1000
                    event_ts = datetime.fromtimestamp(ts_raw, tz=timezone.utc)
                elif isinstance(ts_raw, str):
                    event_ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
            except Exception:
                pass

        if event_type == "price_change" and isinstance(payload.get("price_changes"), list):
            for change in payload["price_changes"]:
                if not isinstance(change, dict):
                    continue
                token_id = self._token_id_from_payload(change)
                if token_id is None or token_id not in self._token_to_game:
                    continue
                market_id = payload.get("market_id") or payload.get("condition_id") or "unknown"
                if token_id not in self._books:
                    self._books[token_id] = BookState(market_id=market_id, token_id=token_id)
                self._books[token_id].apply_price_change(change)
                if event_ts:
                    self._books[token_id].ts = event_ts
                updated.add(token_id)
            return updated

        token_id = self._token_id_from_payload(payload)
        if token_id is None or token_id not in self._token_to_game:
            return updated

        market_id = payload.get("market_id") or payload.get("condition_id") or "unknown"
        if token_id not in self._books:
            self._books[token_id] = BookState(market_id=market_id, token_id=token_id)

        state = self._books[token_id]
        if event_type == "book":
            normalized = dict(payload)
            if "buys" in payload and "bids" not in payload:
                normalized["bids"] = payload["buys"]
            if "sells" in payload and "asks" not in payload:
                normalized["asks"] = payload["sells"]
            state.apply_snapshot(normalized)
        elif event_type == "price_change":
            changes = payload.get("changes")
            if isinstance(changes, list):
                for change in changes:
                    if isinstance(change, dict):
                        state.apply_price_change(change)
            else:
                state.apply_price_change(payload)
            if event_ts:
                state.ts = event_ts
        elif event_type == "tick_size_change":
            tick_size = payload.get("tick_size") or payload.get("tickSize")
            if tick_size is not None:
                state.apply_tick_size(tick_size)

        updated.add(token_id)
        return updated

    def _refresh_prices(self, updated_tokens: set[str]) -> None:
        """Update LivePrice entries from book state changes.

        Only the YES token drives the canonical game price (used for edge calc
        and display). Both tokens are streamed for trading, but the NO token's
        book is the complement and would double-invert the probability if used.
        """
        for token_id in updated_tokens:
            event_id = self._token_to_game.get(token_id)
            if event_id is None:
                continue
            # Only update price from the YES token
            market = self._token_to_market.get(token_id)
            if market is None or token_id != market.yes_token:
                continue
            state = self._books.get(token_id)
            if state is None:
                continue
            self._prices[event_id] = LivePrice(
                event_id=event_id,
                token_id=token_id,
                best_bid=state.best_bid,
                best_ask=state.best_ask,
                midpoint=state.midpoint,
                updated_at=datetime.now(timezone.utc),
            )

    def _build_broadcast_payload(self) -> dict[str, Any]:
        """Build the JSON payload to broadcast to frontend clients.

        Converts YES-token midpoint → home_prob so the frontend can display
        it directly without needing to know token-team mapping.
        """
        games: dict[str, dict[str, Any]] = {}
        for event_id, price in self._prices.items():
            # Convert YES token mid → home win probability
            market = self._game_to_market.get(event_id)
            if market and market.yes_team_id == market.home_team_id:
                home_prob = price.midpoint
            else:
                home_prob = 1.0 - price.midpoint

            model_prob = self._model_probs.get(event_id)
            edge = None
            if model_prob is not None and home_prob > 0:
                edge = round((model_prob - home_prob) * 100, 1)

            games[str(event_id)] = {
                "bid": round(price.best_bid, 4),
                "ask": round(price.best_ask, 4),
                "mid": round(home_prob, 4),
                "spread": round(price.spread, 4),
                "edge": edge,
                "updated": price.updated_at.isoformat() if price.updated_at else None,
            }
        return {"type": "price_update", "games": games}

    async def _broadcast(self) -> None:
        """Fan out current prices to all connected browser clients."""
        if not self._subscribers:
            return
        payload = self._build_broadcast_payload()
        if not payload["games"]:
            return

        dead: list[WebSocket] = []
        data = json.dumps(payload)
        for ws in self._subscribers:
            try:
                await ws.send_text(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._subscribers.discard(ws)
