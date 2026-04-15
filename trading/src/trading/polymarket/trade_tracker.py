"""Trade tracker: syncs positions from Poly Data API and checks settlements.

Background loops:
  - Position sync: polls GET /positions every 60s → upserts into DB
  - Settlement check: polls Gamma /markets every 5min → settles resolved trades
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any

import httpx

from trading.polymarket import db

logger = logging.getLogger(__name__)


class TradeTracker:
    """Fetches positions from Polymarket and reconciles settlements."""

    POLY_DATA_API = "https://data-api.polymarket.com"

    def __init__(self, funder_address: str, gamma_base_url: str) -> None:
        self._address = funder_address
        self._gamma_base = gamma_base_url.rstrip("/")
        self._client: httpx.AsyncClient | None = None
        self._tasks: list[asyncio.Task[Any]] = []

    async def start(self) -> None:
        self._client = httpx.AsyncClient(timeout=15.0)
        self._tasks.append(asyncio.create_task(self._position_loop()))
        self._tasks.append(asyncio.create_task(self._settlement_loop()))
        logger.info("TradeTracker started for %s", self._address[:12])

    async def shutdown(self) -> None:
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks.clear()
        if self._client:
            await self._client.aclose()

    # ── Position sync ───────────────────────────────────────────────

    async def fetch_positions(self) -> list[dict]:
        """Fetch current positions from Poly Data API."""
        if not self._client or not self._address:
            return []
        try:
            resp = await self._client.get(
                f"{self.POLY_DATA_API}/positions",
                params={"user": self._address, "sizeThreshold": "0", "limit": "500"},
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list):
                return data
            return []
        except Exception as exc:
            logger.warning("Position fetch failed: %s", exc)
            return []

    async def sync_positions(self) -> int:
        """Fetch positions from Poly API and upsert into DB. Returns count."""
        raw_positions = await self.fetch_positions()
        if not raw_positions:
            return 0

        count = 0
        for p in raw_positions:
            token_id = p.get("asset", p.get("tokenId", ""))
            condition_id = p.get("conditionId", p.get("condition_id", ""))
            if not condition_id or not token_id:
                continue

            size = float(p.get("size", 0))
            if size <= 0:
                continue

            # Look up event_id from our market_mappings
            mapping = db.get_condition_ids_for_tokens([token_id])
            event_id = None
            if token_id in mapping:
                event_id = mapping[token_id].get("event_id")

            initial_value = float(p.get("initialValue", 0))
            current_value = float(p.get("currentValue", 0))
            cur_price = float(p.get("curPrice", 0))
            avg_price = (initial_value / size) if size > 0 else 0
            pnl = current_value - initial_value

            db.upsert_position(
                condition_id=condition_id,
                event_id=event_id,
                token_id=token_id,
                outcome=p.get("outcome", p.get("title", "")),
                size=size,
                avg_price=round(avg_price, 4),
                current_price=round(cur_price, 4),
                initial_value=round(initial_value, 4),
                current_value=round(current_value, 4),
                pnl=round(pnl, 4),
                settled=bool(p.get("redeemable", False)),
            )
            count += 1

        logger.info("Synced %d positions from Poly API", count)
        return count

    async def _position_loop(self, interval: float = 60.0) -> None:
        """Background loop: sync positions every interval seconds."""
        while True:
            try:
                await self.sync_positions()
            except Exception as exc:
                logger.warning("Position sync error: %s", exc)
            await asyncio.sleep(interval)

    # ── Settlement check ────────────────────────────────────────────

    async def check_settlements(self) -> int:
        """Check unsettled trades for market resolution. Returns count settled."""
        unsettled = db.get_unsettled_trades()
        if not unsettled:
            return 0

        # Group by condition_id to avoid duplicate lookups
        by_condition: dict[str, list[dict]] = {}
        for t in unsettled:
            cid = t["condition_id"]
            by_condition.setdefault(cid, []).append(t)

        settled_count = 0
        for condition_id, trades in by_condition.items():
            settle_price = await self._check_settlement(condition_id, trades[0].get("token_id", ""))
            if settle_price is None:
                continue

            for trade in trades:
                fill_price = trade.get("poly_fill_price") or 0
                contracts = trade.get("poly_size_matched") or 0
                realized_pnl = round((settle_price - fill_price) * contracts, 4)

                db.settle_trade(trade["id"], settle_price, realized_pnl)
                settled_count += 1
                logger.info(
                    "Settled trade %d: %s pnl=$%.2f (settle=%.2f fill=%.4f size=%.2f)",
                    trade["id"], trade.get("question", "")[:40],
                    realized_pnl, settle_price, fill_price, contracts,
                )

        return settled_count

    async def _check_settlement(self, condition_id: str, token_id: str) -> float | None:
        """Check if a market has settled via Gamma API. Returns settle_price or None."""
        if not self._client:
            return None

        # Try both lookup methods (same pattern as polybot)
        market = None
        for param_key, param_val in [("clob_token_ids", token_id), ("condition_id", condition_id)]:
            try:
                resp = await self._client.get(
                    f"{self._gamma_base}/markets",
                    params={param_key: param_val},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if data and isinstance(data, list) and len(data) > 0:
                        market = data[0]
                        break
            except Exception:
                continue

        if market is None or not market.get("closed"):
            return None

        # Parse outcome prices to find our token's settle price
        outcome_prices_raw = market.get("outcomePrices")
        clob_token_ids_raw = market.get("clobTokenIds")

        if not outcome_prices_raw or not clob_token_ids_raw:
            return None

        try:
            if isinstance(outcome_prices_raw, str):
                outcome_prices = json.loads(outcome_prices_raw)
            else:
                outcome_prices = outcome_prices_raw

            if isinstance(clob_token_ids_raw, str):
                clob_token_ids = json.loads(clob_token_ids_raw)
            else:
                clob_token_ids = clob_token_ids_raw
        except (ValueError, TypeError):
            return None

        # Match token_id to its outcome price
        for i, tid in enumerate(clob_token_ids):
            if str(tid) == str(token_id) and i < len(outcome_prices):
                return float(outcome_prices[i])

        return None

    async def _settlement_loop(self, interval: float = 300.0) -> None:
        """Background loop: check settlements every interval seconds."""
        while True:
            try:
                count = await self.check_settlements()
                if count:
                    logger.info("Settled %d trades", count)
            except Exception as exc:
                logger.warning("Settlement check error: %s", exc)
            await asyncio.sleep(interval)
