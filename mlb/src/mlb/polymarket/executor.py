"""Trade executor for Polymarket orders.

Wraps py-clob-client to place FOK limit orders. Supports dry-run mode
(default) for safe testing. Replicates the proven patterns from polybot's
ClobOrderExecutor + AsyncPolyExecutor.

Setup:
    1. Export MetaMask private key → POLYMARKET_PRIVATE_KEY in .env
    2. Find Polymarket proxy wallet address → POLYMARKET_FUNDER_ADDRESS in .env
    3. First call to from_env() derives API credentials and caches them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import dataclass, field
from os import getenv
from pathlib import Path

from mlb.polymarket.types import TradeResult

logger = logging.getLogger(__name__)

CLOB_HOST = "https://clob.polymarket.com"
POLYGON_CHAIN_ID = 137
CREDS_FILE = ".polymarket_creds.json"

# Max position size per game (safety guard)
MAX_TRADE_USD = 50.0


@dataclass
class MlbTradeExecutor:
    """Async trade executor for MLB Polymarket orders."""

    _client: object = None  # ClobClient (lazy import)
    dry_run: bool = True

    @classmethod
    def from_env(cls) -> "MlbTradeExecutor":
        """Build executor from environment variables.

        Derives or loads API credentials, configures py-clob-client.
        """
        from py_clob_client.client import ClobClient
        from py_clob_client.clob_types import ApiCreds

        private_key = getenv("POLYMARKET_PRIVATE_KEY", "")
        funder = getenv("POLYMARKET_FUNDER_ADDRESS", "")
        dry_run = getenv("POLY_DRY_RUN", "true").lower() in ("true", "1", "yes")

        if not private_key or not funder:
            raise RuntimeError(
                "POLYMARKET_PRIVATE_KEY and POLYMARKET_FUNDER_ADDRESS must be set"
            )

        creds_path = Path(CREDS_FILE)

        # Derive or load API credentials
        if creds_path.exists():
            with open(creds_path) as f:
                creds_dict = json.load(f)
            logger.info("Loaded API credentials from %s", creds_path)
        else:
            logger.info("Deriving new API credentials...")
            tmp = ClobClient(
                CLOB_HOST,
                chain_id=POLYGON_CHAIN_ID,
                key=private_key,
                signature_type=2,
                funder=funder,
            )
            creds = tmp.create_or_derive_api_creds()
            creds_dict = {
                "api_key": creds.api_key,
                "api_secret": creds.api_secret,
                "api_passphrase": creds.api_passphrase,
            }
            with open(creds_path, "w") as f:
                json.dump(creds_dict, f)
            logger.info("Saved API credentials to %s", creds_path)

        client = ClobClient(
            CLOB_HOST,
            chain_id=POLYGON_CHAIN_ID,
            key=private_key,
            creds=ApiCreds(**creds_dict),
            signature_type=2,
            funder=funder,
        )

        logger.info(
            "MlbTradeExecutor ready  dry_run=%s  funder=%s",
            dry_run, funder,
        )
        return cls(_client=client, dry_run=dry_run)

    async def place_trade(
        self,
        token_id: str,
        side: str,
        size_usd: float,
        limit_price: float,
    ) -> TradeResult:
        """Place a FOK limit order on Polymarket.

        Args:
            token_id: CLOB token ID (yes or no token)
            side: "buy" or "sell"
            size_usd: Dollar amount to spend
            limit_price: Max price willing to pay (buy) or min to receive (sell)
        """
        from py_clob_client.clob_types import MarketOrderArgs, OrderType, PartialCreateOrderOptions
        from py_clob_client.order_builder.constants import BUY, SELL

        # Safety: cap trade size
        size_usd = min(size_usd, MAX_TRADE_USD)

        clob_side = BUY if side == "buy" else SELL
        price = round(limit_price, 2)

        # Compute amount: BUY = USDC to spend, SELL = contracts to sell
        if clob_side == BUY:
            amount = math.floor(size_usd * 100) / 100
        else:
            amount = math.floor(size_usd * 100) / 100

        order_args = MarketOrderArgs(
            token_id=token_id,
            amount=amount,
            side=clob_side,
            price=price,
        )

        # Force tick_size="0.01" for safe rounding
        opts = PartialCreateOrderOptions(tick_size="0.01")

        loop = asyncio.get_running_loop()

        if self.dry_run:
            try:
                signed = await loop.run_in_executor(
                    None,
                    lambda: self._client.create_market_order(order_args, options=opts),
                )
                logger.info(
                    "[DRY RUN] FOK order: %s %s @ %.4f $%.2f",
                    side, token_id[:12], price, amount,
                )
            except Exception as exc:
                logger.error("[DRY RUN] Order creation failed: %s", exc)
                return TradeResult(success=False, error=str(exc))

            return TradeResult(
                success=True,
                order_id="dry-run",
                status="DRY_RUN",
                size_matched=amount,
            )

        # Live order
        try:
            signed = await loop.run_in_executor(
                None,
                lambda: self._client.create_market_order(order_args, options=opts),
            )
            resp = await loop.run_in_executor(
                None,
                lambda: self._client.post_order(signed, orderType=OrderType.FOK),
            )
        except Exception as exc:
            logger.error("FOK order error: %s", exc)
            return TradeResult(success=False, error=str(exc))

        success = resp.get("success", False)
        order_id = resp.get("orderID", "unknown")
        status = resp.get("status", "unknown")

        logger.info(
            "FOK order %s: status=%s success=%s amount=$%.2f",
            order_id, status, success, amount,
        )

        if not success:
            return TradeResult(
                success=False,
                order_id=order_id,
                status=status,
                error=resp.get("errorMsg") or "FOK rejected",
            )

        # Verify fill via get_trades (Poly API quirk: get_order often returns None for FOK)
        avg_price = None
        size_matched = 0.0
        for attempt in range(4):
            await asyncio.sleep(0.5 if attempt == 0 else 1.0)
            try:
                trades_resp = await loop.run_in_executor(
                    None, lambda: self._client.get_trades(),
                )
                trades_list = (
                    trades_resp
                    if isinstance(trades_resp, list)
                    else trades_resp.get("data", [])
                )
                fills = [
                    t for t in trades_list if t.get("taker_order_id") == order_id
                ]
                if fills:
                    total_sz = sum(float(t.get("size", 0)) for t in fills)
                    if total_sz > 0:
                        vwap = sum(
                            float(t.get("price", 0)) * float(t.get("size", 0))
                            for t in fills
                        ) / total_sz
                        avg_price = round(vwap, 6)
                        size_matched = total_sz
                        break
            except Exception as exc:
                logger.warning(
                    "get_trades error for %s (attempt %d): %s",
                    order_id[:20], attempt + 1, exc,
                )

        return TradeResult(
            success=size_matched > 0,
            order_id=order_id,
            status="MATCHED" if size_matched > 0 else "FOK_KILLED",
            size_matched=size_matched,
            avg_price=avg_price,
            error="" if size_matched > 0 else "FOK killed: no fills confirmed",
        )
