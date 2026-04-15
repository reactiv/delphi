"""Polymarket API configuration."""

from __future__ import annotations

from dataclasses import dataclass
from os import getenv


@dataclass(frozen=True)
class PolyConfig:
    gamma_base_url: str = "https://gamma-api.polymarket.com"
    clob_base_url: str = "https://clob.polymarket.com"
    clob_wss_url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/"
    polygon_chain_id: int = 137

    # Trading credentials (optional — only needed for order execution)
    private_key: str = ""
    funder_address: str = ""

    # Safety
    dry_run: bool = True

    @classmethod
    def from_env(cls) -> "PolyConfig":
        return cls(
            gamma_base_url=getenv("GAMMA_BASE_URL", cls.gamma_base_url),
            clob_base_url=getenv("CLOB_BASE_URL", cls.clob_base_url),
            clob_wss_url=getenv("CLOB_WSS_URL", cls.clob_wss_url),
            private_key=getenv("POLYMARKET_PRIVATE_KEY", ""),
            funder_address=getenv("POLYMARKET_FUNDER_ADDRESS", ""),
            dry_run=getenv("POLY_DRY_RUN", "true").lower() in ("true", "1", "yes"),
        )

    @property
    def has_trading_creds(self) -> bool:
        return bool(self.private_key and self.funder_address)
