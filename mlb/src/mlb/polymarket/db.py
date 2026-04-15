"""SQLite persistence for Polymarket market mappings, trades, and positions."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from mlb import config

DB_PATH = config.DATA_DIR / "polymarket.db"


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db() -> None:
    """Create tables if they don't exist."""
    conn = _connect()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS market_mappings (
            game_id         INTEGER NOT NULL,
            game_date       TEXT NOT NULL,
            home_team_id    INTEGER NOT NULL,
            away_team_id    INTEGER NOT NULL,
            home_abbr       TEXT NOT NULL DEFAULT '',
            away_abbr       TEXT NOT NULL DEFAULT '',
            poly_slug       TEXT NOT NULL DEFAULT '',
            condition_id    TEXT NOT NULL PRIMARY KEY,
            yes_token       TEXT NOT NULL,
            no_token        TEXT NOT NULL,
            yes_team_id     INTEGER,
            question        TEXT NOT NULL DEFAULT '',
            created_at      TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS trades (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id             INTEGER,
            condition_id        TEXT NOT NULL,
            token_id            TEXT NOT NULL,
            question            TEXT NOT NULL DEFAULT '',
            side                TEXT NOT NULL,
            team_side           TEXT NOT NULL DEFAULT '',
            model_prob          REAL NOT NULL DEFAULT 0,
            market_prob         REAL NOT NULL DEFAULT 0,
            book_prob           REAL NOT NULL DEFAULT 0,
            edge_pp             REAL NOT NULL DEFAULT 0,
            size_usd            REAL NOT NULL DEFAULT 0,
            limit_price         REAL NOT NULL DEFAULT 0,
            dry_run             INTEGER NOT NULL DEFAULT 1,
            status              TEXT NOT NULL DEFAULT 'pending',
            poly_order_id       TEXT NOT NULL DEFAULT '',
            poly_size_matched   REAL NOT NULL DEFAULT 0,
            poly_fill_price     REAL,
            poly_cost_usd       REAL NOT NULL DEFAULT 0,
            error               TEXT,
            settled_at          TEXT,
            settle_price        REAL,
            realized_pnl        REAL,
            created_at          TEXT NOT NULL,
            filled_at           TEXT
        );

        CREATE TABLE IF NOT EXISTS positions (
            condition_id    TEXT PRIMARY KEY,
            game_id         INTEGER,
            token_id        TEXT NOT NULL,
            outcome         TEXT NOT NULL DEFAULT '',
            size            REAL NOT NULL DEFAULT 0,
            avg_price       REAL NOT NULL DEFAULT 0,
            current_price   REAL NOT NULL DEFAULT 0,
            initial_value   REAL NOT NULL DEFAULT 0,
            current_value   REAL NOT NULL DEFAULT 0,
            pnl             REAL NOT NULL DEFAULT 0,
            settled         INTEGER NOT NULL DEFAULT 0,
            updated_at      TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_mappings_date ON market_mappings(game_date);
        CREATE INDEX IF NOT EXISTS idx_trades_condition ON trades(condition_id);
        CREATE INDEX IF NOT EXISTS idx_trades_game ON trades(game_id);
        CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status);
    """)
    conn.commit()
    conn.close()


# ── Market mappings ─────────────────────────────────────────────────


def save_mapping(
    game_id: int,
    game_date: str,
    home_team_id: int,
    away_team_id: int,
    home_abbr: str,
    away_abbr: str,
    poly_slug: str,
    condition_id: str,
    yes_token: str,
    no_token: str,
    yes_team_id: int | None,
    question: str,
) -> None:
    conn = _connect()
    conn.execute(
        """INSERT OR REPLACE INTO market_mappings
           (game_id, game_date, home_team_id, away_team_id, home_abbr, away_abbr,
            poly_slug, condition_id, yes_token, no_token, yes_team_id, question, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (game_id, game_date, home_team_id, away_team_id, home_abbr, away_abbr,
         poly_slug, condition_id, yes_token, no_token, yes_team_id, question, _now()),
    )
    conn.commit()
    conn.close()


def get_mapping_by_condition(condition_id: str) -> dict | None:
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM market_mappings WHERE condition_id = ?", (condition_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_mapping_by_game(game_id: int) -> dict | None:
    conn = _connect()
    row = conn.execute(
        "SELECT * FROM market_mappings WHERE game_id = ? LIMIT 1", (game_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_mappings() -> list[dict]:
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM market_mappings ORDER BY game_date DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_condition_ids_for_tokens(token_ids: list[str]) -> dict[str, dict]:
    """Map token_id → mapping dict for known tokens."""
    if not token_ids:
        return {}
    conn = _connect()
    result = {}
    for tid in token_ids:
        row = conn.execute(
            "SELECT * FROM market_mappings WHERE yes_token = ? OR no_token = ?",
            (tid, tid),
        ).fetchone()
        if row:
            result[tid] = dict(row)
    conn.close()
    return result


# ── Trades ──────────────────────────────────────────────────────────


def insert_trade(
    game_id: int | None,
    condition_id: str,
    token_id: str,
    question: str,
    side: str,
    team_side: str,
    model_prob: float,
    market_prob: float,
    book_prob: float,
    edge_pp: float,
    size_usd: float,
    limit_price: float,
    dry_run: bool,
) -> int:
    """Record trade intent. Returns trade_id."""
    conn = _connect()
    cur = conn.execute(
        """INSERT INTO trades
           (game_id, condition_id, token_id, question, side, team_side,
            model_prob, market_prob, book_prob, edge_pp,
            size_usd, limit_price, dry_run, status, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)""",
        (game_id, condition_id, token_id, question, side, team_side,
         model_prob, market_prob, book_prob, edge_pp,
         size_usd, limit_price, 1 if dry_run else 0, _now()),
    )
    conn.commit()
    trade_id = cur.lastrowid
    conn.close()
    return trade_id


def update_trade_fill(
    trade_id: int,
    status: str,
    poly_order_id: str = "",
    poly_size_matched: float = 0,
    poly_fill_price: float | None = None,
    poly_cost_usd: float = 0,
    error: str | None = None,
) -> None:
    """Update trade with execution result."""
    conn = _connect()
    conn.execute(
        """UPDATE trades SET
            status=?, poly_order_id=?, poly_size_matched=?,
            poly_fill_price=?, poly_cost_usd=?, error=?, filled_at=?
           WHERE id=?""",
        (status, poly_order_id, poly_size_matched,
         poly_fill_price, poly_cost_usd, error, _now(), trade_id),
    )
    conn.commit()
    conn.close()


def settle_trade(
    trade_id: int,
    settle_price: float,
    realized_pnl: float,
) -> None:
    """Mark trade as settled with P&L."""
    conn = _connect()
    conn.execute(
        "UPDATE trades SET status='settled', settle_price=?, realized_pnl=?, settled_at=? WHERE id=?",
        (settle_price, realized_pnl, _now(), trade_id),
    )
    conn.commit()
    conn.close()


def get_trades(limit: int = 100) -> list[dict]:
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM trades ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_trades_by_game_ids(game_ids: list[int]) -> dict[int, list[dict]]:
    """Get trades grouped by game_id for a list of game IDs."""
    if not game_ids:
        return {}
    conn = _connect()
    placeholders = ",".join("?" * len(game_ids))
    rows = conn.execute(
        f"SELECT * FROM trades WHERE game_id IN ({placeholders}) ORDER BY created_at DESC",
        game_ids,
    ).fetchall()
    conn.close()
    result: dict[int, list[dict]] = {}
    for r in rows:
        d = dict(r)
        gid = d["game_id"]
        result.setdefault(gid, []).append(d)
    return result


def get_positions_by_game_ids(game_ids: list[int]) -> dict[int, list[dict]]:
    """Get positions grouped by game_id for a list of game IDs."""
    if not game_ids:
        return {}
    conn = _connect()
    placeholders = ",".join("?" * len(game_ids))
    rows = conn.execute(
        f"SELECT * FROM positions WHERE game_id IN ({placeholders}) AND game_id IS NOT NULL AND size > 0 ORDER BY updated_at DESC",
        game_ids,
    ).fetchall()
    conn.close()
    result: dict[int, list[dict]] = {}
    for r in rows:
        d = dict(r)
        gid = d["game_id"]
        result.setdefault(gid, []).append(d)
    return result


def get_unsettled_trades() -> list[dict]:
    """Get filled trades awaiting settlement."""
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM trades WHERE status='filled' AND settled_at IS NULL AND side='buy'"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── Positions (Poly API cache) ─────────────────────────────────────


def upsert_position(
    condition_id: str,
    game_id: int | None,
    token_id: str,
    outcome: str,
    size: float,
    avg_price: float,
    current_price: float,
    initial_value: float,
    current_value: float,
    pnl: float,
    settled: bool = False,
) -> None:
    conn = _connect()
    conn.execute(
        """INSERT OR REPLACE INTO positions
           (condition_id, game_id, token_id, outcome, size, avg_price,
            current_price, initial_value, current_value, pnl, settled, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (condition_id, game_id, token_id, outcome, size, avg_price,
         current_price, initial_value, current_value, pnl,
         1 if settled else 0, _now()),
    )
    conn.commit()
    conn.close()


def get_positions(active_only: bool = True) -> list[dict]:
    conn = _connect()
    if active_only:
        rows = conn.execute(
            "SELECT * FROM positions WHERE size > 0 ORDER BY updated_at DESC"
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM positions ORDER BY updated_at DESC"
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def clear_positions() -> None:
    """Clear all positions (before full sync from Poly API)."""
    conn = _connect()
    conn.execute("DELETE FROM positions")
    conn.commit()
    conn.close()
