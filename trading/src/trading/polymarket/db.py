"""SQLite persistence for Polymarket market mappings, trades, and positions.

Sport-agnostic: uses string event_id instead of int game_id.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from trading.config import DATA_DIR

DB_PATH = DATA_DIR / "polymarket.db"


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
    conn = _connect()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS market_mappings (
            sport           TEXT NOT NULL DEFAULT '',
            event_id        TEXT NOT NULL,
            event_date      TEXT NOT NULL,
            team1_name      TEXT NOT NULL DEFAULT '',
            team2_name      TEXT NOT NULL DEFAULT '',
            team1_abbr      TEXT NOT NULL DEFAULT '',
            team2_abbr      TEXT NOT NULL DEFAULT '',
            condition_id    TEXT NOT NULL PRIMARY KEY,
            yes_token       TEXT NOT NULL,
            no_token        TEXT NOT NULL,
            yes_team_name   TEXT NOT NULL DEFAULT '',
            question        TEXT NOT NULL DEFAULT '',
            created_at      TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS trades (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            sport               TEXT NOT NULL DEFAULT '',
            event_id            TEXT,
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
            sport           TEXT NOT NULL DEFAULT '',
            event_id        TEXT,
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

        CREATE INDEX IF NOT EXISTS idx_mappings_date ON market_mappings(event_date);
        CREATE INDEX IF NOT EXISTS idx_mappings_sport ON market_mappings(sport);
        CREATE INDEX IF NOT EXISTS idx_trades_condition ON trades(condition_id);
        CREATE INDEX IF NOT EXISTS idx_trades_event ON trades(event_id);
        CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status);
    """)
    conn.commit()
    conn.close()


def save_mapping(
    sport: str,
    event_id: str,
    event_date: str,
    team1_name: str,
    team2_name: str,
    team1_abbr: str,
    team2_abbr: str,
    condition_id: str,
    yes_token: str,
    no_token: str,
    yes_team_name: str,
    question: str,
) -> None:
    conn = _connect()
    conn.execute(
        """INSERT OR REPLACE INTO market_mappings
           (sport, event_id, event_date, team1_name, team2_name, team1_abbr, team2_abbr,
            condition_id, yes_token, no_token, yes_team_name, question, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (sport, event_id, event_date, team1_name, team2_name, team1_abbr, team2_abbr,
         condition_id, yes_token, no_token, yes_team_name, question, _now()),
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


def get_mappings_by_sport(sport: str) -> list[dict]:
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM market_mappings WHERE sport = ? ORDER BY event_date DESC", (sport,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_condition_ids_for_tokens(token_ids: list[str]) -> dict[str, dict]:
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


def insert_trade(
    sport: str,
    event_id: str | None,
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
    conn = _connect()
    cur = conn.execute(
        """INSERT INTO trades
           (sport, event_id, condition_id, token_id, question, side, team_side,
            model_prob, market_prob, book_prob, edge_pp,
            size_usd, limit_price, dry_run, status, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)""",
        (sport, event_id, condition_id, token_id, question, side, team_side,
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


def get_trades(limit: int = 100, sport: str | None = None) -> list[dict]:
    conn = _connect()
    if sport:
        rows = conn.execute(
            "SELECT * FROM trades WHERE sport = ? ORDER BY created_at DESC LIMIT ?",
            (sport, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM trades ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_trades_by_event_ids(event_ids: list[str]) -> dict[str, list[dict]]:
    if not event_ids:
        return {}
    conn = _connect()
    placeholders = ",".join("?" * len(event_ids))
    rows = conn.execute(
        f"SELECT * FROM trades WHERE event_id IN ({placeholders}) ORDER BY created_at DESC",
        event_ids,
    ).fetchall()
    conn.close()
    result: dict[str, list[dict]] = {}
    for r in rows:
        d = dict(r)
        eid = d["event_id"]
        result.setdefault(eid, []).append(d)
    return result


def get_positions_by_event_ids(event_ids: list[str]) -> dict[str, list[dict]]:
    if not event_ids:
        return {}
    conn = _connect()
    placeholders = ",".join("?" * len(event_ids))
    rows = conn.execute(
        f"SELECT * FROM positions WHERE event_id IN ({placeholders}) AND size > 0 ORDER BY updated_at DESC",
        event_ids,
    ).fetchall()
    conn.close()
    result: dict[str, list[dict]] = {}
    for r in rows:
        d = dict(r)
        eid = d["event_id"]
        result.setdefault(eid, []).append(d)
    return result


def upsert_position(
    condition_id: str,
    sport: str,
    event_id: str | None,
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
           (condition_id, sport, event_id, token_id, outcome, size, avg_price,
            current_price, initial_value, current_value, pnl, settled, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (condition_id, sport, event_id, token_id, outcome, size, avg_price,
         current_price, initial_value, current_value, pnl,
         1 if settled else 0, _now()),
    )
    conn.commit()
    conn.close()


def get_positions(active_only: bool = True, sport: str | None = None) -> list[dict]:
    conn = _connect()
    clauses = []
    params = []
    if active_only:
        clauses.append("size > 0")
    if sport:
        clauses.append("sport = ?")
        params.append(sport)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = conn.execute(
        f"SELECT * FROM positions {where} ORDER BY updated_at DESC", params
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_unsettled_trades() -> list[dict]:
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM trades WHERE status='filled' AND settled_at IS NULL AND side='buy'"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
