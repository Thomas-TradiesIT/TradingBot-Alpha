"""
database.py — DuckDB Persistence Layer
========================================
Handles all state that must survive restarts:
  • Daily predictions & ground truth
  • Trade log with P&L
  • Model metadata (version, accuracy)
  • Bot runtime state (halted flag, SOD equity)

DuckDB is used over SQLite for its superior analytical query performance
and native Parquet/Pandas interop, while still being a single-file embedded DB.
"""

import duckdb
import pandas as pd
from datetime import date, datetime
from typing import Optional
from config import DB_PATH, logger

# ── Connection Factory ───────────────────────────────────────────────────────
# DuckDB supports concurrent readers but single writer, which is fine for our
# architecture: main.py writes, app.py reads.

def get_connection() -> duckdb.DuckDBPyConnection:
    """Return a connection to the bot database, creating tables if needed."""
    conn = duckdb.connect(str(DB_PATH))
    _ensure_schema(conn)
    return conn


def _ensure_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Idempotently create all required tables."""

    # ── Daily prediction + ground-truth log ──────────────────────────────────
    conn.execute("""
        CREATE TABLE IF NOT EXISTS daily_log (
            trade_date       DATE PRIMARY KEY,
            prediction       INTEGER,          -- 1 = Good Day, 0 = Sit Out
            probability      DOUBLE,           -- model P(good_day)
            actual_good_day  INTEGER,          -- NULL until EOD truth computed
            strategy_used    VARCHAR,          -- 'ORB', 'VWAP', or NULL
            pnl_dollars      DOUBLE DEFAULT 0, -- realized P&L for the day
            sod_equity       DOUBLE,           -- start-of-day account equity
            eod_equity       DOUBLE,           -- end-of-day equity
            halted           BOOLEAN DEFAULT FALSE, -- kill switch fired?
            notes            VARCHAR,
            created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ── Individual trade log ─────────────────────────────────────────────────
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id               INTEGER PRIMARY KEY DEFAULT nextval('trade_seq'),
            trade_date       DATE,
            symbol           VARCHAR,
            side             VARCHAR,           -- 'buy' or 'sell'
            qty              DOUBLE,
            price            DOUBLE,
            order_type       VARCHAR,           -- 'market', 'limit', 'stop'
            strategy         VARCHAR,           -- 'ORB', 'VWAP', 'KILL_SWITCH'
            alpaca_order_id  VARCHAR,
            filled_at        TIMESTAMP,
            created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # Ensure the sequence exists for auto-incrementing trade IDs
    conn.execute("CREATE SEQUENCE IF NOT EXISTS trade_seq START 1")

    # ── Model metadata ───────────────────────────────────────────────────────
    conn.execute("""
        CREATE TABLE IF NOT EXISTS model_metadata (
            version          INTEGER PRIMARY KEY,
            trained_at       TIMESTAMP,
            n_samples        INTEGER,
            accuracy         DOUBLE,
            f1_score         DOUBLE,
            feature_importances VARCHAR,  -- JSON blob
            notes            VARCHAR
        )
    """)

    # ── Runtime state (single row, upserted) ─────────────────────────────────
    conn.execute("""
        CREATE TABLE IF NOT EXISTS bot_state (
            key   VARCHAR PRIMARY KEY,
            value VARCHAR
        )
    """)


# ── Daily Log Operations ────────────────────────────────────────────────────

def log_prediction(
    trade_date: date,
    prediction: int,
    probability: float,
    sod_equity: float,
) -> None:
    """Record the pre-market prediction for today."""
    conn = get_connection()
    conn.execute("""
        INSERT INTO daily_log (trade_date, prediction, probability, sod_equity)
        VALUES (?, ?, ?, ?)
        ON CONFLICT (trade_date) DO UPDATE SET
            prediction = excluded.prediction,
            probability = excluded.probability,
            sod_equity = excluded.sod_equity
    """, [trade_date, prediction, probability, sod_equity])
    conn.close()
    logger.info(f"Logged prediction for {trade_date}: pred={prediction}, prob={probability:.3f}")


def update_daily_result(
    trade_date: date,
    actual_good_day: Optional[int] = None,
    strategy_used: Optional[str] = None,
    pnl_dollars: Optional[float] = None,
    eod_equity: Optional[float] = None,
    halted: Optional[bool] = None,
    notes: Optional[str] = None,
) -> None:
    """Update end-of-day fields for a given trading date."""
    conn = get_connection()
    updates, params = [], []
    if actual_good_day is not None:
        updates.append("actual_good_day = ?"); params.append(actual_good_day)
    if strategy_used is not None:
        updates.append("strategy_used = ?"); params.append(strategy_used)
    if pnl_dollars is not None:
        updates.append("pnl_dollars = ?"); params.append(pnl_dollars)
    if eod_equity is not None:
        updates.append("eod_equity = ?"); params.append(eod_equity)
    if halted is not None:
        updates.append("halted = ?"); params.append(halted)
    if notes is not None:
        updates.append("notes = ?"); params.append(notes)

    if updates:
        params.append(trade_date)
        conn.execute(
            f"UPDATE daily_log SET {', '.join(updates)} WHERE trade_date = ?",
            params,
        )
    conn.close()


def log_trade(
    trade_date: date,
    symbol: str,
    side: str,
    qty: float,
    price: float,
    order_type: str,
    strategy: str,
    alpaca_order_id: str = "",
    filled_at: Optional[datetime] = None,
) -> None:
    """Record an individual trade execution."""
    conn = get_connection()
    conn.execute("""
        INSERT INTO trades (trade_date, symbol, side, qty, price,
                            order_type, strategy, alpaca_order_id, filled_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, [trade_date, symbol, side, qty, price, order_type,
          strategy, alpaca_order_id, filled_at])
    conn.close()


# ── Bot State (key-value store for runtime flags) ───────────────────────────

def set_state(key: str, value: str) -> None:
    conn = get_connection()
    conn.execute("""
        INSERT INTO bot_state (key, value) VALUES (?, ?)
        ON CONFLICT (key) DO UPDATE SET value = excluded.value
    """, [key, value])
    conn.close()


def get_state(key: str, default: str = "") -> str:
    conn = get_connection()
    result = conn.execute(
        "SELECT value FROM bot_state WHERE key = ?", [key]
    ).fetchone()
    conn.close()
    return result[0] if result else default


# ── Query Helpers for the Dashboard ─────────────────────────────────────────

def get_daily_log_df(limit: int = 60) -> pd.DataFrame:
    """Return recent daily log as a DataFrame for the Streamlit UI."""
    conn = get_connection()
    df = conn.execute(f"""
        SELECT * FROM daily_log
        ORDER BY trade_date DESC
        LIMIT {limit}
    """).fetchdf()
    conn.close()
    return df


def get_cumulative_pnl() -> pd.DataFrame:
    """Return cumulative P&L series for charting."""
    conn = get_connection()
    df = conn.execute("""
        SELECT trade_date,
               pnl_dollars,
               SUM(pnl_dollars) OVER (ORDER BY trade_date) AS cumulative_pnl
        FROM daily_log
        WHERE pnl_dollars IS NOT NULL
        ORDER BY trade_date
    """).fetchdf()
    conn.close()
    return df


def get_model_metadata() -> pd.DataFrame:
    """Return all model versions and their metrics."""
    conn = get_connection()
    df = conn.execute("""
        SELECT * FROM model_metadata ORDER BY version DESC
    """).fetchdf()
    conn.close()
    return df


def get_trade_log(limit: int = 100) -> pd.DataFrame:
    conn = get_connection()
    df = conn.execute(f"""
        SELECT * FROM trades ORDER BY created_at DESC LIMIT {limit}
    """).fetchdf()
    conn.close()
    return df
