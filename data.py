"""
data.py — Resilient Data Pipeline
===================================
All external data acquisition lives here. Every API call is wrapped in
exponential-backoff retry logic via tenacity. Three data sources:

  1. yfinance   — Historical daily OHLCV for SPY, QQQ, IWM, ^VIX
  2. alpaca-py  — Pre-market quotes, intraday bars, account state, execution
  3. Finnhub    — Macro economic calendar (FOMC, CPI, NFP flagging)
"""

import time
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
import requests
import yfinance as yf
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest,
    LimitOrderRequest,
    GetOrdersRequest,
)
from alpaca.trading.enums import OrderSide, TimeInForce, OrderStatus, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import (
    StockLatestQuoteRequest,
    StockBarsRequest,
    StockSnapshotRequest,
)
from alpaca.data.timeframe import TimeFrame

from config import (
    ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_BASE_URL,
    FINNHUB_API_KEY,
    PRIMARY_SYMBOL, BREADTH_SYMBOLS, VOLATILITY_SYMBOL,
    LOOKBACK_DAYS, HISTORICAL_CACHE,
    logger,
)

# ═══════════════════════════════════════════════════════════════════════════════
# RETRY DECORATOR — exponential backoff: 1s, 2s, 4s (max 3 attempts)
# ═══════════════════════════════════════════════════════════════════════════════
_retry_config = dict(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((requests.RequestException, Exception)),
    before_sleep=before_sleep_log(logger, "WARNING"),
    reraise=True,
)

# ═══════════════════════════════════════════════════════════════════════════════
# ALPACA CLIENT SINGLETONS
# ═══════════════════════════════════════════════════════════════════════════════
# These are initialized lazily on first use so config validation can run first.
_trading_client: Optional[TradingClient] = None
_data_client: Optional[StockHistoricalDataClient] = None


def get_trading_client() -> TradingClient:
    """Lazy-init Alpaca trading client (paper mode)."""
    global _trading_client
    if _trading_client is None:
        _trading_client = TradingClient(
            ALPACA_API_KEY,
            ALPACA_SECRET_KEY,
            paper=True,  # ALWAYS paper trading
        )
        logger.info("Alpaca TradingClient initialized (paper mode).")
    return _trading_client


def get_data_client() -> StockHistoricalDataClient:
    """Lazy-init Alpaca historical data client."""
    global _data_client
    if _data_client is None:
        _data_client = StockHistoricalDataClient(
            ALPACA_API_KEY,
            ALPACA_SECRET_KEY,
        )
        logger.info("Alpaca StockHistoricalDataClient initialized.")
    return _data_client


# ═══════════════════════════════════════════════════════════════════════════════
# 1. HISTORICAL DATA (yfinance)
# ═══════════════════════════════════════════════════════════════════════════════

@retry(**_retry_config)
def fetch_historical_ohlcv(
    symbols: List[str],
    lookback_days: int = LOOKBACK_DAYS,
) -> Dict[str, pd.DataFrame]:
    """
    Fetch daily OHLCV for multiple symbols from yfinance.
    Returns a dict of {symbol: DataFrame} with columns:
        Open, High, Low, Close, Volume
    Index is DatetimeIndex (timezone-naive, date only).
    """
    end = date.today()
    start = end - timedelta(days=int(lookback_days * 1.5))  # buffer for weekends

    result = {}
    for sym in symbols:
        logger.info(f"Fetching historical data for {sym} ({start} → {end})")
        ticker = yf.Ticker(sym)
        df = ticker.history(start=str(start), end=str(end), auto_adjust=True)

        if df.empty:
            raise ValueError(f"No data returned for {sym}")

        # Normalize index to date-only
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df = df.tail(lookback_days)
        result[sym] = df
        logger.info(f"  → {len(df)} bars for {sym}")

    return result


def fetch_and_cache_history() -> Dict[str, pd.DataFrame]:
    """
    Fetch full historical dataset and cache to parquet for fast restarts.
    Returns the dict of DataFrames.
    """
    all_symbols = BREADTH_SYMBOLS + [VOLATILITY_SYMBOL]
    data = fetch_historical_ohlcv(all_symbols)

    # Cache SPY as the primary reference (features merge on its index)
    if PRIMARY_SYMBOL in data:
        data[PRIMARY_SYMBOL].to_parquet(HISTORICAL_CACHE)
        logger.info(f"Cached {PRIMARY_SYMBOL} history → {HISTORICAL_CACHE}")

    return data


# ═══════════════════════════════════════════════════════════════════════════════
# 2. PRE-MARKET / INTRADAY DATA (Alpaca)
# ═══════════════════════════════════════════════════════════════════════════════

@retry(**_retry_config)
def get_latest_quotes(symbols: List[str]) -> Dict[str, dict]:
    """
    Fetch the latest quote (bid/ask/last) for each symbol via Alpaca.
    Returns {symbol: {bid, ask, last, timestamp}}.
    """
    client = get_data_client()
    request = StockLatestQuoteRequest(symbol_or_symbols=symbols)
    quotes = client.get_stock_latest_quote(request)

    result = {}
    for sym, quote in quotes.items():
        result[sym] = {
            "bid": float(quote.bid_price) if quote.bid_price else None,
            "ask": float(quote.ask_price) if quote.ask_price else None,
            "last": float(quote.ask_price or quote.bid_price or 0),
            "timestamp": quote.timestamp,
        }
    return result


@retry(**_retry_config)
def get_intraday_bars(
    symbol: str,
    timeframe: TimeFrame = TimeFrame.Minute,
    limit: int = 390,  # full trading day
) -> pd.DataFrame:
    """
    Fetch recent intraday bars for a symbol.
    Returns DataFrame with Open, High, Low, Close, Volume, VWAP.
    """
    client = get_data_client()
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=timeframe,
        limit=limit,
    )
    bars = client.get_stock_bars(request)
    records = []
    for bar in bars[symbol]:
        records.append({
            "timestamp": bar.timestamp,
            "open": float(bar.open),
            "high": float(bar.high),
            "low": float(bar.low),
            "close": float(bar.close),
            "volume": float(bar.volume),
            "vwap": float(bar.vwap) if bar.vwap else None,
        })
    df = pd.DataFrame(records)
    if not df.empty:
        df.set_index("timestamp", inplace=True)
    return df


@retry(**_retry_config)
def get_snapshot(symbol: str) -> dict:
    """Get the full snapshot (quote + latest bar + daily bar) for a symbol."""
    client = get_data_client()
    request = StockSnapshotRequest(symbol_or_symbols=symbol)
    snapshots = client.get_stock_snapshot(request)
    snap = snapshots.get(symbol)
    if snap is None:
        return {}
    return {
        "latest_trade_price": float(snap.latest_trade.price) if snap.latest_trade else None,
        "prev_daily_close": float(snap.previous_daily_bar.close) if snap.previous_daily_bar else None,
        "prev_daily_high": float(snap.previous_daily_bar.high) if snap.previous_daily_bar else None,
        "prev_daily_low": float(snap.previous_daily_bar.low) if snap.previous_daily_bar else None,
        "minute_bar_close": float(snap.minute_bar.close) if snap.minute_bar else None,
        "minute_bar_vwap": float(snap.minute_bar.vwap) if snap.minute_bar and snap.minute_bar.vwap else None,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. ACCOUNT & POSITION STATE (Alpaca) — for crash recovery
# ═══════════════════════════════════════════════════════════════════════════════

@retry(**_retry_config)
def get_account_info() -> dict:
    """Return current account equity, cash, buying power."""
    client = get_trading_client()
    acct = client.get_account()
    return {
        "equity": float(acct.equity),
        "cash": float(acct.cash),
        "buying_power": float(acct.buying_power),
        "portfolio_value": float(acct.portfolio_value),
        "last_equity": float(acct.last_equity),
    }


@retry(**_retry_config)
def get_open_positions() -> List[dict]:
    """Return list of currently open positions."""
    client = get_trading_client()
    positions = client.get_all_positions()
    return [
        {
            "symbol": pos.symbol,
            "qty": float(pos.qty),
            "side": pos.side,
            "avg_entry_price": float(pos.avg_entry_price),
            "current_price": float(pos.current_price),
            "unrealized_pl": float(pos.unrealized_pl),
            "market_value": float(pos.market_value),
        }
        for pos in positions
    ]


@retry(**_retry_config)
def get_open_orders() -> List[dict]:
    """Return list of currently open/pending orders."""
    client = get_trading_client()
    request = GetOrdersRequest(status=QueryOrderStatus.OPEN)
    orders = client.get_orders(request)
    return [
        {
            "id": str(order.id),
            "symbol": order.symbol,
            "side": str(order.side),
            "qty": float(order.qty) if order.qty else None,
            "type": str(order.type),
            "status": str(order.status),
            "submitted_at": order.submitted_at,
        }
        for order in orders
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# 4. MACRO CALENDAR (Finnhub)
# ═══════════════════════════════════════════════════════════════════════════════

@retry(**_retry_config)
def fetch_macro_events(
    from_date: Optional[date] = None,
    to_date: Optional[date] = None,
) -> List[dict]:
    """
    Fetch economic calendar events from Finnhub.
    Returns list of events with impact ratings.
    High-impact keywords: FOMC, CPI, Non-Farm Payroll, GDP, PPI, PCE.
    """
    if from_date is None:
        from_date = date.today()
    if to_date is None:
        to_date = from_date + timedelta(days=1)

    url = "https://finnhub.io/api/v1/calendar/economic"
    params = {
        "from": from_date.isoformat(),
        "to": to_date.isoformat(),
        "token": FINNHUB_API_KEY,
    }

    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    events = data.get("economicCalendar", [])
    logger.info(f"Finnhub: {len(events)} macro events for {from_date}")
    return events


# High-impact event keywords used for feature flagging
HIGH_IMPACT_KEYWORDS = [
    "FOMC", "Federal Funds Rate", "CPI", "Consumer Price Index",
    "Non-Farm", "Nonfarm", "NFP", "GDP", "PPI", "PCE",
    "Retail Sales", "Unemployment Rate", "Interest Rate Decision",
]


def is_high_impact_day(events: Optional[List[dict]] = None) -> bool:
    """
    Check if today has any high-impact macro events.
    Returns True if FOMC/CPI/NFP etc. are scheduled.
    """
    if events is None:
        try:
            events = fetch_macro_events()
        except Exception as e:
            logger.warning(f"Could not fetch macro calendar: {e}. Assuming no events.")
            return False

    for event in events:
        event_name = event.get("event", "").upper()
        impact = event.get("impact", "").lower()
        # Flag if explicitly high impact OR matches our keywords
        if impact == "high" or any(kw.upper() in event_name for kw in HIGH_IMPACT_KEYWORDS):
            logger.warning(f"HIGH IMPACT EVENT: {event.get('event')} at {event.get('time', 'N/A')}")
            return True
    return False


# ═══════════════════════════════════════════════════════════════════════════════
# 5. ORDER EXECUTION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

@retry(**_retry_config)
def submit_market_order(symbol: str, qty: float, side: str) -> dict:
    """Submit a market order. Returns order details dict."""
    client = get_trading_client()
    order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
    request = MarketOrderRequest(
        symbol=symbol,
        qty=qty,
        side=order_side,
        time_in_force=TimeInForce.DAY,
    )
    order = client.submit_order(request)
    logger.info(f"MARKET ORDER submitted: {side} {qty} {symbol} → ID={order.id}")
    return {
        "id": str(order.id),
        "symbol": order.symbol,
        "side": str(order.side),
        "qty": float(order.qty) if order.qty else qty,
        "status": str(order.status),
    }


@retry(**_retry_config)
def submit_limit_order(
    symbol: str, qty: float, side: str, limit_price: float,
) -> dict:
    """Submit a limit order. Returns order details dict."""
    client = get_trading_client()
    order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
    request = LimitOrderRequest(
        symbol=symbol,
        qty=qty,
        side=order_side,
        limit_price=round(limit_price, 2),
        time_in_force=TimeInForce.DAY,
    )
    order = client.submit_order(request)
    logger.info(
        f"LIMIT ORDER submitted: {side} {qty} {symbol} @ ${limit_price:.2f} → ID={order.id}"
    )
    return {
        "id": str(order.id),
        "symbol": order.symbol,
        "side": str(order.side),
        "qty": float(order.qty) if order.qty else qty,
        "status": str(order.status),
    }


@retry(**_retry_config)
def cancel_all_orders() -> int:
    """Cancel all open orders. Returns count cancelled."""
    client = get_trading_client()
    cancelled = client.cancel_orders()
    count = len(cancelled) if cancelled else 0
    logger.info(f"Cancelled {count} open orders.")
    return count


@retry(**_retry_config)
def liquidate_all_positions() -> int:
    """Close all open positions at market. Returns count closed."""
    client = get_trading_client()
    client.close_all_positions(cancel_orders=True)
    logger.warning("LIQUIDATED all positions.")
    return 1
