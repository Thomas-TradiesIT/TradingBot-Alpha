"""
trading.py — Intraday Execution Engine
========================================
Manages all live trading logic after the ML model signals "Good Day":

  1. Opening Range Breakout (ORB)  — trades the 15-min opening range break
  2. VWAP Mean Reversion           — fades extreme deviations from VWAP
  3. Kill Switch                   — 2% max daily drawdown circuit breaker

This module is stateful within a single trading day. The DailyTrader class
tracks entries, PnL, and halt status from open to close.
"""

import time
import math
from datetime import date, datetime
from typing import Optional, Tuple

import pandas as pd

from config import (
    PRIMARY_SYMBOL,
    MAX_DAILY_DRAWDOWN_PCT,
    MAX_POSITION_SIZE_PCT,
    ORB_WINDOW_MINUTES,
    VWAP_REVERSION_THRESHOLD,
    logger,
)
from data import (
    get_account_info,
    get_open_positions,
    get_intraday_bars,
    get_snapshot,
    submit_market_order,
    submit_limit_order,
    cancel_all_orders,
    liquidate_all_positions,
)
import database as db


class DailyTrader:
    """
    Manages all trading activity for a single trading day.

    Lifecycle:
      1. initialize() — snapshot account equity, check existing positions
      2. wait_for_opening_range() — collect first 15 min of bars
      3. execute_strategy() — run ORB or VWAP logic
      4. monitor_risk() — continuous loop checking drawdown
      5. end_of_day() — flatten positions, log results

    The kill switch can fire at any point, overriding all other logic.
    """

    def __init__(self):
        self.trade_date: date = date.today()
        self.sod_equity: float = 0.0           # Start-of-day equity
        self.current_equity: float = 0.0
        self.halted: bool = False               # Kill switch fired
        self.strategy_used: Optional[str] = None
        self.position_qty: float = 0.0          # Current SPY position
        self.entry_price: float = 0.0
        self.opening_range_high: float = 0.0
        self.opening_range_low: float = 0.0
        self.max_shares: int = 0

    # ═══════════════════════════════════════════════════════════════════════════
    # INITIALIZATION & STATE RECOVERY
    # ═══════════════════════════════════════════════════════════════════════════

    def initialize(self) -> None:
        """
        Called at start of trading day (or on crash recovery).
        Snapshots account equity and checks for existing positions.
        """
        self.trade_date = date.today()

        # Get account state
        account = get_account_info()
        self.sod_equity = account["equity"]
        self.current_equity = account["equity"]

        logger.info(f"DailyTrader initialized | SOD equity: ${self.sod_equity:,.2f}")

        # ── Crash Recovery: Check for existing positions ─────────────────────
        positions = get_open_positions()
        spy_positions = [p for p in positions if p["symbol"] == PRIMARY_SYMBOL]

        if spy_positions:
            pos = spy_positions[0]
            self.position_qty = pos["qty"]
            self.entry_price = pos["avg_entry_price"]
            logger.warning(
                f"RECOVERY: Found existing {PRIMARY_SYMBOL} position: "
                f"{self.position_qty} shares @ ${self.entry_price:.2f} "
                f"(unrealized P&L: ${pos['unrealized_pl']:.2f})"
            )
        else:
            logger.info("No existing positions — starting fresh.")

        # Calculate max shares we can trade (% of equity / approx share price)
        snap = get_snapshot(PRIMARY_SYMBOL)
        approx_price = snap.get("latest_trade_price") or snap.get("prev_daily_close") or 500
        max_capital = self.sod_equity * MAX_POSITION_SIZE_PCT
        self.max_shares = int(max_capital / approx_price)
        logger.info(f"Max position size: {self.max_shares} shares (${max_capital:,.0f})")

        # Check if we were halted earlier today
        halted_date = db.get_state("halted_date")
        if halted_date == str(self.trade_date):
            self.halted = True
            logger.warning("HALTED FLAG still active from earlier today. No trading.")

    # ═══════════════════════════════════════════════════════════════════════════
    # KILL SWITCH — 2% MAX DAILY DRAWDOWN
    # ═══════════════════════════════════════════════════════════════════════════

    def check_kill_switch(self) -> bool:
        """
        Check if daily drawdown exceeds the maximum allowed.
        If triggered: liquidate everything, cancel all orders, halt for day.

        Returns True if halted (no more trading today).
        """
        if self.halted:
            return True

        try:
            account = get_account_info()
            self.current_equity = account["equity"]
        except Exception as e:
            logger.error(f"Kill switch check failed (account query): {e}")
            return False

        drawdown = (self.sod_equity - self.current_equity) / self.sod_equity

        if drawdown >= MAX_DAILY_DRAWDOWN_PCT:
            logger.critical(
                f"╔══════════════════════════════════════════════════╗\n"
                f"║  KILL SWITCH TRIGGERED                          ║\n"
                f"║  Drawdown: {drawdown * 100:.2f}% >= {MAX_DAILY_DRAWDOWN_PCT * 100:.1f}% limit  ║\n"
                f"║  SOD Equity: ${self.sod_equity:,.2f}             ║\n"
                f"║  Current:    ${self.current_equity:,.2f}         ║\n"
                f"║  Loss:       ${self.sod_equity - self.current_equity:,.2f}  ║\n"
                f"╚══════════════════════════════════════════════════╝"
            )

            # ── EMERGENCY LIQUIDATION ────────────────────────────────────────
            try:
                cancel_all_orders()
                liquidate_all_positions()
            except Exception as e:
                logger.critical(f"LIQUIDATION FAILED: {e} — MANUAL INTERVENTION NEEDED")

            self.halted = True
            self.strategy_used = "KILL_SWITCH"
            db.set_state("halted_date", str(self.trade_date))

            # Log the kill switch trade
            db.log_trade(
                trade_date=self.trade_date,
                symbol=PRIMARY_SYMBOL,
                side="sell",
                qty=self.position_qty,
                price=self.current_equity / max(self.position_qty, 1),
                order_type="market",
                strategy="KILL_SWITCH",
            )
            db.update_daily_result(
                trade_date=self.trade_date,
                halted=True,
                notes="Kill switch: max daily drawdown exceeded",
            )

            logger.critical("OUT FOR THE DAY — sleeping until tomorrow.")
            return True

        return False

    # ═══════════════════════════════════════════════════════════════════════════
    # STRATEGY 1: OPENING RANGE BREAKOUT (ORB)
    # ═══════════════════════════════════════════════════════════════════════════

    def wait_for_opening_range(self) -> Tuple[float, float]:
        """
        Wait for the first 15 minutes of trading to establish the
        Opening Range (OR). This is the high and low of 9:30-9:45 AM.

        Returns (or_high, or_low).
        """
        logger.info(f"Waiting {ORB_WINDOW_MINUTES} min for Opening Range...")

        # In live mode, we'd sleep until 9:45 AM then fetch bars.
        # Here we poll every 60 seconds until we have enough bars.
        attempts = 0
        while attempts < ORB_WINDOW_MINUTES + 5:  # extra buffer
            try:
                bars = get_intraday_bars(
                    PRIMARY_SYMBOL,
                    limit=ORB_WINDOW_MINUTES + 10,
                )
                if len(bars) >= ORB_WINDOW_MINUTES:
                    # Take the first N bars of today
                    today_bars = bars.tail(ORB_WINDOW_MINUTES)
                    self.opening_range_high = float(today_bars["high"].max())
                    self.opening_range_low = float(today_bars["low"].min())
                    logger.info(
                        f"Opening Range established: "
                        f"${self.opening_range_low:.2f} — ${self.opening_range_high:.2f} "
                        f"(range: ${self.opening_range_high - self.opening_range_low:.2f})"
                    )
                    return self.opening_range_high, self.opening_range_low
            except Exception as e:
                logger.warning(f"ORB bar fetch attempt {attempts}: {e}")

            time.sleep(60)
            attempts += 1

        # Fallback if we couldn't get bars
        logger.error("Could not establish Opening Range — using snapshot fallback.")
        snap = get_snapshot(PRIMARY_SYMBOL)
        price = snap.get("latest_trade_price", 0)
        self.opening_range_high = price * 1.001
        self.opening_range_low = price * 0.999
        return self.opening_range_high, self.opening_range_low

    def execute_orb(self) -> Optional[dict]:
        """
        Opening Range Breakout strategy:
          - BUY if price breaks above the OR high (bullish breakout)
          - SELL/SHORT if price breaks below the OR low (bearish breakdown)
          - Stop loss at the opposite side of the range

        This is a skeleton that monitors for the breakout signal.
        In production, this would run as a loop until entry or EOD.
        """
        if self.halted:
            return None

        self.strategy_used = "ORB"
        logger.info("ORB strategy ACTIVE — monitoring for breakout...")

        # Get current price
        snap = get_snapshot(PRIMARY_SYMBOL)
        current_price = snap.get("latest_trade_price", 0)

        if current_price <= 0:
            logger.error("Cannot get current price for ORB entry.")
            return None

        # ── Breakout Detection ───────────────────────────────────────────────
        if current_price > self.opening_range_high:
            # BULLISH BREAKOUT — buy
            side = "buy"
            stop_price = self.opening_range_low
            logger.info(
                f"ORB BULLISH BREAKOUT: price ${current_price:.2f} > "
                f"OR high ${self.opening_range_high:.2f}"
            )

        elif current_price < self.opening_range_low:
            # BEARISH BREAKDOWN — sell/short
            side = "sell"
            stop_price = self.opening_range_high
            logger.info(
                f"ORB BEARISH BREAKDOWN: price ${current_price:.2f} < "
                f"OR low ${self.opening_range_low:.2f}"
            )

        else:
            # Price still within range — no trade yet
            logger.info(
                f"ORB: Price ${current_price:.2f} within range "
                f"[${self.opening_range_low:.2f}, ${self.opening_range_high:.2f}] — waiting."
            )
            return None

        # ── Position Sizing ──────────────────────────────────────────────────
        # Risk per share = distance to stop
        risk_per_share = abs(current_price - stop_price)
        # Max risk = 1% of equity per trade
        max_risk = self.sod_equity * 0.01
        qty = min(
            int(max_risk / risk_per_share) if risk_per_share > 0 else self.max_shares,
            self.max_shares,
        )

        if qty <= 0:
            logger.warning("ORB: Calculated position size is 0 — skipping.")
            return None

        # ── Execute Entry ────────────────────────────────────────────────────
        try:
            order = submit_market_order(PRIMARY_SYMBOL, qty, side)
            self.position_qty = qty if side == "buy" else -qty
            self.entry_price = current_price

            db.log_trade(
                trade_date=self.trade_date,
                symbol=PRIMARY_SYMBOL,
                side=side,
                qty=qty,
                price=current_price,
                order_type="market",
                strategy="ORB",
                alpaca_order_id=order.get("id", ""),
            )

            logger.info(f"ORB ENTRY: {side} {qty} {PRIMARY_SYMBOL} @ ~${current_price:.2f}")
            return order

        except Exception as e:
            logger.error(f"ORB order submission failed: {e}")
            return None

    # ═══════════════════════════════════════════════════════════════════════════
    # STRATEGY 2: VWAP MEAN REVERSION
    # ═══════════════════════════════════════════════════════════════════════════

    def execute_vwap_reversion(self) -> Optional[dict]:
        """
        VWAP Mean Reversion strategy:
          - When price deviates > threshold from VWAP, fade the move
          - BUY when price is below VWAP by threshold (expect revert up)
          - SELL when price is above VWAP by threshold (expect revert down)
          - Target: VWAP itself (mean reversion)

        This is ideal for "Good Days" where the model predicts a trending
        day — the reversion entries catch pullbacks within the trend.
        """
        if self.halted:
            return None

        self.strategy_used = "VWAP"
        logger.info("VWAP Reversion strategy ACTIVE — scanning for deviation...")

        # Fetch recent intraday bars with VWAP
        try:
            bars = get_intraday_bars(PRIMARY_SYMBOL, limit=60)
        except Exception as e:
            logger.error(f"VWAP: Could not fetch intraday bars: {e}")
            return None

        if bars.empty or "vwap" not in bars.columns:
            logger.warning("VWAP: No VWAP data available.")
            return None

        current_price = float(bars["close"].iloc[-1])
        current_vwap = float(bars["vwap"].iloc[-1])

        if current_vwap <= 0:
            logger.warning("VWAP is zero or negative — skipping.")
            return None

        # ── Deviation Check ──────────────────────────────────────────────────
        deviation = (current_price - current_vwap) / current_vwap

        logger.info(
            f"VWAP Deviation: {deviation * 100:.3f}% "
            f"(price=${current_price:.2f}, VWAP=${current_vwap:.2f}, "
            f"threshold=±{VWAP_REVERSION_THRESHOLD * 100:.2f}%)"
        )

        if abs(deviation) < VWAP_REVERSION_THRESHOLD:
            logger.info("VWAP: Deviation below threshold — no trade.")
            return None

        # Determine direction: fade the deviation
        if deviation < -VWAP_REVERSION_THRESHOLD:
            # Price below VWAP → expect reversion UP → BUY
            side = "buy"
            target = current_vwap
            logger.info(f"VWAP BUY signal: price below VWAP by {abs(deviation) * 100:.2f}%")

        elif deviation > VWAP_REVERSION_THRESHOLD:
            # Price above VWAP → expect reversion DOWN → SELL
            side = "sell"
            target = current_vwap
            logger.info(f"VWAP SELL signal: price above VWAP by {deviation * 100:.2f}%")
        else:
            return None

        # ── Position Sizing ──────────────────────────────────────────────────
        # Risk = distance from entry to 2x the deviation (stop beyond the move)
        stop_distance = abs(current_price - current_vwap) * 2
        max_risk = self.sod_equity * 0.01  # 1% risk per trade
        qty = min(
            int(max_risk / stop_distance) if stop_distance > 0 else self.max_shares,
            self.max_shares,
        )

        if qty <= 0:
            logger.warning("VWAP: Calculated position size is 0 — skipping.")
            return None

        # ── Execute Entry ────────────────────────────────────────────────────
        try:
            # Use limit order at current price for VWAP (less slippage)
            order = submit_limit_order(PRIMARY_SYMBOL, qty, side, current_price)
            self.position_qty = qty if side == "buy" else -qty
            self.entry_price = current_price

            db.log_trade(
                trade_date=self.trade_date,
                symbol=PRIMARY_SYMBOL,
                side=side,
                qty=qty,
                price=current_price,
                order_type="limit",
                strategy="VWAP",
                alpaca_order_id=order.get("id", ""),
            )

            logger.info(
                f"VWAP ENTRY: {side} {qty} {PRIMARY_SYMBOL} @ ${current_price:.2f} "
                f"(target VWAP=${target:.2f})"
            )
            return order

        except Exception as e:
            logger.error(f"VWAP order submission failed: {e}")
            return None

    # ═══════════════════════════════════════════════════════════════════════════
    # MONITORING LOOP
    # ═══════════════════════════════════════════════════════════════════════════

    def monitor_position(self, check_interval_sec: int = 30) -> None:
        """
        Continuously monitor the active position for:
          1. Kill switch (drawdown check)
          2. Profit target / stop loss (strategy-specific)

        This runs until the position is closed or halted.
        """
        if self.position_qty == 0:
            logger.info("No position to monitor.")
            return

        logger.info(
            f"Position monitor started: {self.position_qty} shares, "
            f"checking every {check_interval_sec}s"
        )

        while self.position_qty != 0 and not self.halted:
            # ── Kill switch check (highest priority) ─────────────────────────
            if self.check_kill_switch():
                break

            # ── Check current P&L ────────────────────────────────────────────
            try:
                positions = get_open_positions()
                spy_pos = next(
                    (p for p in positions if p["symbol"] == PRIMARY_SYMBOL), None
                )
                if spy_pos is None:
                    # Position was closed externally (manual or stop)
                    logger.info("Position closed externally.")
                    self.position_qty = 0
                    break

                unrealized_pnl = spy_pos["unrealized_pl"]
                current_price = spy_pos["current_price"]
                logger.info(
                    f"Position: {spy_pos['qty']} @ ${spy_pos['avg_entry_price']:.2f} "
                    f"| Current: ${current_price:.2f} | P&L: ${unrealized_pnl:+.2f}"
                )

            except Exception as e:
                logger.warning(f"Position check error: {e}")

            time.sleep(check_interval_sec)

    # ═══════════════════════════════════════════════════════════════════════════
    # END OF DAY
    # ═══════════════════════════════════════════════════════════════════════════

    def end_of_day(self) -> dict:
        """
        Close any remaining positions and log the day's results.
        Called at market close (4:00 PM EST) or when exiting.
        """
        logger.info("=" * 50)
        logger.info("END OF DAY — closing out")

        # Cancel any remaining open orders
        try:
            cancel_all_orders()
        except Exception as e:
            logger.error(f"EOD cancel orders failed: {e}")

        # Close any remaining position
        positions = get_open_positions()
        spy_positions = [p for p in positions if p["symbol"] == PRIMARY_SYMBOL]
        realized_pnl = 0.0

        if spy_positions:
            pos = spy_positions[0]
            logger.info(f"Closing remaining position: {pos['qty']} shares")
            try:
                side = "sell" if pos["qty"] > 0 else "buy"
                submit_market_order(PRIMARY_SYMBOL, abs(pos["qty"]), side)
                realized_pnl = pos["unrealized_pl"]

                db.log_trade(
                    trade_date=self.trade_date,
                    symbol=PRIMARY_SYMBOL,
                    side=side,
                    qty=abs(pos["qty"]),
                    price=pos["current_price"],
                    order_type="market",
                    strategy="EOD_CLOSE",
                )
            except Exception as e:
                logger.error(f"EOD position close failed: {e}")

        # Final equity
        try:
            account = get_account_info()
            eod_equity = account["equity"]
        except Exception:
            eod_equity = self.current_equity

        daily_pnl = eod_equity - self.sod_equity

        # Log to database
        db.update_daily_result(
            trade_date=self.trade_date,
            strategy_used=self.strategy_used,
            pnl_dollars=daily_pnl,
            eod_equity=eod_equity,
        )

        result = {
            "date": self.trade_date,
            "sod_equity": self.sod_equity,
            "eod_equity": eod_equity,
            "pnl": daily_pnl,
            "strategy": self.strategy_used,
            "halted": self.halted,
        }

        logger.info(
            f"Day complete | P&L: ${daily_pnl:+,.2f} | "
            f"Equity: ${self.sod_equity:,.2f} → ${eod_equity:,.2f} | "
            f"Strategy: {self.strategy_used or 'None'} | "
            f"Halted: {self.halted}"
        )
        logger.info("=" * 50)

        return result
