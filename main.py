"""
main.py — Bot Orchestrator
============================
The main entry point. Responsibilities:

  1. Validate configuration (API keys present)
  2. Initialize/load the ML model (train if no saved model exists)
  3. Recover state from any mid-day crash
  4. Schedule the daily prediction job (9:25 AM EST)
  5. Schedule weekly model retraining (Saturday)
  6. Schedule end-of-day cleanup (4:05 PM EST)
  7. Keep the process alive

Usage:
    python main.py              # Normal startup
    python main.py --retrain    # Force immediate retraining then start
"""

import sys
import signal
import argparse
from datetime import date, datetime

import pytz
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from config import (
    validate_config,
    PREDICTION_HOUR, PREDICTION_MINUTE,
    RETRAIN_DAY, TIMEZONE,
    BREADTH_SYMBOLS, VOLATILITY_SYMBOL, PRIMARY_SYMBOL,
    logger,
)
from data import (
    fetch_historical_ohlcv,
    fetch_and_cache_history,
    get_latest_quotes,
    get_account_info,
    get_open_positions,
    get_open_orders,
    is_high_impact_day,
)
from features import build_live_features
from model import good_day_model
from trading import DailyTrader
import database as db

# ═══════════════════════════════════════════════════════════════════════════════
# DAILY PREDICTION JOB — runs at 9:25 AM EST every weekday
# ═══════════════════════════════════════════════════════════════════════════════

def daily_prediction_job():
    """
    The core daily workflow:
      1. Fetch fresh historical + pre-market data
      2. Build the live feature vector
      3. Run the ML prediction
      4. If "Good Day" → activate intraday execution
      5. If not → sit in cash, log the decision
    """
    today = date.today()
    logger.info("=" * 70)
    logger.info(f"  DAILY PREDICTION JOB — {today}")
    logger.info("=" * 70)

    # ── Step 1: Fetch data ───────────────────────────────────────────────────
    try:
        all_symbols = BREADTH_SYMBOLS + [VOLATILITY_SYMBOL]
        historical_data = fetch_historical_ohlcv(all_symbols)
    except Exception as e:
        logger.error(f"CRITICAL: Historical data fetch failed: {e}")
        db.log_prediction(today, prediction=0, probability=0, sod_equity=0)
        db.update_daily_result(today, notes=f"Data fetch failed: {e}")
        return

    # Get pre-market quotes for breadth calculation
    try:
        live_quotes = get_latest_quotes(BREADTH_SYMBOLS)
    except Exception as e:
        logger.warning(f"Pre-market quotes failed: {e}. Using empty quotes.")
        live_quotes = {}

    # Check for high-impact macro events
    try:
        macro_day = is_high_impact_day()
    except Exception:
        macro_day = False

    # Get account info
    try:
        account = get_account_info()
        sod_equity = account["equity"]
    except Exception as e:
        logger.error(f"Account query failed: {e}")
        sod_equity = 0

    # ── Step 2: Build feature vector ─────────────────────────────────────────
    try:
        features = build_live_features(historical_data, live_quotes, macro_day)
        logger.info(f"Live features:\n{features.to_string()}")
    except Exception as e:
        logger.error(f"Feature engineering failed: {e}")
        db.log_prediction(today, prediction=0, probability=0, sod_equity=sod_equity)
        return

    # ── Step 3: Predict ──────────────────────────────────────────────────────
    try:
        prediction, probability = good_day_model.predict(features)
    except Exception as e:
        logger.error(f"Model prediction failed: {e}")
        db.log_prediction(today, prediction=0, probability=0, sod_equity=sod_equity)
        return

    # ── Step 4: Log prediction ───────────────────────────────────────────────
    db.log_prediction(today, prediction, probability, sod_equity)

    if macro_day:
        logger.warning("HIGH IMPACT MACRO DAY detected — extra caution advised.")

    # ── Step 5: Act on prediction ────────────────────────────────────────────
    if prediction == 1:
        logger.info(
            f"╔══════════════════════════════════════════╗\n"
            f"║  GOOD DAY PREDICTED — TRADING ACTIVE     ║\n"
            f"║  Probability: {probability:.3f}                    ║\n"
            f"╚══════════════════════════════════════════╝"
        )
        db.set_state("status", "TRADING ACTIVE")
        db.set_state("probability", f"{probability:.4f}")

        # Launch intraday execution in background
        _run_intraday_execution(historical_data)

    else:
        logger.info(
            f"╔══════════════════════════════════════════╗\n"
            f"║  SITTING OUT — Not a Good Day            ║\n"
            f"║  Probability: {probability:.3f}                    ║\n"
            f"╚══════════════════════════════════════════╝"
        )
        db.set_state("status", "SITTING OUT")
        db.set_state("probability", f"{probability:.4f}")
        db.update_daily_result(today, notes="Model predicted sit-out day")


def _run_intraday_execution(historical_data):
    """
    Run the full intraday trading sequence.
    Called only when the model predicts a "Good Day".
    """
    trader = DailyTrader()
    trader.initialize()

    if trader.halted:
        logger.warning("Trader is halted — no execution.")
        return

    # Wait for the 15-minute opening range
    or_high, or_low = trader.wait_for_opening_range()

    # Check kill switch before entering
    if trader.check_kill_switch():
        return

    # ── Strategy Selection ───────────────────────────────────────────────────
    # Primary: ORB (breakout of opening range)
    # Fallback: VWAP reversion if ORB doesn't trigger within the range
    order = trader.execute_orb()

    if order is None:
        # ORB didn't trigger — try VWAP reversion
        logger.info("ORB did not trigger — falling back to VWAP reversion.")
        order = trader.execute_vwap_reversion()

    if order is not None:
        # Monitor the position (blocking loop with kill switch checks)
        trader.monitor_position(check_interval_sec=30)


# ═══════════════════════════════════════════════════════════════════════════════
# END-OF-DAY JOB — runs at 4:05 PM EST
# ═══════════════════════════════════════════════════════════════════════════════

def end_of_day_job():
    """Close all positions and log daily results."""
    logger.info("END-OF-DAY job triggered.")
    trader = DailyTrader()
    trader.initialize()
    result = trader.end_of_day()
    db.set_state("status", "MARKET CLOSED")
    logger.info(f"EOD result: {result}")


# ═══════════════════════════════════════════════════════════════════════════════
# GROUND TRUTH LABELING — runs at 5:00 PM EST (after market data settles)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_ground_truth_job():
    """
    After the market closes, compute whether today was ACTUALLY a Good Day
    using the same labeling function as training. This feeds the feedback loop.
    """
    from features import label_good_days
    from config import GOOD_DAY_ATR_MULTIPLIER, GOOD_DAY_CLOSE_PERCENTILE

    today = date.today()
    logger.info(f"Computing ground truth for {today}...")

    try:
        data = fetch_historical_ohlcv([PRIMARY_SYMBOL], lookback_days=30)
        spy = data[PRIMARY_SYMBOL]
        labels = label_good_days(spy, GOOD_DAY_ATR_MULTIPLIER, GOOD_DAY_CLOSE_PERCENTILE)

        # Get today's actual label
        today_ts = spy.index[-1]
        actual = int(labels.iloc[-1]) if len(labels) > 0 else None

        db.update_daily_result(today, actual_good_day=actual)
        logger.info(f"Ground truth for {today}: {'GOOD DAY' if actual == 1 else 'NOT GOOD'}")

    except Exception as e:
        logger.error(f"Ground truth computation failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# WEEKLY RETRAIN JOB — runs every Saturday
# ═══════════════════════════════════════════════════════════════════════════════

def weekly_retrain_job():
    """
    Pull latest data, rebuild the full dataset, and retrain the model.
    This keeps the model adapting to changing market regimes.
    """
    logger.info("=" * 70)
    logger.info("  WEEKLY RETRAIN JOB")
    logger.info("=" * 70)

    try:
        all_symbols = BREADTH_SYMBOLS + [VOLATILITY_SYMBOL]
        historical_data = fetch_historical_ohlcv(all_symbols)
        metrics = good_day_model.retrain(historical_data)
        logger.info(f"Retrain complete: {metrics}")
    except Exception as e:
        logger.error(f"Weekly retrain failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# STARTUP & RECOVERY
# ═══════════════════════════════════════════════════════════════════════════════

def startup_sequence(force_retrain: bool = False):
    """
    Run on every bot start:
      1. Validate config
      2. Initialize database
      3. Load or train the ML model
      4. Check for existing positions (crash recovery)
    """
    logger.info("=" * 70)
    logger.info("  SPY GOOD DAY BOT — STARTING UP")
    logger.info("=" * 70)

    # ── Config validation ────────────────────────────────────────────────────
    if not validate_config():
        logger.critical("Configuration invalid — exiting.")
        sys.exit(1)

    # ── Database initialization ──────────────────────────────────────────────
    db.get_connection().close()  # Creates tables if needed
    logger.info("Database initialized.")

    # ── Model loading ────────────────────────────────────────────────────────
    if force_retrain or not good_day_model.load():
        logger.info("No saved model found (or retrain forced) — training from scratch...")
        try:
            all_symbols = BREADTH_SYMBOLS + [VOLATILITY_SYMBOL]
            historical_data = fetch_historical_ohlcv(all_symbols)
            good_day_model.train(historical_data)
        except Exception as e:
            logger.critical(f"Initial model training failed: {e}")
            logger.critical("Bot cannot run without a model. Fix data issues and retry.")
            sys.exit(1)
    else:
        logger.info(f"Loaded existing model (v{good_day_model.version}).")

    # ── Crash Recovery ───────────────────────────────────────────────────────
    logger.info("Checking for existing positions (crash recovery)...")
    try:
        positions = get_open_positions()
        orders = get_open_orders()
        account = get_account_info()

        logger.info(f"Account equity: ${account['equity']:,.2f}")
        logger.info(f"Open positions: {len(positions)}")
        logger.info(f"Open orders: {len(orders)}")

        for pos in positions:
            logger.warning(
                f"  Existing position: {pos['symbol']} {pos['qty']} shares "
                f"(P&L: ${pos['unrealized_pl']:+.2f})"
            )
        for order in orders:
            logger.warning(
                f"  Pending order: {order['side']} {order['qty']} {order['symbol']} "
                f"({order['status']})"
            )

        db.set_state("status", "READY")
    except Exception as e:
        logger.error(f"Crash recovery check failed: {e}")

    logger.info("Startup complete ✓")


# ═══════════════════════════════════════════════════════════════════════════════
# SCHEDULER SETUP
# ═══════════════════════════════════════════════════════════════════════════════

def run_scheduler():
    """Configure and start the APScheduler with all cron jobs."""
    scheduler = BlockingScheduler(timezone=pytz.timezone(TIMEZONE))

    # ── Daily prediction: 9:25 AM EST, Mon-Fri ───────────────────────────────
    scheduler.add_job(
        daily_prediction_job,
        CronTrigger(
            hour=PREDICTION_HOUR,
            minute=PREDICTION_MINUTE,
            day_of_week="mon-fri",
            timezone=pytz.timezone(TIMEZONE),
        ),
        id="daily_prediction",
        name="Daily ML Prediction (9:25 AM)",
        misfire_grace_time=300,  # 5 min grace period
    )

    # ── End of day: 4:05 PM EST, Mon-Fri ────────────────────────────────────
    scheduler.add_job(
        end_of_day_job,
        CronTrigger(
            hour=16, minute=5,
            day_of_week="mon-fri",
            timezone=pytz.timezone(TIMEZONE),
        ),
        id="end_of_day",
        name="End of Day Cleanup (4:05 PM)",
        misfire_grace_time=300,
    )

    # ── Ground truth: 5:00 PM EST, Mon-Fri ──────────────────────────────────
    scheduler.add_job(
        compute_ground_truth_job,
        CronTrigger(
            hour=17, minute=0,
            day_of_week="mon-fri",
            timezone=pytz.timezone(TIMEZONE),
        ),
        id="ground_truth",
        name="Compute Ground Truth (5:00 PM)",
        misfire_grace_time=600,
    )

    # ── Weekly retrain: Saturday 10:00 AM EST ────────────────────────────────
    scheduler.add_job(
        weekly_retrain_job,
        CronTrigger(
            hour=10, minute=0,
            day_of_week=RETRAIN_DAY,
            timezone=pytz.timezone(TIMEZONE),
        ),
        id="weekly_retrain",
        name="Weekly Model Retrain (Saturday 10 AM)",
        misfire_grace_time=3600,
    )

    logger.info("Scheduled jobs:")
    for job in scheduler.get_jobs():
        logger.info(f"  • {job.name} → {job.trigger}")

    # Graceful shutdown on SIGINT/SIGTERM
    def shutdown(signum, frame):
        logger.info("Shutdown signal received — stopping scheduler.")
        scheduler.shutdown(wait=False)
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    logger.info("Scheduler running — waiting for next trigger...")
    scheduler.start()


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SPY Good Day Trading Bot")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force model retraining before starting the scheduler.",
    )
    args = parser.parse_args()

    startup_sequence(force_retrain=args.retrain)
    run_scheduler()
