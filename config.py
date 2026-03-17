"""
config.py — Central Configuration & Constants
===============================================
Single source of truth for every tunable parameter.
Loads .env, configures logging, and exposes typed constants.
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# ── Load .env from project root ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-18s | %(message)s"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format=LOG_FORMAT,
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(PROJECT_ROOT / "bot.log", mode="a"),
    ],
)
logger = logging.getLogger("spy_bot")

# ── Alpaca ───────────────────────────────────────────────────────────────────
ALPACA_API_KEY: str = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY: str = os.getenv("ALPACA_SECRET_KEY", "")
ALPACA_BASE_URL: str = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

# ── Finnhub ──────────────────────────────────────────────────────────────────
FINNHUB_API_KEY: str = os.getenv("FINNHUB_API_KEY", "")

# ── Symbols ──────────────────────────────────────────────────────────────────
PRIMARY_SYMBOL = "SPY"
BREADTH_SYMBOLS = ["SPY", "QQQ", "IWM"]
VOLATILITY_SYMBOL = "^VIX"

# ── Risk Management ─────────────────────────────────────────────────────────
MAX_DAILY_DRAWDOWN_PCT: float = float(os.getenv("MAX_DAILY_DRAWDOWN_PCT", "0.02"))
MAX_POSITION_SIZE_PCT: float = float(os.getenv("MAX_POSITION_SIZE_PCT", "0.95"))

# ── ML Target Definition ────────────────────────────────────────────────────
# A "Good Day" requires:
#   1) Daily range > ATR_MULT × 14-day ATR  (strong move)
#   2) Close in top/bottom CLOSE_PCT of daily range  (clean trend, not chop)
GOOD_DAY_ATR_MULTIPLIER: float = float(os.getenv("GOOD_DAY_ATR_MULTIPLIER", "1.2"))
GOOD_DAY_CLOSE_PERCENTILE: float = float(os.getenv("GOOD_DAY_CLOSE_PERCENTILE", "0.25"))

# ── XGBoost Hyperparameters ─────────────────────────────────────────────────
XGB_N_ESTIMATORS: int = int(os.getenv("XGBOOST_N_ESTIMATORS", "200"))
XGB_MAX_DEPTH: int = int(os.getenv("XGBOOST_MAX_DEPTH", "4"))
XGB_LEARNING_RATE: float = float(os.getenv("XGBOOST_LEARNING_RATE", "0.05"))

# ── Scheduling ───────────────────────────────────────────────────────────────
PREDICTION_HOUR: int = int(os.getenv("PREDICTION_HOUR", "9"))
PREDICTION_MINUTE: int = int(os.getenv("PREDICTION_MINUTE", "25"))
RETRAIN_DAY: str = os.getenv("RETRAIN_DAY_OF_WEEK", "sat")
TIMEZONE = "US/Eastern"

# ── Paths ────────────────────────────────────────────────────────────────────
DB_PATH: Path = PROJECT_ROOT / "bot_state.db"
MODEL_PATH: Path = PROJECT_ROOT / "model.json"
HISTORICAL_CACHE: Path = PROJECT_ROOT / "historical_cache.parquet"

# ── Feature Engineering ──────────────────────────────────────────────────────
EMA_SHORT_PERIOD = 20
EMA_LONG_PERIOD = 50
ATR_PERIOD = 14
LOOKBACK_DAYS = 504  # ~2 years of trading days

# ── Intraday Execution ──────────────────────────────────────────────────────
ORB_WINDOW_MINUTES = 15       # Opening Range = first 15 minutes
VWAP_REVERSION_THRESHOLD = 0.003  # 0.3% deviation from VWAP to trigger entry

# ── Validation ───────────────────────────────────────────────────────────────
def validate_config() -> bool:
    """Check that critical secrets are set. Returns True if valid."""
    missing = []
    if not ALPACA_API_KEY:
        missing.append("ALPACA_API_KEY")
    if not ALPACA_SECRET_KEY:
        missing.append("ALPACA_SECRET_KEY")
    if not FINNHUB_API_KEY:
        missing.append("FINNHUB_API_KEY")
    if missing:
        logger.error(f"Missing required env vars: {', '.join(missing)}")
        logger.error("Copy .env.example → .env and fill in your keys.")
        return False
    logger.info("Configuration validated — all API keys present.")
    return True
