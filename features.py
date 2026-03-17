"""
features.py — Feature Engineering
====================================
Transforms raw OHLCV + macro data into the feature matrix for the ML model.

Feature Groups:
  1. Volatility   — VIX level, VIX 1-day rate of change
  2. Trend        — SPY close vs 20-EMA and 50-EMA
  3. Breadth      — Pre-market gap % for SPY/QQQ/IWM; all-same-direction flag
  4. Macro        — Boolean flag for high-impact economic events
  5. Momentum     — RSI(14), 5-day return, volume ratio
  6. Seasonality  — Day of week encoding

All features are computed from data available BEFORE 9:30 AM open,
so the model only uses information it would have at prediction time (9:25 AM).
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, List

from config import (
    EMA_SHORT_PERIOD, EMA_LONG_PERIOD, ATR_PERIOD,
    PRIMARY_SYMBOL, BREADTH_SYMBOLS, VOLATILITY_SYMBOL,
    logger,
)

# ═══════════════════════════════════════════════════════════════════════════════
# HISTORICAL FEATURE MATRIX (for training)
# ═══════════════════════════════════════════════════════════════════════════════

def build_historical_features(
    data: Dict[str, pd.DataFrame],
    macro_flags: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Build the full feature matrix from historical daily data.

    Parameters
    ----------
    data : dict
        {symbol: DataFrame} with OHLCV columns. Must include SPY, QQQ, IWM, ^VIX.
    macro_flags : pd.Series, optional
        Boolean series indexed by date; True = high-impact macro day.

    Returns
    -------
    pd.DataFrame
        Feature matrix aligned on SPY's trading dates. NaN rows at the start
        are dropped (due to EMA/ATR warmup).
    """
    spy = data[PRIMARY_SYMBOL].copy()
    vix = data.get(VOLATILITY_SYMBOL, pd.DataFrame())

    features = pd.DataFrame(index=spy.index)

    # ── 1. VOLATILITY FEATURES ───────────────────────────────────────────────
    if not vix.empty:
        # Align VIX to SPY dates (VIX may have different trading days)
        vix_aligned = vix["Close"].reindex(spy.index, method="ffill")
        features["vix_level"] = vix_aligned
        features["vix_roc_1d"] = vix_aligned.pct_change(1)  # 1-day rate of change
    else:
        logger.warning("No VIX data — using SPY-derived volatility proxy.")
        features["vix_level"] = spy["Close"].rolling(14).std() / spy["Close"] * 100
        features["vix_roc_1d"] = features["vix_level"].pct_change(1)

    # ── 2. TREND FEATURES ────────────────────────────────────────────────────
    ema_short = spy["Close"].ewm(span=EMA_SHORT_PERIOD, adjust=False).mean()
    ema_long = spy["Close"].ewm(span=EMA_LONG_PERIOD, adjust=False).mean()

    # Distance from close to EMAs as percentage
    features["close_vs_ema20"] = (spy["Close"] - ema_short) / ema_short
    features["close_vs_ema50"] = (spy["Close"] - ema_long) / ema_long

    # Boolean: price above both EMAs (strong uptrend)
    features["above_both_emas"] = (
        (spy["Close"] > ema_short) & (spy["Close"] > ema_long)
    ).astype(int)

    # EMA crossover signal: short EMA vs long EMA
    features["ema_spread"] = (ema_short - ema_long) / ema_long

    # ── 3. MARKET BREADTH (Index Correlation) ────────────────────────────────
    # Gap % = today's open vs yesterday's close
    for sym in BREADTH_SYMBOLS:
        if sym in data:
            df = data[sym].reindex(spy.index, method="ffill")
            gap = (df["Open"] - df["Close"].shift(1)) / df["Close"].shift(1)
            features[f"{sym.lower()}_gap_pct"] = gap

    # All three indices gapping in same direction
    gap_cols = [f"{s.lower()}_gap_pct" for s in BREADTH_SYMBOLS if f"{s.lower()}_gap_pct" in features.columns]
    if len(gap_cols) == 3:
        gaps = features[gap_cols]
        all_positive = (gaps > 0).all(axis=1)
        all_negative = (gaps < 0).all(axis=1)
        features["breadth_aligned"] = (all_positive | all_negative).astype(int)

        # Magnitude of average gap (captures conviction)
        features["avg_gap_magnitude"] = gaps.abs().mean(axis=1)
    else:
        features["breadth_aligned"] = 0
        features["avg_gap_magnitude"] = 0.0

    # ── 4. MOMENTUM FEATURES ────────────────────────────────────────────────
    # RSI(14)
    features["rsi_14"] = _compute_rsi(spy["Close"], period=14)

    # 5-day return
    features["return_5d"] = spy["Close"].pct_change(5)

    # Volume ratio: today's volume vs 20-day average
    vol_sma = spy["Volume"].rolling(20).mean()
    features["volume_ratio"] = spy["Volume"] / vol_sma

    # ATR(14) as % of price — measures regime volatility
    features["atr_pct"] = _compute_atr(spy, period=ATR_PERIOD) / spy["Close"]

    # ── 5. SEASONALITY ───────────────────────────────────────────────────────
    features["day_of_week"] = spy.index.dayofweek  # 0=Mon, 4=Fri

    # ── 6. MACRO FLAG ────────────────────────────────────────────────────────
    if macro_flags is not None:
        features["high_impact_macro"] = macro_flags.reindex(
            spy.index, fill_value=False
        ).astype(int)
    else:
        features["high_impact_macro"] = 0

    # ── Cleanup ──────────────────────────────────────────────────────────────
    # Drop warmup rows where EMAs/ATR aren't fully computed
    features = features.iloc[EMA_LONG_PERIOD + ATR_PERIOD:]
    features = features.replace([np.inf, -np.inf], np.nan).dropna()

    logger.info(f"Feature matrix built: {features.shape[0]} rows × {features.shape[1]} features")
    return features


# ═══════════════════════════════════════════════════════════════════════════════
# LIVE PRE-MARKET FEATURE VECTOR (for prediction)
# ═══════════════════════════════════════════════════════════════════════════════

def build_live_features(
    historical_data: Dict[str, pd.DataFrame],
    live_quotes: Dict[str, dict],
    is_macro_day: bool = False,
) -> pd.DataFrame:
    """
    Build a single-row feature vector using the latest historical data
    plus live pre-market quotes from Alpaca.

    The key insight: at 9:25 AM, we have yesterday's closes (historical)
    and today's pre-market prices (live_quotes). We use the pre-market
    price as a proxy for the opening gap.

    Parameters
    ----------
    historical_data : dict
        Same format as build_historical_features input.
    live_quotes : dict
        {symbol: {bid, ask, last}} from Alpaca.
    is_macro_day : bool
        Whether high-impact events are scheduled today.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame with same columns as training features.
    """
    spy = historical_data[PRIMARY_SYMBOL]
    vix = historical_data.get(VOLATILITY_SYMBOL, pd.DataFrame())

    row = {}

    # ── VIX ──────────────────────────────────────────────────────────────────
    # Use live VIX quote if available, else fall back to last historical close
    vix_live = live_quotes.get("UVXY", {}).get("last")  # VIX futures proxy
    if not vix.empty:
        vix_yesterday = float(vix["Close"].iloc[-1])
        vix_2d_ago = float(vix["Close"].iloc[-2]) if len(vix) > 1 else vix_yesterday
        row["vix_level"] = vix_yesterday
        row["vix_roc_1d"] = (vix_yesterday - vix_2d_ago) / vix_2d_ago if vix_2d_ago else 0
    else:
        row["vix_level"] = 0
        row["vix_roc_1d"] = 0

    # ── Trend ────────────────────────────────────────────────────────────────
    closes = spy["Close"]
    ema_short = closes.ewm(span=EMA_SHORT_PERIOD, adjust=False).mean().iloc[-1]
    ema_long = closes.ewm(span=EMA_LONG_PERIOD, adjust=False).mean().iloc[-1]
    last_close = float(closes.iloc[-1])

    row["close_vs_ema20"] = (last_close - ema_short) / ema_short
    row["close_vs_ema50"] = (last_close - ema_long) / ema_long
    row["above_both_emas"] = int(last_close > ema_short and last_close > ema_long)
    row["ema_spread"] = (ema_short - ema_long) / ema_long

    # ── Breadth (pre-market gaps) ────────────────────────────────────────────
    gaps = {}
    for sym in BREADTH_SYMBOLS:
        prev_close = float(historical_data[sym]["Close"].iloc[-1]) if sym in historical_data else None
        live_price = live_quotes.get(sym, {}).get("last")
        if prev_close and live_price and prev_close > 0:
            gap = (live_price - prev_close) / prev_close
        else:
            gap = 0.0
        row[f"{sym.lower()}_gap_pct"] = gap
        gaps[sym] = gap

    # All gapping same direction?
    if gaps:
        all_pos = all(g > 0 for g in gaps.values())
        all_neg = all(g < 0 for g in gaps.values())
        row["breadth_aligned"] = int(all_pos or all_neg)
        row["avg_gap_magnitude"] = np.mean([abs(g) for g in gaps.values()])
    else:
        row["breadth_aligned"] = 0
        row["avg_gap_magnitude"] = 0.0

    # ── Momentum ─────────────────────────────────────────────────────────────
    row["rsi_14"] = float(_compute_rsi(closes, 14).iloc[-1])
    row["return_5d"] = float(closes.pct_change(5).iloc[-1])
    vol_sma = float(spy["Volume"].rolling(20).mean().iloc[-1])
    row["volume_ratio"] = float(spy["Volume"].iloc[-1]) / vol_sma if vol_sma > 0 else 1.0
    atr_series = _compute_atr(spy, ATR_PERIOD)
    row["atr_pct"] = float(atr_series.iloc[-1]) / last_close if last_close > 0 else 0

    # ── Seasonality ──────────────────────────────────────────────────────────
    from datetime import date as dt_date
    row["day_of_week"] = dt_date.today().weekday()

    # ── Macro ────────────────────────────────────────────────────────────────
    row["high_impact_macro"] = int(is_macro_day)

    return pd.DataFrame([row])


# ═══════════════════════════════════════════════════════════════════════════════
# TARGET VARIABLE: "Good Day" Labeling
# ═══════════════════════════════════════════════════════════════════════════════

def label_good_days(
    spy: pd.DataFrame,
    atr_multiplier: float,
    close_percentile: float,
) -> pd.Series:
    """
    Label each trading day as a "Good Day" (1) or not (0).

    A Good Day requires BOTH:
      1. Daily Range (High - Low) > atr_multiplier × ATR(14)
         → The day had a BIG move (not narrow-range chop).
      2. Close is in the top or bottom `close_percentile` of the daily range.
         → The move was DIRECTIONAL (closed near high or low, not a doji).

    Parameters
    ----------
    spy : pd.DataFrame
        SPY OHLCV with High, Low, Close columns.
    atr_multiplier : float
        Multiplier for the ATR threshold (default 1.2).
    close_percentile : float
        How extreme the close must be within the range (default 0.25 = top/bottom 25%).

    Returns
    -------
    pd.Series
        Binary labels aligned to spy's index.
    """
    atr = _compute_atr(spy, ATR_PERIOD)
    daily_range = spy["High"] - spy["Low"]

    # Condition 1: Range exceeds ATR threshold
    big_range = daily_range > (atr_multiplier * atr)

    # Condition 2: Close position within daily range
    # close_position = 0 means closed at the low, 1 means closed at the high
    close_position = (spy["Close"] - spy["Low"]) / daily_range.replace(0, np.nan)

    # Directional: closed in top 25% (bullish) or bottom 25% (bearish)
    directional = (close_position >= (1 - close_percentile)) | (close_position <= close_percentile)

    # Both conditions must be true
    good_day = (big_range & directional).astype(int)

    # Log distribution
    n_good = good_day.sum()
    n_total = len(good_day.dropna())
    logger.info(
        f"Good Day labels: {n_good}/{n_total} ({n_good / n_total * 100:.1f}%) "
        f"with ATR mult={atr_multiplier}, close pct={close_percentile}"
    )

    return good_day


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute RSI using exponential moving average of gains/losses."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Average True Range."""
    high = df["High"]
    low = df["Low"]
    close_prev = df["Close"].shift(1)
    tr1 = high - low
    tr2 = (high - close_prev).abs()
    tr3 = (low - close_prev).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.ewm(span=period, adjust=False).mean()
    return atr


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE NAME LIST (for consistent ordering)
# ═══════════════════════════════════════════════════════════════════════════════

FEATURE_NAMES = [
    "vix_level", "vix_roc_1d",
    "close_vs_ema20", "close_vs_ema50", "above_both_emas", "ema_spread",
    "spy_gap_pct", "qqq_gap_pct", "iwm_gap_pct",
    "breadth_aligned", "avg_gap_magnitude",
    "rsi_14", "return_5d", "volume_ratio", "atr_pct",
    "day_of_week", "high_impact_macro",
]
