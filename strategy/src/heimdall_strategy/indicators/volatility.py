"""Volatility indicators: how much the market is moving, not which way.

Same rules as trend.py: no look-ahead, same index out as in, NaN during
warm-up, and bad input raises instead of spreading silently.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = ("high", "low", "close")


def true_range(candles: pd.DataFrame) -> pd.Series:
    """How far price really travelled in each candle, including gaps.

        TR = max(high - low, |high - previous close|, |low - previous close|)

    High minus low alone misses gaps: if a candle opens far above the last
    close, the jump is real movement your stop has to survive. The first
    candle has no previous close, so its true range is just high - low.
    """
    _check(candles)
    high = candles["high"].to_numpy(dtype="float64")
    low = candles["low"].to_numpy(dtype="float64")
    close = candles["close"].to_numpy(dtype="float64")

    tr = high - low
    if len(tr) > 1:
        prev_close = close[:-1]
        tr[1:] = np.maximum.reduce(
            [high[1:] - low[1:], np.abs(high[1:] - prev_close), np.abs(low[1:] - prev_close)]
        )
    return pd.Series(tr, index=candles.index)


def atr(candles: pd.DataFrame, period: int) -> pd.Series:
    """Average True Range with Wilder's smoothing.

        atr[t] = (atr[t - 1] * (period - 1) + tr[t]) / period

    Seeded with the simple average of the first `period` true ranges, so the
    first value appears at index period - 1 (same warm-up as our EMA).

    Note: ATR is exactly 0 in a market that does not move. Anything that
    divides by ATR (position sizing!) must handle that case itself.
    """
    if period < 1:
        raise ValueError(f"period must be at least 1, got {period}")
    tr = true_range(candles).to_numpy()
    out = np.full(len(tr), np.nan)
    if len(tr) < period:
        return pd.Series(out, index=candles.index)

    out[period - 1] = tr[:period].mean()
    for t in range(period, len(tr)):
        out[t] = (out[t - 1] * (period - 1) + tr[t]) / period
    return pd.Series(out, index=candles.index)


def _check(candles: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED if col not in candles.columns]
    if missing:
        raise ValueError(f"candles are missing columns: {', '.join(missing)}")
    prices = candles[list(REQUIRED)]
    if prices.isna().to_numpy().any():
        raise ValueError("candles contain NaN; clean the data before computing indicators")
    if (candles["high"] < candles["low"]).any():
        raise ValueError("candles contain high below low; the data is corrupt")
