"""Trend indicators.

Every indicator here follows the same rules:
- It only ever looks at the current and earlier candles (no look-ahead).
- It returns a Series with the same index as its input.
- The warm-up period is NaN: no made-up values before there is enough data.
- Bad input (NaN prices, invalid periods) raises instead of silently spreading.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(prices: pd.Series, period: int) -> pd.Series:
    """Exponential moving average.

    A weighted average where recent prices count more:
        alpha  = 2 / (period + 1)
        ema[t] = alpha * price[t] + (1 - alpha) * ema[t - 1]

    The first value is seeded with the simple average of the first `period`
    prices (the TA-Lib convention), so the result starts at index period - 1.
    """
    if period < 1:
        raise ValueError(f"period must be at least 1, got {period}")
    if prices.isna().any():
        raise ValueError("prices contain NaN; clean the data before computing indicators")

    values = prices.to_numpy(dtype="float64")
    out = np.full(len(values), np.nan)
    if len(values) < period:
        return pd.Series(out, index=prices.index)

    alpha = 2.0 / (period + 1)
    out[period - 1] = values[:period].mean()
    for t in range(period, len(values)):
        out[t] = alpha * values[t] + (1 - alpha) * out[t - 1]
    return pd.Series(out, index=prices.index)
