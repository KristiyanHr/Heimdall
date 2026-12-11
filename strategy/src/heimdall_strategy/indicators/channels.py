"""Price channels: the support and resistance levels for breakout entries.

Same rules as the other indicators: no look-ahead, same index out as in,
NaN during warm-up, and bad input raises.
"""

from __future__ import annotations

import pandas as pd

from heimdall_strategy.indicators._checks import check_candles, check_period

REQUIRED = ("high", "low")


def donchian(candles: pd.DataFrame, period: int) -> pd.DataFrame:
    """Donchian channel over the last `period` candles, INCLUDING the current one.

        upper  = highest high of the window   (resistance)
        lower  = lowest low of the window     (support)
        middle = (upper + lower) / 2

    Use this to draw the channel. To detect a breakout, use previous_channel():
    a candle can never close above a channel that already contains its own high.
    """
    check_period(period)
    check_candles(candles, REQUIRED)

    upper = candles["high"].rolling(period, min_periods=period).max()
    lower = candles["low"].rolling(period, min_periods=period).min()
    return pd.DataFrame(
        {"upper": upper, "lower": lower, "middle": (upper + lower) / 2},
        index=candles.index,
    ).astype("float64")


def previous_channel(candles: pd.DataFrame, period: int) -> pd.DataFrame:
    """The channel of the `period` candles BEFORE the current one.

    This is the level a breakout has to beat: "close above the highest high
    of the previous 20 candles". Its warm-up is one candle longer than donchian().
    """
    return donchian(candles, period).shift(1)
