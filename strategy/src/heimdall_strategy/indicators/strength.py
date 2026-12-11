"""Trend strength: is the market trending at all, regardless of direction?

ADX (Average Directional Index) answers "how strong is the trend?" on a 0-100
scale. Rough reading: below 20 = no real trend (chop, where breakouts fail),
above 25 = a trend worth following. +DI and -DI say which side is winning.

Same rules as the other indicators: no look-ahead, same index out as in,
NaN during warm-up, and bad input raises.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from heimdall_strategy.indicators._checks import check_candles, check_period
from heimdall_strategy.indicators._smoothing import wilder
from heimdall_strategy.indicators.volatility import true_range

REQUIRED = ("high", "low", "close")


def directional_movement(candles: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """How far each candle pushed into new territory, up (+DM) or down (-DM).

        up   = high - previous high
        down = previous low - low
        +DM  = up   if up > down and up > 0,   else 0
        -DM  = down if down > up and down > 0, else 0

    Only the bigger push counts, so a candle is never both. The first candle
    has nothing to compare with, so both are 0.
    """
    check_candles(candles, REQUIRED)
    high = candles["high"].to_numpy(dtype="float64")
    low = candles["low"].to_numpy(dtype="float64")

    up = np.zeros(len(high))
    down = np.zeros(len(high))
    up[1:] = high[1:] - high[:-1]
    down[1:] = low[:-1] - low[1:]

    plus = np.where((up > down) & (up > 0), up, 0.0)
    minus = np.where((down > up) & (down > 0), down, 0.0)
    return pd.Series(plus, index=candles.index), pd.Series(minus, index=candles.index)


def adx(candles: pd.DataFrame, period: int) -> pd.DataFrame:
    """+DI, -DI and ADX, all on a 0-100 scale, with Wilder's smoothing.

        +DI = 100 * smoothed(+DM) / ATR
        -DI = 100 * smoothed(-DM) / ATR
        DX  = 100 * |+DI - -DI| / (+DI + -DI)
        ADX = smoothed(DX)

    Warm-up: DI from index period - 1 (like ATR), ADX from 2 * period - 2.

    Division by zero: a market that does not move has ATR = 0 and DM = 0.
    We read that as "no trend" (0) instead of NaN, because a NaN would feed
    into every later smoothed value and the indicator would never recover.
    """
    check_period(period)
    plus_dm, minus_dm = directional_movement(candles)

    atr = wilder(true_range(candles).to_numpy(), period)
    plus_di = _ratio(wilder(plus_dm.to_numpy(), period), atr)
    minus_di = _ratio(wilder(minus_dm.to_numpy(), period), atr)
    dx = _ratio(np.abs(plus_di - minus_di), plus_di + minus_di)

    return pd.DataFrame(
        {
            "plus_di": plus_di,
            "minus_di": minus_di,
            "adx": wilder(dx, period, start=period - 1),
        },
        index=candles.index,
    )


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """100 * numerator / denominator, where 0 / 0 counts as 0 and NaN stays NaN."""
    out = np.full(len(numerator), np.nan)
    ready = ~np.isnan(numerator) & ~np.isnan(denominator)
    zero = ready & (denominator == 0)
    ok = ready & ~zero
    out[zero] = 0.0
    out[ok] = 100.0 * numerator[ok] / denominator[ok]
    return out
