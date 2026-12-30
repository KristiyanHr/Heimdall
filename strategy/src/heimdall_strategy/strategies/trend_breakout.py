"""Trend breakout: the first real Heimdall strategy (long only).

Three independent questions must ALL say yes before we buy:

  1. Trend:     is the close above its long EMA?          (are we in a bull market?)
  2. Breakout:  is the close above the previous N-candle high?  (did price break resistance?)
  3. Risk:      can we place a sane stop k ATRs below?    (do we know where we're wrong?)

While in a trade:
  - The stop trails at close - k * ATR. The engine only ever moves it UP,
    so in effect the stop sits at the best "close - k*ATR" seen since entry.
  - If the close falls below the trend EMA, the bull case is gone: exit.

Every input is a column computed in prepare(), so decide() stays a pure
function of one row. That is what keeps backtest and live identical.

Ablation switches: each layer can be turned off to measure what it adds.
  trend_filter=False   enter on a breakout even below the EMA
  breakout=False       enter whenever the trend filter says yes
  trend_exit=False     ignore the EMA once in a trade; only the stop gets you out
  trailing_stop=False  keep the entry stop forever (it never moves up)
Turning a switch off changes ONLY that rule; the tests prove it. All variants
wait for every indicator to warm up, so they trade over exactly the same candles.
"""

from __future__ import annotations

import math

import pandas as pd

from heimdall_strategy.backtest.models import Position
from heimdall_strategy.indicators.channels import previous_channel
from heimdall_strategy.indicators.trend import ema
from heimdall_strategy.indicators.volatility import atr
from heimdall_strategy.strategies.base import Action, Decision


class TrendBreakout:
    def __init__(
        self,
        trend_period: int = 200,
        breakout_period: int = 20,
        atr_period: int = 14,
        stop_atr: float = 3.0,
        *,
        trend_filter: bool = True,
        breakout: bool = True,
        trend_exit: bool = True,
        trailing_stop: bool = True,
    ) -> None:
        for name, value in (
            ("trend_period", trend_period),
            ("breakout_period", breakout_period),
            ("atr_period", atr_period),
        ):
            if not (isinstance(value, int) and value >= 1):
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not (math.isfinite(stop_atr) and stop_atr > 0):
            raise ValueError(f"stop_atr must be a positive finite number, got {stop_atr}")

        self.trend_period = trend_period
        self.breakout_period = breakout_period
        self.atr_period = atr_period
        self.stop_atr = stop_atr
        self.trend_filter = trend_filter
        self.breakout = breakout
        self.trend_exit = trend_exit
        self.trailing_stop = trailing_stop
        switches = {
            "trend_filter": trend_filter,
            "breakout": breakout,
            "trend_exit": trend_exit,
            "trailing_stop": trailing_stop,
        }
        off = "".join(f"_no_{name}" for name, on in switches.items() if not on)
        self.name = f"trend_breakout_{trend_period}_{breakout_period}_{stop_atr:g}atr{off}"
        # previous_channel needs one extra candle: it looks at the N candles BEFORE this one.
        self.warmup = max(trend_period, breakout_period + 1, atr_period)

    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        out = candles.copy()
        out["trend_ema"] = ema(candles["close"], self.trend_period)
        out["breakout_level"] = previous_channel(candles, self.breakout_period)["upper"]
        out["atr"] = atr(candles, self.atr_period)
        return out

    def decide(self, row: pd.Series, position: Position | None) -> Decision:
        close = float(row["close"])
        trend = float(row["trend_ema"])
        level = float(row["breakout_level"])
        volatility = float(row["atr"])

        if math.isnan(trend) or math.isnan(level) or math.isnan(volatility):
            return Decision(Action.HOLD, reason="warming up")

        stop = close - self.stop_atr * volatility
        stop_ok = volatility > 0 and stop > 0

        if position is not None:
            if self.trend_exit and close < trend:
                return Decision(
                    Action.EXIT, reason=f"close {close:.2f} below trend EMA {trend:.2f}"
                )
            # Trail the stop. If ATR is broken this candle, keep the old stop rather than guess.
            trail = self.trailing_stop and stop_ok
            return Decision(Action.HOLD, stop=stop if trail else None)

        if self.trend_filter and not close > trend:
            return Decision(Action.HOLD, reason="no trend")
        if self.breakout and not close > level:
            return Decision(Action.HOLD, reason="no breakout")
        if not stop_ok:
            # ATR = 0 means "no stop distance" -> infinite size. A stop <= 0 is meaningless.
            return Decision(Action.HOLD, reason=f"no sane stop (ATR {volatility:.4g})")
        return Decision(
            Action.ENTER,
            stop=stop,
            reason=(
                f"close {close:.2f} > {self.breakout_period}-high {level:.2f}"
                f" and > EMA {trend:.2f}; stop {stop:.2f}"
                if self.trend_filter and self.breakout
                else f"close {close:.2f} ({self.name}); stop {stop:.2f}"
            ),
        )
