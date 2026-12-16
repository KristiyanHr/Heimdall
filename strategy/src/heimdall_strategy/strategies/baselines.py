"""Baseline strategies: the bar every real strategy has to clear.

If a clever strategy cannot beat "just buy and hold" or "hold while price is
above its 200 EMA" after costs, it is not clever, it is noise.
"""

from __future__ import annotations

import math

import pandas as pd

from heimdall_strategy.backtest.models import Position
from heimdall_strategy.indicators.trend import ema
from heimdall_strategy.strategies.base import Action, Decision


class BuyAndHold:
    """Buy on the first candle, never sell."""

    name = "buy_and_hold"
    warmup = 1

    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        return candles.copy()

    def decide(self, row: pd.Series, position: Position | None) -> Decision:
        if position is None:
            return Decision(Action.ENTER, reason="buy and hold")
        return Decision(Action.HOLD)


class EmaRegime:
    """Hold while the close is above its EMA; be out while it is below."""

    def __init__(self, period: int = 200) -> None:
        self.period = period
        self.name = f"ema_regime_{period}"
        self.warmup = period

    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame:
        out = candles.copy()
        out["ema"] = ema(candles["close"], self.period)
        return out

    def decide(self, row: pd.Series, position: Position | None) -> Decision:
        close, average = row["close"], row["ema"]
        if math.isnan(average):
            return Decision(Action.HOLD, reason=f"warming up EMA({self.period})")
        if position is None and close > average:
            return Decision(
                Action.ENTER, reason=f"close {close:.2f} above EMA({self.period}) {average:.2f}"
            )
        if position is not None and close < average:
            return Decision(
                Action.EXIT, reason=f"close {close:.2f} below EMA({self.period}) {average:.2f}"
            )
        return Decision(Action.HOLD)
