"""The strategy interface: the one contract shared by backtest and live trading.

A strategy has two steps:

1. prepare(candles) -> the same candles plus indicator columns.
   Runs once over the whole history in a backtest, or over everything stored so
   far in live trading. Every column must be causal: row T may only use candles
   up to T. Our indicators are proven causal by their no-look-ahead tests.

2. decide(row, position) -> Decision.
   Looks at ONE prepared row (candle T) and the current position, nothing else.
   Anything it needs from earlier candles must already be a column.

Because decide() sees a single row, "backtest reads row T of the full history"
and "live reads the last row of history up to T" are the same input, so they
give the same decision. The parity test checks exactly that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import pandas as pd

from heimdall_strategy.backtest.models import Position


class Action(Enum):
    ENTER = "enter"  # open a long position at the next open
    EXIT = "exit"  # close the position at the next open
    HOLD = "hold"  # do nothing (optionally move the stop up)


@dataclass(frozen=True)
class Decision:
    """What the strategy wants after candle T closes, and why.

    stop: for ENTER, the initial stop. For HOLD while in a position, a new
    trailing stop (the engine only ever moves a stop UP). Ignored for EXIT.
    """

    action: Action
    stop: float | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.stop is not None and not (math.isfinite(self.stop) and self.stop > 0):
            raise ValueError(f"stop must be a positive finite price, got {self.stop}")


class Strategy(Protocol):
    name: str
    warmup: int  # candles of history needed before decisions mean anything

    def prepare(self, candles: pd.DataFrame) -> pd.DataFrame: ...

    def decide(self, row: pd.Series, position: Position | None) -> Decision: ...
