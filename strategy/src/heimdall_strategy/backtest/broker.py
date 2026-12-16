"""A simulated exchange: turns orders into fills, honestly.

Three rules keep a backtest from lying:
1. Orders decided on candle T fill at the OPEN of candle T+1, never at the
   close you just used to make the decision.
2. Every fill pays a fee, and slippage always moves the price against you.
3. A stop fills at the stop price, or WORSE if the market gapped through it.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from heimdall_strategy.backtest.models import Fill, Position, Side

MAX_RATE = 0.1  # 10% per side is not a cost model, it is a typo


@dataclass(frozen=True)
class Costs:
    """Trading costs per side, as fractions: 0.001 = 0.1%."""

    fee_rate: float = 0.001  # Binance standard spot fee; check your own tier
    slippage: float = 0.0005  # distance between the price you see and the price you get

    def __post_init__(self) -> None:
        for name, value in (("fee_rate", self.fee_rate), ("slippage", self.slippage)):
            if not 0 <= value < MAX_RATE:
                raise ValueError(f"{name} must be between 0 and {MAX_RATE}, got {value}")


@dataclass(frozen=True)
class Bar:
    """One candle, as the broker sees it."""

    time: pd.Timestamp
    open: float
    high: float
    low: float
    close: float

    def __post_init__(self) -> None:
        if not self.low > 0:
            raise ValueError(f"prices must be positive, got low={self.low}")
        if not self.low <= min(self.open, self.close) <= max(self.open, self.close) <= self.high:
            raise ValueError(f"impossible candle at {self.time}: {self}")

    @classmethod
    def from_row(cls, row: pd.Series) -> Bar:
        return cls(row["open_time"], row["open"], row["high"], row["low"], row["close"])


@dataclass(frozen=True)
class Order:
    """A market order, decided on one candle and filled at the next one's open."""

    symbol: str
    side: Side
    quantity: float
    reason: str


class SimulatedBroker:
    def __init__(self, costs: Costs) -> None:
        self.costs = costs

    def fill(self, order: Order, bar: Bar) -> Fill:
        """Execute a market order at this bar's open, plus slippage and fee."""
        if order.side is Side.BUY:
            price = bar.open * (1 + self.costs.slippage)
        else:
            price = bar.open * (1 - self.costs.slippage)
        return self._make_fill(order.symbol, order.side, order.quantity, price, bar, order.reason)

    def check_stop(self, position: Position, bar: Bar) -> Fill | None:
        """Exit a long position if this bar reached its stop; otherwise None.

        - Opened at or below the stop (a gap): nobody traded at the stop price,
          so the first real price, the open, is what you get.
        - Traded down to the stop during the bar: filled at the stop.
        Touching the stop exactly counts as hit (the conservative choice).
        """
        stop = position.stop
        if stop is None or bar.low > stop:
            return None
        if bar.open <= stop:
            raw, reason = bar.open, "stop_gap"
        else:
            raw, reason = stop, "stop"
        price = raw * (1 - self.costs.slippage)
        return self._make_fill(position.symbol, Side.SELL, position.quantity, price, bar, reason)

    def _make_fill(
        self, symbol: str, side: Side, quantity: float, price: float, bar: Bar, reason: str
    ) -> Fill:
        fee = quantity * price * self.costs.fee_rate
        return Fill(symbol, side, quantity, price, fee, bar.time, reason)
