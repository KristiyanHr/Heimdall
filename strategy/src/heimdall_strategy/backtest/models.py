"""The small, immutable facts a backtest is made of: fills, positions, trades."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd


class Side(Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True)
class Fill:
    """One executed order: what was traded, at what price, and what it cost."""

    symbol: str
    side: Side
    quantity: float
    price: float
    fee: float
    time: pd.Timestamp
    reason: str

    def __post_init__(self) -> None:
        if not self.quantity > 0:
            raise ValueError(f"quantity must be positive, got {self.quantity}")
        if not self.price > 0:
            raise ValueError(f"price must be positive, got {self.price}")
        if not self.fee >= 0:
            raise ValueError(f"fee cannot be negative, got {self.fee}")


@dataclass
class Position:
    """An open holding. Mutable only in its stop, which trails as the trade runs."""

    symbol: str
    quantity: float
    entry_price: float
    entry_fee: float
    entry_time: pd.Timestamp
    stop: float | None = None


@dataclass(frozen=True)
class Trade:
    """A finished round trip, entry to exit. The unit every metric is built from."""

    symbol: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    quantity: float
    fees: float
    pnl: float  # profit or loss in quote currency (USDT), after BOTH fees
    return_pct: float  # pnl relative to the money put in (cost + entry fee)
    exit_reason: str
