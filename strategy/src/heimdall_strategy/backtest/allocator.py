"""The allocator: turns "buy" into "buy exactly this much", or refuses.

v1 sizing is fixed-fractional risk: if the stop is hit, lose about 1% of equity.

    quantity = (equity * risk_per_trade) / (entry - stop)

A wide stop (volatile market) gives a small position, a tight stop a bigger
one, so every trade risks the same money. Then three caps apply: the cash you
actually have (including fees and slippage), a maximum position size, and the
exchange's minimum order value.

This is the piece that gets swapped for a multi-coin portfolio allocator later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from heimdall_strategy.backtest.broker import Costs

MAX_RISK_PER_TRADE = 0.05  # above 5% per trade, a short losing streak ends the account


@dataclass(frozen=True)
class RiskRules:
    risk_per_trade: float = 0.01  # fraction of equity lost if the stop is hit
    max_position_fraction: float = 1.0  # spot, no leverage: never more than 100% of equity
    min_order_value: float = 10.0  # in USDT; real exchange filters are checked in Phase 6

    def __post_init__(self) -> None:
        if not 0 < self.risk_per_trade <= MAX_RISK_PER_TRADE:
            raise ValueError(
                f"risk_per_trade must be in (0, {MAX_RISK_PER_TRADE}], got {self.risk_per_trade}"
            )
        if not 0 < self.max_position_fraction <= 1:
            raise ValueError(
                f"max_position_fraction must be in (0, 1], got {self.max_position_fraction}"
            )
        if not self.min_order_value >= 0:
            raise ValueError(f"min_order_value cannot be negative, got {self.min_order_value}")


@dataclass(frozen=True)
class Sizing:
    """Either a quantity to buy, or the reason for refusing. Never both."""

    quantity: float | None
    refused: str | None = None
    note: str = ""  # which limit decided the size, for the trade log

    @classmethod
    def refuse(cls, reason: str) -> Sizing:
        return cls(quantity=None, refused=reason)


class Allocator(Protocol):
    """Anything that turns a signal into a position size, or refuses."""

    def size(
        self, entry_price: float, stop: float | None, equity: float, cash: float
    ) -> Sizing: ...


def affordable_quantity(cash: float, price: float, costs: Costs) -> float:
    """The most you can buy with this cash once slippage and the fee are paid."""
    return cash / (price * (1 + costs.slippage) * (1 + costs.fee_rate))


class RiskAllocator:
    def __init__(self, rules: RiskRules, costs: Costs) -> None:
        self.rules = rules
        self.costs = costs

    def size(self, entry_price: float, stop: float | None, equity: float, cash: float) -> Sizing:
        """How much to buy at roughly `entry_price` with this stop. Refuses rather than guesses."""
        if not _positive(entry_price):
            return Sizing.refuse(f"invalid entry price {entry_price}")
        if not _positive(equity):
            return Sizing.refuse(f"invalid equity {equity}")
        if not (math.isfinite(cash) and cash >= 0):
            return Sizing.refuse(f"invalid cash {cash}")
        if stop is None or not _positive(stop):
            return Sizing.refuse(f"invalid stop {stop}")

        distance = entry_price - stop
        if not distance > 0:
            # The ATR = 0 trap: no distance would mean an infinite position.
            return Sizing.refuse(f"stop distance must be positive, got {distance}")

        limits = {
            "risk": equity * self.rules.risk_per_trade / distance,
            "cash": affordable_quantity(cash, entry_price, self.costs),
            "position cap": equity * self.rules.max_position_fraction / entry_price,
        }
        binding = min(limits, key=limits.__getitem__)
        quantity = limits[binding]

        if not (math.isfinite(quantity) and quantity > 0):
            return Sizing.refuse(f"no valid quantity (limited by {binding})")
        if quantity * entry_price < self.rules.min_order_value:
            return Sizing.refuse(
                f"order value {quantity * entry_price:.2f} is below the minimum "
                f"{self.rules.min_order_value:.2f}"
            )
        return Sizing(quantity=quantity, note=f"limited by {binding}")


class AllInAllocator:
    """Spend all available cash (up to the position cap). No stop needed.

    Used by the baselines, which have no stops. A real strategy should use
    RiskAllocator: all-in sizing means one bad gap can take a big bite.
    """

    def __init__(self, rules: RiskRules, costs: Costs) -> None:
        self.rules = rules
        self.costs = costs

    def size(self, entry_price: float, stop: float | None, equity: float, cash: float) -> Sizing:
        if not _positive(entry_price):
            return Sizing.refuse(f"invalid entry price {entry_price}")
        if not _positive(equity):
            return Sizing.refuse(f"invalid equity {equity}")
        if not (math.isfinite(cash) and cash >= 0):
            return Sizing.refuse(f"invalid cash {cash}")

        quantity = min(
            affordable_quantity(cash, entry_price, self.costs),
            equity * self.rules.max_position_fraction / entry_price,
        )
        if not (math.isfinite(quantity) and quantity > 0):
            return Sizing.refuse("no cash to spend")
        if quantity * entry_price < self.rules.min_order_value:
            return Sizing.refuse(
                f"order value {quantity * entry_price:.2f} is below the minimum "
                f"{self.rules.min_order_value:.2f}"
            )
        return Sizing(quantity=quantity, note="all in")


def _positive(x: float) -> bool:
    return math.isfinite(x) and x > 0
