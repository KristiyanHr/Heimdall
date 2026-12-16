"""Portfolio accounting: one pot of cash, positions keyed by symbol, a trade log.

Built for many symbols from day one, even while we backtest one coin at a time:
a single-coin backtest is just a portfolio of one.
"""

from __future__ import annotations

from collections.abc import Mapping

from heimdall_strategy.backtest.models import Fill, Position, Side, Trade


class PortfolioError(RuntimeError):
    """An operation that would break the books. Nothing is changed when it is raised."""


class Portfolio:
    def __init__(self, cash: float) -> None:
        if cash < 0:
            raise ValueError(f"starting cash cannot be negative, got {cash}")
        self.cash = float(cash)
        self.positions: dict[str, Position] = {}
        self.trades: list[Trade] = []

    def apply(self, fill: Fill) -> None:
        """Book a fill. Checks everything first, so a refused fill changes nothing."""
        if fill.side is Side.BUY:
            self._open(fill)
        else:
            self._close(fill)

    def equity(self, prices: Mapping[str, float]) -> float:
        """Cash plus every open position marked at the given prices."""
        total = self.cash
        for symbol, pos in self.positions.items():
            if symbol not in prices:
                raise PortfolioError(f"no price for open position {symbol}; refusing to guess")
            total += pos.quantity * prices[symbol]
        return total

    def _open(self, fill: Fill) -> None:
        if fill.symbol in self.positions:
            raise PortfolioError(f"{fill.symbol}: a position is already open")
        cost = fill.quantity * fill.price + fill.fee
        if cost > self.cash:
            raise PortfolioError(f"{fill.symbol}: needs {cost:.2f} cash, only {self.cash:.2f}")
        self.cash -= cost
        self.positions[fill.symbol] = Position(
            symbol=fill.symbol,
            quantity=fill.quantity,
            entry_price=fill.price,
            entry_fee=fill.fee,
            entry_time=fill.time,
        )

    def _close(self, fill: Fill) -> None:
        pos = self.positions.get(fill.symbol)
        if pos is None:
            raise PortfolioError(f"{fill.symbol}: no open position to sell")
        if fill.quantity != pos.quantity:
            raise PortfolioError(
                f"{fill.symbol}: must sell the whole position ({pos.quantity}), got {fill.quantity}"
            )
        proceeds = fill.quantity * fill.price - fill.fee
        self.cash += proceeds
        del self.positions[fill.symbol]

        invested = pos.quantity * pos.entry_price + pos.entry_fee
        pnl = proceeds - invested
        self.trades.append(
            Trade(
                symbol=fill.symbol,
                entry_time=pos.entry_time,
                exit_time=fill.time,
                entry_price=pos.entry_price,
                exit_price=fill.price,
                quantity=pos.quantity,
                fees=pos.entry_fee + fill.fee,
                pnl=pnl,
                return_pct=pnl / invested,
                exit_reason=fill.reason,
            )
        )
