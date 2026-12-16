"""The backtest engine: strategy -> allocator -> broker -> portfolio, candle by candle.

For each candle T, in this exact order:
  1. Fill the order decided on T-1, at T's open (entries re-checked against cash and stop).
  2. Check the open position's stop against T's low (the gap rule lives in the broker).
  3. Mark equity at T's close.
  4. Ask the strategy what to do, using only row T. Size an entry now; fill it at T+1.

Indicators are computed once by strategy.prepare(); the parity test guarantees
that reading row T here equals what live trading would see at T.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from heimdall_strategy.backtest.allocator import Allocator, affordable_quantity
from heimdall_strategy.backtest.broker import Bar, Order, SimulatedBroker
from heimdall_strategy.backtest.models import Fill, Position, Side, Trade
from heimdall_strategy.backtest.portfolio import Portfolio
from heimdall_strategy.strategies.base import Action, Decision, Strategy

# Shave a hair off "all the cash" so float rounding can never overspend by a cent.
CASH_SAFETY = 1 - 1e-9


class EngineError(RuntimeError):
    """A strategy or setup bug. The backtest stops loudly instead of producing fiction."""


@dataclass(frozen=True)
class BacktestConfig:
    symbol: str
    starting_cash: float = 10_000.0
    start: pd.Timestamp | None = None  # earlier candles are only used to warm up indicators


@dataclass(frozen=True)
class Refusal:
    """A trade the system chose not to make, and why. Kept for the report."""

    time: pd.Timestamp
    reason: str


@dataclass
class BacktestResult:
    equity: pd.Series  # portfolio value at each candle's close
    trades: list[Trade]
    fills: list[Fill]
    fills_notes: list[str]  # one note per fill: which limit sized it, or why it shrank
    refusals: list[Refusal]
    position: Position | None  # still open at the end (valued in the final equity)


@dataclass
class _PendingEntry:
    quantity: float
    stop: float | None
    reason: str
    note: str


@dataclass
class _State:
    portfolio: Portfolio
    entry: _PendingEntry | None = None
    exit_reason: str | None = None
    fills: list[Fill] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    refusals: list[Refusal] = field(default_factory=list)


def run_backtest(
    candles: pd.DataFrame,
    strategy: Strategy,
    allocator: Allocator,
    broker: SimulatedBroker,
    config: BacktestConfig,
) -> BacktestResult:
    prepared = strategy.prepare(candles)
    if len(prepared) != len(candles) or not prepared.index.equals(candles.index):
        raise EngineError(f"{strategy.name}.prepare() must keep every candle, in order")

    if config.start is not None:
        prepared = prepared[prepared["open_time"] >= config.start]

    state = _State(portfolio=Portfolio(config.starting_cash))
    symbol = config.symbol
    equity: dict[pd.Timestamp, float] = {}

    for _, row in prepared.iterrows():
        bar = Bar.from_row(row)
        _execute_pending(state, symbol, bar, broker)

        position = state.portfolio.positions.get(symbol)
        if position is not None:
            stop_fill = broker.check_stop(position, bar)
            if stop_fill is not None:
                _book(state, stop_fill, "stop")

        equity[bar.time] = state.portfolio.equity({symbol: bar.close})

        position = state.portfolio.positions.get(symbol)
        decision = strategy.decide(row, position)
        _handle_decision(state, decision, position, bar, allocator, equity[bar.time])

    return BacktestResult(
        equity=pd.Series(equity, dtype="float64"),
        trades=state.portfolio.trades,
        fills=state.fills,
        fills_notes=state.notes,
        refusals=state.refusals,
        position=state.portfolio.positions.get(symbol),
    )


def _execute_pending(state: _State, symbol: str, bar: Bar, broker: SimulatedBroker) -> None:
    if state.exit_reason is not None:
        quantity = state.portfolio.positions[symbol].quantity
        fill = broker.fill(Order(symbol, Side.SELL, quantity, state.exit_reason), bar)
        _book(state, fill, "exit")
        state.exit_reason = None

    entry, state.entry = state.entry, None
    if entry is None:
        return
    if entry.stop is not None and bar.open <= entry.stop:
        # The market opened through the stop before we could even buy: skip it.
        state.refusals.append(
            Refusal(bar.time, f"opened at {bar.open:.2f}, at or below the stop {entry.stop:.2f}")
        )
        return

    affordable = affordable_quantity(state.portfolio.cash, bar.open, broker.costs) * CASH_SAFETY
    quantity, note = entry.quantity, entry.note
    if quantity > affordable:
        quantity, note = affordable, f"{note}; shrunk: next open gapped up"
    if not quantity > 0:
        state.refusals.append(Refusal(bar.time, "no cash left at the open"))
        return

    fill = broker.fill(Order(symbol, Side.BUY, quantity, entry.reason), bar)
    _book(state, fill, note)
    state.portfolio.positions[symbol].stop = entry.stop


def _handle_decision(
    state: _State,
    decision: Decision,
    position: Position | None,
    bar: Bar,
    allocator: Allocator,
    equity: float,
) -> None:
    if decision.action is Action.ENTER:
        if position is not None:
            raise EngineError(f"{bar.time}: strategy said ENTER, but a position is already open")
        sizing = allocator.size(bar.close, decision.stop, equity, state.portfolio.cash)
        if sizing.quantity is None:
            state.refusals.append(Refusal(bar.time, sizing.refused or "refused"))
            return
        state.entry = _PendingEntry(
            sizing.quantity, decision.stop, decision.reason or "entry", sizing.note
        )

    elif decision.action is Action.EXIT:
        if position is None:
            raise EngineError(f"{bar.time}: strategy said EXIT, but there is no position")
        state.exit_reason = decision.reason or "exit"

    elif decision.stop is not None and position is not None:
        # HOLD with a new trailing stop: only ever move it up.
        if position.stop is None or decision.stop > position.stop:
            position.stop = decision.stop


def _book(state: _State, fill: Fill, note: str) -> None:
    state.portfolio.apply(fill)
    state.fills.append(fill)
    state.notes.append(note)
