"""Simulated broker tests: fills at the next open, honest costs, and the gap rule."""

import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from heimdall_strategy.backtest.broker import Bar, Costs, Order, SimulatedBroker
from heimdall_strategy.backtest.models import Position, Side

T = pd.Timestamp("2024-01-01 04:00", tz="UTC")
NO_COSTS = Costs(fee_rate=0.0, slippage=0.0)


def bar(o: float, h: float, lo: float, c: float) -> Bar:
    return Bar(time=T, open=o, high=h, low=lo, close=c)


def long_position(stop: float | None, qty: float = 2.0) -> Position:
    return Position("BTCUSDT", qty, entry_price=100.0, entry_fee=0.0, entry_time=T, stop=stop)


# ------------------------------------------------------------- market orders


def test_buy_fills_at_the_open_without_costs() -> None:
    fill = SimulatedBroker(NO_COSTS).fill(
        Order("BTCUSDT", Side.BUY, 2.0, "entry"), bar(100, 110, 90, 105)
    )

    assert fill.price == 100
    assert fill.fee == 0
    assert fill.time == T
    assert fill.reason == "entry"


def test_buy_pays_slippage_and_fee() -> None:
    broker = SimulatedBroker(Costs(fee_rate=0.001, slippage=0.0005))

    fill = broker.fill(Order("BTCUSDT", Side.BUY, 2.0, "entry"), bar(100, 110, 90, 105))

    assert fill.price == pytest.approx(100.05)  # buying pushes the price UP against you
    assert fill.fee == pytest.approx(2.0 * 100.05 * 0.001)


def test_sell_slippage_works_against_you_too() -> None:
    broker = SimulatedBroker(Costs(fee_rate=0.001, slippage=0.0005))

    fill = broker.fill(Order("BTCUSDT", Side.SELL, 2.0, "exit"), bar(100, 110, 90, 105))

    assert fill.price == pytest.approx(99.95)  # selling pushes the price DOWN against you


# ----------------------------------------------------------------- stops


def test_no_stop_no_exit() -> None:
    assert SimulatedBroker(NO_COSTS).check_stop(long_position(None), bar(100, 110, 50, 60)) is None


def test_stop_not_reached() -> None:
    assert SimulatedBroker(NO_COSTS).check_stop(long_position(90), bar(100, 110, 91, 105)) is None


def test_stop_hit_during_the_candle_fills_at_the_stop() -> None:
    fill = SimulatedBroker(NO_COSTS).check_stop(long_position(95), bar(100, 102, 90, 98))

    assert fill is not None
    assert fill.side is Side.SELL
    assert fill.price == 95
    assert fill.quantity == 2.0
    assert fill.reason == "stop"


def test_touching_the_stop_exactly_counts_as_hit() -> None:
    # Conservative: if the low equals the stop, assume it was triggered.
    fill = SimulatedBroker(NO_COSTS).check_stop(long_position(90), bar(100, 105, 90, 101))

    assert fill is not None
    assert fill.price == 90


def test_gap_through_the_stop_fills_at_the_open() -> None:
    # The March 2020 shape: stop at 95, but the next candle OPENS at 80.
    # Nobody could sell at 95 - there was no trading there. The first real price is 80.
    fill = SimulatedBroker(NO_COSTS).check_stop(long_position(95), bar(80, 85, 70, 75))

    assert fill is not None
    assert fill.price == 80  # worse than the stop: that is the honest result
    assert fill.reason == "stop_gap"


def test_stop_fill_pays_slippage_and_fee() -> None:
    broker = SimulatedBroker(Costs(fee_rate=0.001, slippage=0.0005))

    fill = broker.check_stop(long_position(95), bar(100, 102, 90, 98))

    assert fill is not None
    assert fill.price == pytest.approx(95 * 0.9995)
    assert fill.fee == pytest.approx(2.0 * 95 * 0.9995 * 0.001)


# ------------------------------------------------------------------ guards


@pytest.mark.parametrize(("fee", "slip"), [(-0.001, 0.0), (0.0, -0.01), (0.5, 0.0), (0.0, 0.5)])
def test_rejects_unrealistic_costs(fee: float, slip: float) -> None:
    with pytest.raises(ValueError):
        Costs(fee_rate=fee, slippage=slip)


@pytest.mark.parametrize(
    ("o", "h", "lo", "c"),
    [
        (120, 110, 90, 100),
        (80, 110, 90, 100),
        (100, 110, 90, 120),
        (100, 90, 110, 100),
        (0, 1, 0, 1),
    ],
)
def test_rejects_impossible_bars(o: float, h: float, lo: float, c: float) -> None:
    with pytest.raises(ValueError):
        bar(o, h, lo, c)


def test_bar_from_a_candle_row() -> None:
    row = pd.Series({"open_time": T, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5})

    assert Bar.from_row(row) == Bar(T, 1.0, 2.0, 0.5, 1.5)


# ---------------------------------------------------- properties (Hypothesis)


@st.composite
def bars(draw: st.DrawFn) -> Bar:
    low = draw(st.floats(1.0, 1e5))
    high = low + draw(st.floats(0.0, 1e4))
    o = low + draw(st.floats(0.0, 1.0)) * (high - low)
    c = low + draw(st.floats(0.0, 1.0)) * (high - low)
    return Bar(T, min(max(o, low), high), high, low, min(max(c, low), high))


costs = st.builds(Costs, fee_rate=st.floats(0.0, 0.01), slippage=st.floats(0.0, 0.01))


@settings(max_examples=500, deadline=None)
@given(b=bars(), stop=st.floats(1.0, 2e5), cost=costs)
def test_a_stop_exit_is_never_better_than_the_stop(b: Bar, stop: float, cost: Costs) -> None:
    """The core honesty rule: a stop can only ever fill at the stop price or worse."""
    fill = SimulatedBroker(cost).check_stop(long_position(stop), b)

    if fill is not None:
        assert fill.price <= stop
        assert fill.price <= b.open  # and never above where the market actually was


@settings(max_examples=500, deadline=None)
@given(b=bars(), stop=st.floats(1.0, 2e5))
def test_a_stop_fires_exactly_when_the_low_reaches_it(b: Bar, stop: float) -> None:
    fired = SimulatedBroker(NO_COSTS).check_stop(long_position(stop), b) is not None

    assert fired == (b.low <= stop)


@settings(max_examples=500, deadline=None)
@given(b=bars(), cost=costs, qty=st.floats(0.0001, 100.0))
def test_costs_always_work_against_you(b: Bar, cost: Costs, qty: float) -> None:
    broker = SimulatedBroker(cost)
    buy = broker.fill(Order("BTCUSDT", Side.BUY, qty, "entry"), b)
    sell = broker.fill(Order("BTCUSDT", Side.SELL, qty, "exit"), b)

    assert buy.price >= b.open >= sell.price
    assert buy.fee >= 0
    assert sell.fee >= 0


@settings(max_examples=300, deadline=None)
@given(b=bars(), stop=st.floats(1.0, 2e5))
def test_without_costs_a_stop_fills_at_the_stop_or_the_open(b: Bar, stop: float) -> None:
    assume(b.low <= stop)
    fill = SimulatedBroker(NO_COSTS).check_stop(long_position(stop), b)

    assert fill is not None
    assert fill.price == min(stop, b.open)
