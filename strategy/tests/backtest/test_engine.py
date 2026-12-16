"""Engine tests: the whole pipeline, candle by candle, on markets we fully control."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from heimdall_strategy.backtest.allocator import AllInAllocator, RiskAllocator, RiskRules
from heimdall_strategy.backtest.broker import Costs, SimulatedBroker
from heimdall_strategy.backtest.engine import BacktestConfig, EngineError, run_backtest
from heimdall_strategy.backtest.models import Position
from heimdall_strategy.strategies.base import Action, Decision
from heimdall_strategy.strategies.baselines import BuyAndHold, EmaRegime
from tests.market_data import markets

NO_COSTS = Costs(fee_rate=0.0, slippage=0.0)
COSTS = Costs(fee_rate=0.001, slippage=0.0005)
RULES = RiskRules(min_order_value=0.0)


def candles(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """Build candles from (open, high, low, close) tuples, 4h apart."""
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype="float64")
    df.insert(0, "open_time", pd.date_range("2024-01-01", periods=len(df), freq="4h", tz="UTC"))
    return df


class Scripted:
    """A test strategy that says exactly what we tell it to, on the candles we choose."""

    name = "scripted"
    warmup = 1

    def __init__(self, script: dict[int, Decision]) -> None:
        self.script = script

    def prepare(self, c: pd.DataFrame) -> pd.DataFrame:
        return c.copy()

    def decide(self, row: pd.Series, position: Position | None) -> Decision:
        return self.script.get(int(row.name), Decision(Action.HOLD))


def run(df, strategy, costs=NO_COSTS, allocator=None, **config):
    allocator = allocator or AllInAllocator(RULES, costs)
    cfg = BacktestConfig(symbol="BTCUSDT", starting_cash=10_000, **config)
    return run_backtest(df, strategy, allocator, SimulatedBroker(costs), cfg)


FLAT4 = [(100, 101, 99, 100)] * 4


# ------------------------------------------------------------------- timing


def test_decision_on_close_fills_at_the_next_open() -> None:
    df = candles([(100, 101, 99, 100), (104, 106, 103, 105), (105, 107, 104, 106)])

    result = run(df, BuyAndHold())

    (fill,) = result.fills
    assert fill.time == df["open_time"][1]  # decided on candle 0, filled on candle 1
    assert fill.price == 104  # at candle 1's OPEN, not candle 0's close


def test_buy_and_hold_tracks_the_price_exactly_without_costs() -> None:
    df = candles([(100, 101, 99, 100), (100, 101, 99, 100), (150, 151, 149, 150)])

    result = run(df, BuyAndHold())

    assert result.equity.iloc[-1] == pytest.approx(15_000)
    assert result.equity.index.equals(pd.DatetimeIndex(df["open_time"]))


def test_a_decision_on_the_last_candle_never_fills() -> None:
    result = run(candles(FLAT4), Scripted({3: Decision(Action.ENTER)}))

    assert not result.fills
    assert result.position is None


def test_costs_make_the_result_worse() -> None:
    df = candles([(100, 101, 99, 100)] + [(110, 111, 109, 110)] * 3)

    free = run(df, BuyAndHold(), costs=NO_COSTS).equity.iloc[-1]
    real = run(df, BuyAndHold(), costs=COSTS).equity.iloc[-1]

    assert real < free


# -------------------------------------------------------------------- stops


def test_stop_exits_inside_the_candle() -> None:
    df = candles([(100, 101, 99, 100), (100, 101, 99, 100), (100, 100, 90, 92), FLAT4[0]])

    result = run(df, Scripted({0: Decision(Action.ENTER, stop=95)}))

    (trade,) = result.trades
    assert trade.exit_reason == "stop"
    assert trade.exit_price == 95
    assert result.position is None


def test_gap_through_the_stop_exits_at_the_open() -> None:
    df = candles([(100, 101, 99, 100), (100, 101, 99, 100), (80, 82, 70, 75)])

    result = run(df, Scripted({0: Decision(Action.ENTER, stop=95)}))

    (trade,) = result.trades
    assert trade.exit_reason == "stop_gap"
    assert trade.exit_price == 80


def test_stop_can_be_hit_on_the_entry_candle() -> None:
    # Bought at the open of candle 1, and the same candle trades down through the stop.
    df = candles([(100, 101, 99, 100), (100, 101, 90, 92), FLAT4[0]])

    result = run(df, Scripted({0: Decision(Action.ENTER, stop=95)}))

    assert result.trades[0].exit_reason == "stop"
    assert result.trades[0].exit_time == df["open_time"][1]


def test_trailing_stop_only_moves_up() -> None:
    script = {
        0: Decision(Action.ENTER, stop=90),
        1: Decision(Action.HOLD, stop=95),  # raise: accepted
        2: Decision(Action.HOLD, stop=80),  # lower: ignored
    }
    df = candles([(100, 101, 99, 100)] * 3 + [(100, 100, 93, 94)])

    result = run(df, Scripted(script))

    assert result.trades[0].exit_price == 95  # the raised stop held, the lower one was ignored


# ----------------------------------------------------------------- refusals


def test_entry_is_skipped_if_the_market_opens_below_the_stop() -> None:
    # Decided at 100 with stop 95, but the next candle opens at 90: already through the stop.
    df = candles([(100, 101, 99, 100), (90, 91, 89, 90), FLAT4[0]])

    result = run(df, Scripted({0: Decision(Action.ENTER, stop=95)}))

    assert not result.fills
    assert "below the stop" in result.refusals[0].reason


def test_allocator_refusal_is_logged_not_raised() -> None:
    # Stop equal to the close: the ATR = 0 trap. Refused, logged, the backtest goes on.
    risk = RiskAllocator(RULES, NO_COSTS)

    result = run(candles(FLAT4), Scripted({0: Decision(Action.ENTER, stop=100)}), allocator=risk)

    assert not result.fills
    assert "stop distance" in result.refusals[0].reason
    assert result.refusals[0].time == pd.Timestamp("2024-01-01", tz="UTC")


def test_gap_up_shrinks_the_order_to_the_cash_available() -> None:
    # Sized at 100, but the next candle opens 20% higher: the order must shrink, not fail.
    df = candles([(100, 101, 99, 100), (120, 121, 119, 120), (120, 121, 119, 120)])

    result = run(df, BuyAndHold(), costs=COSTS)

    assert result.fills[0].quantity * 120 * 1.0005 * 1.001 <= 10_000 * (1 + 1e-12)
    assert "shrunk" in result.fills_notes[0]


# ------------------------------------------------------------ strategy bugs


def test_entering_twice_is_a_strategy_bug() -> None:
    script = {0: Decision(Action.ENTER), 1: Decision(Action.ENTER)}

    with pytest.raises(EngineError, match="already"):
        run(candles(FLAT4), Scripted(script))


def test_exiting_from_nothing_is_a_strategy_bug() -> None:
    with pytest.raises(EngineError, match="no position"):
        run(candles(FLAT4), Scripted({0: Decision(Action.EXIT)}))


def test_prepare_must_keep_every_row() -> None:
    class Dropper(BuyAndHold):
        def prepare(self, c: pd.DataFrame) -> pd.DataFrame:
            return c.iloc[1:].copy()

    with pytest.raises(EngineError, match="prepare"):
        run(candles(FLAT4), Dropper())


# --------------------------------------------------------------- start date


def test_history_before_the_start_is_only_used_for_warm_up() -> None:
    df = candles([(100.0 + i, 101.0 + i, 99.0 + i, 100.0 + i) for i in range(10)])
    start = df["open_time"][5]

    result = run(df, BuyAndHold(), start=start)

    assert result.equity.index[0] == start
    assert result.fills[0].time == df["open_time"][6]  # first decision at the start candle


# ---------------------------------------------------- properties (Hypothesis)


PRICES = [1.0, 1.0, 1.0, 2.0, 31501.0, 1.0, 1.0, 1.0, 779.0, 9881.0, 1.0, 1.0]


def with_times(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["open"] = out["close"]
    out.insert(0, "open_time", pd.date_range("2024-01-01", periods=len(out), freq="4h", tz="UTC"))
    return out


# Regression case found by Hypothesis: prices jump 1 -> 31,501 -> 1, equity collapses to ~0.
@example(
    df=pd.DataFrame({"high": PRICES, "low": PRICES, "close": PRICES}),
    period=2,
    costs=NO_COSTS,
)
@settings(max_examples=150, deadline=None)
@given(df=markets(), period=st.integers(1, 20), costs=st.sampled_from([NO_COSTS, COSTS]))
def test_the_books_always_balance(df: pd.DataFrame, period: int, costs: Costs) -> None:
    """Final equity = starting cash + closed-trade profits + the open position's value change.

    Every unit of money is accounted for, whatever the market does.
    """
    result = run(with_times(df), EmaRegime(period), costs=costs)
    last_close = df["close"].iloc[-1]

    open_pnl = 0.0
    if result.position is not None:
        p = result.position
        open_pnl = p.quantity * last_close - (p.quantity * p.entry_price + p.entry_fee)
    expected = 10_000 + sum(t.pnl for t in result.trades) + open_pnl

    # Tolerance scales with the money that FLOWED, not with the final balance:
    # a big win then a big loss can leave a tiny balance carrying the rounding
    # error of the big numbers (the ATR lesson again).
    money_moved = 10_000 + sum(abs(t.pnl) for t in result.trades) + abs(open_pnl)
    assert result.equity.iloc[-1] == pytest.approx(expected, rel=1e-9, abs=1e-9 * money_moved)


@settings(max_examples=150, deadline=None)
@given(df=markets(), period=st.integers(1, 20))
def test_spot_trading_can_never_go_below_zero(df: pd.DataFrame, period: int) -> None:
    result = run(with_times(df), EmaRegime(period), costs=COSTS)

    assert (result.equity > 0).all()
    assert np.isfinite(result.equity).all()
