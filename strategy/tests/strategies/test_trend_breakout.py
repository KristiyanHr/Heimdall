"""TrendBreakout tests: the decision rules, crash/pump scenarios through the engine, parity."""

import math

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from heimdall_strategy.backtest.allocator import RiskAllocator, RiskRules
from heimdall_strategy.backtest.broker import Costs, SimulatedBroker
from heimdall_strategy.backtest.engine import BacktestConfig, run_backtest
from heimdall_strategy.backtest.models import Position
from heimdall_strategy.strategies.base import Action
from heimdall_strategy.strategies.trend_breakout import TrendBreakout
from tests.market_data import markets

T = pd.Timestamp("2024-01-01", tz="UTC")
OPEN = Position("BTCUSDT", 1.0, entry_price=100.0, entry_fee=0.0, entry_time=T, stop=90.0)
NO_COSTS = Costs(fee_rate=0.0, slippage=0.0)
SMALL = {"trend_period": 5, "breakout_period": 5, "atr_period": 3, "stop_atr": 3.0}


def row(close: float, trend: float, level: float, atr: float) -> pd.Series:
    """A hand-made prepared row, to test decide() one rule at a time."""
    return pd.Series({"close": close, "trend_ema": trend, "breakout_level": level, "atr": atr})


def candles(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype="float64")
    df.insert(0, "open_time", pd.date_range("2024-01-01", periods=len(df), freq="4h", tz="UTC"))
    return df


FLAT = [(100.0, 101.0, 99.0, 100.0)] * 20  # a quiet range: resistance at 101
BREAKOUT = (100.0, 104.0, 100.0, 103.0)  # closes above 101 and above the flat EMA


def backtest(rows: list[tuple[float, float, float, float]]):
    return run_backtest(
        candles(rows),
        TrendBreakout(**SMALL),
        RiskAllocator(RiskRules(min_order_value=0.0), NO_COSTS),
        SimulatedBroker(NO_COSTS),
        BacktestConfig(symbol="BTCUSDT", starting_cash=10_000.0),
    )


# ------------------------------------------------------------------ setup


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trend_period": 0},
        {"breakout_period": -1},
        {"atr_period": 2.5},
        {"stop_atr": 0.0},
        {"stop_atr": math.nan},
        {"stop_atr": math.inf},
    ],
)
def test_rejects_nonsense_parameters(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        TrendBreakout(**kwargs)


def test_warm_up_covers_the_slowest_indicator() -> None:
    assert TrendBreakout(trend_period=200, breakout_period=20).warmup == 200
    # previous_channel looks at the N candles BEFORE this one: one extra.
    assert TrendBreakout(trend_period=5, breakout_period=30, atr_period=14).warmup == 31


# ------------------------------------------------------- entry: all three must agree


def test_enters_when_trend_breakout_and_stop_all_agree() -> None:
    d = TrendBreakout(stop_atr=3.0).decide(row(110, trend=100, level=105, atr=2), None)

    assert d.action is Action.ENTER
    assert d.stop == pytest.approx(104.0)  # 110 - 3 * 2
    assert "20-high" in d.reason


@pytest.mark.parametrize(
    ("r", "why"),
    [
        (row(110, trend=120, level=105, atr=2), "no trend"),  # breakout in a bear market
        (row(110, trend=100, level=110, atr=2), "no breakout"),  # touching is not breaking
        (row(110, trend=110, level=105, atr=2), "no trend"),  # on the EMA is not above it
        (row(110, trend=100, level=105, atr=0), "no sane stop"),  # ATR = 0 -> infinite size
        (row(10, trend=5, level=8, atr=4), "no sane stop"),  # stop would be below zero
    ],
)
def test_one_missing_condition_means_no_trade(r: pd.Series, why: str) -> None:
    d = TrendBreakout(stop_atr=3.0).decide(r, None)

    assert d.action is Action.HOLD
    assert why in d.reason


@pytest.mark.parametrize("missing", ["trend_ema", "breakout_level", "atr"])
def test_waits_while_any_indicator_is_warming_up(missing: str) -> None:
    r = row(110, trend=100, level=105, atr=2)
    r[missing] = math.nan

    for position in (None, OPEN):
        d = TrendBreakout().decide(r, position)
        assert d.action is Action.HOLD
        assert d.stop is None


# --------------------------------------------------------------- in a trade


def test_trails_the_stop_while_the_trend_holds() -> None:
    d = TrendBreakout(stop_atr=3.0).decide(row(130, trend=100, level=125, atr=4), OPEN)

    assert d.action is Action.HOLD
    assert d.stop == pytest.approx(118.0)  # 130 - 3 * 4; the engine only moves it up


def test_exits_when_the_trend_breaks() -> None:
    d = TrendBreakout().decide(row(95, trend=100, level=105, atr=2), OPEN)

    assert d.action is Action.EXIT
    assert "below trend" in d.reason


def test_keeps_the_old_stop_when_atr_is_broken() -> None:
    d = TrendBreakout().decide(row(130, trend=100, level=125, atr=0), OPEN)

    assert d.action is Action.HOLD
    assert d.stop is None  # None = "don't touch the stop", never a guess


# ------------------------------------------------- scenarios through the engine


def test_a_wick_through_the_stop_costs_at_most_one_percent() -> None:
    # Breakout, enter at 103, then a flash wick to 90 that closes back up.
    result = backtest([*FLAT, BREAKOUT, (103.0, 104.0, 102.0, 103.5), (103.5, 104.0, 90.0, 103.0)])

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.exit_reason == "stop"
    assert trade.pnl < 0
    assert -trade.pnl <= 0.01 * 10_000 + 1e-6  # the 1% risk rule held


def test_a_gap_crash_can_cost_more_than_the_stop_promised() -> None:
    # Honest about the danger: the market opens at 60, far below the stop.
    # We sell at the open (stop_gap), so the loss is bigger than 1%. That is
    # why position size is capped and why live stops must sit on the exchange.
    result = backtest([*FLAT, BREAKOUT, (103.0, 104.0, 102.0, 103.5), (60.0, 62.0, 55.0, 58.0)])

    trade = result.trades[0]
    assert trade.exit_reason == "stop_gap"
    assert trade.exit_price == pytest.approx(60.0)
    assert -trade.pnl > 0.01 * 10_000  # worse than planned...
    assert result.equity.min() > 0  # ...but the account survives


def test_a_pump_is_ridden_and_the_stop_locks_in_profit() -> None:
    rally = [(103.0 + 5 * i, 109.0 + 5 * i, 102.0 + 5 * i, 108.0 + 5 * i) for i in range(10)]
    top = rally[-1][3]
    dump = (top, top + 1, top - 30, top - 2)  # wick far below the trailing stop
    result = backtest([*FLAT, BREAKOUT, *rally, dump])

    trade = result.trades[0]
    assert trade.exit_reason == "stop"
    assert trade.exit_price > trade.entry_price  # the trailing stop moved above entry
    assert trade.pnl > 0


def test_a_slow_bleed_below_the_trend_exits_by_signal() -> None:
    bleed = [(103.0 - 2 * i, 104.0 - 2 * i, 100.0 - 2 * i, 101.0 - 2 * i) for i in range(8)]
    result = backtest([*FLAT, BREAKOUT, *bleed])

    assert result.trades, "should have exited during the bleed"
    assert "below trend" in result.trades[0].exit_reason


def test_flat_market_never_trades() -> None:
    result = backtest(FLAT * 3)

    assert result.trades == []
    assert result.position is None


# ------------------------------------------------------- ablation switches


def test_name_says_which_layers_are_off() -> None:
    assert TrendBreakout().name == "trend_breakout_200_20_3atr"
    assert TrendBreakout(trend_exit=False, trailing_stop=False).name == (
        "trend_breakout_200_20_3atr_no_trend_exit_no_trailing_stop"
    )


def test_without_trend_filter_a_breakout_below_the_ema_is_enough() -> None:
    d = TrendBreakout(trend_filter=False).decide(row(110, trend=120, level=105, atr=2), None)

    assert d.action is Action.ENTER


def test_without_breakout_the_trend_alone_is_enough() -> None:
    d = TrendBreakout(breakout=False).decide(row(110, trend=100, level=130, atr=2), None)

    assert d.action is Action.ENTER


def test_even_with_both_entry_filters_off_a_sane_stop_is_required() -> None:
    bare = TrendBreakout(trend_filter=False, breakout=False)

    assert bare.decide(row(110, trend=120, level=130, atr=2), None).action is Action.ENTER
    assert bare.decide(row(110, trend=120, level=130, atr=0), None).action is Action.HOLD


def test_without_trend_exit_only_the_stop_gets_you_out() -> None:
    d = TrendBreakout(trend_exit=False, stop_atr=3.0).decide(
        row(95, trend=100, level=105, atr=2), OPEN
    )

    assert d.action is Action.HOLD
    assert d.stop == pytest.approx(89.0)  # still trailing; the engine ignores it below 90


def test_without_trailing_the_entry_stop_never_moves() -> None:
    d = TrendBreakout(trailing_stop=False).decide(row(130, trend=100, level=125, atr=4), OPEN)

    assert d.action is Action.HOLD
    assert d.stop is None


def test_fixed_stop_still_exits_on_a_trend_break() -> None:
    d = TrendBreakout(trailing_stop=False).decide(row(95, trend=100, level=105, atr=2), OPEN)

    assert d.action is Action.EXIT


# What may differ when ONE switch is off, given the default decision for the same row.
# Anything else differing means the switch leaked into another rule.
ONLY_CHANGES = {
    "trend_filter": lambda default, pos: pos is None and default.reason == "no trend",
    "breakout": lambda default, pos: pos is None and default.reason == "no breakout",
    "trend_exit": lambda default, pos: pos is not None and default.action is Action.EXIT,
    "trailing_stop": lambda default, pos: pos is not None and default.action is Action.HOLD,
}


@settings(max_examples=150, deadline=None)
@given(df=markets(), switch=st.sampled_from(sorted(ONLY_CHANGES)))
def test_a_switch_changes_only_its_own_rule(df: pd.DataFrame, switch: str) -> None:
    small = {"trend_period": 5, "breakout_period": 5, "atr_period": 3}
    full = TrendBreakout(**small)
    ablated = TrendBreakout(**small, **{switch: False})
    prepared = full.prepare(with_times(df))
    pd.testing.assert_frame_equal(prepared, ablated.prepare(with_times(df)))

    for _, r in prepared.iterrows():
        for position in (None, OPEN):
            default, changed = full.decide(r, position), ablated.decide(r, position)
            # Compare what the engine acts on; the reason text may name the variant.
            if (default.action, default.stop) != (changed.action, changed.stop):
                assert ONLY_CHANGES[switch](default, position), (switch, default, changed)


# ---------------------------------------------------- properties (Hypothesis)


def with_times(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["open"] = out["close"]
    out["open_time"] = pd.date_range("2024-01-01", periods=len(out), freq="4h", tz="UTC")
    return out


params = st.fixed_dictionaries(
    {
        "trend_period": st.integers(1, 30),
        "breakout_period": st.integers(1, 30),
        "atr_period": st.integers(1, 30),
        "stop_atr": st.floats(0.5, 6.0),
        "trend_filter": st.booleans(),
        "breakout": st.booleans(),
        "trend_exit": st.booleans(),
        "trailing_stop": st.booleans(),
    }
)


@settings(max_examples=200, deadline=None)
@given(df=markets(), kwargs=params, cut=st.integers(0, 149), in_position=st.booleans())
def test_backtest_and_live_make_identical_decisions(
    df: pd.DataFrame, kwargs: dict, cut: int, in_position: bool
) -> None:
    candles_ = with_times(df)
    t = min(cut, len(candles_) - 1)
    position = OPEN if in_position else None
    strategy = TrendBreakout(**kwargs)

    backtest_ = strategy.decide(strategy.prepare(candles_).iloc[t], position)
    live = strategy.decide(strategy.prepare(candles_.iloc[: t + 1]).iloc[-1], position)
    assert backtest_ == live


@settings(max_examples=200, deadline=None)
@given(df=markets(), kwargs=params)
def test_every_entry_has_a_stop_strictly_below_the_close(df: pd.DataFrame, kwargs: dict) -> None:
    strategy = TrendBreakout(**kwargs)
    for _, r in strategy.prepare(with_times(df)).iterrows():
        d = strategy.decide(r, None)
        if d.action is Action.ENTER:
            assert d.stop is not None
            assert 0 < d.stop < r["close"]


@settings(max_examples=100, deadline=None)
@given(df=markets(), kwargs=params)
def test_survives_any_market_through_the_engine(df: pd.DataFrame, kwargs: dict) -> None:
    """Random crashes, pumps, flat lines: the engine must finish with books that make sense."""
    result = run_backtest(
        with_times(df),
        TrendBreakout(**kwargs),
        RiskAllocator(RiskRules(), Costs(fee_rate=0.0025, slippage=0.0005)),
        SimulatedBroker(Costs(fee_rate=0.0025, slippage=0.0005)),
        BacktestConfig(symbol="BTCUSDT", starting_cash=1_000.0),
    )
    assert result.equity.notna().all()
    assert (result.equity > 0).all()  # spot, no leverage: you can't go below zero
