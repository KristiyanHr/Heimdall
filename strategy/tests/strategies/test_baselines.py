"""Strategy interface and baseline tests, including the backtest/live parity check."""

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from heimdall_strategy.backtest.models import Position
from heimdall_strategy.strategies.base import Action, Decision, Strategy
from heimdall_strategy.strategies.baselines import BuyAndHold, EmaRegime
from tests.market_data import markets

T = pd.Timestamp("2024-01-01", tz="UTC")
OPEN = Position("BTCUSDT", 1.0, entry_price=100.0, entry_fee=0.0, entry_time=T)


def candles_from_closes(closes: list[float]) -> pd.DataFrame:
    c = np.asarray(closes, dtype="float64")
    return pd.DataFrame(
        {
            "open_time": pd.date_range("2024-01-01", periods=len(c), freq="4h", tz="UTC"),
            "open": c,
            "high": c * 1.01,
            "low": c * 0.99,
            "close": c,
            "volume": 1.0,
        }
    )


def decisions(strategy: Strategy, candles: pd.DataFrame) -> list[Action]:
    """Walk the candles like a backtest would, tracking a simple in/out state."""
    prepared = strategy.prepare(candles)
    position, out = None, []
    for _, row in prepared.iterrows():
        d = strategy.decide(row, position)
        out.append(d.action)
        if d.action is Action.ENTER:
            position = OPEN
        elif d.action is Action.EXIT:
            position = None
    return out


# ------------------------------------------------------------------ decision


def test_decision_defaults_to_no_stop() -> None:
    d = Decision(Action.HOLD)

    assert d.stop is None
    assert d.reason == ""


@pytest.mark.parametrize("stop", [math.nan, math.inf, 0.0, -1.0])
def test_decision_rejects_a_nonsense_stop(stop: float) -> None:
    # A strategy bug must crash the backtest loudly, not become a weird order.
    with pytest.raises(ValueError, match="stop"):
        Decision(Action.ENTER, stop=stop)


# -------------------------------------------------------------- buy and hold


def test_buy_and_hold_enters_once_and_never_leaves() -> None:
    actions = decisions(BuyAndHold(), candles_from_closes([100, 90, 50, 200, 10]))

    assert actions == [Action.ENTER] + [Action.HOLD] * 4


# ---------------------------------------------------------------- EMA regime


def test_ema_regime_follows_price_across_the_average() -> None:
    # 10 flat candles, rally well above the average, then crash below it.
    closes = [100.0] * 10 + [120.0] * 5 + [60.0] * 5
    actions = decisions(EmaRegime(period=5), candles_from_closes(closes))

    assert actions[:4] == [Action.HOLD] * 4  # warming up: EMA(5) needs 5 candles
    assert actions.count(Action.ENTER) == 1
    assert actions.count(Action.EXIT) == 1
    assert actions.index(Action.ENTER) == 10  # first close above the average
    assert actions.index(Action.EXIT) == 15  # first close below it


def test_ema_regime_says_why() -> None:
    prepared = EmaRegime(period=3).prepare(candles_from_closes([100, 100, 100, 130]))

    d = EmaRegime(period=3).decide(prepared.iloc[-1], None)

    assert d.action is Action.ENTER
    assert "above EMA(3)" in d.reason


def test_ema_regime_waits_during_warm_up() -> None:
    prepared = EmaRegime(period=50).prepare(candles_from_closes([100.0] * 10))

    d = EmaRegime(period=50).decide(prepared.iloc[-1], None)

    assert d.action is Action.HOLD
    assert "warming up" in d.reason


def test_warm_up_is_declared() -> None:
    # The live service needs to know how much history to load.
    assert EmaRegime(period=200).warmup == 200
    assert BuyAndHold().warmup == 1


# ---------------------------------------------------------- prepare() contract


@pytest.mark.parametrize("strategy", [BuyAndHold(), EmaRegime(period=5)])
def test_prepare_keeps_every_row_and_never_mutates_input(strategy: Strategy) -> None:
    candles = candles_from_closes([100.0, 101, 99, 105, 110, 108, 115])
    before = candles.copy()

    prepared = strategy.prepare(candles)

    pd.testing.assert_frame_equal(candles, before)  # input untouched
    assert prepared.index.equals(candles.index)  # same rows, same order
    for col in candles.columns:
        pd.testing.assert_series_equal(prepared[col], candles[col])


# ---------------------------------------------------- properties (Hypothesis)


def with_times(df: pd.DataFrame) -> pd.DataFrame:
    """markets() gives high/low/close; add what a real candle frame has."""
    out = df.copy()
    out["open"] = out["close"]
    out["open_time"] = pd.date_range("2024-01-01", periods=len(out), freq="4h", tz="UTC")
    return out


@settings(max_examples=200, deadline=None)
@given(
    df=markets(),
    period=st.integers(1, 30),
    cut=st.integers(0, 149),
    in_position=st.booleans(),
)
def test_backtest_and_live_make_identical_decisions(
    df: pd.DataFrame, period: int, cut: int, in_position: bool
) -> None:
    """THE parity test.

    Backtest: prepare the whole history once, then read row t.
    Live:     only candles up to t exist; prepare them, read the last row.
    Both must reach exactly the same decision, or backtest results mean nothing.
    """
    candles = with_times(df)
    t = min(cut, len(candles) - 1)
    position = OPEN if in_position else None

    for strategy in (BuyAndHold(), EmaRegime(period=period)):
        backtest = strategy.decide(strategy.prepare(candles).iloc[t], position)
        live = strategy.decide(strategy.prepare(candles.iloc[: t + 1]).iloc[-1], position)
        assert backtest == live


@settings(max_examples=200, deadline=None)
@given(df=markets(), period=st.integers(1, 30))
def test_never_enters_twice_or_exits_from_nothing(df: pd.DataFrame, period: int) -> None:
    actions = decisions(EmaRegime(period=period), with_times(df))
    holding = False
    for action in actions:
        if action is Action.ENTER:
            assert not holding
            holding = True
        elif action is Action.EXIT:
            assert holding
            holding = False
