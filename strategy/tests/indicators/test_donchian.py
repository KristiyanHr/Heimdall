"""Donchian channel tests, with special attention to the off-by-one trap."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from heimdall_strategy.indicators.channels import donchian, previous_channel
from tests.market_data import markets, periods


def candles(rows: list[tuple[float, float, float]]) -> pd.DataFrame:
    """Build candles from (high, low, close) tuples."""
    return pd.DataFrame(rows, columns=["high", "low", "close"])


# ---------------------------------------------------------------- exact values


def test_hand_computed_example() -> None:
    df = candles([(10, 5, 8), (12, 6, 11), (11, 7, 9), (9, 4, 5)])

    ch = donchian(df, period=3)

    # window of candles 0-2: highest high 12, lowest low 5
    # window of candles 1-3: highest high 12, lowest low 4
    assert ch["upper"].tolist()[2:] == [12, 12]
    assert ch["lower"].tolist()[2:] == [5, 4]
    assert ch["middle"].tolist()[2:] == [8.5, 8.0]
    assert ch.iloc[:2].isna().all().all()


def test_matches_brute_force_loop() -> None:
    # Reference: the most obvious possible implementation, one window at a time.
    rng = np.random.default_rng(3)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300)))
    df = pd.DataFrame({"high": close * 1.01, "low": close * 0.99, "close": close})
    period = 20

    ch = donchian(df, period)

    for t in range(period - 1, len(df)):
        window = df.iloc[t - period + 1 : t + 1]
        assert ch["upper"].iloc[t] == window["high"].max()
        assert ch["lower"].iloc[t] == window["low"].min()


# ---------------------------------------------------- the off-by-one trap


def test_a_close_can_never_break_its_own_channel() -> None:
    # The channel that INCLUDES the current candle always contains its close,
    # so `close > donchian(...)["upper"]` would never fire. A breakout must be
    # measured against the channel of the candles BEFORE it.
    df = candles([(100, 90, 95)] * 5 + [(130, 99, 128)])  # big breakout candle

    current = donchian(df, period=5)
    before = previous_channel(df, period=5)

    assert not df["close"].iloc[-1] > current["upper"].iloc[-1]
    assert df["close"].iloc[-1] > before["upper"].iloc[-1]  # 128 > 100: breakout


def test_previous_channel_ignores_the_current_candle() -> None:
    df = candles([(100, 90, 95)] * 5 + [(130, 50, 60)])

    before = previous_channel(df, period=5)

    assert before["upper"].iloc[-1] == 100  # not 130
    assert before["lower"].iloc[-1] == 90  # not 50


# ------------------------------------------------------------------ edge cases


def test_keeps_the_index() -> None:
    times = pd.date_range("2024-01-01", periods=4, freq="4h", tz="UTC")
    df = candles([(110, 90, 100)] * 4).set_axis(times)

    assert donchian(df, 2).index.equals(times)
    assert previous_channel(df, 2).index.equals(times)


def test_shorter_than_period_is_all_nan() -> None:
    assert donchian(candles([(110, 90, 100)] * 3), period=5).isna().all().all()


def test_empty_input() -> None:
    assert donchian(candles([]), period=3).empty


def test_flat_market_has_zero_width() -> None:
    ch = donchian(candles([(100, 100, 100)] * 10), period=4).dropna()

    assert (ch["upper"] == ch["lower"]).all()


@pytest.mark.parametrize("period", [0, -2])
def test_rejects_invalid_period(period: int) -> None:
    with pytest.raises(ValueError, match="period"):
        donchian(candles([(110, 90, 100)] * 3), period)


def test_rejects_missing_prices() -> None:
    with pytest.raises(ValueError, match="NaN"):
        donchian(candles([(110, 90, 100), (np.nan, 95, 104)]), period=1)


def test_rejects_impossible_candle() -> None:
    with pytest.raises(ValueError, match="high below low"):
        donchian(candles([(90, 110, 100)]), period=1)


def test_only_needs_high_and_low() -> None:
    df = pd.DataFrame({"high": [2.0, 3.0], "low": [1.0, 2.0]})

    assert donchian(df, period=2)["upper"].iloc[-1] == 3.0


# ---------------------------------------------------- properties (Hypothesis)


@settings(max_examples=300, deadline=None)
@given(df=markets(), period=periods, cut=st.integers(0, 150))
def test_no_look_ahead(df: pd.DataFrame, period: int, cut: int) -> None:
    k = min(cut, len(df))

    pd.testing.assert_frame_equal(donchian(df, period).iloc[:k], donchian(df.iloc[:k], period))
    pd.testing.assert_frame_equal(
        previous_channel(df, period).iloc[:k], previous_channel(df.iloc[:k], period)
    )


@settings(max_examples=300, deadline=None)
@given(df=markets(), period=periods)
def test_channel_contains_the_current_candle(df: pd.DataFrame, period: int) -> None:
    ch = donchian(df, period).dropna()
    rows = df.loc[ch.index]

    assert (ch["lower"] <= ch["middle"]).all()
    assert (ch["middle"] <= ch["upper"]).all()
    assert (rows["high"] <= ch["upper"]).all()
    assert (rows["low"] >= ch["lower"]).all()


@settings(max_examples=300, deadline=None)
@given(df=markets(), period=periods)
def test_previous_channel_is_the_channel_one_candle_earlier(df: pd.DataFrame, period: int) -> None:
    pd.testing.assert_frame_equal(previous_channel(df, period), donchian(df, period).shift(1))


@settings(max_examples=200, deadline=None)
@given(df=markets(), period=periods)
def test_warm_up_lengths(df: pd.DataFrame, period: int) -> None:
    current = donchian(df, period)
    before = previous_channel(df, period)

    assert current.iloc[: period - 1].isna().all().all()
    assert current.iloc[period - 1 :].notna().all().all()
    assert before.iloc[:period].isna().all().all()  # one candle longer
    assert before.iloc[period:].notna().all().all()


@settings(max_examples=200, deadline=None)
@given(df=markets(), period=periods, scale=st.floats(0.001, 1000.0))
def test_scales_with_price(df: pd.DataFrame, period: int, scale: float) -> None:
    pd.testing.assert_frame_equal(
        donchian(df * scale, period), donchian(df, period) * scale, rtol=1e-12
    )
