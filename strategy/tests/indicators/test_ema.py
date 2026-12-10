"""EMA tests: exact maths, edge cases, and properties checked on random markets."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from heimdall_strategy.indicators.trend import ema

# ---------------------------------------------------------------- exact values


def test_hand_computed_example() -> None:
    # period 3 -> alpha = 2 / (3 + 1) = 0.5
    # seed = SMA of first 3 values = (1 + 2 + 3) / 3 = 2
    # then: 0.5 * 4 + 0.5 * 2 = 3,  0.5 * 5 + 0.5 * 3 = 4
    result = ema(pd.Series([1.0, 2, 3, 4, 5]), period=3)

    expected = pd.Series([np.nan, np.nan, 2.0, 3.0, 4.0])
    pd.testing.assert_series_equal(result, expected)


def test_matches_independent_pandas_implementation() -> None:
    # Reference: pandas' own exponential smoothing, seeded the same way.
    prices = pd.Series(np.random.default_rng(7).lognormal(10, 0.05, 500))
    period = 21

    seeded = prices.iloc[period - 1 :].copy()
    seeded.iloc[0] = prices.iloc[:period].mean()
    reference = seeded.ewm(alpha=2 / (period + 1), adjust=False).mean()
    reference = reference.reindex(prices.index)

    pd.testing.assert_series_equal(ema(prices, period), reference, rtol=1e-12)


def test_period_one_is_the_price_itself() -> None:
    prices = pd.Series([5.0, 7.0, 6.0])

    pd.testing.assert_series_equal(ema(prices, 1), prices)


# ------------------------------------------------------------------ edge cases


def test_keeps_the_index() -> None:
    times = pd.date_range("2024-01-01", periods=5, freq="4h", tz="UTC")
    result = ema(pd.Series([1.0, 2, 3, 4, 5], index=times), period=2)

    assert result.index.equals(times)


def test_shorter_than_period_is_all_nan() -> None:
    result = ema(pd.Series([1.0, 2.0]), period=5)

    assert len(result) == 2
    assert result.isna().all()


def test_empty_input() -> None:
    assert ema(pd.Series([], dtype="float64"), period=3).empty


def test_flat_market_stays_flat() -> None:
    result = ema(pd.Series([100.0] * 50), period=10)

    assert (result.dropna() == 100.0).all()


def test_integer_prices_are_accepted() -> None:
    result = ema(pd.Series([1, 2, 3, 4, 5]), period=3)

    assert result.iloc[-1] == 4.0


@pytest.mark.parametrize("period", [0, -3])
def test_rejects_invalid_period(period: int) -> None:
    with pytest.raises(ValueError, match="period"):
        ema(pd.Series([1.0, 2.0, 3.0]), period)


def test_rejects_missing_prices() -> None:
    # A NaN would poison every value after it. Fail loudly instead.
    with pytest.raises(ValueError, match="NaN"):
        ema(pd.Series([1.0, np.nan, 3.0, 4.0]), period=2)


def test_crash_candle_moves_ema_by_exactly_alpha() -> None:
    # A -50% crash: the EMA moves alpha of the way towards the new price, no more.
    prices = pd.Series([100.0] * 10 + [50.0])
    period = 9
    alpha = 2 / (period + 1)

    result = ema(prices, period)

    assert result.iloc[-1] == pytest.approx(100 - alpha * 50)


# ---------------------------------------------------- properties (Hypothesis)

prices_strategy = st.lists(
    st.floats(min_value=0.01, max_value=1e6, allow_nan=False, allow_infinity=False),
    min_size=1,
    max_size=200,
)


@settings(max_examples=300, deadline=None)
@given(
    values=prices_strategy, period=st.integers(min_value=1, max_value=50), cut=st.integers(0, 200)
)
def test_no_look_ahead(values: list[float], period: int, cut: int) -> None:
    """Adding future candles must never change a past EMA value."""
    full = ema(pd.Series(values), period)
    k = min(cut, len(values))
    past_only = ema(pd.Series(values[:k]), period)

    pd.testing.assert_series_equal(full.iloc[:k], past_only, check_index_type=False)


@settings(max_examples=300, deadline=None)
@given(values=prices_strategy, period=st.integers(min_value=1, max_value=50))
def test_stays_within_the_price_range_seen_so_far(values: list[float], period: int) -> None:
    """An average can never be above the highest or below the lowest price so far."""
    prices = pd.Series(values)
    result = ema(prices, period)
    tolerance = 1e-9 * prices.abs().max()

    for i in result.dropna().index:
        assert prices.iloc[: i + 1].min() - tolerance <= result.iloc[i]
        assert result.iloc[i] <= prices.iloc[: i + 1].max() + tolerance


@settings(max_examples=200, deadline=None)
@given(values=prices_strategy, period=st.integers(min_value=1, max_value=50))
def test_warm_up_length(values: list[float], period: int) -> None:
    """Exactly period - 1 NaNs at the start, then a value on every candle."""
    result = ema(pd.Series(values), period)
    warm_up = min(period - 1, len(values))

    assert result.iloc[:warm_up].isna().all()
    assert result.iloc[warm_up:].notna().all()
