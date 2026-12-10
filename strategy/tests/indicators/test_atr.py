"""ATR tests: exact maths, gaps and crashes, and properties on random markets."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from heimdall_strategy.indicators.volatility import atr, true_range


def candles(rows: list[tuple[float, float, float]]) -> pd.DataFrame:
    """Build candles from (high, low, close) tuples."""
    return pd.DataFrame(rows, columns=["high", "low", "close"])


# ---------------------------------------------------------------- true range


def test_true_range_normal_candle_is_high_minus_low() -> None:
    df = candles([(110, 90, 100), (108, 95, 104)])

    tr = true_range(df)

    assert tr.iloc[0] == 20  # first candle: no previous close, so high - low
    assert tr.iloc[1] == 13  # both prices inside the previous close's reach


def test_true_range_includes_a_gap_up() -> None:
    # Previous close 100, then the market opens far higher: low 150, high 160.
    # High - low alone (10) would hide the 60-point jump. True range catches it.
    df = candles([(105, 95, 100), (160, 150, 155)])

    assert true_range(df).iloc[1] == 60


def test_true_range_includes_a_gap_down() -> None:
    # The March 2020 shape: close 100, next candle trades 70-80.
    df = candles([(105, 95, 100), (80, 70, 75)])

    assert true_range(df).iloc[1] == 30


# ---------------------------------------------------------------- exact values


def test_hand_computed_example() -> None:
    # True ranges: 20, 13, 12, 10
    # period 3: seed = mean(20, 13, 12) = 15
    # then Wilder smoothing: (15 * 2 + 10) / 3 = 13.333...
    df = candles([(110, 90, 100), (108, 95, 104), (112, 100, 110), (115, 105, 112)])

    result = atr(df, period=3)

    assert result.iloc[:2].isna().all()
    assert result.iloc[2] == pytest.approx(15.0)
    assert result.iloc[3] == pytest.approx(40 / 3)


def test_matches_independent_pandas_implementation() -> None:
    rng = np.random.default_rng(11)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 400)))
    spread = close * rng.uniform(0.001, 0.03, 400)
    df = pd.DataFrame({"high": close + spread, "low": close - spread, "close": close})
    period = 14

    tr = true_range(df)
    seeded = tr.iloc[period - 1 :].copy()
    seeded.iloc[0] = tr.iloc[:period].mean()
    reference = seeded.ewm(alpha=1 / period, adjust=False).mean().reindex(df.index)

    pd.testing.assert_series_equal(atr(df, period), reference, rtol=1e-12)


# ------------------------------------------------------------------ edge cases


def test_flat_market_atr_is_exactly_zero() -> None:
    # This is real: a halted or dead market has zero range.
    # ATR must report 0 honestly. Position sizing (Phase 3) divides by ATR,
    # so it must refuse to trade when ATR is 0, or it computes an infinite size.
    df = candles([(100, 100, 100)] * 20)

    assert (atr(df, period=5).dropna() == 0).all()


def test_crash_candle_raises_atr_by_one_period_share() -> None:
    # Calm market (true range 2) then one candle with a true range of 32.
    # Wilder smoothing gives the shock exactly 1/period of the weight.
    df = candles([(101, 99, 100)] * 10 + [(100, 68, 70)])
    period = 10

    result = atr(df, period)

    assert result.iloc[-1] == pytest.approx((2 * (period - 1) + 32) / period)


def test_keeps_the_index() -> None:
    times = pd.date_range("2024-01-01", periods=4, freq="4h", tz="UTC")
    df = candles([(110, 90, 100)] * 4).set_axis(times)

    assert atr(df, period=2).index.equals(times)


def test_shorter_than_period_is_all_nan() -> None:
    assert atr(candles([(110, 90, 100)] * 3), period=5).isna().all()


def test_empty_input() -> None:
    assert atr(candles([]), period=3).empty


@pytest.mark.parametrize("period", [0, -1])
def test_rejects_invalid_period(period: int) -> None:
    with pytest.raises(ValueError, match="period"):
        atr(candles([(110, 90, 100)] * 3), period)


def test_rejects_missing_prices() -> None:
    df = candles([(110, 90, 100), (np.nan, 95, 104), (112, 100, 110)])

    with pytest.raises(ValueError, match="NaN"):
        atr(df, period=2)


def test_rejects_impossible_candle() -> None:
    df = candles([(110, 90, 100), (90, 110, 100)])  # high below low

    with pytest.raises(ValueError, match="high below low"):
        atr(df, period=1)


def test_rejects_missing_columns() -> None:
    with pytest.raises(ValueError, match="close"):
        atr(pd.DataFrame({"high": [1.0], "low": [1.0]}), period=1)


# ---------------------------------------------------- properties (Hypothesis)


@st.composite
def markets(draw: st.DrawFn, max_size: int = 150) -> pd.DataFrame:
    """Random but always valid candles: low <= close <= high, all prices positive."""
    n = draw(st.integers(min_value=1, max_value=max_size))
    lows = draw(st.lists(st.floats(1.0, 1e5), min_size=n, max_size=n))
    ranges = draw(st.lists(st.floats(0.0, 1e4), min_size=n, max_size=n))
    where = draw(st.lists(st.floats(0.0, 1.0), min_size=n, max_size=n))
    high = [lo + r for lo, r in zip(lows, ranges, strict=True)]
    close = [lo + w * r for lo, r, w in zip(lows, ranges, where, strict=True)]
    return pd.DataFrame({"high": high, "low": lows, "close": close})


periods = st.integers(min_value=1, max_value=40)


@settings(max_examples=300, deadline=None)
@given(df=markets(), period=periods, cut=st.integers(0, 150))
def test_no_look_ahead(df: pd.DataFrame, period: int, cut: int) -> None:
    k = min(cut, len(df))

    pd.testing.assert_series_equal(atr(df, period).iloc[:k], atr(df.iloc[:k], period))


@settings(max_examples=300, deadline=None)
@given(df=markets(), period=periods)
def test_never_negative(df: pd.DataFrame, period: int) -> None:
    assert (atr(df, period).dropna() >= 0).all()


@settings(max_examples=300, deadline=None)
@given(df=markets(), period=periods)
def test_stays_within_true_ranges_seen_so_far(df: pd.DataFrame, period: int) -> None:
    tr = true_range(df)
    result = atr(df, period)
    tolerance = 1e-9 * max(tr.max(), 1.0)

    for i in result.dropna().index:
        assert tr.iloc[: i + 1].min() - tolerance <= result.iloc[i]
        assert result.iloc[i] <= tr.iloc[: i + 1].max() + tolerance


EPS = np.finfo(np.float64).eps  # ~2.2e-16: the relative precision of a float


# Regression case found by Hypothesis: a tiny range on a large price.
@example(
    df=pd.DataFrame(
        {
            "high": [50653.0 + 2**-24] + [1.0] * 149,
            "low": [50653.0] + [1.0] * 149,
            "close": [50653.0] + [1.0] * 149,
        }
    ),
    period=1,
    scale=662.4375,
)
@settings(max_examples=200, deadline=None)
@given(df=markets(), period=periods, scale=st.floats(0.001, 1000.0))
def test_scales_with_price(df: pd.DataFrame, period: int, scale: float) -> None:
    """Price the same market in cents instead of dollars: ATR scales by the same factor.

    This catches unit bugs, like accidentally mixing a percentage into a price.

    Tolerance: a float stores ~16 significant digits, so high - low on two big,
    nearly equal prices is only exact to a few units in the last digit of the
    PRICE (not of the range). We allow 16 of those units, and nothing more.
    """
    scaled = atr(df * scale, period)
    expected = atr(df, period) * scale
    price_precision = 16 * EPS * float(df.to_numpy().max()) * scale

    pd.testing.assert_series_equal(scaled, expected, rtol=1e-9, atol=price_precision)


@settings(max_examples=200, deadline=None)
@given(df=markets(), period=periods)
def test_warm_up_length(df: pd.DataFrame, period: int) -> None:
    result = atr(df, period)
    warm_up = min(period - 1, len(df))

    assert result.iloc[:warm_up].isna().all()
    assert result.iloc[warm_up:].notna().all()
