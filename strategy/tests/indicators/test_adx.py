"""ADX tests: exact maths, flat markets, trend scenarios and properties."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from heimdall_strategy.indicators.strength import adx, directional_movement
from heimdall_strategy.indicators.volatility import true_range
from tests.market_data import markets, periods


def candles(rows: list[tuple[float, float, float]]) -> pd.DataFrame:
    """Build candles from (high, low, close) tuples."""
    return pd.DataFrame(rows, columns=["high", "low", "close"])


def trend(n: int, step: float, start: float = 100.0, wick: float = 1.0) -> pd.DataFrame:
    """A steady market: each candle `step` higher (or lower) than the last."""
    mids = start + step * np.arange(n)
    return pd.DataFrame({"high": mids + wick, "low": mids - wick, "close": mids})


# ---------------------------------------------------------- directional movement


def test_up_move_counts_only_when_bigger_than_down_move() -> None:
    # Candle 1: high +5, low +1 (low rose, so no down move) -> +DM 5, -DM 0
    # Candle 2: high +1, low -4 -> down move (4) is bigger -> +DM 0, -DM 4
    # Candle 3: inside candle, high -2, low +2 -> neither -> 0, 0
    df = candles([(100, 90, 95), (105, 91, 100), (106, 87, 90), (104, 89, 95)])

    plus, minus = directional_movement(df)

    assert plus.tolist() == [0, 5, 0, 0]
    assert minus.tolist() == [0, 0, 4, 0]


def test_equal_moves_cancel_out() -> None:
    # Outside candle: high +3 and low -3. Neither direction wins.
    plus, minus = directional_movement(candles([(100, 90, 95), (103, 87, 95)]))

    assert plus.iloc[1] == 0
    assert minus.iloc[1] == 0


# ---------------------------------------------------------------- exact values


def test_matches_independent_pandas_implementation() -> None:
    rng = np.random.default_rng(5)
    close = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, 400)))
    spread = close * rng.uniform(0.002, 0.03, 400)
    df = pd.DataFrame({"high": close + spread, "low": close - spread, "close": close})
    period = 14

    def wilder_ref(s: pd.Series, start: int = 0) -> pd.Series:
        seeded = s.iloc[start + period - 1 :].copy()
        seeded.iloc[0] = s.iloc[start : start + period].mean()
        return seeded.ewm(alpha=1 / period, adjust=False).mean().reindex(s.index)

    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0).fillna(0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0).fillna(0.0)
    atr_ref = wilder_ref(true_range(df))
    plus_di = 100 * wilder_ref(plus_dm) / atr_ref
    minus_di = 100 * wilder_ref(minus_dm) / atr_ref
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx_ref = wilder_ref(dx, start=period - 1)

    result = adx(df, period)

    pd.testing.assert_series_equal(result["plus_di"], plus_di, rtol=1e-10, check_names=False)
    pd.testing.assert_series_equal(result["minus_di"], minus_di, rtol=1e-10, check_names=False)
    pd.testing.assert_series_equal(result["adx"], adx_ref, rtol=1e-10, check_names=False)


# ------------------------------------------------------------ scenarios (layer 4)


def test_steady_uptrend_is_strong_and_bullish() -> None:
    result = adx(trend(100, step=+2.0), period=14).iloc[-1]

    assert result["plus_di"] > result["minus_di"]
    assert result["adx"] > 50


def test_steady_downtrend_is_strong_and_bearish() -> None:
    # ADX measures STRENGTH, not direction: a crash is a strong trend too.
    result = adx(trend(100, step=-2.0), period=14).iloc[-1]

    assert result["minus_di"] > result["plus_di"]
    assert result["adx"] > 50


def test_choppy_market_is_weak() -> None:
    # Up, down, up, down: lots of movement, no trend. This is where breakouts trap you.
    mids = 100 + 3 * np.tile([1.0, -1.0], 50)
    df = pd.DataFrame({"high": mids + 1, "low": mids - 1, "close": mids})

    assert adx(df, period=14)["adx"].iloc[-1] < 20


def test_trend_reversal_flips_the_lines() -> None:
    df = pd.concat([trend(60, +2.0), trend(60, -2.0, start=220.0)], ignore_index=True)

    result = adx(df, period=14)

    assert result["plus_di"].iloc[59] > result["minus_di"].iloc[59]
    assert result["minus_di"].iloc[-1] > result["plus_di"].iloc[-1]


# ------------------------------------------------------------------ edge cases


def test_flat_market_reads_zero_not_nan() -> None:
    # No movement at all: ATR = 0 and DM = 0, so DI would be 0 / 0.
    # NaN here would poison every later ADX value (the smoothing feeds on itself),
    # so a market that does not move reads as "no trend": 0.
    df = candles([(100, 100, 100)] * 40)

    result = adx(df, period=5).dropna()

    assert not result.empty
    assert (result == 0).all().all()


def test_recovers_after_a_flat_stretch() -> None:
    # A halt followed by a trend: values after the halt must be real numbers.
    df = pd.concat([candles([(100, 100, 100)] * 30), trend(60, +2.0)], ignore_index=True)

    result = adx(df, period=10)

    assert result.iloc[-1].notna().all()
    assert result["adx"].iloc[-1] > 50


def test_keeps_the_index() -> None:
    times = pd.date_range("2024-01-01", periods=30, freq="4h", tz="UTC")

    assert adx(trend(30, 1.0).set_axis(times), period=5).index.equals(times)


def test_warm_up_lengths() -> None:
    result = adx(trend(50, 1.0), period=10)

    # DI needs `period` candles (like ATR); ADX smooths DX again: 2 * period - 1
    assert result["plus_di"].iloc[:9].isna().all()
    assert result["plus_di"].iloc[9:].notna().all()
    assert result["adx"].iloc[:18].isna().all()
    assert result["adx"].iloc[18:].notna().all()


def test_empty_input() -> None:
    assert adx(candles([]), period=3).empty


@pytest.mark.parametrize("period", [0, -5])
def test_rejects_invalid_period(period: int) -> None:
    with pytest.raises(ValueError, match="period"):
        adx(trend(10, 1.0), period)


def test_rejects_missing_prices() -> None:
    with pytest.raises(ValueError, match="NaN"):
        adx(candles([(110, 90, 100), (np.nan, 95, 104)]), period=1)


# ---------------------------------------------------- properties (Hypothesis)


@settings(max_examples=300, deadline=None)
@given(df=markets(), period=periods, cut=st.integers(0, 150))
def test_no_look_ahead(df: pd.DataFrame, period: int, cut: int) -> None:
    k = min(cut, len(df))

    pd.testing.assert_frame_equal(adx(df, period).iloc[:k], adx(df.iloc[:k], period))


@settings(max_examples=300, deadline=None)
@given(df=markets())
def test_only_one_direction_per_candle(df: pd.DataFrame) -> None:
    plus, minus = directional_movement(df)

    assert ((plus >= 0) & (minus >= 0)).all()
    assert not ((plus > 0) & (minus > 0)).any()


@settings(max_examples=300, deadline=None)
@given(df=markets(), period=periods)
def test_values_stay_between_0_and_100(df: pd.DataFrame, period: int) -> None:
    result = adx(df, period).dropna()
    tolerance = 1e-9

    assert ((result >= -tolerance) & (result <= 100 + tolerance)).all().all()


@settings(max_examples=200, deadline=None)
@given(df=markets(), period=periods, power=st.integers(-10, 10))
def test_unchanged_when_prices_are_rescaled(df: pd.DataFrame, period: int, power: int) -> None:
    """ADX is a ratio, so dollars or cents must not matter.

    We scale by powers of two on purpose: computers store numbers in binary, so
    multiplying by 2, 4, 0.5... is EXACT, with no rounding at all. That lets us
    demand bit-for-bit equality and avoid the tolerance problem we hit with ATR.
    """
    scale = 2.0**power

    pd.testing.assert_frame_equal(adx(df * scale, period), adx(df, period), rtol=0, atol=0)
