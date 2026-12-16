"""Metrics tests: every number checked by hand on tiny equity curves."""

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from heimdall_strategy.backtest.metrics import compute_metrics
from heimdall_strategy.backtest.models import Trade

T0 = pd.Timestamp("2024-01-01", tz="UTC")


def curve(values: list[float], step: str = "4h") -> pd.Series:
    index = pd.date_range(T0, periods=len(values), freq=step)
    return pd.Series(values, index=index, dtype="float64")


def trade(pnl: float, entry: int = 0, exit_: int = 1, fees: float = 0.0) -> Trade:
    step = pd.Timedelta(hours=4)
    return Trade(
        symbol="BTCUSDT",
        entry_time=T0 + entry * step,
        exit_time=T0 + exit_ * step,
        entry_price=100.0,
        exit_price=100.0 + pnl,
        quantity=1.0,
        fees=fees,
        pnl=pnl,
        return_pct=pnl / 100,
        exit_reason="exit",
    )


# ------------------------------------------------------------ equity metrics


def test_total_return() -> None:
    m = compute_metrics(curve([100, 110, 99, 121]), trades=[], starting_cash=100)

    assert m.total_return == pytest.approx(0.21)
    assert m.final_equity == 121


def test_max_drawdown_is_the_worst_fall_from_a_peak() -> None:
    # Peak 110, trough 99: -10%. The later new high does not undo it.
    m = compute_metrics(curve([100, 110, 99, 121]), trades=[], starting_cash=100)

    assert m.max_drawdown == pytest.approx(-0.10)


def test_drawdown_counts_from_the_starting_cash() -> None:
    # A loss on the very first candle is a drawdown too.
    m = compute_metrics(curve([90, 95, 100]), trades=[], starting_cash=100)

    assert m.max_drawdown == pytest.approx(-0.10)


def test_longest_time_under_water() -> None:
    # Peak at candle 1, not recovered until candle 5: 4 candles = 16 hours.
    m = compute_metrics(curve([100, 110, 100, 105, 108, 111]), trades=[], starting_cash=100)

    assert m.longest_drawdown == pd.Timedelta(hours=16)


def test_unrecovered_drawdown_runs_to_the_end() -> None:
    m = compute_metrics(curve([100, 110, 90, 95]), trades=[], starting_cash=100)

    assert m.longest_drawdown == pd.Timedelta(hours=8)


def test_cagr_of_a_double_in_one_year_is_100_percent() -> None:
    equity = pd.Series([100.0, 200.0], index=[T0, T0 + pd.Timedelta(days=365.25)])

    m = compute_metrics(equity, trades=[], starting_cash=100)

    assert m.cagr == pytest.approx(1.0)


def test_cagr_is_undefined_for_very_short_backtests() -> None:
    # Doubling in 4 hours "annualises" to 2 ** 2191: an overflow, and meaningless anyway.
    m = compute_metrics(curve([1.0, 2.0]), trades=[], starting_cash=1.0)

    assert math.isnan(m.cagr)
    assert m.total_return == pytest.approx(1.0)  # the plain return is still reported


def test_sharpe_is_zero_when_gains_and_losses_cancel() -> None:
    # Returns +10% then -10%... of different bases, so check the formula by hand.
    equity = curve([100, 110, 99])
    m = compute_metrics(equity, trades=[], starting_cash=100)

    r = np.array([0.1, -0.1])
    expected = r.mean() / r.std(ddof=1) * math.sqrt(2191.5)
    assert m.sharpe == pytest.approx(expected)


def test_sharpe_is_undefined_for_a_flat_curve() -> None:
    # No movement at all means no risk to divide by. Report "undefined", not infinity.
    m = compute_metrics(curve([100.0] * 10), trades=[], starting_cash=100)

    assert math.isnan(m.sharpe)
    assert m.max_drawdown == 0


def test_candles_per_year_follow_the_timeframe() -> None:
    # Crypto trades 24/7: 6 four-hour candles a day, 365.25 days a year.
    four_hour = compute_metrics(curve([100, 101, 100]), trades=[], starting_cash=100)
    daily = compute_metrics(curve([100, 101, 100], step="1D"), trades=[], starting_cash=100)

    assert four_hour.periods_per_year == pytest.approx(2191.5)
    assert daily.periods_per_year == pytest.approx(365.25)


def test_calmar_is_cagr_over_drawdown() -> None:
    equity = pd.Series(
        [100.0, 80.0, 200.0], index=[T0, T0 + pd.Timedelta(days=1), T0 + pd.Timedelta(days=365.25)]
    )

    m = compute_metrics(equity, trades=[], starting_cash=100)

    assert m.calmar == pytest.approx(1.0 / 0.2)


# ------------------------------------------------------------- trade metrics


def test_trade_statistics() -> None:
    trades = [trade(100), trade(-50), trade(30), trade(-20)]

    m = compute_metrics(curve([100, 160]), trades=trades, starting_cash=100)

    assert m.trades == 4
    assert m.win_rate == pytest.approx(0.5)
    assert m.profit_factor == pytest.approx(130 / 70)
    assert m.avg_win == pytest.approx(65)
    assert m.avg_loss == pytest.approx(-35)
    assert m.expectancy == pytest.approx(15)


def test_no_trades_means_undefined_trade_stats() -> None:
    m = compute_metrics(curve([100, 100]), trades=[], starting_cash=100)

    assert m.trades == 0
    assert math.isnan(m.win_rate)
    assert math.isnan(m.profit_factor)


def test_only_winners_gives_infinite_profit_factor() -> None:
    m = compute_metrics(curve([100, 130]), trades=[trade(10), trade(20)], starting_cash=100)

    assert m.profit_factor == math.inf


def test_fees_are_totalled() -> None:
    trades = [trade(10, fees=1.5), trade(-5, fees=2.5)]

    assert compute_metrics(curve([100, 105]), trades, 100).fees_paid == pytest.approx(4.0)


def test_exposure_is_the_share_of_time_in_a_position() -> None:
    # 8 candles; one trade held from candle 2 to candle 6 = 4 of 8 candles.
    m = compute_metrics(curve([100.0] * 8), trades=[trade(0, 2, 6)], starting_cash=100)

    assert m.exposure == pytest.approx(0.5)


def test_open_position_counts_towards_exposure() -> None:
    m = compute_metrics(
        curve([100.0] * 8), trades=[], starting_cash=100, open_since=T0 + pd.Timedelta(hours=16)
    )

    assert m.exposure == pytest.approx(0.5)  # candles 4..7


def test_average_holding_time() -> None:
    trades = [trade(1, 0, 2), trade(1, 3, 7)]  # 8h and 16h

    m = compute_metrics(curve([100.0] * 8), trades, 100)

    assert m.avg_holding == pd.Timedelta(hours=12)


# ---------------------------------------------------- properties (Hypothesis)

equity_curves = st.lists(st.floats(1.0, 1e6), min_size=2, max_size=200)


@settings(max_examples=300, deadline=None)
@given(values=equity_curves)
def test_drawdown_is_between_minus_100_percent_and_zero(values: list[float]) -> None:
    m = compute_metrics(curve(values), trades=[], starting_cash=values[0])

    assert -1 <= m.max_drawdown <= 0


@settings(max_examples=300, deadline=None)
@given(values=equity_curves)
def test_a_curve_that_never_falls_has_no_drawdown(values: list[float]) -> None:
    rising = sorted(values)
    m = compute_metrics(curve(rising), trades=[], starting_cash=rising[0])

    assert m.max_drawdown == 0
    assert m.longest_drawdown == pd.Timedelta(0)


@settings(max_examples=300, deadline=None)
@given(values=equity_curves, power=st.integers(-10, 10))
def test_ratios_do_not_depend_on_account_size(values: list[float], power: int) -> None:
    """10,000 or 1,000,000 starting cash: every percentage metric must be identical."""
    scale = 2.0**power  # exact in binary, so we can demand exact equality
    a = compute_metrics(curve(values), trades=[], starting_cash=values[0])
    b = compute_metrics(
        curve([v * scale for v in values]), trades=[], starting_cash=values[0] * scale
    )

    for name in ("total_return", "max_drawdown", "cagr", "sharpe"):
        x, y = getattr(a, name), getattr(b, name)
        assert (math.isnan(x) and math.isnan(y)) or x == y, name
