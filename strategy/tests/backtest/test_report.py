"""Report tests: a comparison table people can read, and a chart that gets saved."""

import math

import pandas as pd
import pytest

from heimdall_strategy.backtest.metrics import Metrics
from heimdall_strategy.backtest.report import format_table, plot_equity, spread_labels

T0 = pd.Timestamp("2024-01-01", tz="UTC")


def metrics(**overrides: object) -> Metrics:
    base = dict(
        final_equity=12_345.6,
        total_return=0.234,
        cagr=0.051,
        max_drawdown=-0.4321,
        longest_drawdown=pd.Timedelta(days=412, hours=8),
        sharpe=0.87,
        calmar=0.118,
        periods_per_year=2191.5,
        trades=37,
        win_rate=0.405,
        profit_factor=1.62,
        avg_win=410.0,
        avg_loss=-170.0,
        expectancy=64.2,
        avg_holding=pd.Timedelta(days=9, hours=4),
        exposure=0.55,
        fees_paid=321.0,
    )
    base.update(overrides)
    return Metrics(**base)


def test_table_has_a_column_per_strategy_and_readable_values() -> None:
    table = format_table({"Buy & hold": metrics(), "EMA regime": metrics(trades=3)})

    assert "Buy & hold" in table
    assert "EMA regime" in table
    assert "+23.4%" in table  # total return
    assert "-43.2%" in table  # max drawdown
    assert "412 d" in table  # longest drawdown, in days
    assert "1.62" in table  # profit factor
    assert "12,346" in table  # final equity, rounded with separators


def test_undefined_values_say_so() -> None:
    table = format_table(
        {"Idle": metrics(trades=0, win_rate=math.nan, profit_factor=math.nan, avg_holding=pd.NaT)}
    )

    assert "n/a" in table
    assert "nan" not in table.lower()


def test_infinite_profit_factor_is_shown_plainly() -> None:
    assert "inf" in format_table({"Lucky": metrics(profit_factor=math.inf)})


def test_plot_equity_saves_a_file(tmp_path) -> None:
    index = pd.date_range(T0, periods=50, freq="4h")
    curves = {
        "Buy & hold": pd.Series(range(100, 150), index=index, dtype="float64"),
        "EMA regime": pd.Series(range(100, 125, 1), index=index[:25], dtype="float64"),
    }

    out = plot_equity(curves, "BTCUSDT 4h", tmp_path / "reports" / "chart.png")

    assert out.is_file()
    assert out.stat().st_size > 0


# ------------------------------------------------------------- label spacing


def test_spread_labels_leaves_distant_labels_alone() -> None:
    assert spread_labels([1.0, 2.0, 3.0], min_gap=0.1) == pytest.approx([1.0, 2.0, 3.0])


def test_spread_labels_pushes_close_labels_apart_and_keeps_order() -> None:
    # Buy & hold 17,839 vs Trend breakout 16,643: on a log axis, almost the same height.
    values = [math.log10(17_839), math.log10(253_000), math.log10(16_643)]
    out = spread_labels(values, min_gap=0.07)

    ranked = sorted(out)
    assert all(b - a >= 0.07 - 1e-12 for a, b in zip(ranked, ranked[1:], strict=False))
    assert out[2] < out[0] < out[1]  # same order as the lines
    assert out[1] == pytest.approx(values[1], abs=0.07)  # far label barely moves


def test_spread_labels_handles_empty_and_identical() -> None:
    assert spread_labels([], min_gap=0.1) == []
    out = spread_labels([5.0, 5.0, 5.0], min_gap=0.1)
    assert sorted(out) == pytest.approx([4.9, 5.0, 5.1])


def test_spread_labels_stays_inside_the_axis() -> None:
    # Three labels at the very top must slide down, not get pushed off the chart.
    out = spread_labels([10.0, 10.0, 10.0], min_gap=0.5, lo=0.0, hi=10.0)

    assert max(out) <= 10.0
    assert sorted(out) == pytest.approx([9.0, 9.5, 10.0])


def test_plot_refuses_more_curves_than_colours(tmp_path) -> None:
    index = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    curves = {f"s{i}": pd.Series([1.0, 2.0, 3.0], index=index) for i in range(6)}

    with pytest.raises(ValueError, match="at most"):
        plot_equity(curves, "too many", tmp_path / "x.png")
