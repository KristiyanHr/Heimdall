"""Turning an equity curve and a trade log into the numbers that judge a strategy.

Conventions:
- Returns are fractions: 0.21 means +21%. Drawdowns are negative: -0.10 is -10%.
- Crypto trades 24/7, so a year is 365.25 days of candles, not 252 trading days.
- Sharpe uses a 0% risk-free rate and per-candle returns, annualised.
- A metric that has no meaning (Sharpe of a flat line, win rate with no trades,
  CAGR of a backtest shorter than 30 days) is NaN, never a made-up 0 or
  infinity that could look like a result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from heimdall_strategy.backtest.models import Trade

YEAR = pd.Timedelta(days=365.25)
MIN_SPAN_FOR_CAGR = pd.Timedelta(days=30)  # shorter than this, "per year" is fiction


@dataclass(frozen=True)
class Metrics:
    # equity curve
    final_equity: float
    total_return: float
    cagr: float  # compound annual growth rate
    max_drawdown: float  # worst fall from a peak, e.g. -0.35
    longest_drawdown: pd.Timedelta  # longest time from a peak until it was regained
    sharpe: float
    calmar: float  # cagr / |max_drawdown|: return per unit of pain
    periods_per_year: float
    # trades
    trades: int
    win_rate: float
    profit_factor: float  # gross profit / gross loss; above 1 means the winners pay for the losers
    avg_win: float
    avg_loss: float
    expectancy: float  # average profit per trade, in quote currency
    avg_holding: pd.Timedelta
    exposure: float  # share of candles spent holding a position
    fees_paid: float


def compute_metrics(
    equity: pd.Series,
    trades: list[Trade],
    starting_cash: float,
    open_since: pd.Timestamp | None = None,
) -> Metrics:
    """Every metric for one backtest. `open_since` is the entry time of a still-open position."""
    final = float(equity.iloc[-1])
    span = equity.index[-1] - equity.index[0]
    periods_per_year = (
        YEAR / pd.Series(equity.index).diff().median() if len(equity) > 1 else math.nan
    )

    max_dd = _max_drawdown(equity, starting_cash)
    cagr = _cagr(final, starting_cash, span)
    pnls = np.array([t.pnl for t in trades], dtype="float64")
    wins, losses = pnls[pnls > 0], pnls[pnls < 0]

    return Metrics(
        final_equity=final,
        total_return=final / starting_cash - 1,
        cagr=cagr,
        max_drawdown=max_dd,
        longest_drawdown=_longest_drawdown(equity, starting_cash),
        sharpe=_sharpe(equity, periods_per_year),
        calmar=cagr / abs(max_dd) if max_dd < 0 else math.nan,
        periods_per_year=periods_per_year,
        trades=len(trades),
        win_rate=len(wins) / len(pnls) if len(pnls) else math.nan,
        profit_factor=_profit_factor(wins.sum(), -losses.sum(), len(pnls)),
        avg_win=float(wins.mean()) if len(wins) else math.nan,
        avg_loss=float(losses.mean()) if len(losses) else math.nan,
        expectancy=float(pnls.mean()) if len(pnls) else math.nan,
        avg_holding=(
            pd.Series([t.exit_time - t.entry_time for t in trades]).mean() if trades else pd.NaT
        ),
        exposure=_exposure(equity.index, trades, open_since),
        fees_paid=float(sum(t.fees for t in trades)),
    )


def _max_drawdown(equity: pd.Series, starting_cash: float) -> float:
    # The starting cash is the first peak: losing money on candle one is a drawdown too.
    peaks = equity.cummax().clip(lower=starting_cash)
    return min(float((equity / peaks - 1).min()), 0.0)


def _longest_drawdown(equity: pd.Series, starting_cash: float) -> pd.Timedelta:
    longest = pd.Timedelta(0)
    peak, peak_time, under = starting_cash, equity.index[0], False
    for time, value in equity.items():
        if value >= peak:
            if under:
                longest = max(longest, time - peak_time)
                under = False
            peak, peak_time = value, time
        else:
            under = True
    if under:  # still below the last peak when the data ends
        longest = max(longest, equity.index[-1] - peak_time)
    return longest


def _cagr(final: float, start: float, span: pd.Timedelta) -> float:
    if span < MIN_SPAN_FOR_CAGR or final <= 0:
        return math.nan
    # In log space: a huge ratio over a short span must not overflow.
    growth = math.log(final / start) * (YEAR / span)
    return math.expm1(growth) if growth < 700 else math.inf


def _sharpe(equity: pd.Series, periods_per_year: float) -> float:
    returns = equity.pct_change().dropna()
    if len(returns) < 2:
        return math.nan
    std = returns.std(ddof=1)
    if not std > 0:
        return math.nan  # a flat line has no risk to measure return against
    return float(returns.mean() / std * math.sqrt(periods_per_year))


def _profit_factor(gross_profit: float, gross_loss: float, n: int) -> float:
    if n == 0:
        return math.nan
    if gross_loss == 0:
        return math.inf if gross_profit > 0 else math.nan
    return float(gross_profit / gross_loss)


def _exposure(index: pd.Index, trades: list[Trade], open_since: pd.Timestamp | None) -> float:
    held = np.zeros(len(index), dtype=bool)
    for t in trades:
        held |= (index >= t.entry_time) & (index < t.exit_time)
    if open_since is not None:
        held |= index >= open_since
    return float(held.mean()) if len(index) else math.nan
