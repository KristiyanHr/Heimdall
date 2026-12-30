"""Showing backtest results to a human: a comparison table and an equity chart."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from heimdall_strategy.backtest.metrics import Metrics

# Reference palette: categorical slots in fixed order; text and grid stay neutral.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
DAY = pd.Timedelta(days=1)


def _missing(x: object) -> bool:
    return x is None or x is pd.NaT or (isinstance(x, float) and math.isnan(x))


def _pct(signed: bool) -> Callable[[float], str]:
    return lambda v: f"{v:+.1%}" if signed else f"{v:.1%}"


def _num(v: float) -> str:
    return "inf" if v == math.inf else f"{v:.2f}"


ROWS: list[tuple[str, str, Callable[[object], str]]] = [
    ("Final equity", "final_equity", lambda v: f"{v:,.0f}"),
    ("Total return", "total_return", _pct(signed=True)),
    ("CAGR", "cagr", _pct(signed=True)),
    ("Max drawdown", "max_drawdown", _pct(signed=True)),
    ("Longest drawdown", "longest_drawdown", lambda v: f"{v.days} d"),
    ("Sharpe", "sharpe", _num),
    ("Calmar", "calmar", _num),
    ("Trades", "trades", lambda v: f"{v:d}"),
    ("Win rate", "win_rate", _pct(signed=False)),
    ("Profit factor", "profit_factor", _num),
    ("Expectancy / trade", "expectancy", lambda v: f"{v:+,.2f}"),
    ("Avg holding", "avg_holding", lambda v: f"{v / DAY:.1f} d"),
    ("Exposure", "exposure", _pct(signed=False)),
    ("Fees paid", "fees_paid", lambda v: f"{v:,.0f}"),
]


def format_table(results: dict[str, Metrics]) -> str:
    """One column per strategy, one row per metric. Undefined values read 'n/a'."""
    names = list(results)
    cells = [
        [label] + [("n/a" if _missing(v := getattr(results[n], attr)) else fmt(v)) for n in names]
        for label, attr, fmt in ROWS
    ]
    header = ["Metric", *names]
    widths = [max(len(row[i]) for row in [header, *cells]) for i in range(len(header))]

    def line(row: list[str]) -> str:
        first = row[0].ljust(widths[0])
        rest = [cell.rjust(w) for cell, w in zip(row[1:], widths[1:], strict=True)]
        return "  ".join([first, *rest])

    rule = "  ".join("-" * w for w in widths)
    return "\n".join([line(header), rule, *(line(r) for r in cells)])


def spread_labels(
    values: list[float], min_gap: float, lo: float | None = None, hi: float | None = None
) -> list[float]:
    """Nudge label heights apart so no two are closer than min_gap. Keeps their order.

    Works in whatever space you pass (we pass log10 of equity, matching the log axis).
    Labels are pushed up from the bottom one, then the whole stack is re-centred
    on the original values so labels stay as close to their lines as possible,
    and finally slid back inside [lo, hi] (the visible axis) when given.
    """
    if not values:
        return []
    order = sorted(range(len(values)), key=values.__getitem__)
    placed = [values[order[0]]]
    for i in order[1:]:
        placed.append(max(values[i], placed[-1] + min_gap))
    shift = (sum(placed) - sum(values[i] for i in order)) / len(values)
    placed = [p - shift for p in placed]
    if hi is not None and placed[-1] > hi:
        placed = [p - (placed[-1] - hi) for p in placed]
    if lo is not None and placed[0] < lo:
        placed = [p + (lo - placed[0]) for p in placed]
    out = [0.0] * len(values)
    for rank, i in enumerate(order):
        out[i] = placed[rank]
    return out


def plot_equity(curves: dict[str, pd.Series], title: str, out: Path) -> Path:
    """Equity curves on one log-scale panel: same unit (USDT), so one axis is honest."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    if len(curves) > len(SERIES):
        # Never recycle colours: two lines sharing one would be indistinguishable.
        raise ValueError(f"at most {len(SERIES)} curves per chart, got {len(curves)}")
    colors = SERIES[: len(curves)]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for (name, curve), color in zip(curves.items(), colors, strict=True):
        ax.plot(curve.index, curve.values, color=color, linewidth=1.4, label=name)
    ax.set_yscale("log")

    # End labels: a dot at the true value, the text beside it nudged apart from the
    # others, so identity never depends on colour alone and labels never overlap.
    # Spacing is a share of the visible height, so it works for wide and narrow ranges.
    bottom, top = (math.log10(v) for v in ax.get_ylim())
    ends = [math.log10(c.iloc[-1]) for c in curves.values()]
    heights = spread_labels(ends, min_gap=0.05 * (top - bottom), lo=bottom, hi=top)
    for (name, curve), color, height in zip(curves.items(), colors, heights, strict=True):
        ax.scatter([curve.index[-1]], [curve.iloc[-1]], color=color, s=24, zorder=3)
        ax.annotate(
            f" {name}: {curve.iloc[-1]:,.0f}",
            xy=(curve.index[-1], curve.iloc[-1]),
            xytext=(curve.index[-1], 10**height),
            color=TEXT,
            fontsize=9,
            va="center",
        )

    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(f"{title}: equity (log scale)", loc="left", color=TEXT, fontsize=11)
    ax.set_ylabel("USDT", color=TEXT_SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(which="both", colors=TEXT_SECONDARY)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="upper left", frameon=False, labelcolor=TEXT)
    ax.margins(x=0.12)  # room for the end labels

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
