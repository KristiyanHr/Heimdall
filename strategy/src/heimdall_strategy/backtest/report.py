"""Showing backtest results to a human: a comparison table and an equity chart."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from heimdall_strategy.backtest.metrics import Metrics

# Reference palette: categorical slots in fixed order; text and grid stay neutral.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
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


def spread_labels(values: list[float], min_gap: float) -> list[float]:
    """Nudge label heights apart so no two are closer than min_gap. Keeps their order.

    Works in whatever space you pass (we pass log10 of equity, matching the log axis).
    Labels are pushed up from the bottom one, then the whole stack is re-centred
    on the original values so labels stay as close to their lines as possible.
    """
    if not values:
        return []
    order = sorted(range(len(values)), key=values.__getitem__)
    placed = [values[order[0]]]
    for i in order[1:]:
        placed.append(max(values[i], placed[-1] + min_gap))
    shift = (sum(placed) - sum(values[i] for i in order)) / len(values)
    out = [0.0] * len(values)
    for rank, i in enumerate(order):
        out[i] = placed[rank] - shift
    return out


def plot_equity(curves: dict[str, pd.Series], title: str, out: Path) -> Path:
    """Equity curves on one log-scale panel: same unit (USDT), so one axis is honest."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ends = [math.log10(c.iloc[-1]) for c in curves.values()]
    label_heights = spread_labels(ends, min_gap=0.07)  # ~0.07 decades = one text line
    for (name, curve), color, height in zip(curves.items(), SERIES, label_heights, strict=False):
        ax.plot(curve.index, curve.values, color=color, linewidth=1.4, label=name)
        # Dot at the true end; the label sits beside it, nudged apart from the others,
        # so identity never depends on colour alone and labels never overlap.
        ax.scatter([curve.index[-1]], [curve.iloc[-1]], color=color, s=24, zorder=3)
        ax.annotate(
            f" {name}: {curve.iloc[-1]:,.0f}",
            xy=(curve.index[-1], curve.iloc[-1]),
            xytext=(curve.index[-1], 10**height),
            color=TEXT,
            fontsize=9,
            va="center",
        )

    ax.set_yscale("log")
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
