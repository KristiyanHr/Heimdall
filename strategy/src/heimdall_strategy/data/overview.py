"""Look at the downloaded data before trusting it: summary, gaps, and a chart."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from heimdall_strategy.data.candles import INTERVAL_MS, validate_candles

# Reference palette: one series per panel, so one hue; text and grid stay neutral.
SERIES = "#257de0"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def summarize(df: pd.DataFrame, symbol: str, interval: str) -> str:
    """A plain-text report: range, completeness, gaps and the wildest candles."""
    check = validate_candles(df, interval)
    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    first, last = df["open_time"].iloc[0], df["open_time"].iloc[-1]
    expected = int((last - first) / step) + 1
    missing = expected - len(df)

    lines = [
        f"== {symbol} {interval}",
        f"range:     {first:%Y-%m-%d %H:%M} -> {last:%Y-%m-%d %H:%M} UTC",
        f"candles:   {len(df):,} of {expected:,} expected "
        f"({missing:,} missing, {len(df) / expected:.2%} complete)",
        f"gaps:      {len(check.gaps)}",
    ]
    for before, after in sorted(check.gaps, key=lambda g: g[1] - g[0], reverse=True):
        lost = int((after - before) / step) - 1
        lines.append(f"  {before:%Y-%m-%d %H:%M} -> {after:%Y-%m-%d %H:%M}  ({lost} candles lost)")

    moves = (df["close"] / df["open"] - 1).abs()
    lines.append("largest single-candle moves:")
    for i in moves.nlargest(3).index:
        row = df.loc[i]
        change = row["close"] / row["open"] - 1
        lines.append(f"  {row['open_time']:%Y-%m-%d %H:%M}  {change:+.1%}")
    return "\n".join(lines)


def plot(series: dict[str, pd.DataFrame], interval: str, out: Path) -> Path:
    """One panel per symbol (different price scales never share an axis)."""
    import matplotlib

    matplotlib.use("Agg")  # draw to a file, no window needed
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    from matplotlib.transforms import blended_transform_factory

    fig, axes = plt.subplots(len(series), 1, figsize=(10, 3.2 * len(series)), sharex=True)
    axes = [axes] if len(series) == 1 else list(axes)

    for ax, (symbol, df) in zip(axes, series.items(), strict=True):
        ax.plot(df["open_time"], df["close"], color=SERIES, linewidth=1.4)
        ax.set_yscale("log")  # equal % moves look equal across the years
        # Plain prices (20,000), not 2x10^4: ticks at 1, 2, 3 and 5 of each power of ten.
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_formatter(NullFormatter())

        # A day-long gap is invisible on a 9-year chart, so mark each one with a
        # triangle along the bottom edge as well as a band.
        along_bottom = blended_transform_factory(ax.transData, ax.transAxes)
        for before, after in validate_candles(df, interval).gaps:
            ax.axvspan(before, after, color=TEXT_SECONDARY, alpha=0.35, linewidth=0)
            ax.scatter(
                [before + (after - before) / 2],
                [0.03],
                marker="^",
                s=36,
                color=TEXT_SECONDARY,
                transform=along_bottom,
                zorder=3,
                clip_on=False,
            )
        ax.set_title(
            f"{symbol} close, {interval} candles (log scale)", loc="left", color=TEXT, fontsize=11
        )
        ax.set_ylabel("USDT", color=TEXT_SECONDARY)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.tick_params(which="both", colors=TEXT_SECONDARY)
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.text(
        0.01,
        0.005,
        "Grey triangles and bands: missing candles (exchange outages)",
        color=TEXT_SECONDARY,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
