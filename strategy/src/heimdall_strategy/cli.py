from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from heimdall_strategy.backtest.allocator import AllInAllocator, RiskAllocator, RiskRules
from heimdall_strategy.backtest.broker import Costs, SimulatedBroker
from heimdall_strategy.backtest.engine import BacktestConfig, run_backtest
from heimdall_strategy.backtest.metrics import compute_metrics
from heimdall_strategy.backtest.report import format_table, plot_equity
from heimdall_strategy.data.binance import fetch_klines, make_client
from heimdall_strategy.data.candles import INTERVAL_MS, validate_candles
from heimdall_strategy.data.overview import plot, summarize
from heimdall_strategy.data.storage import CandleStore
from heimdall_strategy.strategies.base import Strategy
from heimdall_strategy.strategies.baselines import BuyAndHold, EmaRegime
from heimdall_strategy.strategies.trend_breakout import TrendBreakout

DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT"]
DEFAULT_START = "2017-01-01"


def default_data_dir() -> Path:
    return Path(os.environ.get("HEIMDALL_DATA_DIR", "../data"))


def to_ms(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)


def download(store: CandleStore, symbols: list[str], interval: str, start: str) -> int:

    step = INTERVAL_MS[interval]
    exit_code = 0
    with make_client() as client:
        for symbol in symbols:
            if store.exists(symbol, interval):
                last = store.load(symbol, interval)["open_time"].max()
                start_ms = int(last.timestamp() * 1000) + step
                print(f"{symbol} {interval}: updating after {last:%Y-%m-%d %H:%M} UTC")
            else:
                start_ms = to_ms(start)
                print(f"{symbol} {interval}: first download from {start}")

            new = fetch_klines(client, symbol, interval, start_ms)
            full = store.append(new, symbol, interval)
            exit_code |= report(full, symbol, interval, len(new), store.path(symbol, interval))
    return exit_code


def report(df: pd.DataFrame, symbol: str, interval: str, added: int, path: Path) -> int:
    check = validate_candles(df, interval)
    size_kb = path.stat().st_size / 1024
    print(f"  +{added} new candles, {len(df)} total, {size_kb:.0f} KB -> {path}")
    if not df.empty:
        first, last = df["open_time"].iloc[0], df["open_time"].iloc[-1]
        print(f"  range: {first:%Y-%m-%d %H:%M} -> {last:%Y-%m-%d %H:%M} UTC")
    print(
        f"  gaps: {len(check.gaps)}  duplicates: {len(check.duplicates)}  "
        f"bad candles: {len(check.bad_ohlc)}  unsorted: {check.unsorted}"
    )
    for before, after in check.gaps[:5]:
        print(f"    gap: {before:%Y-%m-%d %H:%M} -> {after:%Y-%m-%d %H:%M}  ({after - before})")
    if len(check.gaps) > 5:
        print(f"    ... and {len(check.gaps) - 5} more")
    return 0 if not (check.duplicates or check.bad_ohlc or check.unsorted) else 1


def inspect(store: CandleStore, symbols: list[str], interval: str, data_dir: Path) -> int:
    series = {}
    for symbol in symbols:
        if not store.exists(symbol, interval):
            print(f"{symbol} {interval}: no data yet, run `download` first")
            return 1
        series[symbol] = store.load(symbol, interval)
        print(summarize(series[symbol], symbol, interval))
        print()
    chart = plot(series, interval, data_dir / "reports" / f"overview_{interval}.png")
    print(f"chart saved: {chart}")
    return 0


# name -> (strategy, sizing). Baselines have no stop, so they go all in;
# real strategies risk 1% of equity per trade, sized from their stop.
Lineup = dict[str, tuple[Strategy, type[AllInAllocator] | type[RiskAllocator]]]


def baselines_lineup() -> Lineup:
    return {
        "Buy & hold": (BuyAndHold(), AllInAllocator),
        "EMA regime (200)": (EmaRegime(200), AllInAllocator),
        "Trend breakout": (TrendBreakout(), RiskAllocator),
    }


LAYERS = ("trend_filter", "breakout", "trend_exit", "trailing_stop")


def ablation_lineup(base_off: tuple[str, ...] = ()) -> Lineup:
    """A base strategy, then the base with ONE layer flipped each time.

    base_off lists the layers the base already runs without, e.g. ("trailing_stop",).
    Layers that are on get switched off ("No ..."); layers that are off get switched
    back on ("With ..."), so we also see what re-adding a removed layer would do.
    """
    unknown = set(base_off) - set(LAYERS)
    if unknown:
        raise ValueError(f"unknown layers {sorted(unknown)}, choose from {LAYERS}")
    base = {layer: layer not in base_off for layer in LAYERS}
    lineup: Lineup = {"Base": (TrendBreakout(**base), RiskAllocator)}
    for layer in LAYERS:
        flipped = {**base, layer: not base[layer]}
        label = f"{'No' if base[layer] else 'With'} {layer.replace('_', ' ')}"
        lineup[label] = (TrendBreakout(**flipped), RiskAllocator)
    return lineup


def compare(
    store: CandleStore,
    lineup: Lineup,
    report_name: str,
    symbol: str,
    interval: str,
    start: str,
    cash: float,
    costs: Costs,
    data_dir: Path,
) -> int:
    """Run every strategy in the lineup on the same candles and print them side by side."""
    if not store.exists(symbol, interval):
        print(f"{symbol} {interval}: no data yet, run `download` first")
        return 1
    candles = store.load(symbol, interval)
    start_ts = pd.Timestamp(start, tz="UTC")

    history = int((candles["open_time"] < start_ts).sum())
    needed = max(s.warmup for s, _ in lineup.values())
    if history < needed:
        print(
            f"Not enough warm-up: {history} candles before {start}, the strategies need "
            f"{needed}. Pick a later --start."
        )
        return 1

    config = BacktestConfig(symbol=symbol, starting_cash=cash, start=start_ts)
    results, curves, trade_rows = {}, {}, []
    for name, (strategy, sizing) in lineup.items():
        allocator = sizing(RiskRules(), costs)
        result = run_backtest(candles, strategy, allocator, SimulatedBroker(costs), config)
        open_since = result.position.entry_time if result.position else None
        results[name] = compute_metrics(result.equity, result.trades, cash, open_since)
        curves[name] = result.equity
        trade_rows += [{"strategy": name, **vars(t)} for t in result.trades]

    first, last = next(iter(curves.values())).index[[0, -1]]
    print(
        f"{symbol} {interval} | {first:%Y-%m-%d} -> {last:%Y-%m-%d} | start {cash:,.0f} USDT"
        f" | fee {costs.fee_rate:.2%} + slippage {costs.slippage:.2%} per side\n"
    )
    print(format_table(results))

    reports = data_dir / "reports"
    stem = f"{report_name}_{symbol}_{interval}"
    chart = plot_equity(curves, f"{symbol} {interval}", reports / f"{stem}.png")
    trades_csv = reports / f"{stem}_trades.csv"
    columns = ["strategy", "entry_time", "exit_time", "pnl", "exit_reason"]
    pd.DataFrame(trade_rows, columns=None if trade_rows else columns).to_csv(
        trades_csv, index=False
    )
    print(f"\nchart saved:  {chart}\ntrades saved: {trades_csv}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="heimdall-strategy")
    commands = parser.add_subparsers(dest="command", required=True)

    dl = commands.add_parser("download", help="download or update candle history")
    dl.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    dl.add_argument("--interval", choices=sorted(INTERVAL_MS), default="4h")
    dl.add_argument("--start", default=DEFAULT_START, help="first day, e.g. 2019-01-01")
    dl.add_argument("--data-dir", type=Path, default=default_data_dir())

    ins = commands.add_parser("inspect", help="summary, gaps and a chart of stored data")
    ins.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    ins.add_argument("--interval", choices=sorted(INTERVAL_MS), default="4h")
    ins.add_argument("--data-dir", type=Path, default=default_data_dir())

    lineups = {
        "backtest": ("strategies vs the baselines on stored data", baselines_lineup),
        "ablate": ("trend breakout with one layer removed at a time", ablation_lineup),
    }
    for command, (help_text, _) in lineups.items():
        bt = commands.add_parser(command, help=help_text)
        bt.add_argument("--symbol", default="BTCUSDT")
        bt.add_argument("--interval", choices=sorted(INTERVAL_MS), default="4h")
        bt.add_argument("--start", default="2018-01-01", help="first trading day (UTC)")
        bt.add_argument("--cash", type=float, default=10_000.0)
        bt.add_argument(
            "--fee", type=float, default=0.0025, help="per side, 0.0025 = 0.25%% (Bitvavo taker)"
        )
        bt.add_argument("--slippage", type=float, default=0.0005, help="per side")
        bt.add_argument("--data-dir", type=Path, default=default_data_dir())
        if command == "ablate":
            bt.add_argument(
                "--off",
                action="append",
                choices=LAYERS,
                default=[],
                help="layer the base runs without (repeatable), e.g. --off trailing_stop",
            )
    args = parser.parse_args(argv)
    store = CandleStore(args.data_dir)
    if args.command in lineups:
        costs = Costs(fee_rate=args.fee, slippage=args.slippage)
        if args.command == "ablate":
            lineup = ablation_lineup(tuple(args.off))
        else:
            lineup = baselines_lineup()
        return compare(
            store,
            lineup,
            args.command,
            args.symbol.upper(),
            args.interval,
            args.start,
            args.cash,
            costs,
            args.data_dir,
        )
    symbols = [s.upper() for s in args.symbols]
    if args.command == "download":
        return download(store, symbols, args.interval, args.start)
    if args.command == "inspect":
        return inspect(store, symbols, args.interval, args.data_dir)
    return 2
