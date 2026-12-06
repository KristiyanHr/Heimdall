from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from heimdall_strategy.data.binance import fetch_klines, make_client
from heimdall_strategy.data.candles import INTERVAL_MS, validate_candles
from heimdall_strategy.data.overview import plot, summarize
from heimdall_strategy.data.storage import CandleStore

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

    args = parser.parse_args(argv)
    store = CandleStore(args.data_dir)
    symbols = [s.upper() for s in args.symbols]
    if args.command == "download":
        return download(store, symbols, args.interval, args.start)
    if args.command == "inspect":
        return inspect(store, symbols, args.interval, args.data_dir)
    return 2
