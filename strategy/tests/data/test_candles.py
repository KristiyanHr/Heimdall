import pandas as pd

from heimdall_strategy.data.candles import COLUMNS, INTERVAL_MS, parse_klines, validate_candles

H4 = INTERVAL_MS["4h"]
T0 = 1_700_000_000_000 // H4 * H4


def kline(open_ms: int, o="100", h="110", lo="90", c="105", v="1.5", trades=10) -> list:
    """Build one raw Binance kline, the same 12-field shape the API returns."""
    return [open_ms, o, h, lo, c, v, open_ms + H4 - 1, "0", trades, "0", "0", "0"]


def series(n: int) -> list[list]:
    return [kline(T0 + i * H4) for i in range(n)]


def test_parse_klines_types_and_columns() -> None:
    df = parse_klines(series(3))

    assert list(df.columns) == COLUMNS
    assert len(df) == 3
    assert str(df["open_time"].dt.tz) == "UTC"
    assert df["close"].dtype == "float64"
    assert df.loc[0, "close"] == 105.0
    assert df.loc[1, "open_time"] - df.loc[0, "open_time"] == pd.Timedelta(hours=4)


def test_parse_klines_empty_keeps_schema() -> None:
    df = parse_klines([])

    assert df.empty
    assert list(df.columns) == COLUMNS


def test_valid_series_is_ok() -> None:
    assert validate_candles(parse_klines(series(10)), "4h").ok


def test_detects_gap() -> None:
    raw = series(5)
    del raw[2]
    report = validate_candles(parse_klines(raw), "4h")

    assert not report.ok
    assert len(report.gaps) == 1
    before, after = report.gaps[0]
    assert after - before == pd.Timedelta(hours=8)


def test_detects_duplicate() -> None:
    raw = series(3)
    raw.append(raw[1])
    report = validate_candles(parse_klines(raw), "4h")

    assert len(report.duplicates) == 1
    assert report.unsorted


def test_detects_impossible_ohlc() -> None:
    raw = series(3)
    raw[1] = kline(T0 + H4, h="95")
    report = validate_candles(parse_klines(raw), "4h")

    assert len(report.bad_ohlc) == 1
