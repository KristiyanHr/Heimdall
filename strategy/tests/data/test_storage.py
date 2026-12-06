import pandas as pd
import pytest

from heimdall_strategy.data.candles import parse_klines
from heimdall_strategy.data.storage import CandleStore
from tests.data.test_binance import make_market


def candles(n: int, start: int = 0) -> pd.DataFrame:
    return parse_klines(make_market(start + n)[start:])


def test_roundtrip_keeps_types(tmp_path) -> None:
    store = CandleStore(tmp_path)
    store.append(candles(5), "BTCUSDT", "4h")

    loaded = store.load("BTCUSDT", "4h")

    pd.testing.assert_frame_equal(loaded, candles(5))
    assert str(loaded["open_time"].dt.tz) == "UTC"


def test_path_layout(tmp_path) -> None:
    path = CandleStore(tmp_path).path("ETHUSDT", "4h")

    assert path == tmp_path / "raw" / "binance" / "4h" / "ETHUSDT.parquet"


def test_append_adds_only_new_candles(tmp_path) -> None:
    store = CandleStore(tmp_path)
    store.append(candles(5), "BTCUSDT", "4h")

    full = store.append(candles(5, start=3), "BTCUSDT", "4h")  # overlaps candles 3 and 4

    assert len(full) == 8
    assert full["open_time"].is_monotonic_increasing


def test_existing_candles_are_never_overwritten(tmp_path) -> None:
    store = CandleStore(tmp_path)
    store.append(candles(3), "BTCUSDT", "4h")

    changed = candles(3)
    changed["close"] = 999.0  # same times, different prices
    full = store.append(changed, "BTCUSDT", "4h")

    assert (full["close"] == 105.0).all()


def test_no_temp_file_left_behind(tmp_path) -> None:
    store = CandleStore(tmp_path)
    store.append(candles(3), "BTCUSDT", "4h")

    files = [p.name for p in store.path("BTCUSDT", "4h").parent.iterdir()]

    assert files == ["BTCUSDT.parquet"]


def test_load_missing_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        CandleStore(tmp_path).load("BTCUSDT", "4h")
