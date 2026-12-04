import httpx
import pytest

from heimdall_strategy.data.binance import KLINES_PATH, DownloadError, fetch_klines
from heimdall_strategy.data.candles import INTERVAL_MS, validate_candles

H4 = INTERVAL_MS["4h"]
T0 = 1_700_000_000_000 // H4 * H4


def make_market(n: int) -> list[list]:
    """n consecutive fake 4h candles in Binance's raw format."""
    market = []
    for i in range(n):
        open_ms = T0 + i * H4
        close_ms = open_ms + H4 - 1
        market.append([open_ms, "100", "110", "90", "105", "1.0", close_ms, "0", 5, "0", "0", "0"])
    return market


class FakeBinance:
    """Behaves like the klines endpoint: honours startTime, endTime and limit."""

    def __init__(self, candles: list[list], failures: list[int] | None = None) -> None:
        self.candles = candles
        self.failures = list(failures or [])
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.failures:
            return httpx.Response(self.failures.pop(0))
        assert request.url.path == KLINES_PATH
        q = request.url.params
        start = int(q["startTime"])
        end = int(q.get("endTime", 2**62))
        limit = int(q["limit"])
        page = [c for c in self.candles if start <= c[0] <= end][:limit]
        return httpx.Response(200, json=page)

    def client(self) -> httpx.Client:
        return httpx.Client(base_url="https://fake", transport=httpx.MockTransport(self.handler))


def no_sleep(_: float) -> None:
    pass


def test_paginates_through_all_candles() -> None:
    fake = FakeBinance(make_market(2500))
    far_future = T0 + 10_000 * H4

    df = fetch_klines(fake.client(), "BTCUSDT", "4h", T0, now_ms=far_future, sleep=no_sleep)

    assert len(df) == 2500
    assert len(fake.requests) == 3
    assert validate_candles(df, "4h").ok


def test_drops_candle_that_has_not_closed_yet() -> None:
    fake = FakeBinance(make_market(10))
    now = T0 + 9 * H4 + H4 // 2

    df = fetch_klines(fake.client(), "BTCUSDT", "4h", T0, now_ms=now, sleep=no_sleep)

    assert len(df) == 9


def test_respects_end_time() -> None:
    fake = FakeBinance(make_market(50))
    end = T0 + 19 * H4  # inclusive: candles 0..19

    df = fetch_klines(fake.client(), "BTCUSDT", "4h", T0, end, now_ms=T0 + 100 * H4, sleep=no_sleep)

    assert len(df) == 20


def test_retries_rate_limit_then_succeeds() -> None:
    fake = FakeBinance(make_market(5), failures=[429, 503])
    waits: list[float] = []

    df = fetch_klines(fake.client(), "BTCUSDT", "4h", T0, now_ms=T0 + 100 * H4, sleep=waits.append)

    assert len(df) == 5
    assert waits == [1.0, 2.0]  # exponential backoff


def test_gives_up_after_max_retries() -> None:
    fake = FakeBinance(make_market(5), failures=[429] * 10)

    with pytest.raises(DownloadError, match="429"):
        fetch_klines(fake.client(), "BTCUSDT", "4h", T0, max_retries=2, sleep=no_sleep)


def test_bad_request_fails_immediately() -> None:
    fake = FakeBinance(make_market(5), failures=[400])

    with pytest.raises(DownloadError, match="400"):
        fetch_klines(fake.client(), "NOTACOIN", "4h", T0, sleep=no_sleep)
    assert len(fake.requests) == 1  # no pointless retries


def test_rejects_unknown_interval() -> None:
    fake = FakeBinance([])

    with pytest.raises(ValueError, match="unsupported interval"):
        fetch_klines(fake.client(), "BTCUSDT", "7m", T0, sleep=no_sleep)


def test_empty_history_returns_empty_frame() -> None:
    df = fetch_klines(FakeBinance([]).client(), "BTCUSDT", "4h", T0, sleep=no_sleep)

    assert df.empty
