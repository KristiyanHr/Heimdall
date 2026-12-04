"""Download candle history from Binance's public market-data API.

No API key is needed: this only reads public prices. The function takes an
httpx.Client from the caller, so tests can hand in a fake server instead of
the internet (see tests/data/test_binance.py).
"""

from __future__ import annotations

import time
from collections.abc import Callable

import httpx
import pandas as pd

from heimdall_strategy.data.candles import INTERVAL_MS, parse_klines

BASE_URL = "https://data-api.binance.vision"
KLINES_PATH = "/api/v3/klines"
MAX_LIMIT = 1000

RETRYABLE_STATUS = {418, 429, 500, 502, 503, 504}


class DownloadError(RuntimeError):
    """The download could not be completed safely."""


def fetch_klines(
    client: httpx.Client,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int | None = None,
    *,
    now_ms: int | None = None,
    limit: int = MAX_LIMIT,
    pause_s: float = 0.2,
    max_retries: int = 5,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Download all CLOSED candles from start_ms (inclusive) up to end_ms.

    Binance pages its answers: each request returns up to `limit` candles, so we
    keep asking from just after the last candle we got until there is nothing left.
    """
    if interval not in INTERVAL_MS:
        raise ValueError(f"unsupported interval {interval!r}; use one of {sorted(INTERVAL_MS)}")
    step = INTERVAL_MS[interval]
    now = now_ms if now_ms is not None else int(time.time() * 1000)

    rows: list[list] = []
    cursor = start_ms
    while True:
        params: dict[str, str | int] = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "limit": limit,
        }
        if end_ms is not None:
            params["endTime"] = end_ms

        page = _get_with_retry(client, params, max_retries=max_retries, sleep=sleep)
        if not page:
            break
        rows.extend(page)

        next_cursor = page[-1][0] + step
        if next_cursor <= cursor:
            raise DownloadError(f"pagination did not advance at startTime={cursor}")
        cursor = next_cursor

        if len(page) < limit or (end_ms is not None and cursor > end_ms):
            break
        sleep(pause_s)
    closed = [row for row in rows if row[6] < now]

    df = parse_klines(closed)
    return df.drop_duplicates("open_time", keep="last").sort_values("open_time", ignore_index=True)


def _get_with_retry(
    client: httpx.Client,
    params: dict[str, str | int],
    *,
    max_retries: int,
    sleep: Callable[[float], None],
) -> list[list]:
    for attempt in range(max_retries + 1):
        try:
            response = client.get(KLINES_PATH, params=params)
        except httpx.TransportError as exc:
            if attempt == max_retries:
                raise DownloadError(f"network error after {attempt + 1} attempts: {exc}") from exc
            sleep(_backoff(attempt))
            continue

        if response.status_code in RETRYABLE_STATUS:
            if attempt == max_retries:
                raise DownloadError(f"HTTP {response.status_code} after {attempt + 1} attempts")
            retry_after = response.headers.get("Retry-After")
            sleep(float(retry_after) if retry_after else _backoff(attempt))
            continue

        if response.is_error:
            raise DownloadError(f"HTTP {response.status_code}: {response.text[:200]}")
        return response.json()

    raise DownloadError("unreachable")


def _backoff(attempt: int) -> float:
    """Wait 1s, 2s, 4s, 8s... between retries (capped at 30s)."""
    return min(2.0**attempt, 30.0)


def make_client(timeout_s: float = 10.0) -> httpx.Client:
    """An HTTP client with a hard timeout: a hung request must never hang the bot."""
    return httpx.Client(base_url=BASE_URL, timeout=timeout_s)
