"""Input checks shared by every indicator.

Indicators run on data that may never have gone through the downloader
(for example live candles), so each one re-checks its input.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def check_period(period: int) -> None:
    if period < 1:
        raise ValueError(f"period must be at least 1, got {period}")


def check_candles(candles: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [col for col in columns if col not in candles.columns]
    if missing:
        raise ValueError(f"candles are missing columns: {', '.join(missing)}")
    if candles[list(columns)].isna().to_numpy().any():
        raise ValueError("candles contain NaN; clean the data before computing indicators")
    if {"high", "low"} <= set(columns) and (candles["high"] < candles["low"]).any():
        raise ValueError("candles contain high below low; the data is corrupt")
