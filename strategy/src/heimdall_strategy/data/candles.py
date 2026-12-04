from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

INTERVAL_MS: dict[str, int] = {
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}

COLUMNS: list[str] = ["open_time", "open", "high", "low", "close", "volume", "trades"]


def parse_klines(raw: list[list]) -> pd.DataFrame:

    if not raw:
        return pd.DataFrame({col: pd.Series(dtype=_dtype(col)) for col in COLUMNS})

    df = pd.DataFrame(
        {
            "open_time": pd.to_datetime([row[0] for row in raw], unit="ms", utc=True),
            "open": [float(row[1]) for row in raw],
            "high": [float(row[2]) for row in raw],
            "low": [float(row[3]) for row in raw],
            "close": [float(row[4]) for row in raw],
            "volume": [float(row[5]) for row in raw],
            "trades": [int(row[8]) for row in raw],
        }
    )
    return df[COLUMNS]


def _dtype(col: str) -> str:
    if col == "open_time":
        return "datetime64[ns, UTC]"
    if col == "trades":
        return "int64"
    return "float64"


@dataclass
class ValidationReport:
    unsorted: bool = False
    duplicates: list[pd.Timestamp] = field(default_factory=list)
    gaps: list[tuple[pd.Timestamp, pd.Timestamp]] = field(default_factory=list)
    bad_ohlc: list[pd.Timestamp] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.unsorted or self.duplicates or self.gaps or self.bad_ohlc)


def validate_candles(df: pd.DataFrame, interval: str) -> ValidationReport:

    report = ValidationReport()
    if df.empty:
        return report

    times = df["open_time"]
    report.unsorted = not times.is_monotonic_increasing
    report.duplicates = list(times[times.duplicated()])

    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    unique_sorted = times.drop_duplicates().sort_values().reset_index(drop=True)
    diffs = unique_sorted.diff()

    for i in diffs.index[diffs > step]:
        report.gaps.append((unique_sorted[i - 1], unique_sorted[i]))

    bad = (
        (df["low"] > df[["open", "close"]].min(axis=1))
        | (df["high"] < df[["open", "close"]].max(axis=1))
        | (df["low"] > df["high"])
        | (df["volume"] < 0)
    )
    report.bad_ohlc = list(df.loc[bad, "open_time"])
    return report
