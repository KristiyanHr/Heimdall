from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from heimdall_strategy.data.candles import COLUMNS


class CandleStore:
    def __init__(self, root: Path, source: str = "binance") -> None:
        self.root = Path(root)
        self.source = source

    def path(self, symbol: str, interval: str) -> Path:
        return self.root / "raw" / self.source / interval / f"{symbol}.parquet"

    def exists(self, symbol: str, interval: str) -> bool:
        return self.path(symbol, interval).is_file()

    def load(self, symbol: str, interval: str) -> pd.DataFrame:
        path = self.path(symbol, interval)
        if not path.is_file():
            raise FileNotFoundError(f"no data for {symbol} {interval} at {path}")
        return pd.read_parquet(path)[COLUMNS]

    def append(self, new: pd.DataFrame, symbol: str, interval: str) -> pd.DataFrame:

        if self.exists(symbol, interval):
            old = self.load(symbol, interval)
            combined = pd.concat([old, new[COLUMNS]], ignore_index=True)
        else:
            combined = new[COLUMNS]

        combined = combined.drop_duplicates("open_time", keep="first")
        combined = combined.sort_values("open_time", ignore_index=True)
        self._write_atomic(combined, self.path(symbol, interval))
        return combined

    @staticmethod
    def _write_atomic(df: pd.DataFrame, path: Path) -> None:

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
