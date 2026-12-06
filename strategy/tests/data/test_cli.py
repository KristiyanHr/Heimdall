import pandas as pd

from heimdall_strategy import cli
from heimdall_strategy.data.candles import INTERVAL_MS
from heimdall_strategy.data.storage import CandleStore
from tests.data.test_binance import T0, FakeBinance, make_market

H4 = INTERVAL_MS["4h"]


def run(monkeypatch, tmp_path, fake: FakeBinance) -> int:
    monkeypatch.setattr(cli, "make_client", fake.client)
    start = str(pd.Timestamp(T0, unit="ms", tz="UTC").date())
    return cli.main(
        ["download", "--symbols", "btcusdt", "--start", start, "--data-dir", str(tmp_path)]
    )


def test_first_download_then_incremental_update(monkeypatch, tmp_path, capsys) -> None:
    market = make_market(30)
    fake = FakeBinance(market[:20])

    assert run(monkeypatch, tmp_path, fake) == 0
    store = CandleStore(tmp_path)
    assert len(store.load("BTCUSDT", "4h")) == 20

    fake.candles = market
    fake.requests.clear()
    assert run(monkeypatch, tmp_path, fake) == 0

    assert len(store.load("BTCUSDT", "4h")) == 30
    first_request = fake.requests[0].url.params
    assert int(first_request["startTime"]) == T0 + 20 * H4
    assert "updating after" in capsys.readouterr().out
