from heimdall_strategy import cli
from heimdall_strategy.data.candles import parse_klines
from heimdall_strategy.data.storage import CandleStore
from tests.data.test_binance import make_market


def test_inspect_reports_gap_and_saves_chart(tmp_path, capsys) -> None:
    raw = make_market(20)
    del raw[5:8]  # three missing candles
    CandleStore(tmp_path).append(parse_klines(raw), "BTCUSDT", "4h")

    code = cli.main(["inspect", "--symbols", "BTCUSDT", "--data-dir", str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "17 of 20 expected" in out
    assert "(3 candles lost)" in out
    assert (tmp_path / "reports" / "overview_4h.png").is_file()


def test_inspect_without_data_fails_politely(tmp_path, capsys) -> None:
    code = cli.main(["inspect", "--symbols", "BTCUSDT", "--data-dir", str(tmp_path)])

    assert code == 1
    assert "run `download` first" in capsys.readouterr().out
