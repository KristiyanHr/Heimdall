"""The `backtest` command, end to end, on candles stored in a throwaway folder."""

import numpy as np
import pandas as pd

from heimdall_strategy import cli
from heimdall_strategy.data.storage import CandleStore


def store_fake_history(root, n: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    close = 4_000 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n)))
    open_ = np.r_[close[0], close[:-1]]
    df = pd.DataFrame(
        {
            "open_time": pd.date_range("2017-08-17 04:00", periods=n, freq="4h", tz="UTC"),
            "open": open_,
            "high": np.maximum(open_, close) * 1.004,
            "low": np.minimum(open_, close) * 0.996,
            "close": close,
            "volume": 1.0,
            "trades": 1,
        }
    )
    CandleStore(root).append(df, "BTCUSDT", "4h")
    return df


def test_backtest_prints_a_comparison_and_saves_reports(tmp_path, capsys) -> None:
    store_fake_history(tmp_path)

    code = cli.main(
        ["backtest", "--symbol", "btcusdt", "--start", "2018-01-01", "--data-dir", str(tmp_path)]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "Buy & hold" in out
    assert "EMA regime (200)" in out
    assert "Max drawdown" in out
    reports = tmp_path / "reports"
    assert (reports / "backtest_BTCUSDT_4h.png").is_file()
    trades = pd.read_csv(reports / "backtest_BTCUSDT_4h_trades.csv")
    assert {"strategy", "entry_time", "exit_time", "pnl", "exit_reason"} <= set(trades.columns)


def test_backtest_starts_at_the_start_date(tmp_path, capsys) -> None:
    store_fake_history(tmp_path)

    cli.main(
        ["backtest", "--symbol", "BTCUSDT", "--start", "2018-01-01", "--data-dir", str(tmp_path)]
    )

    out = capsys.readouterr().out
    assert "2018-01-01" in out  # the period line shows where trading began


def test_backtest_without_data_fails_politely(tmp_path, capsys) -> None:
    code = cli.main(["backtest", "--symbol", "BTCUSDT", "--data-dir", str(tmp_path)])

    assert code == 1
    assert "run `download` first" in capsys.readouterr().out


def test_backtest_refuses_a_start_with_too_little_warm_up(tmp_path, capsys) -> None:
    # EMA(200) needs 200 candles BEFORE the start date, or its first signals are junk.
    store_fake_history(tmp_path)

    code = cli.main(
        ["backtest", "--symbol", "BTCUSDT", "--start", "2017-08-20", "--data-dir", str(tmp_path)]
    )

    assert code == 1
    assert "warm-up" in capsys.readouterr().out


# ------------------------------------------------------------------ ablate


def test_ablate_compares_every_variant_and_saves_reports(tmp_path, capsys) -> None:
    store_fake_history(tmp_path)

    code = cli.main(["ablate", "--symbol", "BTCUSDT", "--data-dir", str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    for variant in ("Full", "No trend filter", "No breakout", "No trend exit", "Fixed stop"):
        assert variant in out
    reports = tmp_path / "reports"
    assert (reports / "ablate_BTCUSDT_4h.png").is_file()
    trades = pd.read_csv(reports / "ablate_BTCUSDT_4h_trades.csv")
    assert set(trades["strategy"]) <= set(cli.ablation_lineup())


def test_ablation_lineup_removes_exactly_one_layer_per_variant() -> None:
    lineup = cli.ablation_lineup()
    full = lineup["Full"][0]
    layers = ("trend_filter", "breakout", "trend_exit", "trailing_stop")

    assert all(getattr(full, layer) for layer in layers)
    for name, (strategy, _) in lineup.items():
        if name == "Full":
            continue
        off = [layer for layer in layers if not getattr(strategy, layer)]
        assert len(off) == 1, (name, off)
