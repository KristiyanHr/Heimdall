"""Portfolio accounting tests: every unit of money must be accounted for."""

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from heimdall_strategy.backtest.models import Fill, Side
from heimdall_strategy.backtest.portfolio import Portfolio, PortfolioError

T0 = pd.Timestamp("2024-01-01", tz="UTC")
T1 = pd.Timestamp("2024-01-02", tz="UTC")


def buy(symbol: str, qty: float, price: float, fee: float = 0.0) -> Fill:
    return Fill(symbol, Side.BUY, qty, price, fee, T0, "entry")


def sell(symbol: str, qty: float, price: float, fee: float = 0.0, reason: str = "exit") -> Fill:
    return Fill(symbol, Side.SELL, qty, price, fee, T1, reason)


# ------------------------------------------------------------------- buying


def test_buy_spends_cost_plus_fee() -> None:
    pf = Portfolio(cash=10_000)

    pf.apply(buy("BTCUSDT", 0.1, 50_000, fee=5))

    assert pf.cash == pytest.approx(10_000 - 5_000 - 5)
    assert pf.positions["BTCUSDT"].quantity == 0.1
    assert pf.positions["BTCUSDT"].entry_price == 50_000


def test_cannot_spend_money_it_does_not_have() -> None:
    pf = Portfolio(cash=1_000)

    with pytest.raises(PortfolioError, match="cash"):
        pf.apply(buy("BTCUSDT", 1, 50_000))
    assert pf.cash == 1_000  # nothing changed
    assert not pf.positions


def test_one_position_per_symbol() -> None:
    pf = Portfolio(cash=100_000)
    pf.apply(buy("BTCUSDT", 0.1, 50_000))

    with pytest.raises(PortfolioError, match="already"):
        pf.apply(buy("BTCUSDT", 0.1, 50_000))


def test_holds_several_symbols_at_once() -> None:
    # Portfolio-ready from day one: one cash pot, positions keyed by symbol.
    pf = Portfolio(cash=100_000)

    pf.apply(buy("BTCUSDT", 0.5, 50_000))
    pf.apply(buy("ETHUSDT", 10, 3_000))

    assert set(pf.positions) == {"BTCUSDT", "ETHUSDT"}
    assert pf.cash == pytest.approx(100_000 - 25_000 - 30_000)


# ------------------------------------------------------------------ selling


def test_round_trip_records_a_trade() -> None:
    pf = Portfolio(cash=10_000)
    pf.apply(buy("BTCUSDT", 0.1, 50_000, fee=5))

    pf.apply(sell("BTCUSDT", 0.1, 55_000, fee=5.5, reason="stop"))

    assert not pf.positions
    (trade,) = pf.trades
    assert trade.pnl == pytest.approx(500 - 5 - 5.5)  # price gain minus BOTH fees
    assert trade.fees == pytest.approx(10.5)
    assert trade.return_pct == pytest.approx((500 - 10.5) / (5_000 + 5))
    assert trade.exit_reason == "stop"
    assert pf.cash == pytest.approx(10_000 + 500 - 10.5)


def test_losing_trade() -> None:
    pf = Portfolio(cash=10_000)
    pf.apply(buy("BTCUSDT", 0.1, 50_000))

    pf.apply(sell("BTCUSDT", 0.1, 40_000))

    assert pf.trades[0].pnl == pytest.approx(-1_000)
    assert pf.cash == pytest.approx(9_000)


def test_cannot_sell_what_it_does_not_hold() -> None:
    with pytest.raises(PortfolioError, match="no open position"):
        Portfolio(cash=10_000).apply(sell("BTCUSDT", 0.1, 50_000))


def test_must_sell_the_whole_position() -> None:
    # v1 rule: exits close everything. Partial exits are a deliberate later feature.
    pf = Portfolio(cash=10_000)
    pf.apply(buy("BTCUSDT", 0.1, 50_000))

    with pytest.raises(PortfolioError, match="whole position"):
        pf.apply(sell("BTCUSDT", 0.05, 50_000))


@pytest.mark.parametrize(
    ("qty", "price", "fee"), [(0, 100, 0), (-1, 100, 0), (1, 0, 0), (1, 100, -1)]
)
def test_rejects_nonsense_fills(qty: float, price: float, fee: float) -> None:
    with pytest.raises(ValueError):
        Fill("BTCUSDT", Side.BUY, qty, price, fee, T0, "entry")


# ------------------------------------------------------------------- equity


def test_equity_marks_positions_at_current_prices() -> None:
    pf = Portfolio(cash=10_000)
    pf.apply(buy("BTCUSDT", 0.1, 50_000))

    assert pf.equity({"BTCUSDT": 60_000}) == pytest.approx(5_000 + 6_000)


def test_equity_refuses_to_guess_a_missing_price() -> None:
    pf = Portfolio(cash=10_000)
    pf.apply(buy("BTCUSDT", 0.1, 50_000))

    with pytest.raises(PortfolioError, match="no price"):
        pf.equity({"ETHUSDT": 3_000})


# ---------------------------------------------------- properties (Hypothesis)

money = st.floats(min_value=1.0, max_value=1e6)


@settings(max_examples=300, deadline=None)
@given(price=money, qty=st.floats(0.001, 100.0), fee_rate=st.floats(0.0, 0.01))
def test_round_trip_at_same_price_loses_exactly_the_fees(
    price: float, qty: float, fee_rate: float
) -> None:
    fee = qty * price * fee_rate
    start = qty * price * 1.1 + 2 * fee + 1  # always enough cash
    pf = Portfolio(cash=start)

    pf.apply(buy("BTCUSDT", qty, price, fee))
    pf.apply(sell("BTCUSDT", qty, price, fee))

    assert pf.cash == pytest.approx(start - 2 * fee, rel=1e-12)
    assert pf.trades[0].pnl == pytest.approx(-2 * fee, rel=1e-9, abs=1e-9 * start)


@settings(max_examples=300, deadline=None)
@given(price=money, qty=st.floats(0.001, 100.0), fee_rate=st.floats(0.0, 0.01))
def test_a_fill_changes_equity_only_by_its_fee(price: float, qty: float, fee_rate: float) -> None:
    """Swapping cash for coins at a fair price creates or destroys no value; only fees do."""
    fee = qty * price * fee_rate
    pf = Portfolio(cash=qty * price * 1.1 + fee + 1)
    before = pf.equity({"BTCUSDT": price})

    pf.apply(buy("BTCUSDT", qty, price, fee))

    assert pf.equity({"BTCUSDT": price}) == pytest.approx(before - fee, rel=1e-12)
