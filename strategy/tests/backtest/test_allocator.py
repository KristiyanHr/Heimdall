"""Allocator tests: how much to buy, and when to refuse."""

import math

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from heimdall_strategy.backtest.allocator import (
    AllInAllocator,
    RiskAllocator,
    RiskRules,
    affordable_quantity,
)
from heimdall_strategy.backtest.broker import Costs

NO_COSTS = Costs(fee_rate=0.0, slippage=0.0)
COSTS = Costs(fee_rate=0.001, slippage=0.0005)


def allocator(costs: Costs = NO_COSTS, **rules: float) -> RiskAllocator:
    return RiskAllocator(RiskRules(**rules), costs)


# ------------------------------------------------------------------- sizing


def test_risks_one_percent_of_equity() -> None:
    # Equity 10,000 -> risk 100. Stop 10 below entry -> 10 units.
    # If the stop is hit, 10 units x 10 = exactly 100 lost.
    sizing = allocator().size(entry_price=100, stop=90, equity=10_000, cash=10_000)

    assert sizing.quantity == pytest.approx(10)
    assert sizing.refused is None


def test_wider_stop_means_smaller_position() -> None:
    a = allocator()
    tight = a.size(entry_price=100, stop=95, equity=10_000, cash=10_000)
    wide = a.size(entry_price=100, stop=80, equity=10_000, cash=10_000)

    assert tight.quantity == pytest.approx(20)
    assert wide.quantity == pytest.approx(5)


def test_very_tight_stop_is_capped_by_cash() -> None:
    # Risk maths says 1,000 units (100,000 worth) but only 10,000 cash exists.
    sizing = allocator(COSTS).size(entry_price=100, stop=99.9, equity=10_000, cash=10_000)

    assert sizing.quantity == pytest.approx(affordable_quantity(10_000, 100, COSTS))
    assert sizing.quantity * 100 < 10_000
    assert "cash" in sizing.note


def test_position_cap_limits_size() -> None:
    sizing = allocator(max_position_fraction=0.5).size(
        entry_price=100, stop=99.9, equity=10_000, cash=10_000
    )

    assert sizing.quantity == pytest.approx(50)  # 50% of equity / price
    assert "position cap" in sizing.note


def test_affordable_quantity_covers_slippage_and_fee() -> None:
    qty = affordable_quantity(cash=10_000, price=100, costs=COSTS)
    cost = qty * 100 * 1.0005 * (1 + 0.001)

    assert cost == pytest.approx(10_000)


# ---------------------------------------------------------------- refusals


def test_refuses_when_stop_equals_entry() -> None:
    # The ATR = 0 trap: zero stop distance would mean infinite size.
    sizing = allocator().size(entry_price=100, stop=100, equity=10_000, cash=10_000)

    assert sizing.quantity is None
    assert "stop distance" in sizing.refused


def test_refuses_when_stop_is_above_entry() -> None:
    sizing = allocator().size(entry_price=100, stop=105, equity=10_000, cash=10_000)

    assert sizing.quantity is None
    assert "stop distance" in sizing.refused


@pytest.mark.parametrize("stop", [None, math.nan, math.inf, -5.0, 0.0])
def test_refuses_a_missing_or_nonsense_stop(stop: float | None) -> None:
    sizing = allocator().size(entry_price=100, stop=stop, equity=10_000, cash=10_000)

    assert sizing.quantity is None


@pytest.mark.parametrize(
    ("entry", "equity", "cash"), [(0, 10_000, 10_000), (math.nan, 10_000, 10_000), (100, 0, 0)]
)
def test_refuses_nonsense_inputs(entry: float, equity: float, cash: float) -> None:
    assert allocator().size(entry_price=entry, stop=90, equity=equity, cash=cash).quantity is None


def test_refuses_orders_below_the_exchange_minimum() -> None:
    # Tiny account: 1% of 100 = 1 at risk, giving a 5-unit order worth... 5 USDT.
    sizing = allocator(min_order_value=10).size(entry_price=1, stop=0.8, equity=100, cash=100)

    assert sizing.quantity is None
    assert "minimum" in sizing.refused


def test_refuses_when_no_cash_is_left() -> None:
    sizing = allocator().size(entry_price=100, stop=90, equity=10_000, cash=0)

    assert sizing.quantity is None


# -------------------------------------------------------------------- rules


@pytest.mark.parametrize("risk", [0.0, -0.01, 0.2, math.nan])
def test_rejects_reckless_or_nonsense_risk(risk: float) -> None:
    with pytest.raises(ValueError, match="risk_per_trade"):
        RiskRules(risk_per_trade=risk)


@pytest.mark.parametrize("cap", [0.0, 1.5])
def test_rejects_leverage_or_empty_cap(cap: float) -> None:
    with pytest.raises(ValueError, match="max_position_fraction"):
        RiskRules(max_position_fraction=cap)


# ---------------------------------------------------- properties (Hypothesis)

prices = st.floats(0.01, 1e6)
fractions = st.floats(0.001, 0.999)
cost_models = st.builds(Costs, fee_rate=st.floats(0.0, 0.01), slippage=st.floats(0.0, 0.01))


@settings(max_examples=500, deadline=None)
@given(
    entry=prices,
    stop_frac=fractions,
    equity=st.floats(10.0, 1e7),
    cash_frac=st.floats(0.0, 1.0),
    costs=cost_models,
)
def test_never_spends_more_than_the_cash_available(
    entry: float, stop_frac: float, equity: float, cash_frac: float, costs: Costs
) -> None:
    cash = equity * cash_frac
    sizing = RiskAllocator(RiskRules(), costs).size(entry, entry * stop_frac, equity, cash)

    if sizing.quantity is not None:
        worst_cost = sizing.quantity * entry * (1 + costs.slippage) * (1 + costs.fee_rate)
        assert worst_cost <= cash * (1 + 1e-12)


@settings(max_examples=500, deadline=None)
@given(entry=prices, stop_frac=fractions, equity=st.floats(10.0, 1e7))
def test_a_clean_stop_loses_at_most_the_risk_budget(
    entry: float, stop_frac: float, equity: float
) -> None:
    """Without gaps or costs, hitting the stop costs at most 1% of equity. Never more."""
    stop = entry * stop_frac
    sizing = allocator().size(entry, stop, equity, cash=equity)

    if sizing.quantity is not None:
        loss = sizing.quantity * (entry - stop)
        assert loss <= 0.01 * equity * (1 + 1e-9)


@settings(max_examples=500, deadline=None)
@given(
    entry=prices,
    stop=st.one_of(st.none(), st.floats(allow_nan=True, allow_infinity=True)),
    equity=st.floats(allow_nan=True, allow_infinity=True),
    cash=st.floats(allow_nan=True, allow_infinity=True),
)
def test_output_is_always_a_clean_number_or_a_refusal(
    entry: float, stop: float | None, equity: float, cash: float
) -> None:
    """Whatever garbage goes in, what comes out is safe to send to an exchange."""
    sizing = allocator().size(entry, stop, equity, cash)

    if sizing.quantity is None:
        assert sizing.refused
    else:
        assert math.isfinite(sizing.quantity)
        assert sizing.quantity > 0


@settings(max_examples=300, deadline=None)
@given(entry=prices, stop_frac=fractions, equity=st.floats(1e3, 1e7))
def test_wider_stops_never_increase_size(entry: float, stop_frac: float, equity: float) -> None:
    a = allocator()
    near = a.size(entry, entry * stop_frac, equity, cash=equity)
    far = a.size(entry, entry * stop_frac * 0.9, equity, cash=equity)
    assume(near.quantity is not None and far.quantity is not None)

    assert far.quantity <= near.quantity * (1 + 1e-12)


# -------------------------------------------------------- all-in (baselines)


def test_all_in_spends_all_cash_after_costs() -> None:
    sizing = AllInAllocator(RiskRules(), COSTS).size(100, None, equity=10_000, cash=10_000)

    assert sizing.quantity == pytest.approx(affordable_quantity(10_000, 100, COSTS))
    assert "all in" in sizing.note


def test_all_in_needs_no_stop_but_respects_the_position_cap() -> None:
    sizing = AllInAllocator(RiskRules(max_position_fraction=0.5), NO_COSTS).size(
        100, None, equity=10_000, cash=10_000
    )

    assert sizing.quantity == pytest.approx(50)


def test_all_in_refuses_below_the_minimum() -> None:
    sizing = AllInAllocator(RiskRules(min_order_value=10), NO_COSTS).size(
        100, None, equity=5, cash=5
    )

    assert sizing.quantity is None
    assert "minimum" in sizing.refused


@settings(max_examples=300, deadline=None)
@given(
    entry=prices,
    equity=st.floats(allow_nan=True, allow_infinity=True),
    cash=st.floats(allow_nan=True, allow_infinity=True),
)
def test_all_in_output_is_always_clean(entry: float, equity: float, cash: float) -> None:
    sizing = AllInAllocator(RiskRules(), COSTS).size(entry, None, equity, cash)

    if sizing.quantity is None:
        assert sizing.refused
    else:
        assert math.isfinite(sizing.quantity)
        assert sizing.quantity > 0
        assert sizing.quantity * entry * 1.0005 * 1.001 <= cash * (1 + 1e-12)
