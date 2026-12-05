"""Invariants 1-2: yield/price round-trip and price monotone in yield."""

from __future__ import annotations

import datetime as dt

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubi_valuation.pricing import Bond, DayCount, price_from_yield, yield_from_price

DAY_COUNTS = st.sampled_from(list(DayCount))
SLOW = settings(deadline=None, max_examples=80)


@st.composite
def _bond_price_case(draw: st.DrawFn) -> tuple[Bond, dt.date, float]:
    settle = draw(st.dates(min_value=dt.date(2015, 1, 1), max_value=dt.date(2040, 12, 31)))
    tenor = draw(st.integers(min_value=30, max_value=365 * 20))
    freq = draw(st.sampled_from([1, 2, 4, 12]))
    coupon = draw(st.floats(min_value=0.0, max_value=0.2))
    # Clean prices in a solvable band around par.
    price = draw(st.floats(min_value=40.0, max_value=160.0))
    bond = Bond(settle + dt.timedelta(days=tenor), coupon, freq, draw(DAY_COUNTS))
    return bond, settle, price


@pytest.mark.invariant(1)
@SLOW
@given(_bond_price_case())
def test_invariant_01_price_yield_price_round_trip(
    case: tuple[Bond, dt.date, float],
) -> None:
    """price(yield(price)) recovers the input clean price within 1e-9."""
    bond, settle, price = case
    y = yield_from_price(bond, price, settle, clean=True)
    back = price_from_yield(bond, y, settle, clean=True)
    assert abs(back - price) < 1e-9


@pytest.mark.invariant(2)
@SLOW
@given(
    st.dates(min_value=dt.date(2015, 1, 1), max_value=dt.date(2040, 12, 31)),
    st.integers(min_value=60, max_value=365 * 15),
    st.sampled_from([1, 2, 4, 12]),
    st.floats(min_value=0.0, max_value=0.2),
    st.floats(min_value=-0.02, max_value=0.4),
    st.floats(min_value=1e-4, max_value=0.15),
    DAY_COUNTS,
)
def test_invariant_02_price_monotone_decreasing_in_yield(
    settle: dt.date,
    tenor: int,
    freq: int,
    coupon: float,
    y: float,
    bump: float,
    day_count: DayCount,
) -> None:
    bond = Bond(settle + dt.timedelta(days=tenor), coupon, freq, day_count)
    p_lo = price_from_yield(bond, y, settle)
    p_hi = price_from_yield(bond, y + bump, settle)
    assert p_lo > p_hi
