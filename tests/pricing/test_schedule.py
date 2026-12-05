"""Coupon schedules: invariants, month-end and leap-year rules, business-day adjustment."""

from __future__ import annotations

import datetime as dt
import itertools
from typing import cast

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.pricing import reference as ref
from yubi_valuation.pricing import (
    BusinessDayConvention,
    HolidayCalendar,
    InvalidInputError,
    generate_schedule,
)
from yubi_valuation.pricing.schedule import add_months, coupon_grid

FREQ = st.sampled_from([1, 2, 4, 12])
SETTLE = st.dates(min_value=dt.date(2000, 1, 1), max_value=dt.date(2050, 12, 31))
TENOR_DAYS = st.integers(min_value=1, max_value=365 * 30)


def d(text: str) -> dt.date:
    return dt.date.fromisoformat(text)


@given(SETTLE, TENOR_DAYS, FREQ)
def test_schedule_invariants(settle: dt.date, tenor: int, freq: int) -> None:
    maturity = settle + dt.timedelta(days=tenor)
    sched = generate_schedule(maturity, settle, freq)
    dates = sched.accrual_dates
    assert dates[-1] == maturity
    assert all(a < b for a, b in itertools.pairwise(dates))
    assert dates[0] > settle >= sched.previous
    # The previous date and the next one are exactly one coupon period apart (in months).
    months = 12 // freq
    gap = (dates[0].year - sched.previous.year) * 12 + dates[0].month - sched.previous.month
    assert gap == months
    # Number of coupons left is the number of whole periods to maturity, rounded up.
    total = (maturity.year - sched.previous.year) * 12 + maturity.month - sched.previous.month
    assert len(dates) == total // months


@given(SETTLE, TENOR_DAYS, FREQ)
def test_schedule_matches_the_reference(settle: dt.date, tenor: int, freq: int) -> None:
    maturity = settle + dt.timedelta(days=tenor)
    previous, remaining = ref.coupon_dates(maturity, settle, freq)
    sched = generate_schedule(maturity, settle, freq)
    assert sched.previous == previous
    assert list(sched.accrual_dates) == remaining


def test_settlement_on_and_around_a_coupon_date() -> None:
    maturity = d("2030-06-15")
    coupon_date = d("2027-06-15")
    on = generate_schedule(maturity, coupon_date, 1)
    assert on.previous == coupon_date  # the coupon due today belongs to the seller
    assert on.accrual_dates[0] == d("2028-06-15")
    before = generate_schedule(maturity, coupon_date - dt.timedelta(days=1), 1)
    assert before.previous == d("2026-06-15")
    assert before.accrual_dates[0] == coupon_date
    after = generate_schedule(maturity, coupon_date + dt.timedelta(days=1), 1)
    assert after.previous == coupon_date
    assert after.accrual_dates[0] == d("2028-06-15")


def test_leap_day_maturity_uses_the_month_end_rule() -> None:
    sched = generate_schedule(d("2028-02-29"), d("2025-01-10"), 1)
    assert sched.accrual_dates == (
        d("2025-02-28"),
        d("2026-02-28"),
        d("2027-02-28"),
        d("2028-02-29"),
    )
    semi = generate_schedule(d("2028-02-29"), d("2027-01-10"), 2)
    assert semi.accrual_dates == (d("2027-02-28"), d("2027-08-31"), d("2028-02-29"))


def test_month_end_maturities() -> None:
    quarterly = generate_schedule(d("2027-03-31"), d("2026-02-01"), 4)
    assert quarterly.accrual_dates == (
        d("2026-03-31"),
        d("2026-06-30"),
        d("2026-09-30"),
        d("2026-12-31"),
        d("2027-03-31"),
    )
    # A maturity on the 30th is not a month-end rule case: the day is kept, clipped in February.
    thirtieth = generate_schedule(d("2027-04-30"), d("2026-05-01"), 2)
    assert thirtieth.accrual_dates == (d("2026-10-30"), d("2027-04-30"))
    clipped = generate_schedule(d("2027-04-30"), d("2026-12-01"), 12)
    assert clipped.accrual_dates[:3] == (d("2026-12-30"), d("2027-01-30"), d("2027-02-28"))


def test_add_months_rules() -> None:
    assert add_months(d("2024-01-31"), 1, False).item() == d("2024-02-29")
    assert add_months(d("2024-01-31"), 1, True).item() == d("2024-02-29")
    assert add_months(d("2024-01-30"), 1, True).item() == d("2024-02-29")
    assert add_months(d("2023-03-31"), -1, False).item() == d("2023-02-28")
    assert add_months(d("2023-12-15"), 2, False).item() == d("2024-02-15")
    assert add_months(d("2023-01-15"), -13, False).item() == d("2021-12-15")


def test_payment_dates_follow_the_business_day_convention() -> None:
    cal = HolidayCalendar.weekends_only()
    # 2026-08-01 is a Saturday, 2027-01-31 is a Sunday.
    sched = generate_schedule(d("2027-01-31"), d("2026-02-02"), 2, calendar=cal)
    assert sched.accrual_dates == (d("2026-07-31"), d("2027-01-31"))
    # The default is modified following: Sunday 31 Jan cannot roll into February, so it
    # goes back to Friday 29 Jan. The Friday coupon date stays.
    assert sched.payment_dates == (d("2026-07-31"), d("2027-01-29"))
    plain_following = generate_schedule(
        d("2027-01-31"),
        d("2026-02-02"),
        2,
        calendar=cal,
        convention=BusinessDayConvention.FOLLOWING,
    )
    assert plain_following.payment_dates[1] == d("2027-02-01")
    # 2026-10-31 is a Saturday at a month end: modified following goes back to Friday.
    month_end = generate_schedule(
        d("2026-10-31"),
        d("2026-01-02"),
        4,
        calendar=cal,
        convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    assert month_end.payment_dates[-1] == d("2026-10-30")
    following = generate_schedule(
        d("2026-10-31"),
        d("2026-01-02"),
        4,
        calendar=cal,
        convention=BusinessDayConvention.FOLLOWING,
    )
    assert following.payment_dates[-1] == d("2026-11-02")
    # Accrual dates never move.
    assert month_end.accrual_dates == following.accrual_dates


def test_maturity_on_or_before_settlement_is_rejected() -> None:
    with pytest.raises(InvalidInputError, match="is not after settlement date"):
        generate_schedule(d("2026-01-01"), d("2026-01-01"), 2)
    with pytest.raises(InvalidInputError, match="is not after settlement date"):
        generate_schedule(d("2025-12-31"), d("2026-01-01"), 2)


@pytest.mark.parametrize("bad", [0, 3, 5, -1, 2.5, float("nan")])
def test_unsupported_frequency_is_rejected(bad: float) -> None:
    with pytest.raises(InvalidInputError, match="frequency must be one of"):
        coupon_grid(d("2030-01-01"), d("2026-01-01"), bad)


def test_grid_handles_mixed_frequencies_in_one_batch() -> None:
    maturity = np.array(["2030-06-15", "2028-03-31", "2027-12-31"], dtype="datetime64[D]")
    settle = np.datetime64("2026-12-05")
    freq = np.array([1, 4, 12])
    grid = coupon_grid(maturity, settle, freq)
    for row, (m, f) in enumerate(zip(maturity, freq, strict=True)):
        previous, remaining = ref.coupon_dates(
            cast(dt.date, m.item()), cast(dt.date, settle.item()), int(f)
        )
        assert grid.previous[row].item() == previous
        n = int(grid.count[row])
        assert [x.item() for x in grid.dates[row, :n]] == remaining
        assert grid.valid[row].sum() == n
