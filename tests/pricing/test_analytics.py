"""Price, yield, accrued interest and risk measures: invariants, closed forms, textbook values."""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.pricing import reference as ref
from yubi_valuation.pricing import (
    Bond,
    BusinessDayConvention,
    Compounding,
    DayCount,
    HolidayCalendar,
    InvalidInputError,
    SolverError,
    TimeBasis,
    YieldConvention,
    accrued_interest,
    clean_from_dirty,
    convexity,
    dirty_from_clean,
    dv01,
    macaulay_duration,
    modified_duration,
    price_from_yield,
    price_from_yield_batch,
    risk_measures,
    round_half_up,
    yield_from_price,
    yield_from_price_batch,
)

XIRR = YieldConvention()  # the library default: effective annual, ACT/365F year fractions
STREET = YieldConvention(Compounding.PERIODIC, TimeBasis.PERIOD)
ANNUAL_PERIOD = YieldConvention(Compounding.ANNUAL, TimeBasis.PERIOD)
MIXED = YieldConvention(Compounding.PERIODIC, TimeBasis.DAY_COUNT, DayCount.THIRTY_360_US)
SIMPLE_TAIL = YieldConvention(Compounding.ANNUAL, TimeBasis.DAY_COUNT, simple_last_period=True)
CONVENTIONS = [XIRR, STREET, ANNUAL_PERIOD, MIXED, SIMPLE_TAIL]
CONVENTION = st.sampled_from(CONVENTIONS)
DAY_COUNTS = st.sampled_from(list(DayCount))


def d(text: str) -> dt.date:
    return dt.date.fromisoformat(text)


@st.composite
def bond_cases(
    draw: st.DrawFn, min_tenor: int = 20, max_tenor: int = 365 * 30
) -> tuple[Bond, dt.date, float]:
    """A random bond, a settlement date and a yield, all valid."""
    settle = draw(st.dates(min_value=dt.date(2012, 1, 1), max_value=dt.date(2045, 12, 31)))
    tenor = draw(st.integers(min_value=min_tenor, max_value=max_tenor))
    freq = draw(st.sampled_from([1, 2, 4, 12]))
    coupon = draw(st.floats(min_value=0.0, max_value=0.25))
    day_count = draw(DAY_COUNTS)
    y = draw(st.floats(min_value=-0.03, max_value=0.6))
    bond = Bond(settle + dt.timedelta(days=tenor), coupon, freq, day_count)
    return bond, settle, y


SLOW = settings(deadline=None, max_examples=150)


@SLOW
@given(bond_cases(), CONVENTION, st.booleans())
def test_round_trip_yield_to_price_to_yield(
    case: tuple[Bond, dt.date, float], convention: YieldConvention, clean: bool
) -> None:
    bond, settle, y = case
    price = price_from_yield(bond, y, settle, convention=convention, clean=clean)
    back = yield_from_price(bond, price, settle, convention=convention, clean=clean)
    assert abs(back - y) < 1e-9


@SLOW
@given(bond_cases(), CONVENTION, st.floats(min_value=1e-6, max_value=0.2))
def test_price_strictly_decreases_as_yield_rises(
    case: tuple[Bond, dt.date, float], convention: YieldConvention, bump: float
) -> None:
    bond, settle, y = case
    low = price_from_yield(bond, y, settle, convention=convention)
    high = price_from_yield(bond, y + bump, settle, convention=convention)
    assert low > high


@SLOW
@given(bond_cases(), st.sampled_from([STREET, ANNUAL_PERIOD]), st.data())
def test_price_is_par_when_yield_equals_coupon_on_a_coupon_date(
    case: tuple[Bond, dt.date, float], convention: YieldConvention, data: st.DataObject
) -> None:
    bond, settle, _ = case
    # Periodic compounding at the coupon frequency (or annual with annual coupons) and
    # coupon-period time give exactly par on a coupon date.
    if convention is ANNUAL_PERIOD:
        bond = Bond(bond.maturity, bond.coupon, 1, bond.day_count)
    previous, remaining = ref.coupon_dates(bond.maturity, settle, bond.frequency)
    dates = [previous, *remaining[:-1]]  # every coupon date strictly before maturity
    on_coupon = data.draw(st.sampled_from(dates))
    price = price_from_yield(bond, bond.coupon, on_coupon, convention=convention)
    assert price == pytest.approx(100.0, abs=1e-9)
    assert accrued_interest(bond, on_coupon) == 0.0
    above = price_from_yield(bond, bond.coupon + 0.01, on_coupon, convention=convention)
    below = price_from_yield(bond, max(bond.coupon - 0.01, -0.5), on_coupon, convention=convention)
    assert above < 100.0 < below or bond.coupon == 0.0


@SLOW
@given(bond_cases())
def test_default_pricing_matches_the_naive_reference(case: tuple[Bond, dt.date, float]) -> None:
    bond, settle, y = case
    accrual = {DayCount.THIRTY_360_US: "30/360US", DayCount.ACT_365F: "ACT/365F"}.get(
        bond.day_count
    )
    if accrual is None:
        return
    clean, dirty, accrued = ref.xirr_clean_price(
        bond.maturity, settle, bond.coupon, bond.frequency, y, accrual=accrual
    )
    assert price_from_yield(bond, y, settle, convention=XIRR) == pytest.approx(clean, rel=1e-12)
    assert price_from_yield(bond, y, settle, convention=XIRR, clean=False) == pytest.approx(
        dirty, rel=1e-12
    )
    assert accrued_interest(bond, settle) == pytest.approx(accrued, abs=1e-12)


@SLOW
@given(bond_cases())
def test_street_convention_matches_the_naive_reference(case: tuple[Bond, dt.date, float]) -> None:
    convention = STREET
    bond, settle, y = case
    bond = Bond(bond.maturity, bond.coupon, bond.frequency, DayCount.THIRTY_360_US)
    expected = ref.periodic_dirty_price(bond.maturity, settle, bond.coupon, bond.frequency, y)
    got = price_from_yield(bond, y, settle, convention=convention, clean=False)
    assert got == pytest.approx(expected, rel=1e-12)


@SLOW
@given(bond_cases(), st.floats(min_value=-0.03, max_value=0.5))
def test_zero_coupon_closed_forms(case: tuple[Bond, dt.date, float], y: float) -> None:
    bond, settle, _ = case
    zero = Bond(bond.maturity, 0.0, bond.frequency, bond.day_count)
    days = (zero.maturity - settle).days
    # XIRR style: 100 / (1 + y)^(days / 365).
    price = price_from_yield(zero, y, settle, convention=XIRR)
    assert price == pytest.approx(100.0 / (1.0 + y) ** (days / 365.0), rel=1e-12)
    assert accrued_interest(zero, settle) == 0.0
    # Street style on a coupon date: 100 / (1 + y/f)^n for n whole periods.
    previous, remaining = ref.coupon_dates(zero.maturity, settle, zero.frequency)
    n = len(remaining)
    street = price_from_yield(zero, y, previous, convention=STREET)
    assert street == pytest.approx(100.0 / (1.0 + y / zero.frequency) ** n, rel=1e-12)
    # A zero's Macaulay duration is its time to maturity, and its modified duration is
    # that over (1 + y); convexity of an annually compounded zero is t (t + 1) / (1 + y)^2.
    t = days / 365.0
    risk = risk_measures(zero, y, settle, convention=XIRR)
    assert risk.macaulay[0] == pytest.approx(t, rel=1e-12)
    assert risk.modified[0] == pytest.approx(t / (1.0 + y), rel=1e-12)
    assert risk.convexity[0] == pytest.approx(t * (t + 1.0) / (1.0 + y) ** 2, rel=1e-12)


@SLOW
@given(
    st.dates(min_value=dt.date(2015, 1, 1), max_value=dt.date(2040, 12, 31)),
    st.integers(min_value=1, max_value=180),
    st.sampled_from([2, 4, 12]),
    st.floats(min_value=0.0, max_value=0.2),
    st.floats(min_value=-0.02, max_value=0.4),
)
def test_single_cash_flow_closed_form(
    settle: dt.date, days: int, freq: int, coupon: float, y: float
) -> None:
    # With one coupon left, the dirty price is a single discounted amount (principal plus
    # the final coupon): 105-ish / (1 + y)^(t), or / (1 + y t) with simple interest.
    maturity = settle + dt.timedelta(days=days)
    bond = Bond(maturity, coupon, freq, DayCount.ACT_365F)
    _, remaining = ref.coupon_dates(maturity, settle, freq)
    if len(remaining) != 1:
        return
    cash = 100.0 + 100.0 * coupon / freq
    t = days / 365.0
    assert price_from_yield(bond, y, settle, convention=XIRR, clean=False) == pytest.approx(
        cash / (1.0 + y) ** t, rel=1e-12
    )
    assert price_from_yield(bond, y, settle, convention=SIMPLE_TAIL, clean=False) == pytest.approx(
        cash / (1.0 + y * t), rel=1e-12
    )
    price = price_from_yield(bond, y, settle, convention=SIMPLE_TAIL, clean=False)
    assert yield_from_price(
        bond, price, settle, convention=SIMPLE_TAIL, clean=False
    ) == pytest.approx(y, abs=1e-9)


# --- textbook worked examples ------------------------------------------------------------


def test_fabozzi_twenty_year_eight_percent_bond_at_nine_percent() -> None:
    # F. J. Fabozzi, "Bond Markets, Analysis and Strategies": an 8% coupon, 20-year bond with
    # semi-annual coupons priced to yield 9% (bond-equivalent) is 90.7992 per 100.
    bond = Bond(d("2046-01-15"), 0.08, 2)
    price = price_from_yield(bond, 0.09, d("2026-01-15"), convention=STREET)
    assert price == pytest.approx(90.7992, abs=5e-5)
    # Same bond at 7% is the textbook premium: 110.6775 (annuity formula, checked below).
    n, i = 40, 0.07 / 2
    annuity = 4.0 * (1 - (1 + i) ** -n) / i + 100.0 * (1 + i) ** -n
    assert price_from_yield(bond, 0.07, d("2026-01-15"), convention=STREET) == pytest.approx(
        annuity, rel=1e-12
    )


def test_fabozzi_twenty_year_ten_percent_bond_at_eight_percent() -> None:
    # Fabozzi: a 10% coupon, 20-year semi-annual bond at an 8% yield prices at 119.7928.
    bond = Bond(d("2046-01-15"), 0.10, 2)
    price = price_from_yield(bond, 0.08, d("2026-01-15"), convention=STREET)
    assert price == pytest.approx(119.7928, abs=5e-5)


def test_ten_year_zero_coupon_at_five_percent_semi_annual() -> None:
    # Closed form 100 / 1.025^20 = 61.0271, the standard zero-coupon pricing example
    # (Fabozzi, "Fixed Income Mathematics").
    bond = Bond(d("2036-01-15"), 0.0, 2)
    price = price_from_yield(bond, 0.05, d("2026-01-15"), convention=STREET)
    assert price == pytest.approx(61.0271, abs=5e-5)


def test_macaulay_duration_of_a_par_bond_matches_the_annuity_formula() -> None:
    # For a par bond with annual coupons, D = (1 + y)/y * (1 - (1 + y)^-n) (Fabozzi).
    y, n = 0.05, 3
    bond = Bond(d("2029-03-31"), y, 1)
    settle = d("2026-03-31")
    duration = macaulay_duration(bond, y, settle, convention=ANNUAL_PERIOD)
    assert duration == pytest.approx((1 + y) / y * (1 - (1 + y) ** -n), rel=1e-12)
    assert price_from_yield(bond, y, settle, convention=ANNUAL_PERIOD) == pytest.approx(100.0)


def test_accrued_interest_arithmetic_for_a_semi_annual_bond() -> None:
    # 8% semi-annual, last coupon 15 Jan, settled 27 Mar: 72 days on 30/360, so
    # AI = 100 * 0.08 * 72 / 360 = 1.60 (the standard accrued-interest calculation).
    bond = Bond(d("2031-01-15"), 0.08, 2, DayCount.THIRTY_360_US)
    assert accrued_interest(bond, d("2026-03-27")) == pytest.approx(1.6, abs=1e-12)
    actual = Bond(d("2031-01-15"), 0.08, 2, DayCount.ACT_365F)
    assert accrued_interest(actual, d("2026-03-27")) == pytest.approx(
        100 * 0.08 * (d("2026-03-27") - d("2026-01-15")).days / 365, abs=1e-12
    )


# --- settlement around coupon dates, leap years, month ends --------------------------------


def test_dirty_price_drops_by_about_one_coupon_when_settlement_crosses_a_coupon_date() -> None:
    bond = Bond(d("2031-06-15"), 0.09, 2, DayCount.THIRTY_360_US)
    coupon_date = d("2026-12-15")
    before = price_from_yield(bond, 0.08, coupon_date - dt.timedelta(days=1), clean=False)
    on = price_from_yield(bond, 0.08, coupon_date, clean=False)
    # The coupon (4.5) leaves the dirty price; the rest rolls forward one day (~0.02).
    assert before - on == pytest.approx(4.5, abs=0.1)
    # The clean price has no such cliff: accrued interest absorbs the coupon.
    clean_before = price_from_yield(bond, 0.08, coupon_date - dt.timedelta(days=1))
    clean_on = price_from_yield(bond, 0.08, coupon_date)
    assert abs(clean_before - clean_on) < 0.05


def test_clean_price_is_continuous_day_by_day_across_a_coupon_date() -> None:
    bond = Bond(d("2031-06-15"), 0.09, 2, DayCount.ACT_365F)
    settles = [d("2026-12-10") + dt.timedelta(days=k) for k in range(12)]
    prices = [price_from_yield(bond, 0.08, s) for s in settles]
    steps = np.abs(np.diff(prices))
    assert steps.max() < 0.05


def test_leap_year_accrual_depends_on_the_day_count() -> None:
    # Not a month-end maturity, so coupons fall on 26 Feb. From 2024-02-26 to 2024-03-01
    # there are 4 actual days (the leap day 29 Feb is one of them) but 5 days on 30/360 US.
    bond_act = Bond(d("2027-02-26"), 0.073, 1, DayCount.ACT_365F)
    bond_30 = Bond(d("2027-02-26"), 0.073, 1, DayCount.THIRTY_360_US)
    settle = d("2024-03-01")
    assert accrued_interest(bond_act, settle) == pytest.approx(100 * 0.073 * 4 / 365, abs=1e-12)
    assert accrued_interest(bond_30, settle) == pytest.approx(100 * 0.073 * 5 / 360, abs=1e-12)
    # ACT/ACT ISDA accrues days inside a leap year at 1/366.
    isda = Bond(d("2027-02-26"), 0.073, 1, DayCount.ACT_ACT_ISDA)
    assert accrued_interest(isda, settle) == pytest.approx(100 * 0.073 * 4 / 366, abs=1e-12)


def test_month_end_maturity_accrues_from_the_month_end_coupon_date() -> None:
    bond = Bond(d("2027-02-28"), 0.08, 2, DayCount.THIRTY_360_US)
    # Coupon dates 2026-08-31 and 2027-02-28 (month-end rule): nothing accrued on 31 Aug.
    assert accrued_interest(bond, d("2026-08-31")) == 0.0
    # 31 Aug -> 30 Nov is 90 days on 30/360 US.
    assert accrued_interest(bond, d("2026-11-30")) == pytest.approx(
        100 * 0.08 * 90 / 360, abs=1e-12
    )
    leap = Bond(d("2028-02-29"), 0.08, 1, DayCount.ACT_365F)
    assert accrued_interest(leap, d("2027-02-28")) == 0.0
    assert accrued_interest(leap, d("2027-03-01")) == pytest.approx(100 * 0.08 * 1 / 365, abs=1e-12)


@SLOW
@given(bond_cases(), CONVENTION)
def test_accrued_interest_is_within_a_coupon_and_links_clean_and_dirty(
    case: tuple[Bond, dt.date, float], convention: YieldConvention
) -> None:
    bond, settle, y = case
    ai = accrued_interest(bond, settle)
    assert 0.0 <= ai <= 100.0 * bond.coupon / bond.frequency * 1.02 + 1e-12
    clean = price_from_yield(bond, y, settle, convention=convention)
    dirty = price_from_yield(bond, y, settle, convention=convention, clean=False)
    assert dirty - clean == pytest.approx(ai, abs=1e-9)
    assert dirty_from_clean(bond, clean, settle) == pytest.approx(dirty, abs=1e-9)
    assert clean_from_dirty(bond, dirty, settle) == pytest.approx(clean, abs=1e-9)


# --- risk measures ------------------------------------------------------------------------


@SLOW
@given(bond_cases(max_tenor=365 * 10), CONVENTION)
def test_risk_measures_match_finite_differences(
    case: tuple[Bond, dt.date, float], convention: YieldConvention
) -> None:
    bond, settle, y = case
    y = max(y, -0.02)

    def dirty(rate: float) -> float:
        return price_from_yield(bond, rate, settle, convention=convention, clean=False)

    p0 = dirty(y)
    h = 1e-4
    first = (dirty(y + h) - dirty(y - h)) / (2 * h)
    second = (dirty(y + h) - 2 * p0 + dirty(y - h)) / h**2
    risk = risk_measures(bond, y, settle, convention=convention)
    assert risk.dirty[0] == pytest.approx(p0, rel=1e-12)
    assert risk.modified[0] == pytest.approx(-first / p0, rel=1e-5, abs=1e-8)
    assert risk.convexity[0] == pytest.approx(second / p0, rel=2e-4, abs=1e-6)
    one_bp = (dirty(y - 1e-4) - dirty(y + 1e-4)) / 2.0
    assert dv01(bond, y, settle, convention=convention) == pytest.approx(
        one_bp, rel=1e-6, abs=1e-10
    )
    assert risk.dv01[0] >= 0.0


@SLOW
@given(bond_cases())
def test_modified_duration_is_macaulay_over_one_plus_periodic_yield(
    case: tuple[Bond, dt.date, float],
) -> None:
    bond, settle, y = case
    mac = macaulay_duration(bond, y, settle, convention=STREET)
    mod = modified_duration(bond, y, settle, convention=STREET)
    assert mod == pytest.approx(mac / (1.0 + y / bond.frequency), rel=1e-12)
    mac_a = macaulay_duration(bond, y, settle, convention=XIRR)
    mod_a = modified_duration(bond, y, settle, convention=XIRR)
    assert mod_a == pytest.approx(mac_a / (1.0 + y), rel=1e-12)
    assert 0.0 < mac <= (bond.maturity - settle).days / 365.0 * 1.01 + 0.01
    assert convexity(bond, y, settle, convention=XIRR) > 0.0


# --- batch versions -----------------------------------------------------------------------


def _random_batch(n: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    settle = np.datetime64("2026-12-05") + rng.integers(-300, 300, n).astype("timedelta64[D]")
    maturity = settle + rng.integers(15, 365 * 20, n).astype("timedelta64[D]")
    return {
        "settle": settle,
        "maturity": maturity,
        "coupon": rng.uniform(0.0, 0.2, n),
        "freq": rng.choice([1, 2, 4, 12], n),
        "yields": rng.uniform(-0.01, 0.4, n),
    }


def test_batch_equals_scalar_and_the_naive_reference() -> None:
    b = _random_batch(300, seed=11)
    prices = price_from_yield_batch(
        b["maturity"], b["settle"], b["coupon"], b["yields"], b["freq"], day_count=DayCount.ACT_365F
    )
    assert prices.shape == (300,)
    for i in range(0, 300, 7):
        bond = Bond(b["maturity"][i].item(), float(b["coupon"][i]), int(b["freq"][i]))
        scalar = price_from_yield(bond, float(b["yields"][i]), b["settle"][i].item())
        assert prices[i] == pytest.approx(scalar, rel=1e-13)  # same maths, different summation
        clean, _, _ = ref.xirr_clean_price(
            bond.maturity, b["settle"][i].item(), bond.coupon, bond.frequency, float(b["yields"][i])
        )
        assert prices[i] == pytest.approx(clean, rel=1e-12)


def test_batch_round_trip_and_mixed_frequencies() -> None:
    b = _random_batch(500, seed=5)
    prices = price_from_yield_batch(b["maturity"], b["settle"], b["coupon"], b["yields"], b["freq"])
    back = yield_from_price_batch(b["maturity"], b["settle"], b["coupon"], prices, b["freq"])
    np.testing.assert_allclose(back, b["yields"], atol=1e-9)


def test_batch_broadcasts_a_scalar_against_arrays() -> None:
    maturity = np.array(["2030-06-15", "2031-06-15", "2032-06-15"], dtype="datetime64[D]")
    prices = price_from_yield_batch(maturity, "2026-12-05", 0.08, 0.08, 1)
    assert prices.shape == (3,)
    for m, price in zip(maturity, prices, strict=True):
        scalar = price_from_yield(Bond(m.item(), 0.08, 1), 0.08, d("2026-12-05"))
        assert price == pytest.approx(scalar, rel=1e-13)


def test_yield_solver_flags_unsolvable_rows_instead_of_failing_the_batch() -> None:
    maturity = np.array(["2030-06-15", "2026-12-06"], dtype="datetime64[D]")
    coupon = np.array([0.08, 0.0])
    price = np.array([97.0, 1e6])  # no yield above -100% prices a 1-day zero at 1,000,000
    out = yield_from_price_batch(maturity, "2026-12-05", coupon, price, 1, on_fail="nan")
    assert np.isfinite(out[0]) and math.isnan(out[1])
    with pytest.raises(SolverError, match=r"no yield reproduces price 1000000\.0 for row 1"):
        yield_from_price_batch(maturity, "2026-12-05", coupon, price, 1)


def test_rounding_to_the_market_quote_precision() -> None:
    bond = Bond(d("2030-06-15"), 0.0875, 1)
    settle = d("2026-12-05")
    exact = price_from_yield(bond, 0.0933, settle)
    quoted = price_from_yield(bond, 0.0933, settle, round_places=4)
    assert quoted == round_half_up(exact, 4)
    # Recovering the yield from the 4-decimal price is off by at most the price quantum
    # divided by the price sensitivity (DV01 per unit yield).
    recovered = yield_from_price(bond, quoted, settle)
    sensitivity = dv01(bond, 0.0933, settle) * 1e4
    assert abs(recovered - 0.0933) <= 0.5e-4 / sensitivity * 1.001


def test_payment_date_adjustment_reaches_the_pricer() -> None:
    saturday = d("2026-10-31")
    plain = Bond(saturday, 0.08, 1)
    adjusted = Bond(
        saturday,
        0.08,
        1,
        calendar=HolidayCalendar.weekends_only(),
        business_day=BusinessDayConvention.FOLLOWING,
    )
    settle = d("2026-01-02")
    # Paid on Monday 2 Nov instead of Saturday 31 Oct: two days later, so worth less.
    assert price_from_yield(adjusted, 0.07, settle) < price_from_yield(plain, 0.07, settle)


# --- invalid input -------------------------------------------------------------------------


@pytest.mark.parametrize("maturity", [d("2026-12-05"), d("2026-12-04"), d("2020-01-01")])
def test_maturity_not_after_settlement_raises(maturity: dt.date) -> None:
    bond = Bond(maturity, 0.08, 2)
    settle = d("2026-12-05")
    with pytest.raises(InvalidInputError, match="is not after settlement date"):
        price_from_yield(bond, 0.08, settle)
    with pytest.raises(InvalidInputError, match="is not after settlement date"):
        yield_from_price(bond, 99.0, settle)
    with pytest.raises(InvalidInputError, match="is not after settlement date"):
        accrued_interest(bond, settle)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_yield_raises(bad: float) -> None:
    with pytest.raises(InvalidInputError, match="yield contains NaN or infinity"):
        price_from_yield(Bond(d("2030-01-01"), 0.08, 2), bad, d("2026-12-05"))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -5.0])
def test_bad_price_raises(bad: float) -> None:
    with pytest.raises(InvalidInputError, match="price must be positive and finite"):
        yield_from_price(Bond(d("2030-01-01"), 0.08, 2), bad, d("2026-12-05"))


def test_bad_bond_descriptions_raise() -> None:
    with pytest.raises(InvalidInputError, match="coupon must be a decimal fraction"):
        Bond(d("2030-01-01"), -0.01, 2)
    with pytest.raises(InvalidInputError, match=r"0\.0905 for 9\.05 %.*got 9\.05"):
        Bond(d("2030-01-01"), 9.05, 2)  # a percent passed where a fraction is required
    with pytest.raises(InvalidInputError, match="coupon must be a finite number"):
        Bond(d("2030-01-01"), float("nan"), 2)
    with pytest.raises(InvalidInputError, match="frequency must be one of"):
        Bond(d("2030-01-01"), 0.08, 3)
    with pytest.raises(InvalidInputError, match=r"maturity must be a datetime\.date"):
        Bond("2030-01-01", 0.08, 2)  # type: ignore[arg-type]


def test_missing_dates_and_batch_inputs_raise() -> None:
    bond = Bond(d("2030-01-01"), 0.08, 2)
    with pytest.raises(InvalidInputError, match="missing date"):
        price_from_yield_batch(
            np.array(["2030-01-01"], dtype="datetime64[D]"), np.datetime64("NaT"), 0.08, 0.08, 2
        )
    with pytest.raises(InvalidInputError, match="coupon contains NaN"):
        price_from_yield_batch("2030-01-01", "2026-12-05", float("nan"), 0.08, 2)
    with pytest.raises(InvalidInputError, match=r"1 of 2 bonds"):
        price_from_yield_batch(
            np.array(["2030-01-01", "2026-01-01"], dtype="datetime64[D]"),
            "2026-12-05",
            0.08,
            0.08,
            2,
        )
    del bond


def test_yield_at_or_below_the_discount_singularity_raises() -> None:
    bond = Bond(d("2030-01-01"), 0.08, 1)
    with pytest.raises(InvalidInputError, match="at or below the lowest admissible yield"):
        price_from_yield(bond, -1.0, d("2026-12-05"))  # annual: (1 + y) must be positive
    with pytest.raises(InvalidInputError, match="at or below the lowest admissible yield"):
        price_from_yield(Bond(d("2030-01-01"), 0.08, 2), -2.0, d("2026-12-05"), convention=STREET)


def test_conventions_that_cannot_be_evaluated_are_rejected() -> None:
    with pytest.raises(InvalidInputError, match="cannot be ACT/ACT ICMA"):
        YieldConvention(time_day_count=DayCount.ACT_ACT_ICMA)
