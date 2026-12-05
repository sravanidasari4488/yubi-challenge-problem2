"""Day-count conventions: textbook examples, reference agreement and invariants."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.pricing import reference as ref
from yubi_valuation.pricing import DayCount, InvalidInputError, day_count_days, year_fraction
from yubi_valuation.pricing.daycount import parse_day_count, to_dates

DATES = st.dates(min_value=dt.date(1995, 1, 1), max_value=dt.date(2060, 12, 31))
ORDERED = st.tuples(DATES, DATES).map(lambda p: (min(p), max(p)))


def d(text: str) -> dt.date:
    return dt.date.fromisoformat(text)


def test_act_act_isda_textbook_example() -> None:
    # ISDA 2006 Definitions section 4.16(b), the worked example reproduced in the ISDA
    # documentation and in QuantLib's day counter notes: 1 Nov 2003 to 1 May 2004 is
    # 61/365 + 121/366 = 0.497724 years.
    value = float(year_fraction(d("2003-11-01"), d("2004-05-01"), DayCount.ACT_ACT_ISDA))
    assert value == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)
    assert value == pytest.approx(0.497724, abs=5e-7)


@pytest.mark.parametrize(
    ("convention", "expected"),
    [
        # ISDA 2006 Definitions section 4.16(f)/(g) and the ICMA rule book: how each 30/360
        # variant treats the last day of February and the 31st.
        (DayCount.THIRTY_360_US, (28, 30, 180)),
        (DayCount.THIRTY_360_EU, (28, 32, 181)),
        (DayCount.THIRTY_360_ISDA, (30, 30, 180)),
    ],
)
def test_thirty_360_variants_on_month_end_cases(
    convention: DayCount, expected: tuple[int, int, int]
) -> None:
    pairs = [
        (d("2007-01-31"), d("2007-02-28")),
        (d("2007-02-28"), d("2007-03-31")),
        (d("2008-02-29"), d("2008-08-31")),
    ]
    got = tuple(int(day_count_days(a, b, convention)) for a, b in pairs)
    assert got == expected


def test_isda_30e_keeps_end_date_in_february_when_it_is_the_termination_date() -> None:
    start, end = d("2007-08-31"), d("2008-02-29")
    plain = int(day_count_days(start, end, DayCount.THIRTY_360_ISDA))
    final = int(day_count_days(start, end, DayCount.THIRTY_360_ISDA, termination=end))
    assert plain - final == 1  # 29 stays 29 instead of becoming 30


def test_whole_and_partial_years() -> None:
    assert float(year_fraction(d("2020-01-01"), d("2021-01-01"), DayCount.ACT_ACT_ISDA)) == 1.0
    assert float(year_fraction(d("2023-01-01"), d("2025-01-01"), DayCount.ACT_ACT_ISDA)) == 2.0
    leap = float(year_fraction(d("2024-01-01"), d("2024-12-31"), DayCount.ACT_ACT_ISDA))
    assert leap == pytest.approx(365 / 366, abs=1e-15)
    assert float(year_fraction(d("2024-01-01"), d("2025-01-01"), DayCount.ACT_365F)) == 366 / 365
    assert float(year_fraction(d("2026-01-31"), d("2026-07-31"), DayCount.THIRTY_360_US)) == 0.5


def test_icma_year_fraction_of_a_full_coupon_period_is_one_over_frequency() -> None:
    start, end = d("2026-03-31"), d("2026-09-30")
    full = year_fraction(
        start, end, DayCount.ACT_ACT_ICMA, ref_start=start, ref_end=end, frequency=2
    )
    half = year_fraction(
        start, d("2026-06-30"), DayCount.ACT_ACT_ICMA, ref_start=start, ref_end=end, frequency=2
    )
    assert float(full) == 0.5
    assert float(half) == pytest.approx(0.5 * 91 / 183, abs=1e-15)


@given(ORDERED)
def test_thirty_360_variants_match_the_reference(pair: tuple[dt.date, dt.date]) -> None:
    a, b = pair
    assert int(day_count_days(a, b, DayCount.THIRTY_360_US)) == ref.days_30_360_us(a, b)
    assert int(day_count_days(a, b, DayCount.THIRTY_360_EU)) == ref.days_30e_360(a, b)
    assert int(day_count_days(a, b, DayCount.THIRTY_360_ISDA)) == ref.days_30e_360_isda(a, b, None)
    assert int(day_count_days(a, b, DayCount.THIRTY_360_ISDA, termination=b)) == (
        ref.days_30e_360_isda(a, b, b)
    )


@given(ORDERED)
def test_actual_conventions_match_the_reference(pair: tuple[dt.date, dt.date]) -> None:
    a, b = pair
    assert float(year_fraction(a, b, DayCount.ACT_365F)) == (b - a).days / 365
    assert float(year_fraction(a, b, DayCount.ACT_ACT_ISDA)) == pytest.approx(
        ref.act_act_isda(a, b), abs=1e-12
    )


@given(DATES, DATES, DATES)
def test_act_act_isda_is_additive(x: dt.date, y: dt.date, z: dt.date) -> None:
    a, b, c = sorted((x, y, z))
    whole = float(year_fraction(a, c, DayCount.ACT_ACT_ISDA))
    parts = float(year_fraction(a, b, DayCount.ACT_ACT_ISDA)) + float(
        year_fraction(b, c, DayCount.ACT_ACT_ISDA)
    )
    assert whole == pytest.approx(parts, abs=1e-12)


@given(ORDERED, st.sampled_from([c for c in DayCount if c is not DayCount.ACT_ACT_ICMA]))
def test_year_fraction_is_non_negative_and_zero_for_equal_dates(
    pair: tuple[dt.date, dt.date], convention: DayCount
) -> None:
    a, b = pair
    assert float(year_fraction(a, b, convention)) >= 0.0
    assert float(year_fraction(a, a, convention)) == 0.0


def test_vectorised_equals_scalar_loop() -> None:
    rng = np.random.default_rng(7)
    base = np.datetime64("2000-01-01")
    start = base + rng.integers(0, 9000, 500).astype("timedelta64[D]")
    end = start + rng.integers(0, 4000, 500).astype("timedelta64[D]")
    for convention in (DayCount.THIRTY_360_US, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
        batch = year_fraction(start, end, convention)
        scalar = np.array(
            [
                float(year_fraction(s.item(), e.item(), convention))
                for s, e in zip(start, end, strict=True)
            ]
        )
        np.testing.assert_array_equal(batch, scalar)


def test_end_before_start_raises_a_typed_error() -> None:
    with pytest.raises(InvalidInputError, match="end date precedes start date"):
        year_fraction(d("2026-06-01"), d("2026-05-31"), DayCount.ACT_365F)


def test_missing_dates_raise_a_typed_error() -> None:
    with pytest.raises(InvalidInputError, match="missing date"):
        year_fraction(np.datetime64("NaT"), d("2026-05-31"), DayCount.ACT_365F)
    with pytest.raises(InvalidInputError, match="cannot interpret"):
        to_dates("not-a-date", "settle")


def test_icma_needs_the_reference_period() -> None:
    with pytest.raises(InvalidInputError, match="needs ref_start, ref_end and frequency"):
        year_fraction(d("2026-01-01"), d("2026-02-01"), DayCount.ACT_ACT_ICMA)


def test_parse_day_count_accepts_names_and_labels() -> None:
    assert parse_day_count("ACT/365F") is DayCount.ACT_365F
    assert parse_day_count("thirty_360_us") is DayCount.THIRTY_360_US
    assert parse_day_count(DayCount.ACT_ACT_ISDA) is DayCount.ACT_ACT_ISDA
    with pytest.raises(InvalidInputError, match="unknown day count"):
        parse_day_count("ACT/360X")
