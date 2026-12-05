"""Holiday calendars: file loading, adjustment conventions, settlement lags."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from yubi_valuation.pricing import BusinessDayConvention, CalendarError, HolidayCalendar
from yubi_valuation.pricing.holidays import INDIA_STUB_PATH


def d(text: str) -> dt.date:
    return dt.date.fromisoformat(text)


def adjusted(cal: HolidayCalendar, text: str, convention: BusinessDayConvention) -> dt.date:
    return cast(dt.date, cal.adjust(d(text), convention).item())


def test_weekend_adjustment_conventions() -> None:
    cal = HolidayCalendar.weekends_only()
    saturday = "2026-08-01"
    assert adjusted(cal, saturday, BusinessDayConvention.FOLLOWING) == d("2026-08-03")
    assert adjusted(cal, saturday, BusinessDayConvention.PRECEDING) == d("2026-07-31")
    assert adjusted(cal, saturday, BusinessDayConvention.UNADJUSTED) == d(saturday)
    # Month-end Saturday: modified following must not leave the month.
    assert adjusted(cal, "2026-10-31", BusinessDayConvention.MODIFIED_FOLLOWING) == d("2026-10-30")
    assert adjusted(cal, "2026-08-01", BusinessDayConvention.MODIFIED_FOLLOWING) == d("2026-08-03")
    # An open day is never moved.
    for convention in BusinessDayConvention:
        assert adjusted(cal, "2026-08-04", convention) == d("2026-08-04")


def test_calendar_loads_from_a_file_with_comments_and_names(tmp_path: Path) -> None:
    path = tmp_path / "holidays.csv"
    path.write_text(
        "# test calendar\n\n2026-11-09,Diwali Laxmi Pujan\n  2026-11-10 \n# trailing note\n",
        encoding="utf-8",
    )
    cal = HolidayCalendar.from_file(path)
    assert cal.holidays == {d("2026-11-09"), d("2026-11-10")}
    assert cal.name == "holidays"
    assert not bool(cal.is_business_day(d("2026-11-09")))  # a Monday, but a holiday
    assert adjusted(cal, "2026-11-09", BusinessDayConvention.FOLLOWING) == d("2026-11-11")


def test_bad_calendar_files_raise_a_clear_typed_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("2026-01-26\n26/01/2027,Republic Day\n", encoding="utf-8")
    with pytest.raises(CalendarError, match=r"bad\.csv:2: '26/01/2027' is not an ISO date"):
        HolidayCalendar.from_file(bad)
    with pytest.raises(CalendarError, match="cannot read holiday file"):
        HolidayCalendar.from_file(tmp_path / "missing.csv")


def test_bundled_india_stub_is_loadable_and_marked_as_a_stub() -> None:
    cal = HolidayCalendar.india_stub()
    assert d("2027-01-26") in cal.holidays  # Republic Day, a Tuesday
    assert not bool(cal.is_business_day(d("2027-01-26")))
    assert bool(cal.is_business_day(d("2027-01-27")))
    header = INDIA_STUB_PATH.read_text(encoding="utf-8").splitlines()[0]
    assert "STUB" in header


def test_add_business_days_skips_weekends_and_holidays() -> None:
    cal = HolidayCalendar.from_dates([d("2027-01-26")], name="t")
    friday = d("2027-01-22")
    assert cal.add_business_days(friday, 1).item() == d("2027-01-25")
    assert cal.add_business_days(d("2027-01-25"), 1).item() == d("2027-01-27")  # skips the 26th
    assert cal.add_business_days(d("2027-01-25"), 0).item() == d("2027-01-25")
    assert cal.add_business_days(d("2027-01-27"), -1).item() == d("2027-01-25")


def test_adjust_is_vectorised() -> None:
    cal = HolidayCalendar.weekends_only()
    dates = np.arange("2026-08-01", "2026-08-15", dtype="datetime64[D]")
    out = cal.adjust(dates, BusinessDayConvention.FOLLOWING)
    assert out.shape == dates.shape
    assert bool(cal.is_business_day(out).all())
    assert (out >= dates).all()


def test_invalid_weekend_mask_is_rejected() -> None:
    from yubi_valuation.pricing import InvalidInputError

    with pytest.raises(InvalidInputError, match="weekend must list weekday numbers"):
        HolidayCalendar(weekend=(7,))
