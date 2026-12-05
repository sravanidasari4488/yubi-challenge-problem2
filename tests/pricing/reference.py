"""Independent, deliberately naive reference implementations for the pricing tests.

Plain Python with ``datetime`` and ``calendar``; no NumPy, no imports from the library. They
use different algorithms from the vectorised library code (loops instead of array
arithmetic) so a bug in one is unlikely to be mirrored in the other.
"""

from __future__ import annotations

import calendar
import datetime as dt


def last_day(year: int, month: int) -> int:
    return calendar.monthrange(year, month)[1]


def is_last_of_feb(d: dt.date) -> bool:
    return d.month == 2 and d.day == last_day(d.year, 2)


def days_30_360_us(a: dt.date, b: dt.date) -> int:
    d1, d2 = a.day, b.day
    if is_last_of_feb(a) and is_last_of_feb(b):
        d2 = 30
    if is_last_of_feb(a):
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30
    return 360 * (b.year - a.year) + 30 * (b.month - a.month) + (d2 - d1)


def days_30e_360(a: dt.date, b: dt.date) -> int:
    d1, d2 = min(a.day, 30), min(b.day, 30)
    return 360 * (b.year - a.year) + 30 * (b.month - a.month) + (d2 - d1)


def days_30e_360_isda(a: dt.date, b: dt.date, termination: dt.date | None) -> int:
    d1 = 30 if a.day == last_day(a.year, a.month) else a.day
    is_last = b.day == last_day(b.year, b.month)
    d2 = 30 if is_last and not (b.month == 2 and termination == b) else b.day
    return 360 * (b.year - a.year) + 30 * (b.month - a.month) + (d2 - d1)


def act_act_isda(a: dt.date, b: dt.date) -> float:
    """Sum, over each calendar year touched, of days in that year / length of that year."""
    total = 0.0
    cursor = a
    while cursor < b:
        year_end = dt.date(cursor.year + 1, 1, 1)
        stop = min(b, year_end)
        length = 366 if calendar.isleap(cursor.year) else 365
        total += (stop - cursor).days / length
        cursor = stop
    return total


def add_months(d: dt.date, months: int, month_end: bool) -> dt.date:
    index = d.year * 12 + (d.month - 1) + months
    year, month = divmod(index, 12)
    month += 1
    length = last_day(year, month)
    return dt.date(year, month, length if month_end else min(d.day, length))


def coupon_dates(
    maturity: dt.date, settle: dt.date, frequency: int
) -> tuple[dt.date, list[dt.date]]:
    """``(previous, [remaining dates ascending])`` by stepping back from maturity."""
    last = last_day(maturity.year, maturity.month)
    month_end = maturity.day == last and (maturity.day == 31 or maturity.month == 2)
    step = 12 // frequency
    dates: list[dt.date] = []
    k = 0
    while True:
        d = add_months(maturity, -k * step, month_end)
        if d <= settle:
            previous = d
            break
        dates.append(d)
        k += 1
    return previous, dates[::-1]


def xirr_clean_price(
    maturity: dt.date,
    settle: dt.date,
    coupon: float,
    frequency: int,
    yield_: float,
    *,
    accrual: str = "ACT/365F",
) -> tuple[float, float, float]:
    """``(clean, dirty, accrued)`` under the empirical convention: effective annual yield,
    cash flows discounted by actual days / 365, accrued by ``accrual``.
    """
    previous, remaining = coupon_dates(maturity, settle, frequency)
    dirty = 0.0
    for i, d in enumerate(remaining):
        cash = 100.0 * coupon / frequency + (100.0 if i == len(remaining) - 1 else 0.0)
        dirty += cash / (1.0 + yield_) ** ((d - settle).days / 365.0)
    if accrual == "ACT/365F":
        accrued = 100.0 * coupon * (settle - previous).days / 365.0
    elif accrual == "30/360US":
        accrued = 100.0 * coupon * days_30_360_us(previous, settle) / 360.0
    else:
        raise ValueError(accrual)
    return dirty - accrued, dirty, accrued


def periodic_dirty_price(
    maturity: dt.date, settle: dt.date, coupon: float, frequency: int, yield_: float
) -> float:
    """Street convention: ``(1 + y/f)^-(w + j)`` with ``w`` from 30/360 day counts."""
    previous, remaining = coupon_dates(maturity, settle, frequency)
    w = days_30_360_us(settle, remaining[0]) / days_30_360_us(previous, remaining[0])
    dirty = 0.0
    for j, _ in enumerate(remaining):
        cash = 100.0 * coupon / frequency + (100.0 if j == len(remaining) - 1 else 0.0)
        dirty += cash / (1.0 + yield_ / frequency) ** (w + j)
    return dirty
