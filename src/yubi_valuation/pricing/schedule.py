r"""Coupon schedule generation.

Coupon dates are generated **backwards from maturity**, the standard way when the issue date
is unknown (the NSDL extract has none for most bonds). With maturity :math:`T`, ``f`` coupons
a year and step :math:`s = 12/f` months, the :math:`k`-th unadjusted date counted back from
maturity is

.. math:: C_k = T - k\,s \text{ months}, \qquad k = 0, 1, 2, \dots

so :math:`C_0 = T`. The coupon dates still to come after settlement :math:`S` are those with
:math:`C_k > S`; the previous coupon date :math:`P` is the first :math:`C_k \le S`. A
settlement that falls exactly on a coupon date therefore has :math:`P = S` and a full period
ahead (the coupon due that day belongs to the seller).

Month-end rule: when the maturity is the last day of a month *and* is the 31st or in
February, every date is moved to the last day of its month (28 Feb, 30 Aug, ...). Otherwise
the day of month is kept and clipped to the month length (a maturity on the 30th gives
28/29 Feb). Coupon *accrual* uses the unadjusted dates; *payment* dates are the unadjusted
dates moved by the business-day convention.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from yubi_valuation.pricing.daycount import (
    DateArray,
    IntArray,
    _ymd,
    days_in_month,
    is_month_end,
    to_dates,
)
from yubi_valuation.pricing.errors import InvalidInputError
from yubi_valuation.pricing.holidays import BusinessDayConvention, HolidayCalendar

VALID_FREQUENCIES = (1, 2, 4, 12)
"""Coupons per year supported: annual, semi-annual, quarterly, monthly."""


def check_frequency(frequency: Any) -> IntArray:
    """Validate coupon frequencies and return them as an integer array.

    Raises:
        InvalidInputError: If a value is not one of 1, 2, 4, 12 (NaN and fractions included).
    """
    arr = np.asarray(frequency)
    if arr.dtype.kind not in "iuf" or not np.isfinite(arr.astype(np.float64)).all():
        raise InvalidInputError(f"frequency must be one of {VALID_FREQUENCIES}, got {frequency!r}")
    as_int = arr.astype(np.int64)
    if (as_int != arr).any() or not np.isin(as_int, VALID_FREQUENCIES).all():
        bad = np.unique(arr[~np.isin(as_int, VALID_FREQUENCIES) | (as_int != arr)])
        raise InvalidInputError(f"frequency must be one of {VALID_FREQUENCIES}, got {bad[:3]}")
    return as_int


def uses_month_end_rule(maturity: DateArray) -> npt.NDArray[np.bool_]:
    """Whether the end-of-month rule applies: month-end maturity on the 31st or in February."""
    _, month, day = _ymd(maturity)
    return np.asarray(is_month_end(maturity) & ((day == 31) | (month == 2)))


def add_months(dates: Any, months: Any, month_end: Any = False) -> DateArray:
    r"""Shift dates by whole months.

    Formula: with month index :math:`n = 12 Y + (M - 1)`, the new index is
    :math:`n' = n + k`; the day is :math:`\min(D, \text{len}(Y', M'))`, or
    :math:`\text{len}(Y', M')` when ``month_end`` is true.

    Args:
        dates: Dates to shift.
        months: Months to add (negative goes back); broadcast against ``dates``.
        month_end: If true, land on the last day of the target month.

    Returns:
        ``datetime64[D]`` array.
    """
    d = to_dates(dates)
    year, month, day = _ymd(d)
    total = year * 12 + (month - 1) + np.asarray(months, dtype=np.int64)
    new_year = total // 12
    new_month = total % 12 + 1
    length = days_in_month(new_year, new_month)
    new_day = np.where(np.asarray(month_end, dtype=bool), length, np.minimum(day, length))
    first = (total - 1970 * 12).astype("datetime64[M]").astype("datetime64[D]")
    return np.asarray(first + (new_day - 1).astype("timedelta64[D]"), dtype="datetime64[D]")


@dataclass(frozen=True)
class CouponGrid:
    """Remaining coupon dates for a batch of bonds.

    Attributes:
        dates: ``(n, K)`` unadjusted coupon dates after settlement, ascending in time; column
            ``j`` is the ``j``-th coupon still to come. Entries beyond ``count`` are padding.
        valid: ``(n, K)`` mask of real entries.
        count: Number of coupons remaining per bond (at least 1: the maturity).
        previous: The last unadjusted coupon date on or before settlement.
        next: The first coupon date after settlement.
    """

    dates: DateArray
    valid: npt.NDArray[np.bool_]
    count: IntArray
    previous: DateArray
    next: DateArray


def coupon_grid(maturity: Any, settle: Any, frequency: Any) -> CouponGrid:
    r"""Build the remaining-coupon grid for broadcast arrays of maturity, settle, frequency.

    Formula: :math:`C_k = T - k\,(12/f)` months (module docstring); keep :math:`C_k > S`.

    Raises:
        InvalidInputError: If any maturity is not strictly after its settlement date, or a
            frequency is unsupported.
    """
    mat = to_dates(maturity, "maturity")
    stl = to_dates(settle, "settle")
    freq = check_frequency(frequency)
    mat, stl, freq = np.broadcast_arrays(mat, stl, freq)
    mat = np.atleast_1d(mat)
    stl = np.atleast_1d(stl)
    freq = np.atleast_1d(freq)
    bad = mat <= stl
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise InvalidInputError(
            f"maturity {mat[i]} is not after settlement date {stl[i]} "
            f"({int(bad.sum())} of {bad.size} bonds)"
        )
    step = 12 // freq
    my, mm, _ = _ymd(mat)
    sy, sm, _ = _ymd(stl)
    span = (my - sy) * 12 + (mm - sm)
    width = int((span // step).max()) + 3
    k = np.arange(width, dtype=np.int64)
    month_end = uses_month_end_rule(mat)
    grid = add_months(mat[:, None], -(k[None, :] * step[:, None]), month_end[:, None])
    count = (grid > stl[:, None]).sum(axis=1).astype(np.int64)
    rows = np.arange(mat.size)
    previous = grid[rows, count]
    j = np.arange(width, dtype=np.int64)
    idx = count[:, None] - 1 - j[None, :]
    valid = idx >= 0
    ordered = np.take_along_axis(grid, np.clip(idx, 0, width - 1), axis=1)
    return CouponGrid(
        dates=ordered, valid=valid, count=count, previous=previous, next=ordered[:, 0]
    )


@dataclass(frozen=True)
class CouponSchedule:
    """Coupon dates of one bond around a settlement date.

    Attributes:
        previous: Last unadjusted coupon date on or before settlement (accrual start).
        accrual_dates: Unadjusted coupon dates after settlement, ascending; the last is the
            maturity.
        payment_dates: ``accrual_dates`` moved by the business-day convention.
    """

    previous: dt.date
    accrual_dates: tuple[dt.date, ...]
    payment_dates: tuple[dt.date, ...]

    @property
    def next(self) -> dt.date:
        """The next unadjusted coupon date."""
        return self.accrual_dates[0]


def generate_schedule(
    maturity: dt.date,
    settle: dt.date,
    frequency: int,
    *,
    calendar: HolidayCalendar | None = None,
    convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
) -> CouponSchedule:
    r"""Generate the coupon schedule of one bond from settlement to maturity.

    Formula: :math:`C_k = T - k\,(12/f)` months for :math:`k = 0, 1, \dots` while
    :math:`C_k > S` (module docstring); payment date :math:`= \mathrm{adjust}(C_k)`.

    Args:
        maturity: Maturity date.
        settle: Settlement date; must be before ``maturity``.
        frequency: Coupons per year: 1, 2, 4 or 12.
        calendar: Holiday calendar for payment dates; ``None`` means no adjustment.
        convention: Business-day convention for payment dates.

    Returns:
        The schedule. Dates are plain ``datetime.date`` objects.

    Raises:
        InvalidInputError: On a maturity not after settlement or an unsupported frequency.
    """
    grid = coupon_grid(maturity, settle, frequency)
    n = int(grid.count[0])
    unadjusted = grid.dates[0, :n]
    paid = unadjusted if calendar is None else calendar.adjust(unadjusted, convention)
    return CouponSchedule(
        previous=grid.previous[0].item(),
        accrual_dates=tuple(d.item() for d in unadjusted),
        payment_dates=tuple(d.item() for d in paid),
    )
