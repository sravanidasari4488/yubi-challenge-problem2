r"""Day-count conventions, vectorised over NumPy ``datetime64[D]`` arrays.

A day count turns two dates into a number of days (the numerator) and a year fraction.
With :math:`(Y_1, M_1, D_1)` the start and :math:`(Y_2, M_2, D_2)` the end date:

* **30/360 family**: :math:`\text{days} = 360 (Y_2 - Y_1) + 30 (M_2 - M_1) + (D_2 - D_1)`
  after the variant's day-of-month adjustment, and :math:`\tau = \text{days}/360`.

  - ``THIRTY_360_US`` (NASD / Bond Basis with the end-of-February rule): 31 becomes 30; if
    both dates are the last day of February the end day becomes 30; if only the start is the
    last day of February its day becomes 30; an end day of 31 becomes 30 only when the start
    day is 30 or 31.
  - ``THIRTY_360_EU`` (30E/360, Eurobond basis): every 31 becomes 30.
  - ``THIRTY_360_ISDA`` (30E/360 ISDA): the last day of any month becomes 30, except that
    the end date is left alone when it is the termination date and falls in February.

* ``ACT_365F``: :math:`\tau = (\text{end} - \text{start})/365`, leap years ignored.
* ``ACT_ACT_ISDA``: the actual days are split by calendar year,
  :math:`\tau = \frac{d_{Y_1}}{N_{Y_1}} + (Y_2 - Y_1 - 1) + \frac{d_{Y_2}}{N_{Y_2}}`, where
  :math:`N_Y` is 365 or 366 and the middle term is the count of whole years in between.
* ``ACT_ACT_ICMA`` (Actual/Actual ICMA, "ISMA-99"): within a coupon period of ``f`` coupons
  a year, :math:`\tau = \text{act}(s, e) / (f \cdot \text{act}(P_s, P_e))`, where
  :math:`[P_s, P_e]` is the coupon period containing the interval.

The default for Indian corporate bonds is :data:`DEFAULT_DAY_COUNT`. It was chosen
empirically; see ``docs/pricing_reconciliation.md``.
"""

from __future__ import annotations

import datetime as dt
from enum import Enum
from typing import Any

import numpy as np
import numpy.typing as npt

from yubi_valuation.pricing.errors import InvalidInputError

DateArray = npt.NDArray[np.datetime64]
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class DayCount(Enum):
    """Supported day-count conventions."""

    THIRTY_360_US = "30/360 US"
    THIRTY_360_EU = "30E/360"
    THIRTY_360_ISDA = "30E/360 ISDA"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


DEFAULT_DAY_COUNT = DayCount.ACT_365F
"""Day count used when none is given.

Chosen from the reconciliation against reported OTC yields (``docs/pricing_reconciliation.md``):
the data does not say, so the empirical best (ACT/365F) is the default. FIMMDA's 30/360 remains
available and is only marginally worse for accrued interest.
"""


def to_dates(value: Any, name: str = "date") -> DateArray:
    """Convert a date, ``datetime64``, string, sequence or array to ``datetime64[D]``.

    Formula: none; this is input validation. NaT and unparseable values are rejected rather
    than propagated.

    Args:
        value: ``datetime.date``, ``datetime.datetime``, ISO string, ``np.datetime64`` or an
            array-like of those (pandas ``Series`` included).
        name: Name used in the error message.

    Returns:
        A ``datetime64[D]`` array (0-d for a scalar input).

    Raises:
        InvalidInputError: If a value is missing, NaT or not a date.
    """
    try:
        if isinstance(value, dt.datetime):
            value = value.date()
        arr = np.asarray(value)
        if arr.dtype.kind == "O":
            arr = np.array([np.datetime64(v) for v in arr.ravel()]).reshape(arr.shape)
        out = arr.astype("datetime64[D]")
    except (TypeError, ValueError) as exc:
        raise InvalidInputError(f"{name}: cannot interpret {value!r} as a date ({exc})") from exc
    if np.isnat(out).any():
        raise InvalidInputError(f"{name}: contains a missing date (NaT)")
    return out


def _ymd(dates: DateArray) -> tuple[IntArray, IntArray, IntArray]:
    years = dates.astype("datetime64[Y]")
    months = dates.astype("datetime64[M]")
    year = years.astype(np.int64) + 1970
    month = months.astype(np.int64) % 12 + 1
    day = (dates - months.astype("datetime64[D]")).astype(np.int64) + 1
    return year, month, day


def is_leap_year(year: IntArray | int) -> npt.NDArray[np.bool_]:
    """Gregorian leap-year test: divisible by 4, except centuries not divisible by 400."""
    y = np.asarray(year, dtype=np.int64)
    return np.asarray((y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0)))


def days_in_month(year: IntArray, month: IntArray) -> IntArray:
    """Number of days in each (year, month): 28 or 29 for February, else 30 or 31."""
    base = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int64)
    out = base[np.asarray(month, dtype=np.int64) - 1]
    return np.where((month == 2) & is_leap_year(year), 29, out).astype(np.int64)


def is_month_end(dates: DateArray) -> npt.NDArray[np.bool_]:
    """True where the date is the last day of its month."""
    year, month, day = _ymd(dates)
    return np.asarray(day == days_in_month(year, month))


def _thirty_360_days(
    start: DateArray,
    end: DateArray,
    convention: DayCount,
    termination: DateArray | None,
) -> IntArray:
    y1, m1, d1 = _ymd(start)
    y2, m2, d2 = _ymd(end)
    if convention is DayCount.THIRTY_360_US:
        feb_end1 = (m1 == 2) & (d1 == days_in_month(y1, m1))
        feb_end2 = (m2 == 2) & (d2 == days_in_month(y2, m2))
        d2 = np.where(feb_end1 & feb_end2, 30, d2)
        d1 = np.where(feb_end1, 30, d1)
        d2 = np.where((d2 == 31) & (d1 >= 30), 30, d2)
        d1 = np.where(d1 == 31, 30, d1)
    elif convention is DayCount.THIRTY_360_EU:
        d1 = np.minimum(d1, 30)
        d2 = np.minimum(d2, 30)
    else:  # THIRTY_360_ISDA
        last1 = d1 == days_in_month(y1, m1)
        last2 = d2 == days_in_month(y2, m2)
        is_term = np.zeros(np.shape(end), dtype=bool) if termination is None else end == termination
        d1 = np.where(last1, 30, d1)
        d2 = np.where(last2 & ~((m2 == 2) & is_term), 30, d2)
    return np.asarray(360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1), dtype=np.int64)


def day_count_days(
    start: Any,
    end: Any,
    convention: DayCount = DEFAULT_DAY_COUNT,
    *,
    termination: Any = None,
) -> IntArray:
    r"""Numerator of the day count between two dates.

    Formula: actual calendar days :math:`e - s` for the ACT conventions; the
    :math:`360\,\Delta Y + 30\,\Delta M + \Delta D` count of the module docstring for the
    30/360 variants.

    Args:
        start: Start date(s).
        end: End date(s); broadcast against ``start``.
        convention: The day count.
        termination: Maturity date(s), only used by ``THIRTY_360_ISDA``.

    Returns:
        An integer array of days (negative when ``end`` precedes ``start``).
    """
    s = to_dates(start, "start")
    e = to_dates(end, "end")
    s, e = np.broadcast_arrays(s, e)
    if convention in (DayCount.ACT_365F, DayCount.ACT_ACT_ISDA, DayCount.ACT_ACT_ICMA):
        return np.asarray((e - s).astype(np.int64))
    term = None if termination is None else np.broadcast_to(to_dates(termination), e.shape)
    return _thirty_360_days(s, e, convention, term)


def _act_act_isda(start: DateArray, end: DateArray) -> FloatArray:
    y1, _, _ = _ymd(start)
    y2, _, _ = _ymd(end)
    same = y1 == y2
    len1 = np.where(is_leap_year(y1), 366.0, 365.0)
    len2 = np.where(is_leap_year(y2), 366.0, 365.0)
    start_of_next = (y1 - 1970 + 1).astype("datetime64[Y]").astype("datetime64[D]")
    start_of_end_year = (y2 - 1970).astype("datetime64[Y]").astype("datetime64[D]")
    first = (start_of_next - start).astype(np.float64) / len1
    last = (end - start_of_end_year).astype(np.float64) / len2
    whole = (y2 - y1 - 1).astype(np.float64)
    split = first + whole + last
    single = (end - start).astype(np.float64) / len1
    return np.where(same, single, split)


def year_fraction(
    start: Any,
    end: Any,
    convention: DayCount = DEFAULT_DAY_COUNT,
    *,
    termination: Any = None,
    ref_start: Any = None,
    ref_end: Any = None,
    frequency: Any = None,
) -> FloatArray:
    r"""Year fraction :math:`\tau` between two dates under a day-count convention.

    Formulas:

    * 30/360 variants: :math:`\tau = \text{days}_{30/360}/360`.
    * ``ACT_365F``: :math:`\tau = (e - s)/365`.
    * ``ACT_ACT_ISDA``: :math:`\tau = d_{Y_1}/N_{Y_1} + (Y_2 - Y_1 - 1) + d_{Y_2}/N_{Y_2}`
      (a single term :math:`(e-s)/N_Y` inside one calendar year).
    * ``ACT_ACT_ICMA``: :math:`\tau = (e - s) / (f \cdot (P_e - P_s))` for the coupon
      period :math:`[P_s, P_e]` and frequency :math:`f`.

    Args:
        start: Start date(s).
        end: End date(s); broadcast against ``start``. Must not precede ``start``.
        convention: The day count.
        termination: Maturity date(s); only ``THIRTY_360_ISDA`` uses it.
        ref_start: Start of the reference coupon period (``ACT_ACT_ICMA`` only).
        ref_end: End of the reference coupon period (``ACT_ACT_ICMA`` only).
        frequency: Coupons per year (``ACT_ACT_ICMA`` only).

    Returns:
        A float array of year fractions.

    Raises:
        InvalidInputError: If ``end`` precedes ``start`` or the ICMA reference period is
            missing or empty.
    """
    s = to_dates(start, "start")
    e = to_dates(end, "end")
    s, e = np.broadcast_arrays(s, e)
    if (e < s).any():
        raise InvalidInputError("year_fraction: end date precedes start date")
    if convention is DayCount.ACT_365F:
        return np.asarray((e - s).astype(np.float64) / 365.0)
    if convention is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(s, e)
    if convention is DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or frequency is None:
            raise InvalidInputError(
                "ACT/ACT ICMA needs ref_start, ref_end and frequency (the coupon period)"
            )
        rs = to_dates(ref_start, "ref_start")
        re_ = to_dates(ref_end, "ref_end")
        period = (re_ - rs).astype(np.float64)
        if (period <= 0).any():
            raise InvalidInputError("ACT/ACT ICMA: reference period must be positive")
        return np.asarray((e - s).astype(np.float64) / (np.asarray(frequency) * period))
    days = day_count_days(s, e, convention, termination=termination)
    return np.asarray(days.astype(np.float64) / 360.0)


def year_fraction_between(
    start: dt.date, end: dt.date, convention: DayCount = DEFAULT_DAY_COUNT
) -> float:
    """Scalar convenience wrapper: :func:`year_fraction` for two ``datetime.date`` values.

    ``ACT_ACT_ICMA`` is not available here because it needs a reference period.
    """
    return float(year_fraction(start, end, convention))


def parse_day_count(name: str | DayCount) -> DayCount:
    """Look a convention up by enum name or label, e.g. ``"ACT_365F"`` or ``"ACT/365F"``.

    Raises:
        InvalidInputError: If the name matches no convention.
    """
    if isinstance(name, DayCount):
        return name
    key = str(name).strip().upper().replace(" ", "_").replace("/", "_")
    for member in DayCount:
        if key in (member.name, member.value.upper().replace(" ", "_").replace("/", "_")):
            return member
    valid = ", ".join(m.name for m in DayCount)
    raise InvalidInputError(f"unknown day count {name!r}; valid names: {valid}")
