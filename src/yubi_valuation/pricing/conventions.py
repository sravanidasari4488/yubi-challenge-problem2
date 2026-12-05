r"""Yield conventions and the bond description.

A *yield convention* says how a yield :math:`y` discounts the cash flow paid at time
:math:`t` (in years from settlement). All conventions are instances of

.. math:: DF(y, t) = (1 + a\,y)^{-t/a}

* ``PERIODIC`` compounding at the coupon frequency :math:`f`: :math:`a = 1/f`, so
  :math:`DF = (1 + y/f)^{-f t}` (street / bond-equivalent yield).
* ``ANNUAL`` effective annual compounding: :math:`a = 1`, :math:`DF = (1 + y)^{-t}`.
* ``simple_last_period``: a bond with a single cash flow left is discounted with simple
  interest, :math:`DF = 1/(1 + y t)`, as money-market practice does.

The time :math:`t` of a cash flow is either

* ``PERIOD``: :math:`t_j = (w + j)/f` for the :math:`j`-th remaining coupon
  (:math:`j = 0, 1, \dots`), where :math:`w = D(S, C_0) / D(P, C_0)` is the fraction of the
  current coupon period left, :math:`S` settlement, :math:`P` and :math:`C_0` the previous
  and next coupon dates and :math:`D` the bond's day count; or
* ``DAY_COUNT``: :math:`t_j = \tau(S, \text{pay}_j)` under ``time_day_count`` (this is what
  spreadsheet ``XIRR`` does with ACT/365F).
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from enum import Enum

from yubi_valuation.pricing.daycount import DEFAULT_DAY_COUNT, DayCount
from yubi_valuation.pricing.errors import InvalidInputError
from yubi_valuation.pricing.holidays import BusinessDayConvention, HolidayCalendar
from yubi_valuation.pricing.schedule import VALID_FREQUENCIES


class Compounding(Enum):
    """How the yield compounds."""

    PERIODIC = "periodic"
    ANNUAL = "annual"


class TimeBasis(Enum):
    """How the time of a cash flow is measured."""

    PERIOD = "period"
    DAY_COUNT = "day_count"


@dataclass(frozen=True)
class YieldConvention:
    """Price-yield convention (see the module docstring for the formulas).

    Attributes:
        compounding: ``ANNUAL`` (default, the NSDL reported-yield basis) or ``PERIODIC``.
        time_basis: ``DAY_COUNT`` (default, year fractions) or ``PERIOD`` (coupon periods).
        time_day_count: Day count for ``DAY_COUNT`` time; ``ACT_ACT_ICMA`` is not allowed.
        simple_last_period: Use simple interest when one cash flow remains.
    """

    compounding: Compounding = Compounding.ANNUAL
    time_basis: TimeBasis = TimeBasis.DAY_COUNT
    time_day_count: DayCount = DayCount.ACT_365F
    simple_last_period: bool = False

    def __post_init__(self) -> None:
        """Reject combinations that cannot be evaluated."""
        if self.time_day_count is DayCount.ACT_ACT_ICMA:
            raise InvalidInputError("time_day_count cannot be ACT/ACT ICMA (needs a coupon period)")


DEFAULT_CONVENTION = YieldConvention()
"""Effective annual yield with ACT/365F year-fraction exponents (spreadsheet ``XIRR``).

Chosen empirically: the reported OTC yields reproduce under this convention
(``docs/pricing_reconciliation.md``).
"""


@dataclass(frozen=True)
class Bond:
    """A fixed-coupon, bullet bond quoted per 100 of face value.

    Attributes:
        maturity: Redemption date.
        coupon: Annual coupon rate as a **decimal fraction** (0.0905 for 9.05 %).
        frequency: Coupons per year: 1, 2, 4 or 12. Ignored for a zero coupon except to
            define the compounding period.
        day_count: Day count used for accrued interest and the coupon-period fraction.
        calendar: Holiday calendar for payment dates, or ``None`` for no adjustment.
        business_day: Business-day convention applied with ``calendar``.
    """

    maturity: dt.date
    coupon: float
    frequency: int = 1
    day_count: DayCount = DEFAULT_DAY_COUNT
    calendar: HolidayCalendar | None = None
    business_day: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING

    def __post_init__(self) -> None:
        """Validate the description; errors say which field is wrong."""
        if not isinstance(self.maturity, dt.date):
            raise InvalidInputError(f"maturity must be a datetime.date, got {self.maturity!r}")
        if not isinstance(self.coupon, int | float) or not math.isfinite(self.coupon):
            raise InvalidInputError(f"coupon must be a finite number, got {self.coupon!r}")
        if not 0.0 <= self.coupon <= 1.0:
            raise InvalidInputError(
                f"coupon must be a decimal fraction in [0, 1] (0.0905 for 9.05 %), "
                f"got {self.coupon!r}"
            )
        if self.frequency not in VALID_FREQUENCIES:
            raise InvalidInputError(
                f"frequency must be one of {VALID_FREQUENCIES}, got {self.frequency!r}"
            )
