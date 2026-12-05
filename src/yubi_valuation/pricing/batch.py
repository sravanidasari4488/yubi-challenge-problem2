r"""Vectorised bond mathematics over NumPy arrays (the engine behind the scalar API).

Notation, per 100 of face value, for a bond with annual coupon rate :math:`c`, :math:`f`
coupons a year, settlement :math:`S`, previous coupon date :math:`P` and remaining coupon
dates :math:`C_0 < C_1 < \dots < C_{m-1} = T`:

* cash flows: :math:`A_j = 100\,c/f`, plus 100 at :math:`T`;
* discount factor :math:`DF(y, t) = (1 + a y)^{-t/a}` (see :mod:`conventions`);
* **dirty price** :math:`P_d(y) = \sum_j A_j\, DF(y, t_j)`;
* **accrued interest** :math:`AI = 100\,c\,\tau(P, S)`;
* **clean price** :math:`P_c = P_d - AI`.

Risk measures (derivatives with respect to the yield, taken on the dirty price):

* modified duration :math:`D_\text{mod} = -P_d'(y)/P_d`;
* Macaulay duration :math:`D_\text{mac} = \sum_j t_j A_j DF_j / P_d`;
* convexity :math:`C = P_d''(y)/P_d`;
* DV01 :math:`= D_\text{mod}\,P_d \cdot 10^{-4}`, the fall in price per 100 face for a one
  basis point rise in yield.

Yields are decimal fractions (0.0905 is 9.05 %). Every function broadcasts its array
arguments against each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from yubi_valuation.pricing.conventions import (
    DEFAULT_CONVENTION,
    Compounding,
    TimeBasis,
    YieldConvention,
)
from yubi_valuation.pricing.daycount import (
    DEFAULT_DAY_COUNT,
    DayCount,
    FloatArray,
    day_count_days,
    to_dates,
    year_fraction,
)
from yubi_valuation.pricing.errors import InvalidInputError, SolverError
from yubi_valuation.pricing.holidays import BusinessDayConvention, HolidayCalendar
from yubi_valuation.pricing.schedule import coupon_grid
from yubi_valuation.pricing.solver import DEFAULT_TOLERANCE, solve_decreasing

FACE = 100.0
"""Prices are quoted per 100 of face value."""

_YIELD_EDGE = 1e-10
"""Distance kept from the singularity of the discount factor when bracketing."""


@dataclass(frozen=True)
class CashflowGrid:
    """Cash flows and times of a batch of bonds, padded to a common width.

    Attributes:
        amount: ``(n, K)`` cash per 100 face; zero in padding.
        time: ``(n, K)`` time in years from settlement; zero in padding.
        accrued: ``(n,)`` accrued interest per 100 face.
        scale: ``(n, 1)`` the factor :math:`a` of :math:`DF = (1 + a y)^{-t/a}`.
        simple: ``(n, 1)`` true where simple interest applies (single cash flow).
        floor: ``(n,)`` the infimum of admissible yields (price unbounded there).
        coupon: ``(n,)`` coupon rates, kept for the starting guess of the solver.
    """

    amount: FloatArray
    time: FloatArray
    accrued: FloatArray
    scale: FloatArray
    simple: npt.NDArray[np.bool_]
    floor: FloatArray
    coupon: FloatArray


def _check_coupon(coupon: Any) -> FloatArray:
    c = np.atleast_1d(np.asarray(coupon, dtype=np.float64))
    if not np.isfinite(c).all():
        raise InvalidInputError("coupon contains NaN or infinity")
    if ((c < 0) | (c > 1)).any():
        bad = c[(c < 0) | (c > 1)][0]
        raise InvalidInputError(
            f"coupon must be a decimal fraction in [0, 1] (0.0905 for 9.05 %), got {bad!r}"
        )
    return c


def build_cashflows(
    maturity: Any,
    settle: Any,
    coupon: Any,
    frequency: Any = 1,
    *,
    day_count: DayCount = DEFAULT_DAY_COUNT,
    convention: YieldConvention = DEFAULT_CONVENTION,
    calendar: HolidayCalendar | None = None,
    business_day: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
) -> CashflowGrid:
    r"""Build cash flows, times and accrued interest for a batch of bonds.

    Formulas: :math:`A_j = 100 c/f` (+100 at maturity); :math:`AI = 100 c\,\tau(P, S)`
    (for ``ACT_ACT_ICMA``, :math:`AI = 100 c\,(S - P)/(f\,(C_0 - P))`); coupon-period
    fraction left :math:`w = D(S, C_0)/D(P, C_0)`; time :math:`t_j = (w + j)/f` for
    ``TimeBasis.PERIOD`` or :math:`\tau(S, \text{pay}_j)` for ``DAY_COUNT``.

    Raises:
        InvalidInputError: On NaT dates, a maturity not after settlement, an unsupported
            frequency, or a coupon outside [0, 1].
    """
    cpn = _check_coupon(coupon)
    grid = coupon_grid(maturity, settle, frequency)
    n = grid.count.size
    stl = np.broadcast_to(np.atleast_1d(to_dates(settle, "settle")), (n,))
    mat = np.broadcast_to(np.atleast_1d(to_dates(maturity, "maturity")), (n,))
    cpn = np.broadcast_to(cpn, (n,))
    freq = np.broadcast_to(np.atleast_1d(np.asarray(frequency, dtype=np.int64)), (n,))

    days_to_next = day_count_days(stl, grid.next, day_count, termination=mat)
    days_in_period = day_count_days(grid.previous, grid.next, day_count, termination=mat)
    if (days_in_period <= 0).any():
        raise InvalidInputError("coupon period has a non-positive length under the day count")
    left = days_to_next / days_in_period

    if day_count is DayCount.ACT_ACT_ICMA:
        accrued = (
            FACE
            * cpn
            * year_fraction(
                grid.previous,
                stl,
                day_count,
                ref_start=grid.previous,
                ref_end=grid.next,
                frequency=freq,
            )
        )
    else:
        accrued = FACE * cpn * year_fraction(grid.previous, stl, day_count, termination=mat)

    j = np.arange(grid.dates.shape[1], dtype=np.int64)[None, :]
    amount = np.where(grid.valid, (FACE * cpn / freq)[:, None], 0.0)
    last = grid.valid & (j == (grid.count - 1)[:, None])
    amount = np.where(last, amount + FACE, amount)

    if convention.time_basis is TimeBasis.PERIOD:
        time = (left[:, None] + j) / freq[:, None]
    else:
        pay = grid.dates if calendar is None else calendar.adjust(grid.dates, business_day)
        pay = np.maximum(pay, stl[:, None])
        time = year_fraction(stl[:, None], pay, convention.time_day_count)
    time = np.where(grid.valid, time, 0.0)

    annual = convention.compounding is Compounding.ANNUAL
    scale = np.ones((n, 1)) if annual else (1.0 / freq)[:, None].astype(np.float64)
    simple = np.zeros((n, 1), dtype=bool)
    if convention.simple_last_period:
        simple = (grid.count == 1)[:, None]
    longest = time.max(axis=1)
    floor = np.where(simple[:, 0], -1.0 / np.maximum(longest, 1e-12), -1.0 / scale[:, 0])
    return CashflowGrid(
        amount=amount.astype(np.float64),
        time=np.asarray(time, dtype=np.float64),
        accrued=np.asarray(accrued, dtype=np.float64),
        scale=scale,
        simple=simple,
        floor=np.asarray(floor, dtype=np.float64),
        coupon=np.asarray(cpn, dtype=np.float64),
    )


def discount_terms(
    grid: CashflowGrid, yields: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    r"""Discount factor and its first and second derivatives in the yield.

    Formulas, with :math:`a` the scale and :math:`b = 1 + a y`:
    :math:`DF = b^{-t/a}`, :math:`DF' = -t\,b^{-t/a - 1}`,
    :math:`DF'' = t\,(t + a)\,b^{-t/a - 2}` (since :math:`d b/dy = a`). With simple interest
    :math:`DF = 1/(1 + y t)`, :math:`DF' = -t/(1 + y t)^2`, :math:`DF'' = 2t^2/(1 + y t)^3`.

    Args:
        grid: Output of :func:`build_cashflows`.
        yields: ``(n,)`` yields.

    Returns:
        ``(df, d1, d2)``, each ``(n, K)``.
    """
    y = np.asarray(yields, dtype=np.float64)[:, None]
    t = grid.time
    a = grid.scale
    with np.errstate(all="ignore"):
        base = 1.0 + a * y
        expo = -t / a
        df = base**expo
        d1 = -t * base ** (expo - 1.0)
        d2 = t * (t + a) * base ** (expo - 2.0)
        denom = 1.0 + y * t
        s_df = 1.0 / denom
        s_d1 = -t / denom**2
        s_d2 = 2.0 * t**2 / denom**3
    simple = grid.simple
    return (
        np.where(simple, s_df, df),
        np.where(simple, s_d1, d1),
        np.where(simple, s_d2, d2),
    )


def weighted_sum(grid: CashflowGrid, terms: FloatArray) -> FloatArray:
    r"""Row sums :math:`\sum_j A_j\,x_j`, with cash flows of zero amount contributing 0.

    A zero amount (padding, or the intermediate coupons of a zero-coupon bond) times an
    overflowed discount factor would be ``0 * inf = NaN``; it is defined as 0 here, and a
    positive amount times ``inf`` stays ``inf`` (the price really diverges at the floor).
    """
    with np.errstate(all="ignore"):
        return np.asarray(np.where(grid.amount > 0.0, grid.amount * terms, 0.0).sum(axis=1))


def dirty_price(grid: CashflowGrid, yields: FloatArray) -> FloatArray:
    r"""Dirty price :math:`P_d(y) = \sum_j A_j\,DF(y, t_j)` per 100 face."""
    df, _, _ = discount_terms(grid, yields)
    return weighted_sum(grid, df)  # near the yield floor the price is legitimately huge


def _broadcast_yields(grid: CashflowGrid, yields: Any) -> FloatArray:
    y = np.atleast_1d(np.asarray(yields, dtype=np.float64))
    if not np.isfinite(y).all():
        raise InvalidInputError("yield contains NaN or infinity")
    out = np.broadcast_to(y, (grid.amount.shape[0],)).copy()
    below = out <= grid.floor
    if below.any():
        i = int(np.flatnonzero(below)[0])
        raise InvalidInputError(
            f"yield {float(out[i])!r} is at or below the lowest admissible yield "
            f"{float(grid.floor[i])!r}"
        )
    return out


def accrued_interest_batch(
    maturity: Any,
    settle: Any,
    coupon: Any,
    frequency: Any = 1,
    *,
    day_count: DayCount = DEFAULT_DAY_COUNT,
) -> FloatArray:
    r"""Accrued interest per 100 face: :math:`AI = 100\,c\,\tau(P, S)`."""
    return build_cashflows(maturity, settle, coupon, frequency, day_count=day_count).accrued


def price_from_yield_batch(
    maturity: Any,
    settle: Any,
    coupon: Any,
    yields: Any,
    frequency: Any = 1,
    *,
    day_count: DayCount = DEFAULT_DAY_COUNT,
    convention: YieldConvention = DEFAULT_CONVENTION,
    clean: bool = True,
    calendar: HolidayCalendar | None = None,
    business_day: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
) -> FloatArray:
    r"""Price per 100 face from yields.

    Formula: :math:`P_d = \sum_j A_j\,DF(y, t_j)` and :math:`P_c = P_d - AI`.

    Args:
        maturity: Maturity dates.
        settle: Settlement dates.
        coupon: Annual coupon rates as decimal fractions.
        yields: Yields as decimal fractions.
        frequency: Coupons per year (1, 2, 4 or 12).
        day_count: Day count for accrued interest and the coupon-period fraction.
        convention: Yield convention.
        clean: Return the clean price if true, else the dirty price.
        calendar: Holiday calendar for payment dates, or ``None``.
        business_day: Business-day convention for payment dates.

    Returns:
        ``(n,)`` prices.

    Raises:
        InvalidInputError: On malformed inputs (see :func:`build_cashflows`) or a yield at or
            below the singularity of the discount factor.
    """
    grid = build_cashflows(
        maturity,
        settle,
        coupon,
        frequency,
        day_count=day_count,
        convention=convention,
        calendar=calendar,
        business_day=business_day,
    )
    y = _broadcast_yields(grid, yields)
    dirty = dirty_price(grid, y)
    return dirty - grid.accrued if clean else dirty


def _bracket(
    grid: CashflowGrid, target_dirty: FloatArray
) -> tuple[FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    """Find ``lo``, ``hi`` with ``P(lo) > target > P(hi)``; flag rows where none exists."""
    n = target_dirty.size
    lo = grid.floor + np.maximum(1e-10, 1e-10 * np.abs(grid.floor))
    hi = np.full(n, 1.0)
    for _ in range(80):
        need = dirty_price(grid, hi) > target_dirty
        if not need.any():
            break
        hi = np.where(need, hi * 2.0, hi)
    ok = (dirty_price(grid, lo) > target_dirty) & (dirty_price(grid, hi) < target_dirty)
    return lo, hi, np.asarray(ok)


def yield_from_price_batch(
    maturity: Any,
    settle: Any,
    coupon: Any,
    price: Any,
    frequency: Any = 1,
    *,
    day_count: DayCount = DEFAULT_DAY_COUNT,
    convention: YieldConvention = DEFAULT_CONVENTION,
    clean: bool = True,
    calendar: HolidayCalendar | None = None,
    business_day: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
    tol: float = DEFAULT_TOLERANCE,
    on_fail: Literal["raise", "nan"] = "raise",
) -> FloatArray:
    r"""Yield from price per 100 face, by bracketed Newton iterations.

    Formula: the root :math:`y` of :math:`P_d(y) - (P_\text{quoted} + AI\cdot[\text{clean}])
    = 0`. :math:`P_d` is strictly decreasing in :math:`y` on :math:`y > -1/a` (all cash flows
    are positive), so the root is unique; the bracket is :math:`[-1/a + \epsilon, h]` with
    :math:`h` doubled from 100 % until the price falls below the target. See
    :mod:`solver` for the iteration.

    Args:
        maturity: Maturity dates.
        settle: Settlement dates.
        coupon: Annual coupon rates as decimal fractions.
        price: Quoted prices per 100 face; must be positive and finite.
        frequency: Coupons per year.
        day_count: Day count for accrued interest and the coupon-period fraction.
        convention: Yield convention.
        clean: True if ``price`` is clean (accrued interest is added before solving).
        calendar: Holiday calendar for payment dates, or ``None``.
        business_day: Business-day convention for payment dates.
        tol: Absolute tolerance on the yield (a decimal fraction).
        on_fail: ``"raise"`` to raise :class:`SolverError` if any row has no solution, or
            ``"nan"`` to return NaN for those rows.

    Returns:
        ``(n,)`` yields as decimal fractions.

    Raises:
        InvalidInputError: On malformed inputs, including a non-positive or NaN price.
        SolverError: If a row has no yield that reproduces the price (``on_fail="raise"``).
    """
    grid = build_cashflows(
        maturity,
        settle,
        coupon,
        frequency,
        day_count=day_count,
        convention=convention,
        calendar=calendar,
        business_day=business_day,
    )
    n = grid.amount.shape[0]
    quoted = np.broadcast_to(np.atleast_1d(np.asarray(price, dtype=np.float64)), (n,))
    if not np.isfinite(quoted).all() or (quoted <= 0).any():
        raise InvalidInputError("price must be positive and finite (per 100 face value)")
    target = quoted + grid.accrued if clean else quoted.copy()
    lo, hi, ok = _bracket(grid, target)

    last_time = np.maximum(grid.time.max(axis=1), 1e-3)
    start = (grid.coupon * FACE + (FACE - target) / last_time) / ((FACE + target) / 2.0)

    def function(x: FloatArray) -> tuple[FloatArray, FloatArray]:
        df, d1, _ = discount_terms(grid, x)
        value = weighted_sum(grid, df) - target
        slope = weighted_sum(grid, d1)
        return np.asarray(value), np.asarray(slope)

    safe_lo = np.where(ok, lo, 0.0)
    safe_hi = np.where(ok, hi, 1.0)
    result = solve_decreasing(function, safe_lo, safe_hi, start, tol=tol)
    residual = np.abs(function(result.root)[0])
    good = ok & result.converged & (residual <= 1e-8 * np.maximum(target, 1.0))
    if on_fail == "raise" and not good.all():
        i = int(np.flatnonzero(~good)[0])
        raise SolverError(
            f"no yield reproduces price {float(quoted[i])!r} for row {i} "
            f"({int((~good).sum())} of {n} rows failed); the price is outside the range of "
            f"prices attainable with yields above {float(grid.floor[i])!r}"
        )
    return np.where(good, result.root, np.nan)


@dataclass(frozen=True)
class RiskMeasures:
    """Price and sensitivity measures per 100 face value.

    Attributes:
        dirty: Dirty price.
        clean: Clean price.
        accrued: Accrued interest.
        macaulay: Macaulay duration in years.
        modified: Modified duration in years.
        convexity: Convexity, :math:`P_d''/P_d` (per unit yield squared).
        dv01: Fall in price per 100 face for a one basis point rise in yield.
    """

    dirty: FloatArray
    clean: FloatArray
    accrued: FloatArray
    macaulay: FloatArray
    modified: FloatArray
    convexity: FloatArray
    dv01: FloatArray


def risk_measures_batch(
    maturity: Any,
    settle: Any,
    coupon: Any,
    yields: Any,
    frequency: Any = 1,
    *,
    day_count: DayCount = DEFAULT_DAY_COUNT,
    convention: YieldConvention = DEFAULT_CONVENTION,
    calendar: HolidayCalendar | None = None,
    business_day: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
) -> RiskMeasures:
    r"""Prices, durations, convexity and DV01 at the given yields.

    Formulas (derivatives in the yield :math:`y`, analytic):

    * :math:`D_\text{mod} = -\sum_j A_j DF'_j / P_d`
    * :math:`D_\text{mac} = \sum_j t_j A_j DF_j / P_d`
    * :math:`C = \sum_j A_j DF''_j / P_d`
    * :math:`\text{DV01} = D_\text{mod}\,P_d \cdot 10^{-4}`

    For ``PERIODIC`` compounding :math:`D_\text{mod} = D_\text{mac}/(1 + y/f)`.
    """
    grid = build_cashflows(
        maturity,
        settle,
        coupon,
        frequency,
        day_count=day_count,
        convention=convention,
        calendar=calendar,
        business_day=business_day,
    )
    y = _broadcast_yields(grid, yields)
    df, d1, d2 = discount_terms(grid, y)
    dirty = (grid.amount * df).sum(axis=1)
    modified = -(grid.amount * d1).sum(axis=1) / dirty
    macaulay = (grid.amount * grid.time * df).sum(axis=1) / dirty
    convexity = (grid.amount * d2).sum(axis=1) / dirty
    return RiskMeasures(
        dirty=dirty,
        clean=dirty - grid.accrued,
        accrued=grid.accrued,
        macaulay=macaulay,
        modified=modified,
        convexity=convexity,
        dv01=modified * dirty * 1e-4,
    )
