r"""Scalar bond analytics: accrued interest, price, yield, duration, convexity, DV01.

Thin, typed wrappers over :mod:`yubi_valuation.pricing.batch`; the maths lives there so the
scalar and the batch results are the same numbers. All prices are per 100 of face value and
all yields are decimal fractions (0.0905 is 9.05 %).

Quoted prices are rounded to 4 decimals and yields to 4 decimals in percent by the Indian
market; pass ``round_places`` to apply the half-up decimal rule of
:mod:`yubi_valuation.pricing.rounding`. The default is *no* rounding so that round trips are
exact.
"""

from __future__ import annotations

import datetime as dt

from yubi_valuation.pricing.batch import (
    RiskMeasures,
    accrued_interest_batch,
    price_from_yield_batch,
    risk_measures_batch,
    yield_from_price_batch,
)
from yubi_valuation.pricing.conventions import DEFAULT_CONVENTION, Bond, YieldConvention
from yubi_valuation.pricing.rounding import round_half_up
from yubi_valuation.pricing.solver import DEFAULT_TOLERANCE


def _common(bond: Bond) -> dict[str, object]:
    return {
        "day_count": bond.day_count,
        "calendar": bond.calendar,
        "business_day": bond.business_day,
    }


def accrued_interest(bond: Bond, settle: dt.date) -> float:
    r"""Accrued interest per 100 face at ``settle``.

    Formula: :math:`AI = 100\,c\,\tau(P, S)`, where :math:`P` is the last coupon date on
    or before settlement :math:`S` and :math:`\tau` the bond's day-count year fraction
    (``ACT_ACT_ICMA``: :math:`100\,c\,(S-P)/(f\,(C_0-P))`). It is zero on a coupon date.

    Raises:
        InvalidInputError: If the maturity is not after ``settle``.
    """
    out = accrued_interest_batch(
        bond.maturity, settle, bond.coupon, bond.frequency, day_count=bond.day_count
    )
    return float(out[0])


def price_from_yield(
    bond: Bond,
    yield_: float,
    settle: dt.date,
    *,
    convention: YieldConvention = DEFAULT_CONVENTION,
    clean: bool = True,
    round_places: int | None = None,
) -> float:
    r"""Price per 100 face implied by a yield.

    Formula: dirty :math:`P_d = \sum_j A_j\,DF(y, t_j)` with :math:`A_j = 100\,c/f` plus
    100 at maturity; clean :math:`P_c = P_d - AI`. On a coupon date with
    :math:`y = c` and ``PERIODIC`` compounding the clean price is exactly 100.

    Args:
        bond: The bond.
        yield_: Yield as a decimal fraction.
        settle: Settlement date.
        convention: Yield convention.
        clean: Return clean (default) or dirty price.
        round_places: Round half-up to this many decimals (market quote precision is 4).

    Raises:
        InvalidInputError: On a NaN yield, a yield at or below the discount-factor
            singularity, or a maturity not after ``settle``.
    """
    price = price_from_yield_batch(
        bond.maturity,
        settle,
        bond.coupon,
        yield_,
        bond.frequency,
        convention=convention,
        clean=clean,
        **_common(bond),  # type: ignore[arg-type]
    )
    value = float(price[0])
    return value if round_places is None else round_half_up(value, round_places)


def yield_from_price(
    bond: Bond,
    price: float,
    settle: dt.date,
    *,
    convention: YieldConvention = DEFAULT_CONVENTION,
    clean: bool = True,
    tol: float = DEFAULT_TOLERANCE,
) -> float:
    r"""Yield implied by a price per 100 face.

    Formula: the root of :math:`P_d(y) - P_\text{target} = 0` with
    :math:`P_\text{target} = P_\text{quoted} + AI` for a clean quote. Newton's method is
    safeguarded by bisection on a bracket (see :mod:`yubi_valuation.pricing.solver`);
    tolerance ``tol`` (default 1e-12) is on the yield.

    Raises:
        InvalidInputError: On a non-positive or NaN price, or a maturity not after ``settle``.
        SolverError: If no yield reproduces the price.
    """
    out = yield_from_price_batch(
        bond.maturity,
        settle,
        bond.coupon,
        price,
        bond.frequency,
        convention=convention,
        clean=clean,
        tol=tol,
        **_common(bond),  # type: ignore[arg-type]
    )
    return float(out[0])


def dirty_from_clean(bond: Bond, clean_price: float, settle: dt.date) -> float:
    """Dirty price: :math:`P_d = P_c + AI`."""
    return clean_price + accrued_interest(bond, settle)


def clean_from_dirty(bond: Bond, dirty_price: float, settle: dt.date) -> float:
    """Clean price: :math:`P_c = P_d - AI`."""
    return dirty_price - accrued_interest(bond, settle)


def risk_measures(
    bond: Bond,
    yield_: float,
    settle: dt.date,
    *,
    convention: YieldConvention = DEFAULT_CONVENTION,
) -> RiskMeasures:
    """All risk measures at once; each field is a length-one array.

    Formulas: see :func:`modified_duration`, :func:`convexity` and :func:`dv01`.
    """
    return risk_measures_batch(
        bond.maturity,
        settle,
        bond.coupon,
        yield_,
        bond.frequency,
        convention=convention,
        **_common(bond),  # type: ignore[arg-type]
    )


def macaulay_duration(
    bond: Bond, yield_: float, settle: dt.date, *, convention: YieldConvention = DEFAULT_CONVENTION
) -> float:
    r"""Macaulay duration in years: :math:`D_\text{mac} = \sum_j t_j A_j DF_j / P_d`."""
    return float(risk_measures(bond, yield_, settle, convention=convention).macaulay[0])


def modified_duration(
    bond: Bond, yield_: float, settle: dt.date, *, convention: YieldConvention = DEFAULT_CONVENTION
) -> float:
    r"""Modified duration in years: :math:`D_\text{mod} = -P_d'(y)/P_d`.

    For periodic compounding this equals :math:`D_\text{mac}/(1 + y/f)`.
    """
    return float(risk_measures(bond, yield_, settle, convention=convention).modified[0])


def convexity(
    bond: Bond, yield_: float, settle: dt.date, *, convention: YieldConvention = DEFAULT_CONVENTION
) -> float:
    r"""Convexity :math:`C = P_d''(y)/P_d`.

    It enters the price move as
    :math:`\Delta P/P \approx -D\,\Delta y + \tfrac12 C\,\Delta y^2`.
    """
    return float(risk_measures(bond, yield_, settle, convention=convention).convexity[0])


def dv01(
    bond: Bond, yield_: float, settle: dt.date, *, convention: YieldConvention = DEFAULT_CONVENTION
) -> float:
    r"""DV01: fall in price per 100 face for a +1 bp move, :math:`D_\text{mod}\,P_d\,10^{-4}`."""
    return float(risk_measures(bond, yield_, settle, convention=convention).dv01[0])
