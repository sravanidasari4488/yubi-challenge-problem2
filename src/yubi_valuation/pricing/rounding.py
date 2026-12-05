"""Decimal-safe rounding for quoted prices and yields.

Binary floating point cannot represent most decimals, so ``round(2.675, 2)`` gives ``2.67``
although the decimal value is exactly halfway and the market rule is round-half-up. The
functions here round the *shortest decimal representation* of the float (``repr``), which is
the number a person would have typed, using ``decimal.ROUND_HALF_UP``.

Indian debt markets quote clean prices per 100 face value to 4 decimal places and yields in
percent to 4 decimal places; the NSDL files follow that precision.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import overload

import numpy as np
import numpy.typing as npt

from yubi_valuation.pricing.errors import InvalidInputError

PRICE_PLACES = 4
"""Decimal places of a clean price per 100 face value."""

YIELD_PERCENT_PLACES = 4
"""Decimal places of a yield quoted in percent."""


def _round_one(value: float, places: int) -> float:
    if not np.isfinite(value):
        return float(value)
    quantum = Decimal(1).scaleb(-places)
    return float(Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_UP))


@overload
def round_half_up(value: float, places: int) -> float: ...


@overload
def round_half_up(value: npt.NDArray[np.float64], places: int) -> npt.NDArray[np.float64]: ...


def round_half_up(
    value: float | npt.NDArray[np.float64], places: int
) -> float | npt.NDArray[np.float64]:
    r"""Round to ``places`` decimals, ties away from zero, on the decimal representation.

    Formula: with :math:`d = \mathrm{Decimal}(\mathrm{repr}(x))` and
    :math:`q = 10^{-\text{places}}`, the result is
    :math:`\mathrm{sign}(d)\,\lfloor |d|/q + 1/2 \rfloor\, q`, evaluated in exact decimal
    arithmetic. Non-finite values are returned unchanged.

    Args:
        value: A float or an array of floats.
        places: Number of decimal places, between 0 and 12.

    Returns:
        The rounded value, with the same shape as the input.

    Raises:
        InvalidInputError: If ``places`` is outside 0-12.
    """
    if not isinstance(places, int) or isinstance(places, bool) or not 0 <= places <= 12:
        raise InvalidInputError(f"places must be an integer between 0 and 12, got {places!r}")
    if isinstance(value, np.ndarray):
        flat = np.asarray(value, dtype=np.float64).ravel()
        out = np.fromiter((_round_one(v, places) for v in flat), dtype=np.float64, count=flat.size)
        return out.reshape(value.shape)
    return _round_one(float(value), places)


def round_price(price: float, places: int = PRICE_PLACES) -> float:
    """Round a clean price per 100 to the market quote precision (half-up).

    Formula: ``round_half_up(price, places)``.
    """
    return round_half_up(price, places)


def round_yield(yield_decimal: float, percent_places: int = YIELD_PERCENT_PLACES) -> float:
    r"""Round a yield (a decimal fraction) to the market quote precision in percent.

    Formula: :math:`\mathrm{round\_half\_up}(100\,y,\ p)/100`, so 0.07234567 with
    ``p = 4`` becomes 0.072346 (7.2346 %). The scaling by 100 is done in decimal
    arithmetic, so a yield that is exactly halfway in percent rounds up.
    """
    if not np.isfinite(yield_decimal):
        return float(yield_decimal)
    quantum = Decimal(1).scaleb(-percent_places)
    percent = Decimal(repr(float(yield_decimal))).scaleb(2)
    return float(percent.quantize(quantum, rounding=ROUND_HALF_UP).scaleb(-2))
