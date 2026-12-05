r"""Map a yield interval to a clean-price interval through the pricing core.

Clean price :math:`P(y)` is strictly decreasing in yield for a fixed bond and settlement
(positive cash flows, discount factors fall as :math:`y` rises). Therefore

.. math:: y \in [L, U] \;\Longleftrightarrow\; P(y) \in [P(U), P(L)].

Empirical coverage of the price interval equals coverage of the yield interval on every
row where both prices are finite. That identity is proved by
``tests/uncertainty/test_price_interval.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from yubi_valuation.eval.metrics import prices_from_yields


@dataclass(frozen=True)
class PriceInterval:
    """Clean-price bounds per 100 face corresponding to a yield interval."""

    lower: npt.NDArray[np.float64]
    upper: npt.NDArray[np.float64]


def yield_interval_to_price(
    frame: pd.DataFrame,
    yield_lower_pct: npt.NDArray[np.floating] | pd.Series,
    yield_upper_pct: npt.NDArray[np.floating] | pd.Series,
    master: pd.DataFrame,
) -> PriceInterval:
    """Convert ``[L, U]`` in yield percent to ``[P(U), P(L)]`` in clean price.

    Rows where either mapped price is non-finite keep NaN bounds.
    """
    y_lo = pd.Series(np.asarray(yield_lower_pct, dtype=float), index=frame.index)
    y_hi = pd.Series(np.asarray(yield_upper_pct, dtype=float), index=frame.index)
    # Monotone decreasing: lower price ↔ higher yield.
    p_at_hi = prices_from_yields(frame, y_hi, master)
    p_at_lo = prices_from_yields(frame, y_lo, master)
    return PriceInterval(
        lower=np.asarray(p_at_hi, dtype=float),
        upper=np.asarray(p_at_lo, dtype=float),
    )


def coverage_mask(
    y_true: npt.NDArray[np.floating] | pd.Series,
    lower: npt.NDArray[np.floating],
    upper: npt.NDArray[np.floating],
) -> npt.NDArray[np.bool_]:
    """Boolean coverage; non-finite true or bound → False."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return np.asarray(
        np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi) & (y >= lo) & (y <= hi),
        dtype=bool,
    )
