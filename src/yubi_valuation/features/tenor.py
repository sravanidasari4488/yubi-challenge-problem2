r"""Residual tenor and tenor buckets.

Residual tenor in years for bond :math:`b` valued on date :math:`t`:

.. math:: T_b(t) = \max\bigl(0,\ (M_b - t)\cdot 365^{-1}\bigr)

where :math:`M_b` is the maturity date. Tenor buckets (closed on the right except the last):

* ``0_1``: :math:`T \le 1`
* ``1_3``: :math:`1 < T \le 3`
* ``3_5``: :math:`3 < T \le 5`
* ``5_10``: :math:`5 < T \le 10`
* ``10_plus``: :math:`T > 10`
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from yubi_valuation.features.asof import require_as_of

DAYS_PER_YEAR = 365.0
TENOR_EDGES: tuple[float, ...] = (1.0, 3.0, 5.0, 10.0)
TENOR_LABELS: tuple[str, ...] = ("0_1", "1_3", "3_5", "5_10", "10_plus")


def residual_tenor_years(
    maturity: pd.Series | npt.NDArray[np.datetime64], as_of: pd.Timestamp | str
) -> npt.NDArray[np.float64]:
    r""":math:`T = \max(0, (M - t)/365)` in years for each maturity."""
    t = require_as_of(as_of)
    mat = pd.to_datetime(maturity)
    days = (mat - t).dt.days.to_numpy(dtype=float)
    return np.asarray(np.maximum(days / DAYS_PER_YEAR, 0.0), dtype=np.float64)


def tenor_bucket(tenor_years: npt.NDArray[np.float64] | pd.Series) -> npt.NDArray[np.str_]:
    """Map residual tenor in years to a bucket label."""
    t = np.asarray(tenor_years, dtype=float)
    out = np.full(t.shape, TENOR_LABELS[-1], dtype=object)
    out[t <= TENOR_EDGES[0]] = TENOR_LABELS[0]
    out[(t > TENOR_EDGES[0]) & (t <= TENOR_EDGES[1])] = TENOR_LABELS[1]
    out[(t > TENOR_EDGES[1]) & (t <= TENOR_EDGES[2])] = TENOR_LABELS[2]
    out[(t > TENOR_EDGES[2]) & (t <= TENOR_EDGES[3])] = TENOR_LABELS[3]
    out[np.isnan(t)] = "unknown"
    return out.astype(str)
