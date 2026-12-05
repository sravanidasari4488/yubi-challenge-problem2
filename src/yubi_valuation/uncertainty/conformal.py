r"""Split conformal prediction with a normalised absolute residual score.

Score for a calibration point :math:`i`:

.. math:: s_i = \frac{|y_i - \hat y_i|}{\hat\sigma(x_i)}

with :math:`\hat\sigma(x_i) > 0` from the residual-scale model. At miscoverage level
:math:`\alpha`, the split-conformal quantile is the empirical quantile of the calibration
scores at index

.. math:: q = s_{(k)},\qquad k = \left\lceil (n+1)(1-\alpha) \right\rceil

(1-based rank, clipped to :math:`n`). The prediction interval is

.. math:: \hat y(x) \pm q\cdot\hat\sigma(x).

Under exchangeability of calibration and test scores this has finite-sample marginal
coverage at least :math:`1-\alpha`. Time-series data violate exchangeability; see
:mod:`yubi_valuation.uncertainty.adaptive`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

DEFAULT_ALPHA = 0.1


def normalised_scores(
    y_true: npt.NDArray[np.floating] | pd.Series,
    y_hat: npt.NDArray[np.floating] | pd.Series,
    sigma_hat: npt.NDArray[np.floating] | pd.Series,
) -> npt.NDArray[np.float64]:
    r"""Normalised absolute residual ``|y - y_hat| / sigma_hat`` (floored sigma)."""
    y = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_hat, dtype=float)
    sig = np.maximum(np.asarray(sigma_hat, dtype=float), 1e-8)
    return np.asarray(np.abs(y - pred) / sig, dtype=np.float64)


def conformal_quantile(scores: npt.NDArray[np.floating], alpha: float) -> float:
    r"""Empirical quantile at rank :math:`\lceil (n+1)(1-\alpha)\rceil` (clipped to n)."""
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return float("nan")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = s.size
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    ordered = np.sort(s)
    return float(ordered[rank - 1])


@dataclass(frozen=True)
class ConformalInterval:
    """Symmetric normalised-conformal interval in the same units as ``y_hat``."""

    lower: npt.NDArray[np.float64]
    upper: npt.NDArray[np.float64]
    q: float
    alpha: float


def predict_interval(
    y_hat: npt.NDArray[np.floating] | pd.Series,
    sigma_hat: npt.NDArray[np.floating] | pd.Series,
    q: float,
    *,
    alpha: float = DEFAULT_ALPHA,
) -> ConformalInterval:
    r"""Interval ``y_hat +/- q * sigma_hat``."""
    pred = np.asarray(y_hat, dtype=float)
    sig = np.maximum(np.asarray(sigma_hat, dtype=float), 1e-8)
    half = q * sig
    return ConformalInterval(
        lower=pred - half, upper=pred + half, q=float(q), alpha=float(alpha)
    )
