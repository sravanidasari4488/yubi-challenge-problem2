r"""Nelson-Siegel base curve with random-walk level / slope / curvature factors.

The continuously compounded zero rate at tenor :math:`\tau` (years) is

.. math::
   y(\tau) = \beta_0
           + \beta_1\,\frac{1-e^{-\tau/\lambda}}{\tau/\lambda}
           + \beta_2\Bigl(\frac{1-e^{-\tau/\lambda}}{\tau/\lambda}
                          - e^{-\tau/\lambda}\Bigr)

with fixed decay :math:`\lambda` and factors :math:`(\beta_0,\beta_1,\beta_2)` that
evolve as independent Gaussian random walks (one step per trading day). Units are
**percent** per annum, matching the rest of the library.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

DEFAULT_LAMBDA = 1.5
DEFAULT_BETA0 = 6.8
DEFAULT_BETA1 = -1.2
DEFAULT_BETA2 = 0.4
DEFAULT_RW_SIGMA = (0.03, 0.02, 0.025)  # daily RW vols for (β0, β1, β2) in pct


@dataclass(frozen=True)
class NelsonSiegelParams:
    """One day's Nelson-Siegel factor triple plus the decay parameter."""

    beta0: float
    beta1: float
    beta2: float
    lam: float = DEFAULT_LAMBDA

    def yield_pct(self, tenor_years: float | npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
        """Zero rate in percent for one or many tenors."""
        tau = np.asarray(tenor_years, dtype=float)
        out = np.empty_like(tau, dtype=np.float64)
        flat = tau <= 1e-8
        out[flat] = self.beta0 + self.beta1
        live = ~flat
        if live.any():
            x = tau[live] / self.lam
            loading1 = (1.0 - np.exp(-x)) / x
            loading2 = loading1 - np.exp(-x)
            out[live] = self.beta0 + self.beta1 * loading1 + self.beta2 * loading2
        return out


def random_walk_factors(
    n_days: int,
    *,
    seed: int,
    beta0: float = DEFAULT_BETA0,
    beta1: float = DEFAULT_BETA1,
    beta2: float = DEFAULT_BETA2,
    rw_sigma: tuple[float, float, float] = DEFAULT_RW_SIGMA,
    shock_day: int | None = None,
    shock_bp: float = 0.0,
) -> npt.NDArray[np.float64]:
    r"""``(n_days, 3)`` factor path; optional parallel level shock of ``shock_bp`` bps.

    The shock is applied to :math:`\\beta_0` from ``shock_day`` inclusive onward
    (``shock_bp`` is converted from basis points to percent: 100 bp → +1.0).
    """
    if n_days < 1:
        raise ValueError(f"n_days must be >= 1, got {n_days}")
    rng = np.random.default_rng(seed)
    path = np.empty((n_days, 3), dtype=np.float64)
    path[0] = (beta0, beta1, beta2)
    noise = rng.normal(0.0, 1.0, size=(n_days - 1, 3)) * np.asarray(rw_sigma, dtype=float)
    for t in range(1, n_days):
        path[t] = path[t - 1] + noise[t - 1]
    if shock_day is not None:
        if not 0 <= shock_day < n_days:
            raise ValueError(f"shock_day out of range: {shock_day}")
        path[shock_day:, 0] += shock_bp / 100.0
    return path


def factor_frame(
    days: pd.DatetimeIndex | list[pd.Timestamp],
    path: npt.NDArray[np.float64],
    *,
    lam: float = DEFAULT_LAMBDA,
) -> pd.DataFrame:
    """Long table of Nelson-Siegel factors indexed by trading day."""
    days_ts = pd.DatetimeIndex(pd.to_datetime(list(days)))
    if len(days_ts) != len(path):
        raise ValueError("days and path length differ")
    return pd.DataFrame(
        {
            "trade_date": days_ts,
            "beta0": path[:, 0],
            "beta1": path[:, 1],
            "beta2": path[:, 2],
            "lam": lam,
        }
    )


def ns_yield(
    tenor_years: float | npt.NDArray[np.floating],
    beta0: float,
    beta1: float,
    beta2: float,
    *,
    lam: float = DEFAULT_LAMBDA,
) -> npt.NDArray[np.float64]:
    """Convenience wrapper around :meth:`NelsonSiegelParams.yield_pct`."""
    return NelsonSiegelParams(beta0, beta1, beta2, lam).yield_pct(tenor_years)
