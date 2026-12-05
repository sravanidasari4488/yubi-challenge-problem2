r"""Adaptive Conformal Inference (ACI) for non-exchangeable time series.

**Why exchangeability fails.** Split conformal coverage proofs need the calibration and
test scores to be exchangeable (any permutation equally likely). Bond yields are a time
series: a Monday's residuals are closer to Tuesday's than to last month's, volatility
clusters, and a policy shock shifts the whole book. Conditioning on the past, the next
score is not exchangeable with the calibration bag, so a fixed quantile can undercover
after a regime change and overcover in quiet markets.

**ACI as the remedy.** Gibbs & Candès (2021) track a time-varying miscoverage level

.. math:: \alpha_{t+1} = \alpha_t + \gamma\bigl(\alpha - \operatorname{err}_t\bigr)

where :math:`\operatorname{err}_t = 1` if :math:`y_t` falls outside the interval built at
:math:`\alpha_t`, else 0, and :math:`\gamma > 0` is a step size. Because the conformal
quantile uses rank :math:`\lceil(n+1)(1-\alpha_t)\rceil`, a *smaller* :math:`\alpha_t`
gives a *larger* quantile and wider intervals. If the method undercovers
(:math:`\operatorname{err}_t = 1`), :math:`\alpha_t` falls and intervals widen; if it
overcovers, :math:`\alpha_t` rises and intervals shrink. Long-run average coverage
converges to the target :math:`1-\alpha` without assuming exchangeability.

Here ACI updates a global :math:`\alpha_t` while intervals remain Mondrian
(group-conditional scores); only the quantile *level* moves with :math:`\alpha_t`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from yubi_valuation.uncertainty.conformal import DEFAULT_ALPHA
from yubi_valuation.uncertainty.mondrian import MondrianConformal, predict_mondrian

DEFAULT_GAMMA = 0.05


@dataclass
class ACIState:
    """Running ACI miscoverage level and a short history for diagnostics."""

    alpha_target: float
    gamma: float
    alpha_t: float
    history: list[dict[str, float]] = field(default_factory=list)

    def update(self, erred: bool) -> float:
        """Apply one ACI step; returns the new ``alpha_t`` (clipped to ``(1e-4, 1-1e-4)``)."""
        err = 1.0 if erred else 0.0
        self.alpha_t = float(
            np.clip(self.alpha_t + self.gamma * (self.alpha_target - err), 1e-4, 1.0 - 1e-4)
        )
        self.history.append({"err": err, "alpha_t": self.alpha_t})
        return self.alpha_t


def init_aci(*, alpha: float = DEFAULT_ALPHA, gamma: float = DEFAULT_GAMMA) -> ACIState:
    """Start ACI at the target miscoverage level."""
    return ACIState(alpha_target=alpha, gamma=gamma, alpha_t=alpha)


def apply_aci_path(
    fitted: MondrianConformal,
    y_hat: pd.Series,
    sigma_hat: pd.Series,
    keys: pd.Series,
    y_true: pd.Series,
    *,
    state: ACIState | None = None,
    alpha: float = DEFAULT_ALPHA,
    gamma: float = DEFAULT_GAMMA,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], ACIState]:
    """Walk rows in time order, building Mondrian intervals with a moving ``alpha_t``.

    Rows must already be sorted by ``valuation_date`` (stable). Coverage feedback uses
    ``y_true`` after each interval is formed — the online ACI update.
    """
    aci = state if state is not None else init_aci(alpha=alpha, gamma=gamma)
    n = len(y_hat)
    lower = np.empty(n)
    upper = np.empty(n)
    # Process one row at a time so alpha_t is causal.
    for i in range(n):
        interval, _ = predict_mondrian(
            fitted,
            y_hat.iloc[i : i + 1],
            sigma_hat.iloc[i : i + 1],
            keys.iloc[i : i + 1],
            alpha=aci.alpha_t,
        )
        lower[i] = interval.lower[0]
        upper[i] = interval.upper[0]
        y = float(y_true.iloc[i])
        erred = not (interval.lower[0] <= y <= interval.upper[0])
        aci.update(erred)
    return lower, upper, aci
