r"""Adaptive Conformal Inference (ACI) for non-exchangeable time series.

**Why exchangeability fails.** Split conformal coverage proofs need the calibration and
test scores to be exchangeable (any permutation equally likely). Bond yields are a time
series: a Monday's residuals are closer to Tuesday's than to last month's, volatility
clusters, and a policy shock shifts the whole book. Conditioning on the past, the next
score is not exchangeable with the calibration bag, so a fixed quantile can undercover
after a regime change and overcover in quiet markets.

**ACI as the remedy.** Gibbs & Candes (2021) track a time-varying miscoverage level

.. math:: \alpha_{t+1} = \alpha_t + \gamma\bigl(\alpha - \operatorname{err}_t\bigr)

A *smaller* :math:`\alpha_t` means a *larger* conformal quantile and a wider interval, so
misses push :math:`\alpha_t` down and the intervals widen.

**The time step is the valuation day.** Labels for day :math:`d` arrive only after every
bond on day :math:`d` has been valued, so one ACI step is one day and
:math:`\operatorname{err}_d \in [0, 1]` is that day's miss rate (mean of the row
indicators). Applying one step *per row* at the end of the day multiplies the step size by
the number of rows (about 800 here) and makes :math:`\alpha_t` jump between "cover
everything" and "cover nothing" on alternate days.

**No clipping.** :math:`\alpha_t \le 0` means the interval is the whole real line and
:math:`\alpha_t \ge 1` means it is empty. With those two conventions
:math:`\alpha_t \in [-\gamma, 1 + \gamma]` for every :math:`t`, and telescoping the update
gives the distribution-free bound

.. math::
   \Bigl|\tfrac1T\sum_{t=1}^{T}\operatorname{err}_t - \alpha\Bigr|
   \le \frac{\max(\alpha_1, 1 - \alpha_1) + \gamma}{\gamma\,T}.

Clipping :math:`\alpha_t` into :math:`(0, 1)` and using a finite quantile there breaks the
bound: if the scores have shifted above the largest calibration score, a clipped ACI can
never recover.

The guarantee is in the number of **days** :math:`T`. With five days it is vacuous; ACI is
then little more than static Mondrian conformal, and the report says so.

ACI moves a global :math:`\alpha_t`; the score pools stay Mondrian (group-conditional).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from yubi_valuation.uncertainty.conformal import DEFAULT_ALPHA
from yubi_valuation.uncertainty.mondrian import MondrianConformal, predict_mondrian

DEFAULT_GAMMA = 0.05
# Step sizes for a daily update. The larger values only make sense because one step is one
# day; they would be far too large for a per-observation update.
GAMMA_CANDIDATES: tuple[float, ...] = (0.01, 0.05, 0.1, 0.3, 1.0)


@dataclass
class ACIState:
    """Running ACI miscoverage level with one history entry per step (valuation day)."""

    alpha_target: float
    gamma: float
    alpha_t: float
    history: list[dict[str, float]] = field(default_factory=list)
    consumed_days: list[pd.Timestamp] = field(default_factory=list)

    def step(self, miss_rate: float, *, n: int = 1, day: pd.Timestamp | None = None) -> float:
        r"""One update :math:`\alpha \leftarrow \alpha + \gamma(\alpha^\star - \mathrm{err})`.

        Args:
            miss_rate: Share of the step's rows that fell outside their interval, in [0, 1].
            n: Number of rows behind ``miss_rate`` (recorded, not used in the update).
            day: The valuation day whose labels are being consumed.
        """
        if not 0.0 <= miss_rate <= 1.0:
            raise ValueError(f"miss_rate must be in [0, 1], got {miss_rate}")
        used = self.alpha_t
        self.alpha_t = float(used + self.gamma * (self.alpha_target - miss_rate))
        self.history.append(
            {"alpha_used": used, "miss_rate": miss_rate, "n": float(n), "alpha_next": self.alpha_t}
        )
        if day is not None:
            self.consumed_days.append(pd.Timestamp(day))
        return self.alpha_t


def init_aci(*, alpha: float = DEFAULT_ALPHA, gamma: float = DEFAULT_GAMMA) -> ACIState:
    """Start ACI at the target miscoverage level."""
    if gamma <= 0.0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    return ACIState(alpha_target=alpha, gamma=gamma, alpha_t=alpha)


def interval_at(
    fitted: MondrianConformal,
    y_hat: pd.Series,
    sigma_hat: pd.Series,
    keys: pd.Series,
    alpha_t: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Mondrian interval at level ``alpha_t``; whole line if <= 0, a single point if >= 1."""
    pred = np.asarray(y_hat, dtype=float)
    if alpha_t <= 0.0:
        return np.full(len(pred), -np.inf), np.full(len(pred), np.inf)
    if alpha_t >= 1.0:
        return pred.copy(), pred.copy()
    interval, _ = predict_mondrian(fitted, y_hat, sigma_hat, keys, alpha=alpha_t)
    return interval.lower, interval.upper


def apply_aci_path(
    fitted: MondrianConformal,
    y_hat: pd.Series,
    sigma_hat: pd.Series,
    keys: pd.Series,
    y_true: pd.Series,
    *,
    days: pd.Series | None = None,
    state: ACIState | None = None,
    alpha: float = DEFAULT_ALPHA,
    gamma: float = DEFAULT_GAMMA,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], ACIState]:
    """Walk the rows day by day with one ACI step per valuation day.

    Every row of day ``d`` is valued at the ``alpha_t`` fixed before ``d`` started; the day's
    miss rate then drives a single update. Labels of day ``d`` therefore only affect days
    after ``d``. Rows must be sorted by day. Without ``days`` each row is its own step
    (the textbook setting, where the label arrives before the next prediction).

    Returns:
        ``(lower, upper, state)``. Bounds are ``-inf`` / ``+inf`` on days where
        ``alpha_t <= 0``.
    """
    aci = state if state is not None else init_aci(alpha=alpha, gamma=gamma)
    n = len(y_hat)
    lower = np.empty(n)
    upper = np.empty(n)
    pred = y_hat.reset_index(drop=True)
    sig = sigma_hat.reset_index(drop=True)
    key_s = keys.reset_index(drop=True)
    y = np.asarray(y_true, dtype=float)
    if days is None:
        codes = np.arange(n)
        labels: list[pd.Timestamp | None] = [None] * n
    else:
        day_values = pd.to_datetime(days).reset_index(drop=True)
        if not day_values.is_monotonic_increasing:
            raise ValueError("rows must be sorted by valuation day for ACI")
        codes = pd.factorize(day_values)[0]
        labels = [pd.Timestamp(d) for d in day_values.drop_duplicates()]

    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]]) if n else np.array([], int)
    ends = np.r_[starts[1:], n] if n else np.array([], int)
    for step, (lo_i, hi_i) in enumerate(zip(starts, ends, strict=True)):
        block = slice(int(lo_i), int(hi_i))
        alpha_t = aci.alpha_t
        lo, hi = interval_at(fitted, pred.iloc[block], sig.iloc[block], key_s.iloc[block], alpha_t)
        lower[block] = lo
        upper[block] = hi
        scored = np.isfinite(y[block]) & ~np.isnan(lo) & ~np.isnan(hi)
        if not scored.any():
            continue
        covered = (y[block] >= lo) & (y[block] <= hi) & (alpha_t < 1.0)
        miss_rate = float(1.0 - covered[scored].mean())
        aci.step(miss_rate, n=int(scored.sum()), day=labels[step] if days is not None else None)
    return lower, upper, aci
