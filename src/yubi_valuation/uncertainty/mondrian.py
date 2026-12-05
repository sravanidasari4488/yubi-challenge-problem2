r"""Mondrian (group-conditional) conformal prediction.

Groups are ``liquidity_bucket|rating_band|segment``. Each group keeps its own calibration
scores and quantile. When a group has fewer than :data:`MIN_GROUP_SIZE` finite scores, the
**pooled** quantile is used instead and the group key is recorded in ``fallback_groups``
(surfaced in the report). Sparse calibration (only 5 days) makes fallbacks expected.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from yubi_valuation.uncertainty.conformal import (
    DEFAULT_ALPHA,
    ConformalInterval,
    conformal_quantile,
    normalised_scores,
)

logger = logging.getLogger(__name__)

MIN_GROUP_SIZE = 25


def mondrian_key(
    liquidity_bucket: pd.Series,
    rating_band: pd.Series,
    segment: pd.Series,
) -> pd.Series:
    """``liquidity|rating|segment`` group label."""
    return (
        liquidity_bucket.astype(str) + "|" + rating_band.astype(str) + "|" + segment.astype(str)
    )


@dataclass
class MondrianConformal:
    """Per-group score pools; quantiles are computed at call time from ``alpha``."""

    group_scores: dict[str, npt.NDArray[np.float64]]
    pooled_scores: npt.NDArray[np.float64]
    fallback_groups: list[str] = field(default_factory=list)
    min_group_size: int = MIN_GROUP_SIZE
    fit_alpha: float = DEFAULT_ALPHA

    def quantile_for(self, key: str, alpha: float) -> tuple[float, bool]:
        """Return ``(q, used_fallback)`` for a group key at miscoverage ``alpha``."""
        scores = self.group_scores.get(key)
        if scores is None or scores.size < self.min_group_size:
            return conformal_quantile(self.pooled_scores, alpha), True
        return conformal_quantile(scores, alpha), False


def fit_mondrian(
    scores: npt.NDArray[np.floating] | pd.Series,
    keys: pd.Series,
    *,
    alpha: float = DEFAULT_ALPHA,
    min_group_size: int = MIN_GROUP_SIZE,
) -> MondrianConformal:
    """Fit per-group score pools; log and record groups that fall back to pooled."""
    s = np.asarray(scores, dtype=float)
    key_arr = keys.astype(str).to_numpy()
    if key_arr.shape[0] != s.shape[0]:
        raise ValueError("scores and keys must have the same length")
    finite = np.isfinite(s)
    pooled = s[finite]
    group_scores: dict[str, npt.NDArray[np.float64]] = {}
    fallback: list[str] = []
    for key in sorted(set(key_arr.tolist())):
        part = s[(key_arr == key) & finite]
        group_scores[key] = part
        if part.size < min_group_size:
            fallback.append(key)
            logger.warning(
                "Mondrian group %s has %d < %d calibration scores; using pooled quantile",
                key,
                part.size,
                min_group_size,
            )
    return MondrianConformal(
        group_scores=group_scores,
        pooled_scores=pooled,
        fallback_groups=fallback,
        min_group_size=min_group_size,
        fit_alpha=alpha,
    )


def predict_mondrian(
    fitted: MondrianConformal,
    y_hat: npt.NDArray[np.floating] | pd.Series,
    sigma_hat: npt.NDArray[np.floating] | pd.Series,
    keys: pd.Series,
    *,
    alpha: float | None = None,
) -> tuple[ConformalInterval, npt.NDArray[np.bool_]]:
    """Build group-conditional intervals at ``alpha`` (default: the fit-time level)."""
    pred = np.asarray(y_hat, dtype=float)
    sig = np.maximum(np.asarray(sigma_hat, dtype=float), 1e-8)
    key_arr = keys.astype(str).to_numpy()
    level = fitted.fit_alpha if alpha is None else float(alpha)
    lower = np.empty(len(pred))
    upper = np.empty(len(pred))
    used_fallback = np.zeros(len(pred), dtype=bool)
    for i, key in enumerate(key_arr):
        q, fb = fitted.quantile_for(key, level)
        half = q * sig[i]
        lower[i] = pred[i] - half
        upper[i] = pred[i] + half
        used_fallback[i] = fb
    return ConformalInterval(lower=lower, upper=upper, q=float("nan"), alpha=level), used_fallback


def calibration_scores_frame(
    y_true: pd.Series,
    y_hat: pd.Series,
    sigma_hat: pd.Series,
    keys: pd.Series,
) -> pd.DataFrame:
    """Convenience table of scores with group keys."""
    return pd.DataFrame(
        {
            "score": normalised_scores(y_true, y_hat, sigma_hat),
            "key": keys.astype(str).to_numpy(),
            "y_true": y_true.to_numpy(dtype=float),
            "y_hat": y_hat.to_numpy(dtype=float),
            "sigma": sigma_hat.to_numpy(dtype=float),
        }
    )
