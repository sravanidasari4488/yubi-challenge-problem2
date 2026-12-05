r"""Three yield baselines for illiquid bonds (percent per annum).

**B1 - last-traded-yield carry-forward.** :math:`\hat y_b(t) = y_b(d^\star)` where
:math:`d^\star` is the latest print of :math:`b` strictly before :math:`t`. Implemented as
the panel's as-of ``last_yield_pct``. Abstains (NaN) when the bond has no past print, and
always abstains under the cold-start regime (leave-bond-out simulation of never-traded).

**B2 - rating x tenor matrix.** Desk-style matrix pricing: for each rating-band x tenor
bucket,

.. math:: m_k = \operatorname{median}\{ y_i : i \in \text{train},\ \text{bucket}(i)=k \}

and :math:`\hat y_b(t) = m_{k(b)}`. Rating band uses the bond's known notch, else the
issuer notch, else ``NR`` (:func:`yubi_valuation.features.credit.rating_tenor_key`).

**B3 - B2 plus market-factor adjustment.** Fit the bucket median of the *spread to the
market factor* on train, then add back the factor on the valuation day:

.. math::
    s_k = \operatorname{median}\{ y_i - m_{d(i)} \},\qquad
    \hat y_b(t) = s_{k(b)} + m_t

where :math:`m_d` is ``market_factor_pct`` on day :math:`d``. When the factor is missing,
B3 falls back to B2.

Fitting never uses calibration or test rows. Cold-start fits also drop the held-out ISINs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from yubi_valuation.features.credit import rating_tenor_key

B1 = "B1_last_yield"
B2 = "B2_rating_tenor_median"
B3 = "B3_matrix_plus_market"
BASELINE_IDS = (B1, B2, B3)


def effective_rating_notch(frame: pd.DataFrame) -> pd.Series:
    """Own known notch, else issuer notch (NaN → NR band)."""
    own = frame["rating_notch"].astype(float)
    issuer = frame["issuer_rating_notch"].astype(float)
    return own.where(own.notna(), issuer)


def bucket_key(frame: pd.DataFrame) -> pd.Series:
    """Rating-band x tenor key used by B2/B3."""
    return rating_tenor_key(effective_rating_notch(frame), frame["tenor_bucket"].astype(str))


@dataclass
class MatrixFit:
    """Fitted bucket statistics for B2/B3."""

    median_yield: pd.Series  # index: bucket key
    median_spread: pd.Series  # yield minus market factor


def fit_matrix(train: pd.DataFrame) -> MatrixFit:
    """Fit B2/B3 bucket medians on TRAIN rows with a finite target yield."""
    usable = train[train["target_yield_pct"].notna()].copy()
    if usable.empty:
        empty = pd.Series(dtype=float)
        return MatrixFit(median_yield=empty, median_spread=empty)
    usable["bucket"] = bucket_key(usable)
    med_y = usable.groupby("bucket")["target_yield_pct"].median()
    spread = usable["target_yield_pct"].astype(float) - usable["market_factor_pct"].astype(float)
    usable = usable.assign(_spread=spread)
    med_s = usable.groupby("bucket")["_spread"].median()
    return MatrixFit(median_yield=med_y, median_spread=med_s)


def predict_b1(frame: pd.DataFrame, *, force_abstain: bool = False) -> pd.Series:
    """B1 carry-forward. ``force_abstain`` implements the cold-start simulation."""
    if force_abstain:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return frame["last_yield_pct"].astype(float)


def predict_b2(frame: pd.DataFrame, fit: MatrixFit) -> pd.Series:
    """B2 rating x tenor median."""
    keys = bucket_key(frame)
    return keys.map(fit.median_yield).astype(float)


def predict_b3(frame: pd.DataFrame, fit: MatrixFit) -> pd.Series:
    """B3 = bucket median spread + valuation-day market factor."""
    keys = bucket_key(frame)
    spread = keys.map(fit.median_spread).astype(float)
    factor = frame["market_factor_pct"].astype(float)
    out = spread + factor
    # Fall back to B2 when the factor or spread cell is missing.
    fallback = keys.map(fit.median_yield).astype(float)
    return out.where(spread.notna() & factor.notna(), fallback)


def predict_baseline(
    model_id: str,
    frame: pd.DataFrame,
    fit: MatrixFit,
    *,
    force_abstain_b1: bool = False,
) -> pd.Series:
    """Dispatch one baseline; returns a float series of yield predictions in percent."""
    if model_id == B1:
        return predict_b1(frame, force_abstain=force_abstain_b1)
    if model_id == B2:
        return predict_b2(frame, fit)
    if model_id == B3:
        return predict_b3(frame, fit)
    raise ValueError(f"unknown baseline {model_id!r}; expected one of {BASELINE_IDS}")
