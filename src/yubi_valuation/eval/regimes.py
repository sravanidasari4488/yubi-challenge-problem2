r"""Evaluation regimes on the test fold: STALE and COLD-START.

* **STALE.** Bonds that have traded before the valuation date (``never_traded = 0``) but
  not recently: ``days_since_last_trade >= STALE_MIN_DAYS``. These are the desk's usual
  carry-forward problem.
* **COLD-START.** A deterministic leave-bond-out set: ISINs held out of every fitting fold
  (train and calibration) so baselines cannot see their prints. On the test fold they
  simulate never-traded names: B1 must abstain; B2/B3 may still quote a rating x tenor
  matrix built from the remaining bonds.

Cold-start ISINs are chosen by a SHA-1 bucket of the ISIN among bonds that appear in the
test fold (default: 1 in 5). The choice does not depend on yields or on any future row.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd

REGIME_STALE = "stale"
REGIME_COLD_START = "cold_start"
REGIMES = (REGIME_STALE, REGIME_COLD_START)

STALE_MIN_DAYS = 3
COLD_START_MODULUS = 5
COLD_START_BUCKET = 0


@dataclass(frozen=True)
class RegimeMask:
    """Boolean masks over a test frame for each regime, plus the cold-start ISIN set."""

    stale: pd.Series
    cold_start: pd.Series
    cold_start_isins: frozenset[str]


def _bucket(isin: str, modulus: int) -> int:
    return int(hashlib.sha1(isin.encode("ascii")).hexdigest(), 16) % modulus


def cold_start_isins(
    test_isins: pd.Series,
    *,
    modulus: int = COLD_START_MODULUS,
    bucket: int = COLD_START_BUCKET,
) -> frozenset[str]:
    """Deterministic leave-bond-out set among ISINs that appear in the test fold."""
    unique = sorted({str(i) for i in test_isins})
    return frozenset(i for i in unique if _bucket(i, modulus) == bucket)


def regime_masks(
    test: pd.DataFrame,
    *,
    stale_min_days: int = STALE_MIN_DAYS,
    cold_modulus: int = COLD_START_MODULUS,
    cold_bucket: int = COLD_START_BUCKET,
) -> RegimeMask:
    """Build STALE and COLD-START masks on a test-fold panel frame."""
    cold = cold_start_isins(test["isin"], modulus=cold_modulus, bucket=cold_bucket)
    never = test["never_traded"].astype(int) == 1
    days = test["days_since_last_trade"].astype(float)
    stale = (~never) & days.ge(float(stale_min_days))
    # Cold-start rows are the held-out ISINs on the test fold (including those with history
    # in the real calendar - the regime *simulates* never-traded by withholding them).
    cold_mask = test["isin"].astype(str).isin(cold)
    return RegimeMask(stale=stale, cold_start=cold_mask, cold_start_isins=cold)
