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

import numpy as np
import pandas as pd

from yubi_valuation.eval.metrics import liquidity_bucket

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


def simulate_never_traded(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy in which every row looks like a bond with no trading history.

    The cold-start regime withholds a bond's prints from the baselines (B1 abstains). The
    model must be blind to the same information, so every column derived from the bond's
    own past prints is reset to its never-traded value: no last yield, no carry anchor,
    zero counts, zero liquidity, tier B, and the coupon frequency flagged as uncertain.
    ``market_implied_*`` is blanked too because its first choice is the bond's own spread.
    Peer, issuer, static and market columns are kept (they already exclude own prints).
    """
    out = frame.copy()
    blank = (
        "last_yield_pct",
        "days_since_last_trade",
        "days_since_last_yield",
        "last_trade_size",
        "own_yield_vol_bps",
        "spread_to_benchmark_bps",
        "spread_to_rating_curve_bps",
        "market_implied_spread_bps",
        "market_implied_credit_tier",
        "coupon_frequency",
        "carry_anchor_pct",
    )
    zero = ("n_trades_5d", "n_trades_10d", "n_trades_20d", "prior_trade_count", "liquidity_score")
    for col in blank:
        if col in out.columns:
            out[col] = np.nan
    for col in zero:
        if col in out.columns:
            out[col] = 0.0
    out["never_traded"] = np.int8(1)
    if "yield_tier" in out.columns:
        out["yield_tier"] = "B"
    if "wider_uncertainty" in out.columns:
        out["wider_uncertainty"] = True
    if "liquidity_bucket" in out.columns:
        out["liquidity_bucket"] = liquidity_bucket(out["liquidity_score"])
    return out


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
