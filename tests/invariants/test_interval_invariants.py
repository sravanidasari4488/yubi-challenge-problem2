"""Invariants 3 and 8: interval shape and nested nominal levels."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubi_valuation.pricing import Bond, price_from_yield
from yubi_valuation.uncertainty.conformal import conformal_quantile, predict_interval
from yubi_valuation.uncertainty.price_interval import yield_interval_to_price

SLOW = settings(deadline=None, max_examples=40)


@pytest.mark.invariant(3)
@SLOW
@given(
    st.floats(min_value=0.02, max_value=0.25),
    st.floats(min_value=0.001, max_value=0.05),
    st.floats(min_value=0.0, max_value=1.0),
)
def test_invariant_03_point_inside_yield_and_price_intervals(
    y_hat: float, half: float, weight: float
) -> None:
    """lo <= point <= hi, and the price interval is P(y_hi)..P(y_lo)."""
    y_lo = y_hat - half
    y_hi = y_hat + half
    point = y_lo + weight * (y_hi - y_lo)
    assert y_lo <= point <= y_hi

    settle = dt.date(2026, 6, 15)
    bond = Bond(dt.date(2031, 6, 15), 0.08, 1)
    # Yields in the pricing core are decimals.
    p_point = price_from_yield(bond, point, settle)
    p_at_lo = price_from_yield(bond, y_lo, settle)
    p_at_hi = price_from_yield(bond, y_hi, settle)
    assert p_at_hi <= p_point <= p_at_lo

    master = pd.DataFrame({"isin": ["INE0000A07001"], "maturity_date": ["2031-06-15"]})
    frame = pd.DataFrame(
        {
            "isin": ["INE0000A07001"],
            "valuation_date": [settle.isoformat()],
            "coupon_pct": [8.0],
            "coupon_frequency": [1],
        }
    )
    # Library intervals are in percent.
    iv = yield_interval_to_price(frame, np.array([y_lo * 100.0]), np.array([y_hi * 100.0]), master)
    assert iv.lower[0] == pytest.approx(p_at_hi, rel=0.0, abs=1e-9)
    assert iv.upper[0] == pytest.approx(p_at_lo, rel=0.0, abs=1e-9)
    assert iv.lower[0] <= p_point <= iv.upper[0]


@pytest.mark.invariant(8)
def test_invariant_08_quantile_non_crossing_80_inside_95() -> None:
    """The 80% interval (alpha=0.20) sits inside the 95% interval (alpha=0.05)."""
    rng = np.random.default_rng(0)
    scores = np.abs(rng.normal(size=500))
    q80 = conformal_quantile(scores, alpha=0.20)
    q95 = conformal_quantile(scores, alpha=0.05)
    assert q95 >= q80

    y_hat = pd.Series(np.full(20, 8.0))
    sigma = pd.Series(np.full(20, 0.25))
    iv80 = predict_interval(y_hat, sigma, q80, alpha=0.20)
    iv95 = predict_interval(y_hat, sigma, q95, alpha=0.05)
    assert np.all(iv95.lower <= iv80.lower)
    assert np.all(iv80.upper <= iv95.upper)
