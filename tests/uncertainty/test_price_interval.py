"""Price coverage equals yield coverage under the monotone price-yield map."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from yubi_valuation.eval.metrics import prices_from_yields
from yubi_valuation.pricing import Bond, price_from_yield
from yubi_valuation.uncertainty.price_interval import (
    coverage_mask,
    yield_interval_to_price,
)


def test_price_interval_bounds_are_swapped_for_decreasing_map() -> None:
    settle = dt.date(2026, 6, 15)
    bond = Bond(dt.date(2031, 6, 15), 0.08, 1)
    y_lo, y_hi = 0.07, 0.09
    p_lo = price_from_yield(bond, y_hi, settle)  # higher yield → lower price
    p_hi = price_from_yield(bond, y_lo, settle)
    assert p_lo < p_hi

    master = pd.DataFrame(
        {
            "isin": ["INE0000A07001"],
            "maturity_date": ["2031-06-15"],
        }
    )
    frame = pd.DataFrame(
        {
            "isin": ["INE0000A07001"],
            "valuation_date": [settle.isoformat()],
            "coupon_pct": [8.0],
            "coupon_frequency": [1],
        }
    )
    iv = yield_interval_to_price(frame, np.array([y_lo * 100]), np.array([y_hi * 100]), master)
    assert iv.lower[0] == pytest.approx(p_lo, rel=1e-9)
    assert iv.upper[0] == pytest.approx(p_hi, rel=1e-9)


def test_yield_coverage_equals_price_coverage() -> None:
    """For every finite price row, y ∈ [L,U] ⇔ P(y) ∈ [P(U), P(L)]."""
    rng = np.random.default_rng(42)
    n = 40
    settle = pd.Timestamp("2026-06-15")
    isins = [f"INE{i:04d}A07001" for i in range(n)]
    master = pd.DataFrame(
        {
            "isin": isins,
            "maturity_date": [f"{2030 + i % 5}-06-15" for i in range(n)],
        }
    )
    coupon = rng.uniform(6.0, 10.0, size=n)
    y_true = rng.uniform(6.0, 12.0, size=n)
    half = rng.uniform(0.2, 1.5, size=n)
    y_lo = y_true - half
    y_hi = y_true + half
    # Push ~30% of truths outside the interval.
    outside = rng.random(n) < 0.3
    y_true = np.where(outside, y_true + 3.0 * half, y_true)

    frame = pd.DataFrame(
        {
            "isin": isins,
            "valuation_date": [settle] * n,
            "coupon_pct": coupon,
            "coupon_frequency": np.ones(n, dtype=int),
        }
    )
    price_iv = yield_interval_to_price(frame, y_lo, y_hi, master)
    p_true = prices_from_yields(frame, pd.Series(y_true), master)

    y_cov = coverage_mask(y_true, y_lo, y_hi)
    p_cov = coverage_mask(p_true, price_iv.lower, price_iv.upper)
    finite = np.isfinite(p_true) & np.isfinite(price_iv.lower) & np.isfinite(price_iv.upper)
    assert finite.any()
    assert np.array_equal(y_cov[finite], p_cov[finite])
