"""Nelson-Siegel curve and random-walk factor path."""

from __future__ import annotations

import numpy as np

from yubi_valuation.synthetic.curve import (
    NelsonSiegelParams,
    ns_yield,
    random_walk_factors,
)


def test_nelson_siegel_short_rate_is_beta0_plus_beta1() -> None:
    p = NelsonSiegelParams(beta0=7.0, beta1=-1.5, beta2=0.5)
    assert float(p.yield_pct(0.0)) == 5.5


def test_nelson_siegel_positive_tenor_finite() -> None:
    y = ns_yield(np.asarray([1.0, 5.0, 10.0]), 7.0, -1.0, 0.5)
    assert y.shape == (3,)
    assert np.all(np.isfinite(y))


def test_random_walk_is_deterministic_and_shock_lifts_level() -> None:
    a = random_walk_factors(20, seed=1)
    b = random_walk_factors(20, seed=1)
    assert np.allclose(a, b)
    shocked = random_walk_factors(20, seed=1, shock_day=10, shock_bp=100.0)
    assert np.allclose(shocked[:10], a[:10])
    assert np.allclose(shocked[10:, 0], a[10:, 0] + 1.0)
