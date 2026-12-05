"""Invariant 4: held-out conformal coverage meets the nominal level (with tolerance)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yubi_valuation.uncertainty.conformal import DEFAULT_ALPHA, normalised_scores
from yubi_valuation.uncertainty.diagnostics import empirical_coverage
from yubi_valuation.uncertainty.mondrian import fit_mondrian, predict_mondrian

# Finite-sample slack: with exchangeable scores, coverage concentrates around 1-alpha;
# allow 5 percentage points so the invariant is about calibration, not sample noise.
COVERAGE_TOLERANCE = 0.05


@pytest.mark.invariant(4)
def test_invariant_04_held_out_coverage_overall_and_per_mondrian_group() -> None:
    """Split-conformal + Mondrian: empirical coverage >= (1-alpha) - tolerance."""
    rng = np.random.default_rng(7)
    alpha = DEFAULT_ALPHA
    n_cal, n_test = 800, 800
    # Exchangeable residuals; two groups with different scales.
    groups_cal = np.array(["low|A|otc"] * (n_cal // 2) + ["high|A|otc"] * (n_cal - n_cal // 2))
    scale_cal = np.where(groups_cal == "low|A|otc", 1.5, 0.7)
    resid_cal = rng.normal(size=n_cal) * scale_cal
    y_hat_cal = np.zeros(n_cal)
    y_true_cal = y_hat_cal + resid_cal
    sigma_cal = np.ones(n_cal)
    scores = normalised_scores(y_true_cal, y_hat_cal, sigma_cal)
    fitted = fit_mondrian(scores, pd.Series(groups_cal), alpha=alpha, min_group_size=30)

    groups_test = np.array(["low|A|otc"] * (n_test // 2) + ["high|A|otc"] * (n_test - n_test // 2))
    scale_test = np.where(groups_test == "low|A|otc", 1.5, 0.7)
    resid_test = rng.normal(size=n_test) * scale_test
    y_hat = pd.Series(np.zeros(n_test))
    y_true = pd.Series(resid_test)
    sigma = pd.Series(np.ones(n_test))
    keys = pd.Series(groups_test)
    interval, _ = predict_mondrian(fitted, y_hat, sigma, keys, alpha=alpha)

    target = 1.0 - alpha - COVERAGE_TOLERANCE
    overall = empirical_coverage(y_true, interval.lower, interval.upper)
    assert overall >= target, f"overall coverage {overall:.3f} < {target:.3f}"

    for key in ("low|A|otc", "high|A|otc"):
        mask = keys.to_numpy() == key
        cov = empirical_coverage(y_true[mask], interval.lower[mask], interval.upper[mask])
        assert cov >= target, f"group {key} coverage {cov:.3f} < {target:.3f}"
