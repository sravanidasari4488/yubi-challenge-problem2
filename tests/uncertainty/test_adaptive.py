"""ACI updates the miscoverage level from online coverage errors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from yubi_valuation.uncertainty.adaptive import apply_aci_path, init_aci
from yubi_valuation.uncertainty.mondrian import fit_mondrian


def test_aci_raises_alpha_after_misses() -> None:
    scores = np.linspace(0.1, 1.0, 30)
    keys = pd.Series(["g"] * 30)
    fitted = fit_mondrian(scores, keys, alpha=0.1, min_group_size=5)
    # Predictions that systematically miss: true far from hat relative to sigma.
    n = 20
    y_hat = pd.Series(np.zeros(n))
    sigma = pd.Series(np.ones(n) * 0.01)
    keys_t = pd.Series(["g"] * n)
    y_true = pd.Series(np.ones(n) * 5.0)
    state = init_aci(alpha=0.1, gamma=0.05)
    _lo, _hi, final = apply_aci_path(
        fitted, y_hat, sigma, keys_t, y_true, state=state, alpha=0.1, gamma=0.05
    )
    # Misses shrink alpha_t → larger conformal quantile → wider intervals.
    assert final.alpha_t < 0.1
    assert len(final.history) == n
