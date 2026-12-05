"""Toy checks for normalised split conformal and Mondrian fallback."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yubi_valuation.uncertainty.conformal import (
    conformal_quantile,
    normalised_scores,
    predict_interval,
)
from yubi_valuation.uncertainty.mondrian import MIN_GROUP_SIZE, fit_mondrian, predict_mondrian


def test_conformal_quantile_rank_formula() -> None:
    scores = np.arange(1.0, 11.0)  # 1..10
    # n=10, alpha=0.1 → ceil(11*0.9)=10 → 10th ordered = 10
    assert conformal_quantile(scores, 0.1) == pytest.approx(10.0)
    # alpha=0.2 → ceil(11*0.8)=9 → 9
    assert conformal_quantile(scores, 0.2) == pytest.approx(9.0)


def test_normalised_interval_covers_when_score_below_q() -> None:
    y = np.array([1.0, 2.0, 3.0])
    y_hat = np.array([1.0, 2.0, 3.0])
    sigma = np.array([0.5, 0.5, 0.5])
    scores = normalised_scores(y, y_hat, sigma)
    assert np.allclose(scores, 0.0)
    q = conformal_quantile(np.array([0.1, 0.2, 0.3, 0.4]), 0.1)
    interval = predict_interval(y_hat, sigma, q, alpha=0.1)
    assert np.all(y >= interval.lower) and np.all(y <= interval.upper)


def test_mondrian_falls_back_when_group_sparse() -> None:
    n = 40
    scores = np.linspace(0.1, 2.0, n)
    keys = pd.Series(["big|A|otc"] * (n - 3) + ["tiny|NR|otc"] * 3)
    fitted = fit_mondrian(scores, keys, alpha=0.1, min_group_size=MIN_GROUP_SIZE)
    assert "tiny|NR|otc" in fitted.fallback_groups
    assert "big|A|otc" not in fitted.fallback_groups
    y_hat = pd.Series([1.0, 1.0])
    sigma = pd.Series([0.2, 0.2])
    pred_keys = pd.Series(["tiny|NR|otc", "big|A|otc"])
    interval, used_fb = predict_mondrian(fitted, y_hat, sigma, pred_keys)
    assert bool(used_fb[0]) is True
    assert bool(used_fb[1]) is False
    assert interval.upper[0] >= interval.lower[0]
