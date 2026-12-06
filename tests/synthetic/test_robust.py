"""Peer winsorise and MAD sigma floor for adversarial stress training."""

from __future__ import annotations

import numpy as np
import pandas as pd

from yubi_valuation.synthetic.robust import (
    apply_sigma_floor,
    robust_sigma_floor_pct,
    winsorise_targets_by_peer,
)
from yubi_valuation.synthetic.stress import run_scenario


def test_winsorise_clips_train_fat_fingers_not_test() -> None:
    frame = pd.DataFrame(
        {
            "fold": ["train", "train", "train", "train", "train", "test"],
            "rating_band": ["A"] * 6,
            "tenor_bucket": ["2_5"] * 6,
            "target_yield_pct": [8.0, 8.1, 8.2, 8.0, 20.0, 20.0],
        }
    )
    out = winsorise_targets_by_peer(frame)
    assert float(out.loc[out["fold"] == "test", "target_yield_pct"].iloc[0]) == 20.0
    assert float(out.loc[4, "target_yield_pct"]) < 12.0


def test_sigma_floor_positive() -> None:
    frame = pd.DataFrame({"target_yield_pct": [8.0, 8.2, 8.1, 8.3, 12.0]})
    floor = robust_sigma_floor_pct(frame, mad_floor_bps=5.0)
    assert floor >= 0.05
    sigma = pd.Series([0.01, 0.2, np.nan])
    floored = apply_sigma_floor(sigma, floor)
    assert float(floored.iloc[0]) >= floor
    assert np.isnan(floored.iloc[2])


def test_adversarial_robust_keeps_widths_sensible() -> None:
    # Medium world where wash clusters can blow brittle widths.
    brittle = run_scenario(
        "adversarial", seed=21, quick=False, n_test=5, n_calibration=5, robust_train=False
    )
    robust = run_scenario(
        "adversarial", seed=21, quick=False, n_test=5, n_calibration=5, robust_train=True
    )
    assert robust.eval.n_test > 0
    assert robust.eval.mean_width_bps < 500.0
    assert robust.eval.mean_width_bps < brittle.eval.mean_width_bps
    assert robust.eval.coverage_vs_prints >= 0.85
