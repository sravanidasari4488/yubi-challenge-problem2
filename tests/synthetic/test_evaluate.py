"""Calibration error vs known fair yields."""

from __future__ import annotations

import numpy as np

from yubi_valuation.synthetic.evaluate import evaluate_against_truth
from yubi_valuation.synthetic.panel import build_synthetic_panel
from yubi_valuation.synthetic.simulate import ScenarioSpec, SimConfig, simulate_market
from yubi_valuation.synthetic.universe import UniverseConfig


def test_evaluate_against_truth_returns_metrics() -> None:
    world = simulate_market(
        SimConfig(n_days=28, seed=9, universe=UniverseConfig(n_bonds=40, n_issuers=10)),
        scenario=ScenarioSpec(name="baseline"),
    )
    panel = build_synthetic_panel(world)
    result = evaluate_against_truth(
        panel, scenario="baseline", n_test=4, n_calibration=4, min_group_size=15
    )
    assert result.n_test > 0
    assert result.n_covered_truth >= 0
    assert np.isfinite(result.coverage_vs_truth) or result.share_infinite > 0
    assert result.mae_vs_truth_bps >= 0.0
    assert result.b1_mae_vs_truth_bps >= 0.0 or not np.isfinite(result.b1_mae_vs_truth_bps)
    assert result.b3_mae_vs_truth_bps >= 0.0
