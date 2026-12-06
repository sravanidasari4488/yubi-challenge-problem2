"""PRE-TEST leave-ISIN cold-start diagnostic (does not touch TEST)."""

from __future__ import annotations

import logging

import pytest

from yubi_valuation.bench.world import build_bench_world
from yubi_valuation.eval.cold_start_diagnostic import run_cold_start_leave_isin_diagnostic


@pytest.mark.unit
def test_unit_cold_start_leave_isin_pretest_only() -> None:
    logging.disable(logging.WARNING)
    world = build_bench_world(seed=7, n_days=22, n_bonds=32, n_test=3, n_calibration=3)
    pre = world.frame[world.frame["fold"].isin(("train", "calibration"))].copy()
    assert (pre["fold"] == "test").sum() == 0
    diag = run_cold_start_leave_isin_diagnostic(pre, world.bundle.split, min_group_size=10)
    assert diag.n_score > 0
    assert diag.n_holdout_isins > 0
    assert 0.0 <= diag.coverage_without <= 1.0
    assert 0.0 <= diag.coverage_with <= 1.0
    assert "unchanged" in diag.verdict
