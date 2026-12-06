"""Smoke: the ``run`` demo completes on the committed sample."""

from __future__ import annotations

from pathlib import Path

import pytest

from yubi_valuation.app.demo import DEMO_BATCH_SIZE, run_demo


@pytest.mark.unit
def test_unit_run_demo_on_sample(tmp_path: Path) -> None:
    sample = Path("data/sample")
    if not sample.is_dir():
        pytest.skip("committed sample missing")
    summary = run_demo(data=sample, out=tmp_path / "processed")
    assert 8 <= summary.n_batch <= DEMO_BATCH_SIZE
    assert summary.total_seconds < 180.0
    assert summary.n_ok + summary.n_low + summary.n_abstain == summary.n_batch
    assert summary.held_out_n >= 0
    assert summary.n_abstain >= 1
