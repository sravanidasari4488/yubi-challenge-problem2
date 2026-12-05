"""Smoke: bench report path produces markdown and figures on a tiny SYNTHETIC world."""

from __future__ import annotations

from pathlib import Path

import pytest

from yubi_valuation.bench.report import run_benchmark
from yubi_valuation.uncertainty.wilson import wilson_interval


@pytest.mark.unit
def test_unit_wilson_interval_bounds() -> None:
    lo, hi = wilson_interval(90, 100)
    assert 0.0 <= lo < 0.9 < hi <= 1.0


@pytest.mark.unit
def test_unit_bench_quick_writes_report_and_figures(tmp_path: Path) -> None:
    report = tmp_path / "benchmarks.md"
    out = run_benchmark(
        out_dir=tmp_path,
        report_path=report,
        seed=0,
        single_calls=5,
        quick=True,
        real_data_dir=tmp_path / "missing_real_data",
    )
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "SYNTHETIC BENCHMARK" in text
    assert "REAL-DATA RESULTS" in text
    assert "single-valuation latency" in text.lower()
    assert "scale analysis" in text.lower()
    # Tiny-sample accuracy/calibration tables must not appear in SYNTHETIC bench.
    assert "### Nominal vs empirical" not in text
    assert "Accuracy (TEST fold)" not in text
    for name in (
        "bench_latency.png",
        "bench_throughput.png",
        "bench_stress_coverage.png",
        "bench_scale_breakdown.png",
    ):
        assert (tmp_path / name).exists(), name
