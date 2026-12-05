"""Shared pytest configuration and fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import settings

from yubi_valuation.data.loader import LoadResult, load_directory

# Derandomised so a failing property reproduces identically locally and in CI.
settings.register_profile("deterministic", derandomize=True)
settings.load_profile("deterministic")

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture(scope="session")
def sample_dir() -> Path:
    """The committed sample directory."""
    files = sorted(SAMPLE_DIR.glob("TradeRepository_*.xls"))
    assert files, f"no sample files in {SAMPLE_DIR}: run python -m yubi_valuation.data.sample"
    return SAMPLE_DIR


@pytest.fixture(scope="session")
def sample_result(sample_dir: Path) -> LoadResult:
    """The sample loaded through the production path (read-only: do not mutate)."""
    return load_directory(sample_dir)
