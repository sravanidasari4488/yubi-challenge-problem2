"""Paths shared by the data tests (fixtures live in ``tests/conftest.py``)."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SAMPLE_DIR = REPO / "data" / "sample"
RAW_DIR = REPO / "data" / "raw"
