"""Contract tests for ``SUBMISSION.md``: official header, 8-section schema, <=800 words."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_PATH = REPO_ROOT / "SUBMISSION.md"
WORD_LIMIT = 800

REQUIRED_HEADER_LINES = (
    "# Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration",
    "Candidate Name: Sravani Dasari",
    "Institution & Roll Identifier: Vellore Institute of Technology (Andhra Pradesh) | 23BCE20083",
    "GitHub Repository Link: https://github.com/sravanidasari4488/yubi-challenge-problem2.git",
)

REQUIRED_HEADINGS = [
    "## 1. Problem Definition",
    "## 2. Solution Approach with usecase",
    "## 3. User Interface Design",
    "## 4. System Architecture & Technical Approach",
    "## 5. Invariants, Concurrency & Edge Conditions",
    "## 6. Empirical Benchmarks & Performance Metrics",
    "## 7. Trade-Off Analysis & Scalability Limits",
    "## 8. AI Assistance Audit Log",
]


def validate_submission_text(text: str) -> None:
    """Validate word limit, official header fields, and all 8 section headings."""
    words = text.split()
    if not (0 < len(words) <= WORD_LIMIT):
        raise AssertionError(
            f"SUBMISSION.md has {len(words)} whitespace-delimited words (hard limit {WORD_LIMIT})"
        )

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for expected in REQUIRED_HEADER_LINES:
        if expected not in lines:
            raise AssertionError(f"Missing required header line: {expected!r}")

    commit_lines = [line for line in lines if line.startswith("Target Commit Hash:")]
    if len(commit_lines) != 1:
        raise AssertionError("Expected exactly one 'Target Commit Hash:' header line")
    if not commit_lines[0].removeprefix("Target Commit Hash:").strip():
        raise AssertionError("Target Commit Hash placeholder must not be blank")

    headings = [line.rstrip() for line in text.splitlines() if line.startswith("## ")]
    missing = [h for h in REQUIRED_HEADINGS if h not in headings]
    if missing:
        raise AssertionError(f"Missing section heading(s): {missing}")
    if headings != REQUIRED_HEADINGS:
        raise AssertionError(
            f"Section headings out of order or extra '## ' headings present: {headings}"
        )

    parts = re.split(r"^## \d+\..*$", text, flags=re.MULTILINE)
    if len(parts) != len(REQUIRED_HEADINGS) + 1:
        raise AssertionError("Expected 8 section bodies after the header block")
    for heading, body in zip(REQUIRED_HEADINGS, parts[1:], strict=True):
        if len(body.split()) < 20:
            raise AssertionError(f"Section {heading!r} body is empty or too thin")


def test_submission_satisfies_schema_and_word_limit() -> None:
    assert SUBMISSION_PATH.is_file(), "SUBMISSION.md is missing at repo root"
    validate_submission_text(SUBMISSION_PATH.read_text(encoding="utf-8"))


def test_validator_rejects_word_count_over_800() -> None:
    base = SUBMISSION_PATH.read_text(encoding="utf-8")
    bloated = base + "\n" + ("extra " * (WORD_LIMIT + 1))
    with pytest.raises(AssertionError, match="hard limit 800"):
        validate_submission_text(bloated)


@pytest.mark.parametrize("missing_heading", REQUIRED_HEADINGS)
def test_validator_rejects_any_missing_section_heading(missing_heading: str) -> None:
    base = SUBMISSION_PATH.read_text(encoding="utf-8")
    broken = base.replace(missing_heading, "", 1)
    with pytest.raises(AssertionError, match="Missing section heading"):
        validate_submission_text(broken)
