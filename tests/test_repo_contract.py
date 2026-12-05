"""Invariants the evaluator imposes on the repository itself, independent of the model."""

from __future__ import annotations

import importlib
import re
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = REPO_ROOT / "src" / "yubi_valuation"
SUBPACKAGES = sorted(p.name for p in PACKAGE_DIR.iterdir() if (p / "__init__.py").is_file())

EXACT_PIN = re.compile(r"^(?P<name>[A-Za-z0-9._-]+)==(?P<version>\d[A-Za-z0-9.+!]*)$")
LOCKED_PIN = re.compile(r"^(?P<name>[A-Za-z0-9._-]+)==(?P<version>[^\s;\\]+)")
SUBMISSION_WORD_LIMIT = 800
SUBMISSION_HEADINGS = [
    "## 1. Problem Definition",
    "## 2. Solution Approach with usecase",
    "## 3. User Interface Design",
    "## 4. System Architecture & Technical Approach",
    "## 5. Invariants, Concurrency & Edge Conditions",
    "## 6. Empirical Benchmarks & Performance Metrics",
    "## 7. Trade-Off Analysis & Scalability Limits",
    "## 8. AI Assistance Audit Log",
]


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _pyproject_requirements() -> list[str]:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    requirements: list[str] = list(pyproject["build-system"]["requires"])
    requirements += project["dependencies"]
    for extra in project.get("optional-dependencies", {}).values():
        requirements += extra
    return requirements


def _locked_versions(lock_file: str) -> dict[str, str]:
    locked: dict[str, str] = {}
    for line in (REPO_ROOT / lock_file).read_text(encoding="utf-8").splitlines():
        if match := LOCKED_PIN.match(line):
            locked[_normalise(match["name"])] = match["version"]
    return locked


@pytest.mark.parametrize(
    "path", ["README.md", "SUBMISSION.md", "Dockerfile", "Makefile", "src", "tests"]
)
def test_required_layout_exists(path: str) -> None:
    assert (REPO_ROOT / path).exists()


def test_expected_subpackages_exist() -> None:
    expected = {
        "app",
        "bench",
        "data",
        "engine",
        "eval",
        "features",
        "models",
        "pricing",
        "synthetic",
        "uncertainty",
    }
    assert expected <= set(SUBPACKAGES)


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports_and_states_its_purpose(name: str) -> None:
    module = importlib.import_module(f"yubi_valuation.{name}")
    assert module.__doc__ and module.__doc__.strip()


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_tests_mirror_src(name: str) -> None:
    assert (REPO_ROOT / "tests" / name).is_dir()


@pytest.mark.parametrize("requirement", _pyproject_requirements())
def test_pyproject_dependency_is_pinned_exactly(requirement: str) -> None:
    assert EXACT_PIN.match(requirement), f"{requirement!r} is not an exact '==' pin"


@pytest.mark.parametrize("requirement", _pyproject_requirements())
def test_lock_agrees_with_pyproject(requirement: str) -> None:
    match = EXACT_PIN.match(requirement)
    assert match is not None
    locked = _locked_versions("requirements-dev.lock")
    assert locked.get(_normalise(match["name"])) == match["version"]


def test_runtime_lock_is_subset_of_dev_lock() -> None:
    runtime = _locked_versions("requirements.lock")
    dev = _locked_versions("requirements-dev.lock")
    assert runtime
    assert runtime.items() <= dev.items()


@pytest.mark.parametrize("lock_file", ["requirements.lock", "requirements-dev.lock"])
def test_every_locked_requirement_carries_a_hash(lock_file: str) -> None:
    text = (REPO_ROOT / lock_file).read_text(encoding="utf-8").replace("\\\n", " ")
    requirement_lines = [line for line in text.splitlines() if LOCKED_PIN.match(line)]
    assert requirement_lines
    assert all("--hash=sha256:" in line for line in requirement_lines)


@pytest.mark.parametrize("lock_file", ["requirements.lock", "requirements-dev.lock"])
def test_every_locked_requirement_uses_exact_equality(lock_file: str) -> None:
    """Fail if any lock pin uses a range, compatible-release, or unpinned name."""
    bad: list[str] = []
    for raw in (REPO_ROOT / lock_file).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        # Continuation / hash-only lines are not package pins.
        if line.startswith("--") or "==" not in line:
            if re.match(r"^[A-Za-z0-9._-]+(?:\[.*\])?\s*[><=~!]", line):
                bad.append(line)
            continue
        name_ver = line.split(";", 1)[0].strip()
        if not LOCKED_PIN.match(name_ver) and not LOCKED_PIN.match(line):
            bad.append(line)
        if any(op in name_ver for op in (">=", "<=", "~=", "!=", ">", "<")):
            bad.append(line)
    assert not bad, f"{lock_file} has non-exact pins: {bad[:5]}"


def test_docker_base_image_is_pinned_by_digest() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    from_lines = [line for line in dockerfile.splitlines() if line.startswith("FROM ")]
    assert from_lines
    assert all(re.search(r"@sha256:[0-9a-f]{64}\b", line) for line in from_lines)


def test_docker_runs_as_non_root_user() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^USER\s+\S+", dockerfile, flags=re.MULTILINE)


def test_submission_has_exactly_the_official_headings_in_order() -> None:
    submission = (REPO_ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
    headings = [line.rstrip() for line in submission.splitlines() if line.startswith("## ")]
    assert headings == SUBMISSION_HEADINGS


def test_submission_stays_within_the_word_limit() -> None:
    submission = (REPO_ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
    assert len(submission.split()) <= SUBMISSION_WORD_LIMIT
