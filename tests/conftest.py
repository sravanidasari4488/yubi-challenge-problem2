"""Shared pytest configuration, category markers and invariant summary table."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from hypothesis import settings

from tests.invariant_catalog import INVARIANTS
from yubi_valuation.data.loader import LoadResult, load_directory

# Derandomised so a failing property reproduces identically locally and in CI.
settings.register_profile("deterministic", derandomize=True)
settings.load_profile("deterministic")

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"
_INVARIANT_NAME = re.compile(r"test_invariant_0?(\d+)_")
_UNIT_PATHS = (
    "/pricing/",
    "/data/",
    "/features/",
    "/uncertainty/test_conformal",
    "/unit/",
)
_EDGE_PATHS = ("/edge/",)
_INVARIANT_PATHS = ("/invariants/",)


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


def _invariant_id_from_item(item: pytest.Item) -> int | None:
    for mark in item.iter_markers(name="invariant"):
        if mark.args:
            try:
                return int(mark.args[0])
            except (TypeError, ValueError):
                pass
        if "id" in mark.kwargs:
            try:
                return int(mark.kwargs["id"])
            except (TypeError, ValueError):
                pass
    match = _INVARIANT_NAME.search(item.name)
    if match:
        return int(match.group(1))
    match = _INVARIANT_NAME.search(getattr(item, "nodeid", ""))
    if match:
        return int(match.group(1))
    return None


def pytest_configure(config: pytest.Config) -> None:
    config._invariant_outcomes = {i: "MISSING" for i in INVARIANTS}  # type: ignore[attr-defined]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Attach unit / edge / invariant markers from path or name when missing."""
    for item in items:
        path = (
            item.path.as_posix() if hasattr(item, "path") else str(item.fspath).replace("\\", "/")
        )
        name = item.name
        markers = {m.name for m in item.iter_markers()}

        inv_id = _invariant_id_from_item(item)
        if "invariant" not in markers and (
            any(p in path for p in _INVARIANT_PATHS)
            or name.startswith("test_invariant_")
            or inv_id is not None
        ):
            item.add_marker(pytest.mark.invariant(inv_id) if inv_id else pytest.mark.invariant)
            markers.add("invariant")

        if "edge" not in markers and (
            any(p in path for p in _EDGE_PATHS) or name.startswith("test_edge_")
        ):
            item.add_marker(pytest.mark.edge)
            markers.add("edge")

        if (
            "unit" not in markers
            and "invariant" not in markers
            and (any(p in path for p in _UNIT_PATHS) or name.startswith("test_unit_"))
        ):
            item.add_marker(pytest.mark.unit)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[object]):  # type: ignore[type-arg]
    outcome = yield
    rep = outcome.get_result()
    if rep.when != "call":
        return
    inv_id = _invariant_id_from_item(item)
    if inv_id is None or inv_id not in INVARIANTS:
        return
    store: dict[int, str] = item.config._invariant_outcomes  # type: ignore[attr-defined]
    if rep.passed:
        store[inv_id] = "PASS"
    elif rep.failed:
        store[inv_id] = "FAIL"
    elif rep.skipped and store.get(inv_id) == "MISSING":
        store[inv_id] = "SKIP"


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter,
    exitstatus: int,
    config: pytest.Config,
) -> None:
    """Print the nine-invariant pass table at the end of ``make test`` / pytest."""
    by_id: dict[int, str] = getattr(
        config, "_invariant_outcomes", {i: "MISSING" for i in INVARIANTS}
    )
    terminalreporter.write_sep("=", "INVARIANT SUMMARY")
    terminalreporter.write_line(f"{'#':>2}  {'status':<8}  invariant")
    terminalreporter.write_line("-" * 88)
    n_pass = sum(1 for s in by_id.values() if s == "PASS")
    for i, title in INVARIANTS.items():
        terminalreporter.write_line(f"{i:>2}  {by_id.get(i, 'MISSING'):<8}  {title}")
    terminalreporter.write_line("-" * 88)
    n_missing = sum(1 for s in by_id.values() if s == "MISSING")
    terminalreporter.write_line(
        f"{n_pass}/{len(INVARIANTS)} named invariants passed ({n_missing} missing from this run)"
    )
