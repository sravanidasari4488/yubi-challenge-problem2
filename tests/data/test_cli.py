"""CLI: `run` on the sample, `load` with a report, errors, and unfinished stages."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from yubi_valuation import cli


def _strip_timings(text: str) -> str:
    """Drop wall-clock lines so two runs can be compared for content."""
    lines = []
    for line in text.splitlines():
        if re.search(r"\d+\.\d+s", line) and ("timing:" in line or "loaded " in line or "fit done" in line):
            continue
        lines.append(line)
    return "\n".join(lines)


def test_run_on_the_sample_exits_zero_and_prints_valuation_summary(
    sample_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(
        ["run", "--data", str(sample_dir), "--out", str(tmp_path / "out"), "--batch-size", "12"]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "trade rows" in out and "bonds (traded)" in out and "rows excluded" in out
    assert "results summary" in out
    assert "OK / LOW / ABSTAIN" in out
    assert "stratified batch" in out
    assert "held-out coverage" in out
    assert "smoke test" in out
    assert "not implemented yet" not in out
    assert (tmp_path / "out" / "trades.csv").is_file()
    assert (tmp_path / "out" / "bond_master.csv").is_file()


def test_run_outputs_match_between_two_runs(
    sample_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(
        ["run", "--data", str(sample_dir), "--out", str(tmp_path / "a"), "--batch-size", "12"]
    )
    first = _strip_timings(capsys.readouterr().out.replace(str(tmp_path / "a"), "OUT"))
    cli.main(
        ["run", "--data", str(sample_dir), "--out", str(tmp_path / "b"), "--batch-size", "12"]
    )
    second = _strip_timings(capsys.readouterr().out.replace(str(tmp_path / "b"), "OUT"))
    assert first == second
    assert (tmp_path / "a" / "trades.csv").read_bytes() == (
        tmp_path / "b" / "trades.csv"
    ).read_bytes()


def test_run_on_a_missing_or_empty_directory_exits_2_with_a_readable_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for target in (tmp_path / "missing", tmp_path):
        assert cli.main(["run", "--data", str(target), "--out", str(tmp_path / "o")]) == 2
        err = capsys.readouterr().err
        assert err.startswith("error:") and "Traceback" not in err


def test_load_writes_tables_and_the_quality_report(
    sample_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "docs" / "data_quality.md"
    code = cli.main(
        ["load", "--raw", str(sample_dir), "--out", str(tmp_path / "out"), "--report", str(report)]
    )
    assert code == 0 and "loaded 5 day(s)" in capsys.readouterr().out
    assert report.read_text(encoding="utf-8").startswith("# Data quality report")
    assert (tmp_path / "out" / "exclusions.csv").is_file()


def test_a_missing_command_is_an_argparse_error() -> None:
    with pytest.raises(SystemExit) as info:
        cli.main([])
    assert info.value.code == 2
