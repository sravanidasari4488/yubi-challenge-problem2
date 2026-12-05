"""CLI: `run` on the sample, `load` with a report, errors, and the unbuilt stages."""

from __future__ import annotations

from pathlib import Path

import pytest

from yubi_valuation import cli


def test_run_on_the_sample_exits_zero_prints_a_summary_and_says_what_is_missing(
    sample_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(["run", "--data", str(sample_dir), "--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert code == 0
    assert "trade rows" in out and "bonds (traded)" in out and "rows excluded" in out
    assert "not implemented yet" in out and "No valuations were produced" in out
    assert (tmp_path / "out" / "trades.csv").is_file()
    assert (tmp_path / "out" / "bond_master.csv").is_file()


def test_run_output_is_identical_between_two_runs(
    sample_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["run", "--data", str(sample_dir), "--out", str(tmp_path / "a")])
    first = capsys.readouterr().out.replace(str(tmp_path / "a"), "OUT")
    cli.main(["run", "--data", str(sample_dir), "--out", str(tmp_path / "b")])
    second = capsys.readouterr().out.replace(str(tmp_path / "b"), "OUT")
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


@pytest.mark.parametrize("command", ["bench", "app"])
def test_unbuilt_stages_exit_non_zero_instead_of_pretending(
    command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([command]) == 1
    assert "not implemented" in capsys.readouterr().err


def test_a_missing_command_is_an_argparse_error() -> None:
    with pytest.raises(SystemExit) as info:
        cli.main([])
    assert info.value.code == 2
