"""Sample cutter: deterministic ISIN selection, latest days, primary rows all kept."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.data.html_fixtures import PrimaryBond, day_html, make_isin, secondary_row
from yubi_valuation.data import sample, schema
from yubi_valuation.data.errors import DataLoadError
from yubi_valuation.data.html_tables import discover_files, read_day
from yubi_valuation.data.loader import load_directory

DAYS = ["28-Nov-2026", "01-Dec-2026", "02-Dec-2026", "03-Dec-2026"]
ISINS = [make_isin(f"S{i:04d}") for i in range(80)]


def _raw(directory: Path, days: list[str] = DAYS) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    bonds = [
        PrimaryBond(
            isin=ISINS[0], ratings=[("CRISIL Ratings Limited", "AAA"), ("ICRA Limited", "AA")]
        )
    ]
    for n, day in enumerate(reversed(days)):  # file names carry no date, like the real downloads
        (directory / f"TradeRepository ({n}).xls").write_text(
            day_html(
                day,
                capital=[secondary_row(i, date=day, wap="100500.0000") for i in ISINS],
                otc=[secondary_row(i, date=day, wavg_yield="9.0000") for i in ISINS],
                primary=bonds,
                rowspan=5,
            ),
            encoding="utf-8",
        )
    return directory


@given(st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=12, max_size=12))
def test_selection_is_a_pure_function_of_the_isin(isin: str) -> None:
    assert sample.isin_selected(isin) == sample.isin_selected(isin.lower())
    assert sample.isin_selected(isin, 1)  # modulus 1 keeps everything
    expected = int(hashlib.sha1(isin.encode()).hexdigest(), 16) % 4 == 0
    assert sample.isin_selected(isin, 4) == expected


def test_about_one_in_modulus_isins_is_selected() -> None:
    isins = [make_isin(f"Q{i:05d}") for i in range(4000)]
    for modulus in (2, 4, 10):
        share = sum(sample.isin_selected(i, modulus) for i in isins) / len(isins)
        assert abs(share - 1 / modulus) < 0.03, modulus


def test_invalid_modulus_and_days_are_rejected_readably(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="modulus"):
        sample.isin_selected(ISINS[0], 0)
    with pytest.raises(ValueError, match="days"):
        sample.build_sample(_raw(tmp_path / "raw"), tmp_path / "out", days=0)


def test_only_the_latest_days_are_cut_and_files_are_named_by_date(tmp_path: Path) -> None:
    raw = _raw(tmp_path / "raw")
    summary = sample.build_sample(raw, tmp_path / "out", days=2, modulus=2)
    assert summary.files == ("TradeRepository_2026-12-02.xls", "TradeRepository_2026-12-03.xls")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted(summary.files)


def test_secondary_rows_are_kept_iff_selected_and_primary_rows_all_stay(tmp_path: Path) -> None:
    raw = _raw(tmp_path / "raw")
    out = tmp_path / "out"
    sample.build_sample(raw, out, days=2, modulus=3)
    wanted = {i for i in ISINS if sample.isin_selected(i, 3)}
    assert 0 < len(wanted) < len(ISINS)
    for path in discover_files(out):
        day = read_day(path)
        for kind in (schema.TABLE_CAPITAL, schema.TABLE_OTC):
            assert set(day.tables[kind].frame["isin"]) == wanted
        primary = day.tables[schema.TABLE_PRIMARY]
        assert len(primary.frame) == 2  # both ratings of the one bond, whatever the filter
        assert primary.continuation_rows_repaired == 1  # the broken rowspan survives the cut


def test_a_bond_keeps_every_row_on_every_day_and_in_both_segments(tmp_path: Path) -> None:
    out = tmp_path / "out"
    sample.build_sample(_raw(tmp_path / "raw"), out, days=3, modulus=3)
    result = load_directory(out)
    t = result.trades
    per_bond = t.groupby("isin").agg(rows=("price", "size"), segments=("segment", "nunique"))
    assert (per_bond["rows"] == 3 * 2).all() and (per_bond["segments"] == 2).all()


def test_the_cut_is_deterministic_and_replaces_stale_files(tmp_path: Path) -> None:
    raw = _raw(tmp_path / "raw")
    out = tmp_path / "out"
    out.mkdir()
    (out / "TradeRepository_1999-01-01.xls").write_text("stale", encoding="utf-8")
    sample.build_sample(raw, out, days=2, modulus=2)
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    sample.build_sample(raw, out, days=2, modulus=2)
    second = {p.name: p.read_bytes() for p in out.iterdir()}
    assert first == second and "TradeRepository_1999-01-01.xls" not in first
    assert all(b"\r" not in v for v in first.values())


def test_a_directory_without_dated_reports_is_a_readable_error(tmp_path: Path) -> None:
    (tmp_path / "x.xls").write_text("<div>No records found</div>", encoding="utf-8")
    with pytest.raises(DataLoadError, match="no dated daily reports"):
        sample.build_sample(tmp_path, tmp_path / "out")


def test_the_committed_sample_is_a_valid_input_for_the_whole_pipeline(sample_dir: Path) -> None:
    files = discover_files(sample_dir)
    assert len(files) == sample.DEFAULT_DAYS
    dates = [read_day(p).report_date for p in files]
    assert None not in dates and len(set(dates)) == len(dates)
    isins = set(load_directory(sample_dir).trades["isin"])
    assert all(sample.isin_selected(i) for i in isins)  # the cut rule held for every bond
