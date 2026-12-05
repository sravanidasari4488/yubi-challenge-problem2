"""Loader: schema, no duplicate rows, deterministic bytes, exact row reconciliation."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.data.conftest import RAW_DIR
from tests.data.html_fixtures import PrimaryBond, day_html, make_isin, secondary_row
from yubi_valuation.data import loader, schema
from yubi_valuation.data.errors import DataLoadError
from yubi_valuation.data.html_tables import discover_files

KEY = ["isin", "trade_date", "segment", "exchange", "price", "face_value_traded"]
CELL = ["isin", "trade_date", "segment", "exchange"]
DATE = "04-Dec-2026"


def _write(directory: Path, name: str, text: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(text, encoding="utf-8")


def _excluded(result: loader.LoadResult, reason: str, table: str | None = None) -> int:
    return result.log.count("excluded", reason, table)


# --- schema on the committed sample ----------------------------------------------------
def test_trades_schema_and_dtypes(sample_result: loader.LoadResult) -> None:
    t = sample_result.trades
    assert list(t.columns) == list(schema.TRADES_COLUMNS)
    assert pd.api.types.is_datetime64_any_dtype(t["trade_date"])
    for col in ("price", "last_price", "consideration_inr", "face_value_traded"):
        assert pd.api.types.is_float_dtype(t[col]), col
    assert pd.api.types.is_integer_dtype(t["num_trades"])
    for col in (
        "yield_is_reported", "face_value_inferred", "face_value_validated",
        "face_value_ambiguous", "is_yield_outlier", "is_price_outlier",
    ):  # fmt: skip
        assert t[col].dtype == bool, col
    assert set(t["segment"]) <= {schema.SEGMENT_CAPITAL, schema.SEGMENT_OTC}
    assert set(t["exchange"]) <= {"BSE", "NSE"}


def test_trades_values_satisfy_their_contracts(sample_result: loader.LoadResult) -> None:
    t = sample_result.trades
    assert (
        t[["isin", "trade_date", "segment", "exchange", "price", "num_trades"]].notna().all().all()
    )
    assert (t["price"] > 0).all() and (t["num_trades"] >= 1).all()
    assert (t["face_value_traded"] > 0).all() and (t["consideration_inr"] > 0).all()
    assert t["isin"].str.fullmatch(schema.ISIN_PATTERN.pattern).all()
    assert t["trade_date"].is_monotonic_increasing


def test_consideration_equals_face_times_price_over_100_in_both_segments(
    sample_result: loader.LoadResult,
) -> None:
    t = sample_result.trades
    np.testing.assert_allclose(
        t["consideration_inr"], t["face_value_traded"] * t["price"] / 100.0, rtol=1e-9
    )


def test_capital_price_is_the_per_bond_price_scaled_by_the_inferred_face(
    sample_result: loader.LoadResult,
) -> None:
    cap = sample_result.trades[sample_result.trades["segment"] == schema.SEGMENT_CAPITAL]
    known = cap.dropna(subset=["face_value_per_bond"])
    np.testing.assert_allclose(
        known["price"], 100.0 * known["price_as_reported"] / known["face_value_per_bond"], rtol=1e-9
    )
    assert cap["face_value_inferred"].all()  # every capital face value is inferred, never reported


def test_capital_yield_is_never_taken_from_the_portal_zero(
    sample_result: loader.LoadResult,
) -> None:
    t = sample_result.trades
    cap = t[t["segment"] == schema.SEGMENT_CAPITAL]
    otc = t[t["segment"] == schema.SEGMENT_OTC]
    assert cap["yield"].isna().all() and not cap["yield_is_reported"].any()
    assert (otc["yield_is_reported"] == otc["yield"].notna()).all()
    assert (otc["yield"].dropna() != 0.0).all()  # a printed 0 would be missing, not a yield
    assert not otc["face_value_inferred"].any()


def test_face_value_validation_flags_are_consistent(sample_result: loader.LoadResult) -> None:
    cap = sample_result.trades[sample_result.trades["segment"] == schema.SEGMENT_CAPITAL]
    assert not (cap["face_value_ambiguous"] & cap["face_value_validated"]).any()
    assert cap.loc[cap["face_value_ambiguous"], "face_value_source"].eq("price_band").all()


# --- duplicates ---------------------------------------------------------------------------
def test_no_duplicate_isin_date_price_size_rows_after_cleaning(
    sample_result: loader.LoadResult,
) -> None:
    t = sample_result.trades
    assert not t.duplicated(subset=KEY).any()
    assert not t.duplicated(subset=CELL).any()  # one row per bond, day, segment and venue


def test_bond_master_schema_and_internal_consistency(sample_result: loader.LoadResult) -> None:
    m = sample_result.bond_master
    assert list(m.columns) == list(schema.BOND_MASTER_COLUMNS)
    assert m["isin"].is_unique and m["isin"].is_monotonic_increasing
    assert (m["is_supported"] == m["unsupported_reason"].isna()).all()
    assert (m["is_rating_imputed"] == (m["rating_source"] == "issuer_peer")).all()
    notch = m["rating_notch"].dropna()
    assert notch.between(1, 18).all()
    assert (m["rating"].isna() == m["rating_notch"].isna()).all()
    assert (m["rating_source"] == "none").sum() == m["rating"].isna().sum()
    assert set(sample_result.trades["isin"]) <= set(m["isin"])


# --- exact accounting -----------------------------------------------------------------------
def test_every_raw_secondary_row_is_either_a_trade_or_a_logged_exclusion(
    sample_result: loader.LoadResult,
) -> None:
    raw = len(sample_result.raw_secondary)
    excluded = sum(
        _excluded(sample_result, reason, f"secondary:{kind}")
        for kind in (schema.TABLE_CAPITAL, schema.TABLE_OTC)
        for reason in loader.SECONDARY_REASONS
    ) + _excluded(sample_result, "malformed_row_width", "secondary")
    assert raw - excluded == len(sample_result.trades)
    daily = int(sample_result.day_stats[["capital_rows", "otc_rows"]].to_numpy().sum())
    assert daily == raw  # the per-day counts agree with the rows actually parsed


@pytest.mark.skipif(
    not RAW_DIR.is_dir() or len(discover_files(RAW_DIR)) != 31,
    reason="the 31 real daily files are not present (data/raw is not committed)",
)
def test_full_real_dataset_reconciles_43141_minus_211_minus_51() -> None:
    """Snapshot of the real 21 Oct - 4 Dec 2026 data. Skipped on any other data set."""
    result = loader.load_directory(RAW_DIR)
    raw = len(result.raw_secondary)
    duplicates = sum(
        _excluded(result, "exact_duplicate_row", f"secondary:{k}") for k in ("capital", "otc")
    )
    zero_value = sum(
        _excluded(result, "unparseable_or_non_positive_trade_value", f"secondary:{k}")
        for k in ("capital", "otc")
    )
    assert (raw, duplicates, zero_value) == (43_141, 211, 20 + 31)
    assert raw - duplicates - zero_value == 42_879 == len(result.trades)


# --- synthetic edge cases ------------------------------------------------------------------
def _otc(i: int, **kw: str) -> list[str]:
    return secondary_row(make_isin(f"E{i:04d}"), date=DATE, wavg_yield="9.1000", **kw)


def test_invalid_isin_wrong_date_and_zero_value_rows_are_excluded_with_reasons(
    tmp_path: Path,
) -> None:
    good = _otc(1)
    bad_isin = secondary_row("INE000000009", date=DATE, wavg_yield="9.0000")  # wrong check digit
    wrong_day = secondary_row(make_isin("E0002"), date="03-Dec-2026", wavg_yield="9.0000")
    zero_value = _otc(3, value_lacs="0.00")
    no_trades = _otc(4, trades="0")
    bad_price = _otc(5, wap="-")
    _write(
        tmp_path,
        "d.xls",
        day_html(DATE, otc=[good, bad_isin, wrong_day, zero_value, no_trades, bad_price]),
    )
    result = loader.load_directory(tmp_path)
    assert len(result.trades) == 1 and result.trades["isin"].iloc[0] == good[2]
    assert _excluded(result, "invalid_isin", "secondary:otc") == 1
    assert _excluded(result, "trade_date_not_report_date", "secondary:otc") == 1
    assert _excluded(result, "unparseable_or_non_positive_trade_value", "secondary:otc") == 1
    assert _excluded(result, "non_positive_num_trades", "secondary:otc") == 1
    assert _excluded(result, "unparseable_or_non_positive_price", "secondary:otc") == 1
    log = result.log.to_frame()
    examples = log[(log["reason"] == "invalid_isin") & (log["count"] > 0)]["examples"].iloc[0]
    assert "INE000000009" in str(examples)  # the log says which row, not just how many


def test_exact_twins_are_removed_once_but_a_different_price_is_not_a_duplicate(
    tmp_path: Path,
) -> None:
    row = _otc(1)
    other_price = [*row[:12], "99.5000", *row[13:]]
    other_price[11] = "99.5000"
    other_price[2] = row[2]
    other_price[0] = "BSE"  # a different venue: same ISIN, same day, legitimately separate
    _write(tmp_path, "d.xls", day_html(DATE, otc=[row, row, row, other_price]))
    result = loader.load_directory(tmp_path)
    assert _excluded(result, "exact_duplicate_row", "secondary:otc") == 2
    assert len(result.trades) == 2
    assert not result.trades.duplicated(subset=KEY).any()


def test_indian_digit_grouping_in_the_trade_value_is_read_correctly(tmp_path: Path) -> None:
    plain = _otc(1, value_lacs="125000.50")
    indian = _otc(2, value_lacs="1,25,000.50")
    _write(tmp_path, "d.xls", day_html(DATE, otc=[plain, indian]))
    t = loader.load_directory(tmp_path).trades.sort_values("isin")
    assert t["face_value_traded"].nunique() == 1
    assert t["face_value_traded"].iloc[0] == pytest.approx(125000.50 * schema.LAKH)


def test_a_day_with_only_capital_rows_and_no_otc_does_not_crash(tmp_path: Path) -> None:
    rows = [
        secondary_row(
            make_isin(f"C{i}"), date=DATE, wap="100500.0000", last="100500.0000", value_lacs="5.00"
        )
        for i in range(3)
    ]
    _write(tmp_path, "d.xls", day_html(DATE, capital=rows))
    result = loader.load_directory(tmp_path)
    assert len(result.trades) == 3
    assert set(result.trades["face_value_source"]) == {"price_band"}  # the only evidence left
    assert (result.trades["face_value_per_bond"] == 100_000.0).all()


def test_a_day_with_only_otc_rows_and_no_capital_does_not_crash(tmp_path: Path) -> None:
    _write(tmp_path, "d.xls", day_html(DATE, otc=[_otc(1), _otc(2)]))
    result = loader.load_directory(tmp_path)
    assert len(result.trades) == 2 and set(result.trades["segment"]) == {schema.TABLE_OTC}


def test_an_empty_day_next_to_a_normal_day_is_kept_as_a_counted_empty_day(tmp_path: Path) -> None:
    _write(tmp_path, "a_empty.xls", "<div>No records found</div>")
    _write(tmp_path, "b_full.xls", day_html(DATE, otc=[_otc(1)]))
    result = loader.load_directory(tmp_path)
    assert len(result.trades) == 1
    assert result.log.count("excluded", "empty_day_no_tables", "files") == 1


def test_a_directory_of_only_empty_days_gives_empty_correctly_typed_tables(tmp_path: Path) -> None:
    _write(tmp_path, "a.xls", "<div>No records found</div>")
    result = loader.load_directory(tmp_path)
    assert result.trades.empty and result.bond_master.empty
    assert list(result.trades.columns) == list(schema.TRADES_COLUMNS)
    assert list(result.bond_master.columns) == list(schema.BOND_MASTER_COLUMNS)


def test_an_unreadable_file_is_logged_and_the_rest_still_load(tmp_path: Path) -> None:
    (tmp_path / "bad.xls").write_bytes(b"\xff\xfe\x00\x81 not utf-8 \xc3\x28")
    _write(tmp_path, "ok.xls", day_html(DATE, otc=[_otc(1)]))
    result = loader.load_directory(tmp_path)
    assert len(result.trades) == 1
    assert _excluded(result, "unreadable_file", "files") == 1


def test_missing_or_empty_directory_is_a_readable_error(tmp_path: Path) -> None:
    with pytest.raises(DataLoadError, match="not found"):
        loader.load_directory(tmp_path / "nope")
    with pytest.raises(DataLoadError, match="no daily report files"):
        loader.load_directory(tmp_path)


def test_primary_rating_recovery_works_through_the_loader_with_broken_rowspan(
    tmp_path: Path,
) -> None:
    isin = make_isin("PRI1")
    bond = PrimaryBond(
        isin=isin, ratings=[("CRISIL Ratings Limited", "AAA"), ("ICRA Limited", "AA")]
    )
    _write(
        tmp_path,
        "d.xls",
        day_html(DATE, otc=[secondary_row(isin, date=DATE)], primary=[bond], rowspan=7),
    )
    result = loader.load_directory(tmp_path)
    row = result.bond_master.set_index("isin").loc[isin]
    assert row["rating"] == "AA" and row["rating_source"] == "primary_issuance"
    assert result.log.count("repaired", "continuation_rows_completed_from_row_above") == 1


@settings(
    max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    kinds=st.lists(
        st.sampled_from(["ok", "bad_isin", "zero_value", "zero_trades", "dup"]),
        min_size=1,
        max_size=25,
    )
)
def test_raw_rows_equal_trades_plus_exclusions_for_any_mix_of_good_and_bad_rows(
    kinds: list[str], tmp_path_factory: pytest.TempPathFactory
) -> None:
    rows: list[list[str]] = []
    for i, kind in enumerate(kinds):
        base = _otc(i)
        if kind == "bad_isin":
            base[2] = "INE000000009"
        elif kind == "zero_value":
            base[10] = "0.00"
        elif kind == "zero_trades":
            base[9] = "0"
        elif kind == "dup" and rows:
            base = list(rows[-1])
        rows.append(base)
    directory = tmp_path_factory.mktemp("mix")
    _write(directory, "d.xls", day_html(DATE, otc=rows))
    result = loader.load_directory(directory)
    excluded = sum(_excluded(result, r, "secondary:otc") for r in loader.SECONDARY_REASONS)
    assert len(result.raw_secondary) == len(rows)
    assert len(result.trades) + excluded == len(rows)  # nothing disappears unlogged
    assert not result.trades.duplicated(subset=KEY).any()


# --- determinism -------------------------------------------------------------------------------
def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_two_runs_write_byte_identical_files(sample_dir: Path, tmp_path: Path) -> None:
    a = loader.write_outputs(loader.load_directory(sample_dir), tmp_path / "a")
    b = loader.write_outputs(loader.load_directory(sample_dir), tmp_path / "b")
    assert a == b
    for name in a:
        assert _digest(tmp_path / "a" / name) == _digest(tmp_path / "b" / name)
    manifest = (tmp_path / "a" / "manifest.json").read_text(encoding="utf-8")
    assert "\r" not in manifest and all(h in manifest for h in a.values())


def test_input_file_order_does_not_change_the_output(sample_dir: Path, tmp_path: Path) -> None:
    files = discover_files(sample_dir)
    forward = loader.write_outputs(loader.load_files(files), tmp_path / "f")
    backward = loader.write_outputs(loader.load_files(list(reversed(files))), tmp_path / "r")
    assert forward == backward


def test_output_files_use_lf_and_iso_dates_and_read_back_typed(
    sample_result: loader.LoadResult, tmp_path: Path
) -> None:
    loader.write_outputs(sample_result, tmp_path)
    raw = (tmp_path / "trades.csv").read_bytes()
    assert b"\r\n" not in raw
    t = loader.read_trades(tmp_path / "trades.csv")
    assert pd.api.types.is_datetime64_any_dtype(t["trade_date"])
    assert t["trade_date"].dt.date.min() >= date(2000, 1, 1)
    assert len(t) == len(sample_result.trades)
    np.testing.assert_allclose(t["price"], sample_result.trades["price"], rtol=1e-9)
    m = loader.read_bond_master(tmp_path / "bond_master.csv")
    assert str(m["rating_notch"].dtype) == "Int64" and len(m) == len(sample_result.bond_master)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "bond_master.csv", "daily_counts.csv", "exclusions.csv", "manifest.json", "trades.csv",
    ]  # fmt: skip
