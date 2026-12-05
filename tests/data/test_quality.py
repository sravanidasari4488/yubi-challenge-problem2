"""Data-quality report: deterministic, complete, self-reconciling; zero-coupon diagnostic."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from yubi_valuation.data import quality
from yubi_valuation.data.loader import LoadResult, load_directory, load_files

SECTIONS = [
    "## 1. Rows per day",
    "## 2. Exclusions, repairs, imputations and flags",
    "## 3. Missing values per field",
    "## 4. Duplicates",
    "## 5. Outliers",
    "## 6. Liquidity",
    "## 7. Rating coverage",
    "## 8. Capital-market face value",
    "## 9. Instruments the pricer must abstain on",
    "## 10. Is a coupon of 0 really a zero-coupon bond?",
]


def test_report_has_every_section_in_order(sample_result: LoadResult) -> None:
    text = quality.render_report(sample_result)
    positions = [text.index(h) for h in SECTIONS]
    assert positions == sorted(positions)
    assert text.startswith("# Data quality report") and text.endswith("\n")


def test_report_reconciles_its_own_row_counts(sample_result: LoadResult) -> None:
    text = quality.render_report(sample_result)
    assert "(equal)" in text and "MISMATCH" not in text
    assert f"{len(sample_result.trades):,}" in text


def test_report_is_deterministic_across_independent_loads(sample_dir: Path) -> None:
    a = quality.render_report(load_directory(sample_dir))
    b = quality.render_report(load_directory(sample_dir))
    assert a == b


def test_report_has_no_timestamps_or_absolute_paths(sample_result: LoadResult) -> None:
    text = quality.render_report(sample_result)
    assert "00:00:00" not in text and "\r" not in text
    assert "C:\\" not in text and "/home/" not in text and "Users" not in text


def test_report_lists_every_flagged_exclusion_reason_with_a_count(
    sample_result: LoadResult,
) -> None:
    text = quality.render_report(sample_result)
    log = sample_result.log.to_frame()
    for row in log[(log["kind"] == "excluded") & (log["count"] > 0)].itertuples():
        assert row.reason in text


def test_report_on_an_empty_dataset_does_not_crash(tmp_path: Path) -> None:
    (tmp_path / "a.xls").write_text("<div>No records found</div>", encoding="utf-8")
    text = quality.render_report(load_directory(tmp_path))
    assert "# Data quality report" in text and "_no trades_" in text
    assert quality.render_report(load_files([])).startswith("# Data quality report")


def test_markdown_table_escapes_pipes_and_handles_empty() -> None:
    assert quality._md_table(pd.DataFrame()) == "_(none)_\n"
    table = quality._md_table(pd.DataFrame({"a": ["x|y"], "b": [1234567.0]}))
    assert "x\\|y" in table and "1,234,567" in table


# --- zero-coupon diagnostic -------------------------------------------------------------------
def _frames(price: float, yld: float, years: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    trade_date = pd.Timestamp("2026-12-01")
    maturity = trade_date + pd.Timedelta(days=round(years * 365))
    trades = pd.DataFrame(
        {
            "isin": ["INE000000001"],
            "trade_date": [trade_date],
            "segment": ["otc"],
            "price": [price],
            "yield": [yld],
        }
    )
    master = pd.DataFrame(
        {
            "isin": ["INE000000001"],
            "coupon_flag": ["zero_unconfirmed"],
            "maturity_date": [maturity.date()],
        }
    )
    return trades, master


@given(
    st.floats(min_value=3.0, max_value=15.0, allow_nan=False),
    st.floats(min_value=0.5, max_value=10.0, allow_nan=False),
)
def test_a_true_zero_coupon_price_is_consistent_and_a_par_bond_is_not(
    yld: float, years: float
) -> None:
    assume(
        (1 + yld / 100) ** (round(years * 365) / 365.0) - 1 > quality.ZERO_COUPON_PRICE_TOLERANCE
    )
    trades, master = _frames(price=100.0, yld=yld, years=years)
    zcb_price = 100.0 / (1 + yld / 100) ** (round(years * 365) / 365.0)
    consistent = quality.zero_coupon_consistency(*_frames(zcb_price, yld, years))
    assert bool(consistent["consistent"].iloc[0])
    assert abs(float(consistent["relative_gap"].iloc[0])) < 1e-9
    par = quality.zero_coupon_consistency(trades, master)
    assert not bool(par["consistent"].iloc[0])
    assert float(par["relative_gap"].iloc[0]) > quality.ZERO_COUPON_PRICE_TOLERANCE


def test_only_unconfirmed_zero_coupon_otc_rows_with_a_usable_maturity_are_tested() -> None:
    trades, master = _frames(100.0, 9.0, 3.0)
    capital = trades.assign(segment="capital_market", **{"yield": float("nan")})
    assert quality.zero_coupon_consistency(capital, master).empty  # no capital yield to test
    explicit = master.assign(coupon_flag="zero_coupon_explicit")
    assert quality.zero_coupon_consistency(trades, explicit).empty
    sentinel = master.assign(maturity_date=date(9999, 12, 31))
    assert quality.zero_coupon_consistency(trades, sentinel).empty
    nearly_matured = _frames(100.0, 9.0, 0.01)
    assert quality.zero_coupon_consistency(*nearly_matured).empty


def test_rows_that_could_not_have_rejected_a_par_bond_are_not_counted() -> None:
    # 6 months at 3 %: a par bond is only ~1.5 % above the zero-coupon price, inside the 3 %
    # tolerance, so the test is uninformative there and the row is left out.
    assert quality.zero_coupon_consistency(*_frames(100.0, 3.0, 0.5)).empty
    assert len(quality.zero_coupon_consistency(*_frames(100.0, 9.0, 3.0))) == 1


@pytest.mark.parametrize("fraction", [quality.PARTIAL_DAY_FRACTION])
def test_a_partial_day_is_flagged_per_segment(tmp_path: Path, fraction: float) -> None:
    from tests.data.html_fixtures import day_html, make_isin, secondary_row

    def rows(day: str, n: int) -> list[list[str]]:
        return [secondary_row(make_isin(f"P{i:03d}"), date=day) for i in range(n)]

    days = ["01-Dec-2026", "02-Dec-2026", "03-Dec-2026", "04-Dec-2026"]
    for day, n in zip(days, [40, 40, 40, 10], strict=True):
        (tmp_path / f"{day}.xls").write_text(
            day_html(day, capital=rows(day, n), otc=rows(day, 40)), encoding="utf-8"
        )
    assert fraction * 40 > 10
    text = quality.render_report(load_directory(tmp_path))
    assert "2026-12-04" in text and "PARTIAL (capital)" in text
    assert "PARTIAL (otc)" not in text and "PARTIAL (both)" not in text
