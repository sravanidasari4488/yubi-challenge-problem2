"""HTML extraction: three tables by title, continuation repair independent of rowspan."""

from __future__ import annotations

import itertools

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.data.html_fixtures import (
    PrimaryBond,
    day_html,
    make_isin,
    secondary_row,
)
from yubi_valuation.data import schema
from yubi_valuation.data.errors import DataLoadError
from yubi_valuation.data.html_tables import parse_html

DATE = "04-Dec-2026"
AGENCIES = ["CRISIL Ratings Limited", "ICRA Limited", "CARE Ratings Limited"]


def _bonds(rating_counts: list[int]) -> list[PrimaryBond]:
    bonds = []
    for i, n in enumerate(rating_counts):
        ratings = [(AGENCIES[j % len(AGENCIES)], "AAA" if j % 2 == 0 else "AA+") for j in range(n)]
        bonds.append(PrimaryBond(isin=make_isin(f"P{i:04d}"), ratings=ratings))
    return bonds


def _secondary(n: int, prefix: str) -> list[list[str]]:
    return [secondary_row(make_isin(f"{prefix}{i:04d}"), date=DATE) for i in range(n)]


@pytest.mark.parametrize("order", list(itertools.permutations(["capital", "otc", "primary"])))
def test_tables_are_found_by_title_whatever_their_order(order: tuple[str, ...]) -> None:
    html = day_html(
        DATE,
        capital=_secondary(3, "C"),
        otc=_secondary(5, "O"),
        primary=_bonds([1, 2]),
        order=order,
    )
    day = parse_html(html, "x.xls")
    assert set(day.tables) == {schema.TABLE_CAPITAL, schema.TABLE_OTC, schema.TABLE_PRIMARY}
    assert len(day.tables[schema.TABLE_CAPITAL].frame) == 3
    assert len(day.tables[schema.TABLE_OTC].frame) == 5
    assert len(day.tables[schema.TABLE_PRIMARY].frame) == 3  # 1 + 2 rating rows
    assert day.report_date == DATE


@settings(max_examples=40, deadline=None)
@given(
    rating_counts=st.lists(st.integers(min_value=1, max_value=4), min_size=1, max_size=6),
    declared=st.one_of(st.none(), st.integers(min_value=0, max_value=9)),
)
def test_continuation_repair_ignores_the_declared_rowspan(
    rating_counts: list[int], declared: int | None
) -> None:
    bonds = _bonds(rating_counts)
    reference = parse_html(day_html(DATE, primary=bonds, rowspan=1), "ref").tables[
        schema.TABLE_PRIMARY
    ]
    other = parse_html(day_html(DATE, primary=bonds, rowspan=declared), "alt").tables[
        schema.TABLE_PRIMARY
    ]
    pd.testing.assert_frame_equal(reference.frame, other.frame)
    assert len(other.frame) == sum(rating_counts)  # one row per (bond, rating): none lost
    assert other.continuation_rows_repaired == sum(n - 1 for n in rating_counts)
    assert other.malformed_rows == []


@given(st.lists(st.integers(min_value=1, max_value=4), min_size=1, max_size=6))
def test_every_repaired_row_keeps_its_bond_identity_and_its_own_rating(
    rating_counts: list[int],
) -> None:
    bonds = _bonds(rating_counts)
    frame = parse_html(day_html(DATE, primary=bonds), "x").tables[schema.TABLE_PRIMARY].frame
    expected = [
        (bond.isin, bond.issuer, agency, rating)
        for bond in bonds
        for agency, rating in bond.ratings
    ]
    got = list(
        zip(
            frame["isin"],
            frame["issuer_name"],
            frame["rating_agency"],
            frame["rating"],
            strict=True,
        )
    )
    assert got == expected


def test_cells_stay_raw_strings_so_nothing_is_coerced_by_pandas() -> None:
    row = secondary_row(
        make_isin("RAW"), date=DATE, value_lacs="12,345.60", coupon="0.0000", remarks="-"
    )
    frame = parse_html(day_html(DATE, capital=[row]), "x").tables[schema.TABLE_CAPITAL].frame
    assert frame["trade_value_lacs"].tolist() == ["12,345.60"]
    assert frame["coupon_pct"].tolist() == ["0.0000"]
    assert frame["remarks"].tolist() == ["-"]
    assert all(frame[c].map(type).eq(str).all() for c in frame.columns)


def test_isin_text_is_taken_from_inside_the_link() -> None:
    isin = make_isin("LNK")
    frame = (
        parse_html(day_html(DATE, otc=[secondary_row(isin, date=DATE)]), "x")
        .tables[schema.TABLE_OTC]
        .frame
    )
    assert frame["isin"].tolist() == [isin]


def test_empty_and_blank_files_are_empty_days_not_errors() -> None:
    for text in ("", "   \n"):
        day = parse_html(text, "empty.xls")
        assert day.tables == {} and day.report_date is None and day.notes
    no_tables = parse_html("<div>No records found</div>", "closed.xls")
    assert no_tables.tables == {}
    assert any("no recognised tables" in note for note in no_tables.notes)


def test_a_table_with_a_title_but_no_rows_gives_an_empty_typed_frame() -> None:
    day = parse_html(day_html(DATE, capital=[], otc=_secondary(2, "O")), "x")
    capital = day.tables[schema.TABLE_CAPITAL].frame
    assert len(capital) == 0
    assert {"isin", "wap", "trade_value_lacs"} <= set(capital.columns)


def test_unrecognised_tables_are_skipped_with_a_note() -> None:
    html = day_html(DATE, otc=_secondary(1, "O")).replace(
        "</div>",
        "<table><tr><th colspan='1'>Disclaimer</th></tr><tr><th>Note</th></tr>"
        "<tr><td>hello</td></tr></table></div>",
    )
    day = parse_html(html, "x")
    assert set(day.tables) == {schema.TABLE_CAPITAL, schema.TABLE_OTC, schema.TABLE_PRIMARY}
    assert len(day.tables[schema.TABLE_OTC].frame) == 1
    assert any("unrecognised title" in note for note in day.notes)


def test_missing_expected_column_is_a_readable_error_naming_the_column() -> None:
    html = day_html(DATE, otc=_secondary(1, "O")).replace(
        "Weighted Average Yield", "Yield (renamed)"
    )
    with pytest.raises(DataLoadError) as info:
        parse_html(html, "broken.xls")
    message = str(info.value)
    assert "broken.xls" in message and "wavg_yield" in message


def test_title_date_disagreement_is_reported() -> None:
    html = day_html(DATE, capital=_secondary(1, "C")).replace(
        "OTC including RFQ market segment for 04-Dec-2026",
        "OTC including RFQ market segment for 03-Dec-2026",
    )
    html = html.replace("</div>", "") + (
        "<table><tr><th colspan='15'> Secondary market Repository for Bonds traded in OTC "
        "including RFQ market segment for 03-Dec-2026</th></tr></table></div>"
    )
    day = parse_html(html, "x")
    assert any("disagree" in note for note in day.notes)
