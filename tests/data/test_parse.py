"""Scalar parsing: numbers, dates, missing tokens and ISINs."""

from __future__ import annotations

import math
from datetime import date

import pandas as pd
from hypothesis import given
from hypothesis import strategies as st

from tests.data.html_fixtures import isin_check_digit, make_isin
from yubi_valuation.data import parse, schema


def indian_grouping(value: int) -> str:
    """12345678 -> '1,23,45,678' (last three digits, then pairs)."""
    digits = str(abs(value))
    if len(digits) <= 3:
        grouped = digits
    else:
        head, tail = digits[:-3], digits[-3:]
        pairs = []
        while len(head) > 2:
            pairs.insert(0, head[-2:])
            head = head[:-2]
        pairs.insert(0, head)
        grouped = ",".join([*pairs, tail])
    return ("-" if value < 0 else "") + grouped


@given(st.integers(min_value=0, max_value=10**12), st.integers(min_value=0, max_value=99))
def test_indian_western_and_plain_grouping_parse_identically(whole: int, cents: int) -> None:
    plain = f"{whole}.{cents:02d}"
    western = f"{whole:,}.{cents:02d}"
    indian = f"{indian_grouping(whole)}.{cents:02d}"
    expected = float(plain)
    assert parse.parse_number(plain) == expected
    assert parse.parse_number(western) == expected
    assert parse.parse_number(indian) == expected


@given(st.text(alphabet="abcxyz_%$ ", min_size=1, max_size=8))
def test_non_numeric_text_is_nan_never_a_guess(text: str) -> None:
    if parse.is_missing(text):
        return
    assert math.isnan(parse.parse_number(text))


def test_number_with_trailing_junk_is_not_truncated() -> None:
    assert math.isnan(parse.parse_number("12abc"))


@given(st.sampled_from(sorted(schema.MISSING_TOKENS)) | st.none())
def test_missing_tokens_parse_to_nan_and_none(token: str | None) -> None:
    assert parse.is_missing(token)
    assert math.isnan(parse.parse_number(token))
    assert parse.parse_date(token) is None


@given(st.dates(min_value=date(2000, 1, 1), max_value=date(2099, 12, 31)))
def test_every_date_format_seen_in_the_reports_agrees(d: date) -> None:
    formats = [
        d.strftime("%d-%b-%Y"),
        d.strftime("%d/%m/%Y"),
        d.strftime("%Y-%m-%d"),
        d.strftime("%d-%m-%Y"),
    ]
    assert {parse.parse_date(text) for text in formats} == {d}


def test_sentinel_maturity_year_survives_as_a_real_date() -> None:
    assert parse.parse_date("31-Dec-9999") == date(9999, 12, 31)


@given(st.text(alphabet="0123456789-/ ", max_size=12))
def test_unparseable_dates_are_none_not_errors(text: str) -> None:
    result = parse.parse_date(text)
    assert result is None or isinstance(result, date)


@given(st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=9, max_size=9))
def test_check_digit_of_a_constructed_isin_validates(code: str) -> None:
    isin = make_isin(code)
    assert len(isin) == 12
    assert parse.isin_check_digit_ok(isin)
    assert parse.clean_isin(f"  {isin.lower()} ") == isin


@given(
    st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=9, max_size=9),
    st.integers(min_value=1, max_value=9),
)
def test_any_wrong_check_digit_is_rejected(code: str, shift: int) -> None:
    isin = make_isin(code)
    wrong = isin[:11] + str((int(isin[11]) + shift) % 10)
    assert wrong != isin
    assert not parse.isin_check_digit_ok(wrong)
    assert parse.clean_isin(wrong) is None


def test_parser_accepts_publicly_known_isins_and_matches_the_reference_digit() -> None:
    # Equity ISINs published by the issuers/exchanges (Reliance, Infosys, HDFC Bank): an anchor
    # that does not depend on either check-digit implementation in this repo.
    for isin in ("INE002A01018", "INE009A01021", "INE040A01034"):
        assert parse.isin_check_digit_ok(isin)
        assert isin_check_digit(isin[:11]) == isin[11]


def test_vectorised_helpers_count_failures_instead_of_raising() -> None:
    series = pd.Series(["1.5", "-", "abc", "2,00,000"])
    values, failed = parse.numbers(series)
    assert failed == 1  # only "abc"; "-" is missing, not a failure
    assert values.iloc[0] == 1.5 and values.iloc[3] == 200000.0
    parsed, bad = parse.dates(pd.Series(["04-Dec-2026", "", "31-Foo-2026"]))
    assert bad == 1
    assert parsed.iloc[0] == date(2026, 12, 4) and parsed.iloc[1] is None
