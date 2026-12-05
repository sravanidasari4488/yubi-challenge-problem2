"""Scalar parsing for raw report cells: missing tokens, numbers, dates and ISINs.

Every function either returns a parsed value or ``None``/``NaN``; none raises on bad
input, so callers can count failures instead of crashing or silently coercing.

Numbers accept ``1234.5``, ``1,234.5`` and Indian digit grouping ``12,34,567.50``.
Dates accept the formats seen in the reports, ``04-Dec-2026`` (secondary tables and
maturity) and ``03/12/2026`` (primary issue date, day first), plus ISO ``2026-12-04``.

ISIN check digit (ISO 6166): expand letters to two digits (A=10 ... Z=35), then apply
the Luhn algorithm, so that the weighted digit sum is divisible by 10.
"""

from __future__ import annotations

import re
from datetime import date, datetime

import numpy as np
import pandas as pd

from yubi_valuation.data import schema

_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_DATE_FORMATS: tuple[str, ...] = ("%d-%b-%Y", "%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%d %b %Y")


def is_missing(text: str | None) -> bool:
    """True for the portal's "no value" spellings: empty, ``-``, ``NaN``, ``N/A`` ..."""
    return text is None or text.strip().lower() in schema.MISSING_TOKENS


def parse_number(text: str | None) -> float:
    """Parse a numeric cell; ``NaN`` if missing or malformed.

    Thousand separators (Western or Indian grouping) are removed, nothing else is
    guessed: ``"12abc"`` is ``NaN``, not ``12``.
    """
    if text is None or is_missing(text):
        return float("nan")
    cleaned = text.strip().replace(",", "").replace(" ", "")
    if not _NUMBER.match(cleaned):
        return float("nan")
    return float(cleaned)


def parse_date(text: str | None) -> date | None:
    """Parse a date cell in any known format; ``None`` if missing or unrecognised.

    Day-first is assumed for numeric formats (the Indian convention). Dates beyond the
    year 2262 are accepted here and handled by the caller (they are perpetual-maturity
    sentinels such as ``31-Dec-9999``).
    """
    if text is None or is_missing(text):
        return None
    cleaned = text.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def numbers(series: pd.Series) -> tuple[pd.Series, int]:
    """Vectorised :func:`parse_number`.

    Returns the floats and the count of non-missing cells that failed to parse (so the
    caller can log them).
    """
    parsed = series.map(parse_number).astype("float64")
    # astype(bool): on an empty string column ``map`` returns a non-bool dtype, whose sum is "".
    present = ~series.map(is_missing).astype(bool)
    return parsed, int((present & parsed.isna()).sum())


def dates(series: pd.Series) -> tuple[pd.Series, int]:
    """Vectorised :func:`parse_date` to ``object`` dates (``None`` for missing).

    Python ``date`` objects (not ``datetime64``) so far-future sentinel years survive.
    """
    parsed = series.map(parse_date).astype(object)
    present = ~series.map(is_missing).astype(bool)
    return parsed, int((present & parsed.isna()).sum())


def isin_check_digit_ok(isin: str) -> bool:
    """True if ``isin`` is 12 characters and its check digit is valid (ISO 6166 / Luhn)."""
    if not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}[0-9]", isin):
        return False
    digits = "".join(str(int(ch, 36)) for ch in isin)
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def clean_isin(text: str | None) -> str | None:
    """Upper-case and strip an ISIN.

    Returns ``None`` if it is not a well-formed Indian ISIN with a valid check digit.
    """
    if text is None:
        return None
    candidate = text.strip().upper()
    if schema.ISIN_PATTERN.match(candidate) and isin_check_digit_ok(candidate):
        return candidate
    return None


def to_iso(values: pd.Series) -> pd.Series:
    """Format a series of ``date`` objects as ISO strings (``None`` stays missing)."""
    return values.map(lambda d: d.isoformat() if isinstance(d, date) else None)


def nan_to_none(value: float) -> float | None:
    """``NaN`` to ``None`` for JSON/markdown output."""
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else value
