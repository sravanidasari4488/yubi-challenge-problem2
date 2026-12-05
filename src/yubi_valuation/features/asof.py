r"""As-of discipline: features for valuation date :math:`t` see only the close of :math:`t-1`.

Every public feature function takes an ``as_of`` argument. The history it may use is

.. math:: \{d : d < t\}

i.e. every trade dated on or before the previous calendar day. A row dated :math:`t` is
the *target* of the valuation, never a feature. Static bond attributes (coupon, maturity,
issuer, listing, issue size) are known at issuance and are not look-ahead.

The leakage tests in ``tests/features/`` delete or corrupt every row with
``trade_date >= as_of`` and require every feature column to be unchanged.
"""

from __future__ import annotations

import pandas as pd

from yubi_valuation.features.errors import AsOfError


def as_of_timestamp(as_of: pd.Timestamp | str) -> pd.Timestamp:
    """Normalise an as-of date to a midnight Timestamp (timezone-naive)."""
    value = pd.Timestamp(as_of)
    if pd.isna(value):
        raise AsOfError("as_of must be a real date, not NaT")
    return value.normalize()


def history_before(
    frame: pd.DataFrame, as_of: pd.Timestamp | str, column: str = "trade_date"
) -> pd.DataFrame:
    r"""Rows of ``frame`` with ``column`` strictly before ``as_of``.

    Formula: keep rows with dates strictly before ``as_of``. Raises if ``column`` is missing.
    """
    cutoff = as_of_timestamp(as_of)
    if column not in frame.columns:
        raise AsOfError(
            f"frame has no {column!r} column; cannot cut history before {cutoff.date()}"
        )
    dates = pd.to_datetime(frame[column])
    return frame.loc[dates < cutoff].copy()


def require_as_of(as_of: pd.Timestamp | str) -> pd.Timestamp:
    """Validate and return ``as_of``; used at the top of every feature function."""
    return as_of_timestamp(as_of)
