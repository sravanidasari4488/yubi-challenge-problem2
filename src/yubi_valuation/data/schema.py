"""Column vocabulary for the NSDL Trade Repository reports and for the tidy output tables.

Conventions used throughout the data layer (Indian debt-market style):

* **Price** is quoted per 100 of face value ("clean price", percent of par).
* **Yield** is an annualised percentage (``9.25`` means 9.25 % p.a.); spreads are in bps.
* **Trade value** is in rupees; the source reports lakhs (1 lakh = 100 000) and
  issue sizes in crores (1 crore = 10 000 000).
* **ISIN** is 12 characters: ``IN`` + 9 alphanumerics + 1 check digit (ISO 6166, Luhn).
"""

from __future__ import annotations

import re
from typing import Final

LAKH: Final[float] = 1.0e5
CRORE: Final[float] = 1.0e7

SEGMENT_CAPITAL: Final[str] = "capital_market"
SEGMENT_OTC: Final[str] = "otc"
SEGMENTS: Final[tuple[str, ...]] = (SEGMENT_CAPITAL, SEGMENT_OTC)

TABLE_CAPITAL: Final[str] = "capital"
TABLE_OTC: Final[str] = "otc"
TABLE_PRIMARY: Final[str] = "primary"

# Substring that identifies each table by its title row, e.g.
# "Secondary market Repository for Bonds traded in Capital market segment for 04-Dec-2026".
TITLE_PATTERNS: Final[dict[str, re.Pattern[str]]] = {
    TABLE_CAPITAL: re.compile(r"Capital\s+market\s+segment", re.IGNORECASE),
    TABLE_OTC: re.compile(r"OTC\s+including\s+RFQ", re.IGNORECASE),
    TABLE_PRIMARY: re.compile(r"Primary\s+Issuance", re.IGNORECASE),
}
TITLE_DATE_PATTERN: Final[re.Pattern[str]] = re.compile(r"(\d{1,2}-[A-Za-z]{3}-\d{4})")

# Header text (lower-cased, whitespace collapsed, '*' removed) -> canonical raw column name.
SECONDARY_HEADERS: Final[dict[str, str]] = {
    "exchange": "exchange",
    "trade date": "trade_date",
    "isin": "isin",
    "listed/unlisted security": "listing_status",
    "issuer name": "issuer_name",
    "issue description": "issue_description",
    "coupon (%)": "coupon_pct",
    "maturity date": "maturity_date",
    "credit rating": "credit_rating",
    "no. of trades": "num_trades",
    "total trade value in rs. lacs": "trade_value_lacs",
    "last traded price (in rs.)": "last_price",
    "weighted average price": "wap",
    "weighted average yield": "wavg_yield",
    "remarks": "remarks",
}
PRIMARY_HEADERS: Final[dict[str, str]] = {
    "isin": "isin",
    "temporary isin": "temp_isin",
    "issuer name": "issuer_name",
    "issue description": "offer_type",
    "issue type": "issue_type",
    "issue size (rs. in crs)": "issue_size_cr",
    "issue price": "issue_price",
    "issue/ allotment date": "issue_date",
    "maturity date": "maturity_date",
    "coupon(%)": "coupon_pct",
    "mode of issue": "mode_of_issue",
    "credit rating agency name": "rating_agency",
    "credit rating": "rating",
}
HEADERS_BY_TABLE: Final[dict[str, dict[str, str]]] = {
    TABLE_CAPITAL: SECONDARY_HEADERS,
    TABLE_OTC: SECONDARY_HEADERS,
    TABLE_PRIMARY: PRIMARY_HEADERS,
}

# In the primary table a bond with several ratings spans several rows; only these two
# columns differ between those rows.
PRIMARY_PER_RATING_COLUMNS: Final[tuple[str, ...]] = ("rating_agency", "rating")

# Strings the portal uses for "no value".
MISSING_TOKENS: Final[frozenset[str]] = frozenset(
    {"", "-", "--", "nan", "na", "n/a", "null", "none"}
)

ISIN_PATTERN: Final[re.Pattern[str]] = re.compile(r"^IN[A-Z0-9]{9}[0-9]$")

# Output tables. One row per (ISIN, trade date, segment, exchange) in ``trades``; one row
# per ISIN in ``bond_master``.
TRADES_COLUMNS: Final[tuple[str, ...]] = (
    "isin",
    "trade_date",
    "segment",
    "exchange",
    "price",  # clean price per 100 face value
    "last_price",  # last traded price, per 100 face value
    "yield",  # % p.a., NaN unless the portal reported it (never 0 as a stand-in)
    "yield_is_reported",
    "num_trades",
    "consideration_inr",  # cash paid, rupees
    "face_value_traded",  # nominal traded, rupees
    "face_value_per_bond",
    "face_value_inferred",
    "face_value_source",
    "face_value_evidence",
    "face_value_validated",
    "face_value_ambiguous",
    "price_as_reported",  # the portal's number (per bond for capital market, per 100 for OTC)
    "is_yield_outlier",
    "is_price_outlier",
    "source_file",
)
BOND_MASTER_COLUMNS: Final[tuple[str, ...]] = (
    "isin",
    "issuer",
    "issuer_key",
    "seen_in",
    "listing_status",
    "coupon_pct",
    "coupon_flag",
    "coupon_is_ambiguous",
    "maturity_date",
    "issue_date",
    "issue_size_cr",
    "n_issue_tranches",
    "issue_price",
    "mode_of_issue",
    "offer_type",
    "instrument_type",
    "rating",
    "rating_notch",
    "rating_agency",
    "rating_outlook",
    "rating_n_agencies",
    "rating_is_structured",
    "rating_source",
    "rating_source_date",
    "is_rating_imputed",
    "face_value_per_bond",
    "face_value_source",
    "unsupported_reason",
    "is_supported",
)

# Outlier thresholds (flag, never drop).
YIELD_MIN_PCT: Final[float] = 0.0
YIELD_MAX_PCT: Final[float] = 40.0
PRICE_PAR_BAND: Final[tuple[float, float]] = (50.0, 150.0)
