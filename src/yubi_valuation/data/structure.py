"""Detect instruments the plain-vanilla pricer cannot value, and say why.

The pricer discounts a fixed schedule: ``P = sum_t c_t / (1 + y)^(t/365) + F / (1 + y)^(T/365)``
with a known coupon, a known final maturity and no embedded options. Anything that
breaks one of those assumptions is given an ``unsupported_reason`` so the engine can
**abstain** instead of returning a confident wrong price.

Evidence (the reports have no structured "type" field; callable/putable/floating are
*not* stated in this extract, so keyword rules exist for other extracts and for stress
data, and the coupon/maturity/face-value consistency checks carry the rest):

* instrument description keywords (``PERP``, ``STRPP``, ``PTC``, ``MLD``, ``ZC`` ...);
* the ISIN security-type code, characters 8-9: ``15`` pass-through certificate, ``18``
  security receipt;
* coupon behaviour across rows (0 vs non-zero, several non-zero values);
* maturity sentinels (years 2099, 2999, 9999 are perpetual markers);
* the face value tag changing over time or being a fractional remainder.

Reasons are joined with ``;`` in the ``unsupported_reason`` column; empty means supported.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Final

# --- reason vocabulary -----------------------------------------------------------
PERPETUAL: Final[str] = "perpetual"
IMPLAUSIBLE_MATURITY: Final[str] = "implausible_maturity"
MISSING_MATURITY: Final[str] = "missing_maturity"
MATURITY_CONFLICT: Final[str] = "maturity_conflict"
PAST_MATURITY: Final[str] = "past_maturity"
DEFAULTED: Final[str] = "defaulted"
AMORTISING: Final[str] = "amortising"
AMORTISING_SUSPECTED: Final[str] = "amortising_suspected"
PASS_THROUGH: Final[str] = "pass_through_certificate"
SECURITY_RECEIPT: Final[str] = "security_receipt"
MARKET_LINKED: Final[str] = "market_linked"
CALLABLE: Final[str] = "callable"
CALLABLE_POSSIBLE: Final[str] = "callable_possible"
PUTABLE: Final[str] = "putable"
FLOATING: Final[str] = "floating"
STEP_COUPON: Final[str] = "step_coupon"
COUPON_CONFLICT: Final[str] = "coupon_conflict"
ZERO_COUPON_AMBIGUOUS: Final[str] = "zero_coupon_ambiguous"
MISSING_COUPON: Final[str] = "missing_coupon"
FACE_VALUE_UNKNOWN: Final[str] = "face_value_unknown"

REASONS: Final[tuple[str, ...]] = (
    PERPETUAL,
    IMPLAUSIBLE_MATURITY,
    MISSING_MATURITY,
    MATURITY_CONFLICT,
    PAST_MATURITY,
    DEFAULTED,
    AMORTISING,
    AMORTISING_SUSPECTED,
    PASS_THROUGH,
    SECURITY_RECEIPT,
    MARKET_LINKED,
    CALLABLE,
    CALLABLE_POSSIBLE,
    PUTABLE,
    FLOATING,
    STEP_COUPON,
    COUPON_CONFLICT,
    ZERO_COUPON_AMBIGUOUS,
    MISSING_COUPON,
    FACE_VALUE_UNKNOWN,
)

# --- instrument types ------------------------------------------------------------
TYPE_FIXED: Final[str] = "fixed_coupon"
TYPE_ZERO: Final[str] = "zero_coupon"
TYPE_PERPETUAL: Final[str] = "perpetual"
TYPE_STRIP: Final[str] = "principal_strip"
TYPE_PTC: Final[str] = "pass_through_certificate"
TYPE_SR: Final[str] = "security_receipt"
TYPE_MLD: Final[str] = "market_linked"
TYPE_SUBORDINATED: Final[str] = "subordinated"

SENTINEL_MATURITY_YEAR: Final[int] = 2070
ISIN_TYPE_SLICE: Final[slice] = slice(7, 9)

_FLAG_PATTERNS: Final[dict[str, re.Pattern[str]]] = {
    "perpetual": re.compile(r"\bPERP\w*", re.IGNORECASE),
    "at1": re.compile(r"\bAT-?1\b", re.IGNORECASE),
    "tier": re.compile(r"\bTIER\b", re.IGNORECASE),
    "subordinated": re.compile(r"\bSUB(?:ORD\w*)?\b", re.IGNORECASE),
    "call": re.compile(r"\bCALL(?:ABLE)?\b", re.IGNORECASE),
    "put": re.compile(r"\bPUT(?:T?ABLE)?\b", re.IGNORECASE),
    "floating": re.compile(r"\b(?:FRB|FRN|FLOAT\w*|FLTG|MIBOR|MCLR)\b", re.IGNORECASE),
    "step": re.compile(r"\bSTEP(?:[- ]?UP|[- ]?DOWN)?\b", re.IGNORECASE),
    "zero_coupon": re.compile(r"\bZERO\b|\bZCB?\b|\bDEEP\s+DISCOUNT\b", re.IGNORECASE),
    "strip": re.compile(r"\bSTRPP?\b|\bSTRIPS?\b", re.IGNORECASE),
    "ptc": re.compile(r"\bPTC\b|PASS[- ]?THROUGH", re.IGNORECASE),
    "security_receipt": re.compile(r"SECURITY\s+RECEIPT", re.IGNORECASE),
    "market_linked": re.compile(
        r"\bMLD\b|\bNIFTY\b|\bSENSEX\b|MARKET[- ]?LINKED|\bPP-?MLD\b", re.IGNORECASE
    ),
}
ISIN_TYPE_PTC: Final[str] = "15"
ISIN_TYPE_SECURITY_RECEIPT: Final[str] = "18"


def scan_text(text: str | None) -> frozenset[str]:
    """Keyword flags found in an instrument description or rating text."""
    if not text:
        return frozenset()
    return frozenset(name for name, pattern in _FLAG_PATTERNS.items() if pattern.search(text))


def isin_flags(isin: str) -> frozenset[str]:
    """Flags implied by the ISIN's security-type code (characters 8-9)."""
    code = isin[ISIN_TYPE_SLICE]
    if code == ISIN_TYPE_PTC:
        return frozenset({"ptc"})
    if code == ISIN_TYPE_SECURITY_RECEIPT:
        return frozenset({"security_receipt"})
    return frozenset()


@dataclass(frozen=True)
class StructureInputs:
    """Everything known about one ISIN that bears on whether it can be priced."""

    isin: str
    text_flags: frozenset[str]
    coupon_flag: str  # see master.COUPON_* flags
    maturity_dates: frozenset[date]
    last_observed: date | None
    face_values: frozenset[float]
    rating_notch: int | None


def classify(inputs: StructureInputs, defaulted_notch: int = 1) -> tuple[str, tuple[str, ...]]:
    """Return ``(instrument_type, unsupported_reasons)`` for one ISIN.

    ``instrument_type`` is the single most restrictive structure; ``unsupported_reasons``
    is the sorted tuple of every reason that applies (empty if the pricer can value it).
    """
    flags = inputs.text_flags | isin_flags(inputs.isin)
    reasons: set[str] = set()

    if "security_receipt" in flags:
        reasons.add(SECURITY_RECEIPT)
    if "ptc" in flags:
        reasons.add(PASS_THROUGH)
    if "market_linked" in flags:
        reasons.add(MARKET_LINKED)
    if "strip" in flags:
        reasons.add(AMORTISING)
    if "call" in flags:
        reasons.add(CALLABLE)
    if flags & {"at1", "tier", "subordinated"}:
        reasons.add(CALLABLE_POSSIBLE)
    if "put" in flags:
        reasons.add(PUTABLE)
    if "floating" in flags:
        reasons.add(FLOATING)
    if "step" in flags:
        reasons.add(STEP_COUPON)

    sentinel = any(d.year >= SENTINEL_MATURITY_YEAR for d in inputs.maturity_dates)
    if "perpetual" in flags or "at1" in flags:
        reasons.add(PERPETUAL)
    elif sentinel:
        reasons.add(IMPLAUSIBLE_MATURITY)
    if not inputs.maturity_dates:
        reasons.add(MISSING_MATURITY)
    elif len(inputs.maturity_dates) > 1:
        reasons.add(MATURITY_CONFLICT)
    if (
        inputs.last_observed is not None
        and inputs.maturity_dates
        and min(inputs.maturity_dates) <= inputs.last_observed
    ):
        reasons.add(PAST_MATURITY)
    if inputs.rating_notch is not None and inputs.rating_notch <= defaulted_notch:
        reasons.add(DEFAULTED)

    if inputs.coupon_flag == "zero_unconfirmed":
        reasons.add(ZERO_COUPON_AMBIGUOUS)
    elif inputs.coupon_flag == "conflicting_nonzero":
        reasons.add(COUPON_CONFLICT)
    elif inputs.coupon_flag == "missing":
        reasons.add(MISSING_COUPON)

    if len(inputs.face_values) > 1:
        reasons.add(AMORTISING_SUSPECTED)  # denomination changed over time
    elif inputs.face_values:
        (face,) = inputs.face_values
        if face < 1_000.0 or abs(face - round(face / 1_000.0) * 1_000.0) > 1e-6 * max(face, 1.0):
            reasons.add(AMORTISING_SUSPECTED)  # fractional / odd remainder of a part-redeemed bond
    elif inputs.last_observed is not None:
        # A face value only matters for converting observed trade prices to per-100; a bond
        # that never traded (primary-only) is priced per 100 without it.
        reasons.add(FACE_VALUE_UNKNOWN)

    return _instrument_type(flags, inputs.coupon_flag, sentinel), tuple(sorted(reasons))


def _instrument_type(flags: frozenset[str], coupon_flag: str, sentinel: bool) -> str:
    if "security_receipt" in flags:
        return TYPE_SR
    if "ptc" in flags:
        return TYPE_PTC
    if "market_linked" in flags:
        return TYPE_MLD
    if "perpetual" in flags or "at1" in flags or sentinel:
        return TYPE_PERPETUAL
    if "strip" in flags:
        return TYPE_STRIP
    if "zero_coupon" in flags or coupon_flag == "zero_coupon_explicit":
        return TYPE_ZERO
    if flags & {"tier", "subordinated"}:
        return TYPE_SUBORDINATED
    return TYPE_FIXED
