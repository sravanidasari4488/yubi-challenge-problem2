"""Display helpers for the desk UI (rupees, bps, status copy)."""

from __future__ import annotations

from yubi_valuation.engine import ReasonCode, ValuationResult, ValuationStatus

REASON_FIX: dict[ReasonCode, str] = {
    ReasonCode.UNSUPPORTED_INSTRUMENT: (
        "This ISIN is flagged unsupported in the bond master (structure / face / coupon). "
        "A clean fixed-coupon plain-vanilla record would make it eligible."
    ),
    ReasonCode.INSUFFICIENT_PEERS: (
        "Fewer peer prints in the rating/tenor bucket before the as-of date. "
        "More OTC trades in the same bucket (or a wider peer window) would restore confidence."
    ),
    ReasonCode.PAST_MATURITY: "Choose an as-of date strictly before maturity.",
    ReasonCode.NEAR_MATURITY: (
        "Bond is within the near-maturity policy window. Value further from maturity, "
        "or relax the near-maturity threshold for desk review."
    ),
    ReasonCode.INTERVAL_TOO_WIDE: (
        "The conformal interval exceeded the hard width cap. More recent prints or a "
        "tighter peer set would narrow uncertainty."
    ),
    ReasonCode.INTERVAL_WIDE: "Interval is wide relative to policy; treat as low confidence.",
    ReasonCode.VERY_STALE: (
        "Last print is older than the staleness threshold. A fresh trade would update the anchor."
    ),
    ReasonCode.MODEL_UNAVAILABLE: "Model fit failed for this request; re-run the demo fit.",
    ReasonCode.PRICING_FAILED: (
        "Cashflow pricing failed (schedule / day-count). Check maturity, coupon and frequency."
    ),
}


def fmt_yield(y: float | None) -> str:
    """Yield in percent to 3 decimals."""
    if y is None:
        return "—"
    return f"{y:.3f}%"


def fmt_bps(x: float | None) -> str:
    """Basis points to 1 decimal."""
    if x is None:
        return "—"
    return f"{x:.1f} bps"


def fmt_price(p: float | None) -> str:
    """Clean price per 100 face, desk style (not INR currency — bond price points)."""
    if p is None:
        return "—"
    return f"{p:,.4f}"


def fmt_rupees_per_100(p: float | None) -> str:
    """Same clean price annotated as ₹ per ₹100 face."""
    if p is None:
        return "—"
    return f"₹{p:,.4f} / ₹100 face"


def status_label(status: ValuationStatus) -> str:
    """Desk label for a valuation status."""
    if status is ValuationStatus.OK:
        return "OK"
    if status is ValuationStatus.LOW_CONFIDENCE:
        return "LOW CONFIDENCE"
    return "ABSTAIN"


def status_colour(status: ValuationStatus) -> str:
    """Badge colour (hex) for a valuation status."""
    if status is ValuationStatus.OK:
        return "#1f6b4a"
    if status is ValuationStatus.LOW_CONFIDENCE:
        return "#9a6b16"
    return "#8a2f2f"


def abstain_fix(result: ValuationResult) -> str:
    """Plain-language remedy for an abstention reason code."""
    if result.reason_code is None:
        return "No machine reason was attached."
    return REASON_FIX.get(
        result.reason_code,
        f"Reason code: {result.reason_code.value}. Check as-of history and bond master flags.",
    )
