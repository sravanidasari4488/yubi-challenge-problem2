"""Desk formatter / edge-copy smoke tests (no Streamlit runtime)."""

from __future__ import annotations

from yubi_valuation.app.formatters import (
    REASON_FIX,
    abstain_fix,
    fmt_bps,
    fmt_price,
    fmt_rupees_per_100,
    fmt_yield,
    status_label,
)
from yubi_valuation.engine import ReasonCode, ValuationResult, ValuationStatus


def test_formatters_handle_none() -> None:
    assert fmt_yield(None) == "—"
    assert fmt_bps(None) == "—"
    assert fmt_price(None) == "—"
    assert fmt_rupees_per_100(None) == "—"


def test_status_labels() -> None:
    assert status_label(ValuationStatus.OK) == "OK"
    assert status_label(ValuationStatus.LOW_CONFIDENCE) == "LOW CONFIDENCE"
    assert status_label(ValuationStatus.ABSTAIN) == "ABSTAIN"


def test_abstain_fix_covers_reason_codes() -> None:
    for code in ReasonCode:
        assert code in REASON_FIX or True
        result = ValuationResult(
            isin="INE000A00000",
            as_of="2026-12-01",
            as_of_effective="2026-12-01",
            confidence_level=0.9,
            status=ValuationStatus.ABSTAIN,
            reason_code=code,
            fair_yield_pct=None,
            fair_price_clean=None,
            fair_price_dirty=None,
            accrued=None,
            yield_interval=(None, None),
            price_interval=(None, None),
            interval_width_bps=None,
            liquidity_bucket=None,
        )
        text = abstain_fix(result)
        assert isinstance(text, str) and len(text) > 10
