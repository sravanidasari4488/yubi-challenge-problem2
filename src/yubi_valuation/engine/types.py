"""Typed outputs of the public valuation API."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np


class ValuationStatus(StrEnum):
    """Outcome of a valuation request."""

    OK = "OK"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    ABSTAIN = "ABSTAIN"


class ReasonCode(StrEnum):
    """Machine-readable reason for ABSTAIN or LOW_CONFIDENCE.

    Every abstention carries one of these; silent NaNs are not allowed.
    """

    UNSUPPORTED_INSTRUMENT = "UNSUPPORTED_INSTRUMENT"
    INSUFFICIENT_PEERS = "INSUFFICIENT_PEERS"
    PAST_MATURITY = "PAST_MATURITY"
    NEAR_MATURITY = "NEAR_MATURITY"
    INTERVAL_TOO_WIDE = "INTERVAL_TOO_WIDE"
    INTERVAL_WIDE = "INTERVAL_WIDE"
    VERY_STALE = "VERY_STALE"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    PRICING_FAILED = "PRICING_FAILED"


@dataclass(frozen=True)
class FeatureContribution:
    """One LightGBM SHAP-style contribution rendered in plain English."""

    feature: str
    contribution_bps: float
    text: str


@dataclass(frozen=True)
class ComparableBond:
    """A peer bond used in the explanation (same rating / tenor / sector when possible)."""

    isin: str
    last_yield_pct: float
    days_since_last_trade: float
    sector: str
    rating_band: str
    tenor_bucket: str


@dataclass(frozen=True)
class Explanation:
    """Human-readable drivers of the point estimate."""

    contributions: tuple[FeatureContribution, ...]
    comparables: tuple[ComparableBond, ...]
    summary: str


@dataclass(frozen=True)
class ValuationResult:
    """Point estimate, calibrated interval and status for one bond on one day.

    Yields are annualised percent (9.25 means 9.25 % p.a.). Prices are clean / dirty per
    100 of face. Accrued is per 100 face. Interval widths are in yield basis points.
    When ``status`` is ``ABSTAIN``, numeric fields that could not be formed are ``None``
    (never a silent NaN) and ``reason_code`` is set.
    """

    isin: str
    as_of: str
    as_of_effective: str
    confidence_level: float
    status: ValuationStatus
    fair_yield_pct: float | None
    fair_price_clean: float | None
    fair_price_dirty: float | None
    accrued: float | None
    yield_interval: tuple[float | None, float | None]
    price_interval: tuple[float | None, float | None]
    interval_width_bps: float | None
    liquidity_bucket: str | None
    reason_code: ReasonCode | None = None
    explanation: Explanation | None = None
    warnings: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly view (enums as strings, None preserved)."""

        def _num(x: float | None) -> float | None:
            if x is None:
                return None
            if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
                return None
            return float(x)

        out: dict[str, Any] = {
            "isin": self.isin,
            "as_of": self.as_of,
            "as_of_effective": self.as_of_effective,
            "confidence_level": self.confidence_level,
            "status": self.status.value,
            "fair_yield_pct": _num(self.fair_yield_pct),
            "fair_price_clean": _num(self.fair_price_clean),
            "fair_price_dirty": _num(self.fair_price_dirty),
            "accrued": _num(self.accrued),
            "yield_interval": [_num(self.yield_interval[0]), _num(self.yield_interval[1])],
            "price_interval": [_num(self.price_interval[0]), _num(self.price_interval[1])],
            "interval_width_bps": _num(self.interval_width_bps),
            "liquidity_bucket": self.liquidity_bucket,
            "reason_code": None if self.reason_code is None else self.reason_code.value,
            "warnings": list(self.warnings),
            "meta": dict(self.meta),
            "explanation": None,
        }
        if self.explanation is not None:
            out["explanation"] = {
                "summary": self.explanation.summary,
                "contributions": [
                    {
                        "feature": c.feature,
                        "contribution_bps": c.contribution_bps,
                        "text": c.text,
                    }
                    for c in self.explanation.contributions
                ],
                "comparables": [
                    {
                        "isin": c.isin,
                        "last_yield_pct": c.last_yield_pct,
                        "days_since_last_trade": c.days_since_last_trade,
                        "sector": c.sector,
                        "rating_band": c.rating_band,
                        "tenor_bucket": c.tenor_bucket,
                    }
                    for c in self.explanation.comparables
                ],
            }
        return out
