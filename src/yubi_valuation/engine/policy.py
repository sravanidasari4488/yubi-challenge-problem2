r"""Abstention and low-confidence policy for the public API.

Written down so the desk and the tests share one vocabulary.

**ABSTAIN** (no point estimate, no interval that should be used as a quote):

* ``UNSUPPORTED_INSTRUMENT`` — ``bond_master.is_supported`` is false (callable, put,
  floating, amortising, perpetual, MLD, ...).
* ``INSUFFICIENT_PEERS`` — fewer than ``min_peers`` leave-one-out peers in the rating x
  tenor bucket over the last five trading days (``peer_count_5d``).
* ``PAST_MATURITY`` — maturity on or before the effective valuation date.
* ``NEAR_MATURITY`` — residual tenor below ``near_maturity_days`` calendar days.
* ``INTERVAL_TOO_WIDE`` — 90%-equivalent interval width above ``abstain_width_bps``.

**LOW_CONFIDENCE** (estimate returned, but flagged):

* ``INTERVAL_WIDE`` — width in ``[low_confidence_width_bps, abstain_width_bps]``.
* ``VERY_STALE`` — ``days_since_last_trade >= very_stale_days`` (and still under the
  abstain ceiling).

Otherwise **OK**. Every abstention carries a :class:`ReasonCode`; numeric fields that
could not be formed are ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from yubi_valuation.engine.types import ReasonCode, ValuationStatus


@dataclass(frozen=True)
class AbstentionPolicy:
    """Configurable thresholds for status and reason codes."""

    min_peers: int = 5
    near_maturity_days: int = 7
    very_stale_days: float = 10.0
    low_confidence_width_bps: float = 150.0
    abstain_width_bps: float = 400.0


DEFAULT_POLICY = AbstentionPolicy()


def decide_status(
    *,
    unsupported: bool,
    unsupported_reason: str,
    peer_count: float,
    days_to_maturity: float,
    days_since_last_trade: float | None,
    never_traded: bool,
    width_bps: float | None,
    policy: AbstentionPolicy = DEFAULT_POLICY,
) -> tuple[ValuationStatus, ReasonCode | None, list[str]]:
    """Apply the written policy; return ``(status, reason_code, warning_strings)``."""
    warnings: list[str] = []

    if unsupported:
        detail = unsupported_reason.strip() or "unsupported structure"
        warnings.append(f"Instrument is unsupported: {detail}.")
        return ValuationStatus.ABSTAIN, ReasonCode.UNSUPPORTED_INSTRUMENT, warnings

    if not np.isfinite(days_to_maturity) or days_to_maturity <= 0.0:
        warnings.append("Bond is at or past maturity on the valuation date.")
        return ValuationStatus.ABSTAIN, ReasonCode.PAST_MATURITY, warnings

    if days_to_maturity * 365.0 < float(policy.near_maturity_days):
        warnings.append(
            f"Bond matures within {policy.near_maturity_days} calendar days "
            f"({days_to_maturity * 365.0:.1f} days left)."
        )
        return ValuationStatus.ABSTAIN, ReasonCode.NEAR_MATURITY, warnings

    if not np.isfinite(peer_count) or peer_count < float(policy.min_peers):
        warnings.append(
            f"Only {int(peer_count) if np.isfinite(peer_count) else 0} usable peers "
            f"(need {policy.min_peers}) in the rating x tenor bucket."
        )
        return ValuationStatus.ABSTAIN, ReasonCode.INSUFFICIENT_PEERS, warnings

    if width_bps is None or not np.isfinite(width_bps):
        warnings.append("Could not form a finite prediction interval.")
        return ValuationStatus.ABSTAIN, ReasonCode.PRICING_FAILED, warnings

    if width_bps > policy.abstain_width_bps:
        warnings.append(
            f"Interval width {width_bps:.0f} bps exceeds the abstention ceiling "
            f"({policy.abstain_width_bps:.0f} bps)."
        )
        return ValuationStatus.ABSTAIN, ReasonCode.INTERVAL_TOO_WIDE, warnings

    low = False
    reason: ReasonCode | None = None
    if width_bps >= policy.low_confidence_width_bps:
        warnings.append(
            f"Interval width {width_bps:.0f} bps is wide "
            f"(above {policy.low_confidence_width_bps:.0f} bps)."
        )
        low = True
        reason = ReasonCode.INTERVAL_WIDE

    stale = (
        never_traded
        or days_since_last_trade is None
        or not np.isfinite(days_since_last_trade)
        or days_since_last_trade >= policy.very_stale_days
    )
    if stale:
        no_age = (
            never_traded
            or days_since_last_trade is None
            or not np.isfinite(days_since_last_trade)
        )
        age = "never traded" if no_age else f"{days_since_last_trade:.0f} days since last trade"
        warnings.append(f"Bond is very stale ({age}).")
        low = True
        if reason is None:
            reason = ReasonCode.VERY_STALE

    if low:
        return ValuationStatus.LOW_CONFIDENCE, reason, warnings
    return ValuationStatus.OK, None, warnings
