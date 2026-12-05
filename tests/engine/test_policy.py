"""Abstention / low-confidence policy: every branch has an explicit reason code."""

from __future__ import annotations

from yubi_valuation.engine.policy import AbstentionPolicy, decide_status
from yubi_valuation.engine.types import ReasonCode, ValuationStatus


def test_unsupported_abstains() -> None:
    status, reason, warnings = decide_status(
        unsupported=True,
        unsupported_reason="callable;floating",
        peer_count=20,
        days_to_maturity=2.0,
        days_since_last_trade=1.0,
        never_traded=False,
        width_bps=50.0,
    )
    assert status is ValuationStatus.ABSTAIN
    assert reason is ReasonCode.UNSUPPORTED_INSTRUMENT
    assert any("unsupported" in w.lower() for w in warnings)


def test_insufficient_peers_abstains() -> None:
    policy = AbstentionPolicy(min_peers=5)
    status, reason, _ = decide_status(
        unsupported=False,
        unsupported_reason="",
        peer_count=2,
        days_to_maturity=2.0,
        days_since_last_trade=1.0,
        never_traded=False,
        width_bps=50.0,
        policy=policy,
    )
    assert status is ValuationStatus.ABSTAIN
    assert reason is ReasonCode.INSUFFICIENT_PEERS


def test_past_maturity_abstains() -> None:
    status, reason, _ = decide_status(
        unsupported=False,
        unsupported_reason="",
        peer_count=20,
        days_to_maturity=0.0,
        days_since_last_trade=1.0,
        never_traded=False,
        width_bps=50.0,
    )
    assert status is ValuationStatus.ABSTAIN
    assert reason is ReasonCode.PAST_MATURITY


def test_near_maturity_abstains() -> None:
    policy = AbstentionPolicy(near_maturity_days=7)
    status, reason, _ = decide_status(
        unsupported=False,
        unsupported_reason="",
        peer_count=20,
        days_to_maturity=3 / 365.0,
        days_since_last_trade=1.0,
        never_traded=False,
        width_bps=50.0,
        policy=policy,
    )
    assert status is ValuationStatus.ABSTAIN
    assert reason is ReasonCode.NEAR_MATURITY


def test_interval_too_wide_abstains() -> None:
    policy = AbstentionPolicy(abstain_width_bps=200.0, low_confidence_width_bps=100.0)
    status, reason, _ = decide_status(
        unsupported=False,
        unsupported_reason="",
        peer_count=20,
        days_to_maturity=2.0,
        days_since_last_trade=1.0,
        never_traded=False,
        width_bps=250.0,
        policy=policy,
    )
    assert status is ValuationStatus.ABSTAIN
    assert reason is ReasonCode.INTERVAL_TOO_WIDE


def test_wide_but_under_ceiling_is_low_confidence() -> None:
    policy = AbstentionPolicy(abstain_width_bps=400.0, low_confidence_width_bps=150.0)
    status, reason, _ = decide_status(
        unsupported=False,
        unsupported_reason="",
        peer_count=20,
        days_to_maturity=2.0,
        days_since_last_trade=1.0,
        never_traded=False,
        width_bps=200.0,
        policy=policy,
    )
    assert status is ValuationStatus.LOW_CONFIDENCE
    assert reason is ReasonCode.INTERVAL_WIDE


def test_very_stale_is_low_confidence() -> None:
    policy = AbstentionPolicy(very_stale_days=10.0)
    status, reason, _ = decide_status(
        unsupported=False,
        unsupported_reason="",
        peer_count=20,
        days_to_maturity=2.0,
        days_since_last_trade=15.0,
        never_traded=False,
        width_bps=50.0,
        policy=policy,
    )
    assert status is ValuationStatus.LOW_CONFIDENCE
    assert reason is ReasonCode.VERY_STALE


def test_ok_when_fresh_and_sharp() -> None:
    status, reason, warnings = decide_status(
        unsupported=False,
        unsupported_reason="",
        peer_count=20,
        days_to_maturity=2.0,
        days_since_last_trade=1.0,
        never_traded=False,
        width_bps=40.0,
    )
    assert status is ValuationStatus.OK
    assert reason is None
    assert warnings == []


def test_missing_width_abstains_with_pricing_failed() -> None:
    status, reason, _ = decide_status(
        unsupported=False,
        unsupported_reason="",
        peer_count=20,
        days_to_maturity=2.0,
        days_since_last_trade=1.0,
        never_traded=False,
        width_bps=None,
    )
    assert status is ValuationStatus.ABSTAIN
    assert reason is ReasonCode.PRICING_FAILED
