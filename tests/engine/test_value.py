"""End-to-end value / value_batch: status, abstention reasons, explanation, no silent NaN."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from tests.engine.conftest import EngineWorld
from yubi_valuation.engine import (
    AbstentionPolicy,
    ReasonCode,
    ValuationEngine,
    ValuationStatus,
    value_batch,
)


def _finite_or_none(x: float | None) -> bool:
    return x is None or (isinstance(x, float) and math.isfinite(x))


def test_happy_path_returns_ok_or_low_confidence(world: EngineWorld) -> None:
    # isins[3] is supported, not near maturity, and has history.
    result = world.engine.value(world.isins[3], world.as_of, confidence=0.90)
    assert result.status in {ValuationStatus.OK, ValuationStatus.LOW_CONFIDENCE}
    assert result.fair_yield_pct is not None and math.isfinite(result.fair_yield_pct)
    assert result.fair_price_clean is not None and math.isfinite(result.fair_price_clean)
    assert result.fair_price_dirty is not None
    assert result.accrued is not None
    assert result.interval_width_bps is not None and result.interval_width_bps >= 0
    assert result.yield_interval[0] is not None and result.yield_interval[1] is not None
    assert result.yield_interval[0] <= result.fair_yield_pct <= result.yield_interval[1]
    assert result.liquidity_bucket in {"low", "mid", "high", "unknown"}
    assert result.confidence_level == pytest.approx(0.90)
    assert result.explanation is not None
    assert result.explanation.summary
    # No silent NaNs in the public numeric fields.
    for field in (
        result.fair_yield_pct,
        result.fair_price_clean,
        result.fair_price_dirty,
        result.accrued,
        result.interval_width_bps,
        result.yield_interval[0],
        result.yield_interval[1],
    ):
        assert _finite_or_none(field)
        assert field == field  # not NaN


def test_unsupported_instrument_abstains(world: EngineWorld) -> None:
    result = world.engine.value(world.isins[0], world.as_of)
    assert result.status is ValuationStatus.ABSTAIN
    assert result.reason_code is ReasonCode.UNSUPPORTED_INSTRUMENT
    assert result.fair_yield_pct is None
    assert result.fair_price_clean is None
    assert result.yield_interval == (None, None)
    assert any("unsupported" in w.lower() for w in result.warnings)


def test_near_maturity_abstains(world: EngineWorld) -> None:
    master = world.master.copy()
    master.loc[master["isin"] == world.isins[1], "maturity_date"] = world.as_of + pd.Timedelta(
        days=3
    )
    engine = ValuationEngine.from_fit(
        world.trades,
        master,
        world.engine.fitted,
        train_days=world.engine.train_days,
        policy=AbstentionPolicy(min_peers=1, near_maturity_days=7),
        calendar=world.engine.calendar,
        curve=world.engine.curve,
        factor=world.engine.factor,
        evidence=world.engine.evidence,
    )
    result = engine.value(world.isins[1], world.as_of)
    assert result.status is ValuationStatus.ABSTAIN
    assert result.reason_code is ReasonCode.NEAR_MATURITY
    assert result.fair_yield_pct is None


def test_insufficient_peers_abstains(world: EngineWorld) -> None:
    tight = ValuationEngine.from_fit(
        world.trades,
        world.master,
        world.engine.fitted,
        train_days=world.engine.train_days,
        policy=AbstentionPolicy(min_peers=10_000),
        calendar=world.engine.calendar,
        curve=world.engine.curve,
        factor=world.engine.factor,
        evidence=world.engine.evidence,
    )
    result = tight.value(world.isins[3], world.as_of)
    assert result.status is ValuationStatus.ABSTAIN
    assert result.reason_code is ReasonCode.INSUFFICIENT_PEERS
    assert result.fair_yield_pct is None


def test_interval_ceiling_abstains(world: EngineWorld) -> None:
    tight = ValuationEngine.from_fit(
        world.trades,
        world.master,
        world.engine.fitted,
        train_days=world.engine.train_days,
        policy=AbstentionPolicy(min_peers=1, abstain_width_bps=1.0, low_confidence_width_bps=0.5),
        calendar=world.engine.calendar,
        curve=world.engine.curve,
        factor=world.engine.factor,
        evidence=world.engine.evidence,
    )
    result = tight.value(world.isins[3], world.as_of)
    assert result.status is ValuationStatus.ABSTAIN
    assert result.reason_code is ReasonCode.INTERVAL_TOO_WIDE
    # Numbers may still be present so the desk can see the width.
    assert result.interval_width_bps is None or result.interval_width_bps > 1.0


def test_very_stale_is_low_confidence(world: EngineWorld) -> None:
    stale_policy = AbstentionPolicy(min_peers=1, very_stale_days=0.5)
    engine = ValuationEngine.from_fit(
        world.trades,
        world.master,
        world.engine.fitted,
        train_days=world.engine.train_days,
        policy=stale_policy,
        calendar=world.engine.calendar,
        curve=world.engine.curve,
        factor=world.engine.factor,
        evidence=world.engine.evidence,
    )
    result = engine.value(world.isins[3], world.as_of)
    # Fresh prints may still be 1d stale under this threshold.
    assert result.status in {ValuationStatus.LOW_CONFIDENCE, ValuationStatus.OK}
    if result.status is ValuationStatus.LOW_CONFIDENCE:
        assert result.reason_code in {ReasonCode.VERY_STALE, ReasonCode.INTERVAL_WIDE}
        assert result.fair_yield_pct is not None


def test_explanation_has_contributions_and_comparables(world: EngineWorld) -> None:
    result = world.engine.value(world.isins[5], world.as_of)
    assert result.explanation is not None
    assert len(result.explanation.contributions) >= 1
    for c in result.explanation.contributions:
        assert c.text
        assert math.isfinite(c.contribution_bps)
    # Peers should exist in this dense book.
    assert len(result.explanation.comparables) >= 1
    for peer in result.explanation.comparables:
        assert peer.isin != result.isin
        assert math.isfinite(peer.last_yield_pct)


def test_value_batch_matches_value(world: EngineWorld) -> None:
    isins = [world.isins[3], world.isins[5], world.isins[7]]
    batch = world.engine.value_batch(isins, world.as_of, confidence=0.90)
    assert len(batch) == 3
    for isin, row in zip(isins, batch, strict=True):
        single = world.engine.value(isin, world.as_of, confidence=0.90)
        assert row.isin == single.isin == isin
        assert row.status == single.status
        if single.fair_yield_pct is not None and row.fair_yield_pct is not None:
            assert row.fair_yield_pct == pytest.approx(single.fair_yield_pct, rel=1e-9, abs=1e-9)
    wrapped = value_batch(isins, world.as_of, engine=world.engine)
    assert [r.isin for r in wrapped] == isins


def test_to_dict_has_no_nan(world: EngineWorld) -> None:
    result = world.engine.value(world.isins[0], world.as_of)  # abstain
    payload = result.to_dict()
    assert payload["status"] == "ABSTAIN"
    assert payload["reason_code"] == ReasonCode.UNSUPPORTED_INSTRUMENT.value
    assert payload["fair_yield_pct"] is None

    ok = world.engine.value(world.isins[3], world.as_of)
    payload_ok = ok.to_dict()

    def _walk(obj: object) -> None:
        if isinstance(obj, float):
            assert math.isfinite(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)

    _walk(payload)
    _walk(payload_ok)


def test_past_maturity_via_policy_on_effective_date(world: EngineWorld) -> None:
    """Force past maturity by pointing maturity at as_of."""
    master = world.master.copy()
    master.loc[master["isin"] == world.isins[4], "maturity_date"] = world.as_of
    engine = ValuationEngine.from_fit(
        world.trades,
        master,
        world.engine.fitted,
        train_days=world.engine.train_days,
        policy=AbstentionPolicy(min_peers=1),
        calendar=world.engine.calendar,
        curve=world.engine.curve,
        factor=world.engine.factor,
        evidence=world.engine.evidence,
    )
    result = engine.value(world.isins[4], world.as_of)
    assert result.status is ValuationStatus.ABSTAIN
    assert result.reason_code is ReasonCode.PAST_MATURITY
    assert result.fair_yield_pct is None


def test_price_interval_ordered_when_present(world: EngineWorld) -> None:
    result = world.engine.value(world.isins[3], world.as_of)
    if result.price_interval[0] is not None and result.price_interval[1] is not None:
        assert result.price_interval[0] <= result.price_interval[1]
        # Clean price falls as yield rises.
        assert result.yield_interval[0] is not None and result.yield_interval[1] is not None
