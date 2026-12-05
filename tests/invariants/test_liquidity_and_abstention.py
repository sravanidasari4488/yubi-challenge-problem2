"""Invariants 7 and 9: liquidity widening and total abstention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yubi_valuation.engine.policy import AbstentionPolicy, decide_status
from yubi_valuation.engine.types import ReasonCode, ValuationStatus
from yubi_valuation.eval.rolling_origin import scale_sigma
from yubi_valuation.uncertainty.conformal import predict_interval


@pytest.mark.invariant(7)
def test_invariant_07_lower_liquidity_never_narrower_interval() -> None:
    """All else equal, decreasing liquidity_score must not shrink the interval."""
    n = 5
    y_hat = pd.Series(np.full(n, 9.0))
    base_sigma = pd.Series(np.full(n, 0.20))
    # Same residual scale input; only liquidity differs.
    frame = pd.DataFrame(
        {
            "liquidity_score": np.linspace(1.0, 0.0, n),
            "wider_uncertainty": np.zeros(n),
        }
    )
    sigma = scale_sigma(frame, base_sigma)
    # Monotone: as liquidity falls, sigma rises.
    assert np.all(np.diff(sigma.to_numpy()) >= -1e-15)

    q = 1.5
    widths = []
    for i in range(n):
        iv = predict_interval(y_hat.iloc[[i]], sigma.iloc[[i]], q, alpha=0.1)
        widths.append(float(iv.upper[0] - iv.lower[0]))
    assert widths == sorted(widths)  # non-decreasing as liquidity falls


@pytest.mark.invariant(9)
@pytest.mark.parametrize(
    "kwargs,reason",
    [
        (
            {
                "unsupported": True,
                "unsupported_reason": "callable",
                "peer_count": 20,
                "days_to_maturity": 2.0,
                "days_since_last_trade": 1.0,
                "never_traded": False,
                "width_bps": 40.0,
            },
            ReasonCode.UNSUPPORTED_INSTRUMENT,
        ),
        (
            {
                "unsupported": False,
                "unsupported_reason": "",
                "peer_count": 1,
                "days_to_maturity": 2.0,
                "days_since_last_trade": 1.0,
                "never_traded": False,
                "width_bps": 40.0,
            },
            ReasonCode.INSUFFICIENT_PEERS,
        ),
        (
            {
                "unsupported": False,
                "unsupported_reason": "",
                "peer_count": 20,
                "days_to_maturity": -0.1,
                "days_since_last_trade": 1.0,
                "never_traded": False,
                "width_bps": 40.0,
            },
            ReasonCode.PAST_MATURITY,
        ),
        (
            {
                "unsupported": False,
                "unsupported_reason": "",
                "peer_count": 20,
                "days_to_maturity": 2 / 365.0,
                "days_since_last_trade": 1.0,
                "never_traded": False,
                "width_bps": 40.0,
            },
            ReasonCode.NEAR_MATURITY,
        ),
        (
            {
                "unsupported": False,
                "unsupported_reason": "",
                "peer_count": 20,
                "days_to_maturity": 2.0,
                "days_since_last_trade": 1.0,
                "never_traded": False,
                "width_bps": 999.0,
            },
            ReasonCode.INTERVAL_TOO_WIDE,
        ),
        (
            {
                "unsupported": False,
                "unsupported_reason": "",
                "peer_count": 20,
                "days_to_maturity": 2.0,
                "days_since_last_trade": 1.0,
                "never_traded": False,
                "width_bps": None,
            },
            ReasonCode.PRICING_FAILED,
        ),
    ],
)
def test_invariant_09_abstention_is_total_with_reason(kwargs: dict, reason: ReasonCode) -> None:
    """Every unsupported / insufficient-evidence case returns ABSTAIN + reason, never raises."""
    policy = AbstentionPolicy(min_peers=5, near_maturity_days=7, abstain_width_bps=400.0)
    status, code, warnings = decide_status(policy=policy, **kwargs)
    assert status is ValuationStatus.ABSTAIN
    assert code is reason
    assert code is not None
    assert warnings
