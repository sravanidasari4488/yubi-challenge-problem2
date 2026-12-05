"""Market-adjusted last-yield anchor (no cutoff), its features and staleness buckets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yubi_valuation.models.anchor import (
    ANCHOR_B3,
    ANCHOR_CARRY,
    attach_anchors,
    carry_anchor,
    daily_market_factor,
    staleness_bucket,
)
from yubi_valuation.models.baselines import fit_matrix, predict_b3


def _frame() -> pd.DataFrame:
    """One bond: never traded on day 0, then valued 1, 4 and 30 days after its only print."""
    rows = []
    for day, y, last, since, never, m in [
        ("2026-11-02", 9.0, np.nan, np.nan, 1, 8.5),
        ("2026-11-03", 9.2, 9.0, 1.0, 0, 8.6),
        ("2026-11-06", 9.5, 9.0, 4.0, 0, 8.8),
        ("2026-12-02", 9.9, 9.0, 30.0, 0, 9.3),
    ]:
        rows.append(
            {
                "isin": "INE0000A07001",
                "valuation_date": pd.Timestamp(day),
                "segment": "otc",
                "target_yield_pct": y,
                "last_yield_pct": last,
                "days_since_last_trade": since,
                "days_since_last_yield": since,
                "never_traded": never,
                "market_factor_pct": m,
                "rating_notch": 16.0,
                "issuer_rating_notch": 16.0,
                "tenor_bucket": "3_5",
            }
        )
    return pd.DataFrame(rows)


def test_carry_anchor_is_used_at_any_staleness() -> None:
    frame = _frame()
    out = attach_anchors(frame, fit_matrix(frame))
    # The print is on 2026-11-02; its factor is the as-of factor of the next valuation day
    # (8.6 on 2026-11-03). Adjustment = factor at t minus 8.6.
    assert list(out["anchor_type"]) == [ANCHOR_B3, ANCHOR_CARRY, ANCHOR_CARRY, ANCHOR_CARRY]
    assert float(out.loc[1, "anchor_yield_pct"]) == pytest.approx(9.0)  # previous-day print
    assert float(out.loc[2, "anchor_yield_pct"]) == pytest.approx(9.0 + (8.8 - 8.6))
    assert float(out.loc[3, "anchor_yield_pct"]) == pytest.approx(9.0 + (9.3 - 8.6))
    assert list(out["staleness_days"].iloc[1:]) == [1.0, 4.0, 30.0]


def test_bond_without_a_past_yield_keeps_b3() -> None:
    frame = _frame()
    base = fit_matrix(frame)
    out = attach_anchors(frame, base)
    assert out.loc[0, "anchor_type"] == ANCHOR_B3
    assert float(out.loc[0, "anchor_yield_pct"]) == pytest.approx(
        float(predict_b3(frame, base).iloc[0])
    )
    assert np.isnan(out.loc[0, "staleness_days"])
    assert float(out.loc[0, "anchor_minus_peer_bps"]) == pytest.approx(0.0)


def test_anchor_minus_peer_is_anchor_less_b3_in_bps() -> None:
    frame = _frame()
    base = fit_matrix(frame)
    out = attach_anchors(frame, base)
    expected = (out["anchor_yield_pct"] - predict_b3(frame, base)) * 100.0
    pd.testing.assert_series_equal(out["anchor_minus_peer_bps"], expected, check_names=False)


def test_missing_factor_falls_back_to_plain_carry() -> None:
    frame = _frame()
    frame["market_factor_pct"] = np.nan
    anchors = carry_anchor(frame)
    assert np.isnan(anchors.iloc[0])
    assert list(anchors.iloc[1:]) == [9.0, 9.0, 9.0]


def test_carry_anchor_ignores_rows_dated_after_the_valuation_day() -> None:
    """No look-ahead: dropping (or corrupting) later days never changes an earlier anchor."""
    frame = _frame()
    full = carry_anchor(frame, daily_market_factor(frame))
    for cut in range(1, len(frame)):
        head = frame.iloc[: cut + 1]
        truncated = carry_anchor(head, daily_market_factor(head))
        pd.testing.assert_series_equal(full.iloc[: cut + 1], truncated)
    wrecked = frame.copy()
    wrecked.loc[3, "market_factor_pct"] = 99.0
    changed = carry_anchor(wrecked, daily_market_factor(wrecked))
    pd.testing.assert_series_equal(full.iloc[:3], changed.iloc[:3])


def test_precomputed_carry_column_is_trusted() -> None:
    frame = _frame()
    frame["carry_anchor_pct"] = [np.nan, 9.05, 9.15, np.nan]
    out = attach_anchors(frame, fit_matrix(frame))
    assert float(out.loc[1, "anchor_yield_pct"]) == pytest.approx(9.05)
    assert out.loc[3, "anchor_type"] == ANCHOR_B3


def test_staleness_buckets() -> None:
    days = pd.Series([1.0, 2.0, 5.0, 11.0, np.nan])
    never = pd.Series([0, 0, 0, 0, 1])
    buckets = staleness_bucket(days, never)
    assert list(buckets) == ["1d", "2_3d", "4_10d", "10plus", "never"]
