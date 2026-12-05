"""Metrics match hand-computed values on a tiny worked example."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from yubi_valuation.eval.metrics import (
    prices_from_yields,
    score_predictions,
    summarise_price_errors,
    summarise_yield_errors,
    yield_errors_bps,
)
from yubi_valuation.pricing import Bond, price_from_yield


def test_yield_mae_rmse_in_bps_match_hand_calculation() -> None:
    # Quotes in percent: true = 10.00, 10.20; pred = 10.10, 10.00
    # Errors in percentage points: +0.10, -0.20 → +10 bp, -20 bp
    y_true = np.array([10.00, 10.20])
    y_pred = np.array([10.10, 10.00])
    err = yield_errors_bps(y_true, y_pred)
    np.testing.assert_allclose(err, [10.0, -20.0])
    stats = summarise_yield_errors(err)
    assert stats["n"] == 2
    assert stats["mae_bps"] == pytest.approx(15.0)  # (10 + 20) / 2
    assert stats["rmse_bps"] == pytest.approx(float(np.sqrt((100 + 400) / 2)))


def test_price_mae_mape_match_hand_calculation() -> None:
    # Two clean prices: true 100 and 98; pred 101 and 100
    p_true = np.array([100.0, 98.0])
    p_pred = np.array([101.0, 100.0])
    stats = summarise_price_errors(p_true, p_pred)
    assert stats["mae_price"] == pytest.approx(1.5)  # (1 + 2) / 2
    assert stats["mape_price"] == pytest.approx((1 / 100 + 2 / 98) / 2)


def test_score_predictions_on_a_one_bond_toy_matches_library_prices() -> None:
    # One annual 8% bond: true yield 8%, pred 9%. Settle on a coupon date → true price = 100
    # under the street convention is not our default; use the library default and compute
    # both prices the same way so MAE is exactly |P(9%) - P(8%)|.
    maturity = dt.date(2031, 6, 15)
    settle = dt.date(2026, 6, 15)
    bond = Bond(maturity, 0.08, 1)
    p_true = price_from_yield(bond, 0.08, settle)
    p_pred = price_from_yield(bond, 0.09, settle)
    master = pd.DataFrame(
        {
            "isin": ["INE0000A07001"],
            "maturity_date": [maturity.isoformat()],
            "coupon_pct": [8.0],
        }
    )
    frame = pd.DataFrame(
        {
            "isin": ["INE0000A07001"],
            "valuation_date": [pd.Timestamp(settle)],
            "coupon_pct": [8.0],
            "coupon_frequency": [1],
            "target_yield_pct": [8.0],
            "liquidity_bucket": ["high"],
            "rating_band": ["AA_plus"],
            "tenor_bucket": ["3_5"],
        }
    )
    pred = pd.Series([9.0])
    table = score_predictions(
        frame, pred, master, slice_cols=("liquidity_bucket", "rating_band", "tenor_bucket")
    )
    overall = table[table["slice"] == "ALL"].iloc[0]
    assert overall["mae_bps"] == pytest.approx(100.0)  # 1 percentage point
    assert overall["rmse_bps"] == pytest.approx(100.0)
    assert overall["mae_price"] == pytest.approx(abs(p_pred - p_true), rel=1e-9)
    assert overall["mape_price"] == pytest.approx(abs(p_pred - p_true) / abs(p_true), rel=1e-9)
    # prices_from_yields agrees with the scalar API.
    got = prices_from_yields(frame, pred, master)
    assert got[0] == pytest.approx(p_pred, rel=1e-12)


def test_missing_prediction_is_counted_and_excluded() -> None:
    master = pd.DataFrame(
        {
            "isin": ["A", "B"],
            "maturity_date": ["2030-01-01", "2030-01-01"],
            "coupon_pct": [8.0, 8.0],
        }
    )
    frame = pd.DataFrame(
        {
            "isin": ["A", "B"],
            "valuation_date": [pd.Timestamp("2026-06-01")] * 2,
            "coupon_pct": [8.0, 8.0],
            "coupon_frequency": [1, 1],
            "target_yield_pct": [8.0, 9.0],
        }
    )
    pred = pd.Series([8.1, np.nan])
    table = score_predictions(frame, pred, master)
    row = table.iloc[0]
    assert row["n"] == 1
    assert row["n_missing_pred"] == 1
    assert row["mae_bps"] == pytest.approx(10.0)
