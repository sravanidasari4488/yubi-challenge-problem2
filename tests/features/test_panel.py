"""Panel shape, target, liquidity and market-backdrop invariants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from yubi_valuation.data.loader import LoadResult
from yubi_valuation.features.liquidity import liquidity_score
from yubi_valuation.features.market import BENCHMARK_AAA_CURVE, load_gsec
from yubi_valuation.features.panel import build_panel, feature_columns


def test_panel_has_required_columns_and_target(sample_result: LoadResult) -> None:
    panel = build_panel(sample_result.trades, sample_result.bond_master)
    required = {
        "isin",
        "valuation_date",
        "segment",
        "yield_tier",
        "target_yield_pct",
        "rating_notch",
        "is_rating_known",
        "issuer_rating_notch",
        "market_implied_credit_tier",
        "residual_tenor_years",
        "coupon_pct",
        "coupon_minus_peer_median_pct",
        "issue_size_cr",
        "sector",
        "is_listed",
        "years_since_issue",
        "last_yield_pct",
        "days_since_last_trade",
        "days_since_last_yield",
        "prior_trade_count",
        "n_trades_5d",
        "n_trades_10d",
        "n_trades_20d",
        "last_trade_size",
        "own_yield_vol_bps",
        "never_traded",
        "peer_median_yield_1d",
        "peer_mean_yield_1d",
        "peer_dispersion_1d",
        "peer_count_1d",
        "peer_median_yield_5d",
        "peer_mean_yield_5d",
        "peer_dispersion_5d",
        "peer_count_5d",
        "spread_to_rating_curve_bps",
        "same_issuer_yield_pct",
        "market_factor_pct",
        "market_factor_chg_1d_bps",
        "market_factor_chg_5d_bps",
        "benchmark_yield_pct",
        "spread_to_benchmark_bps",
        "benchmark_source",
        "liquidity_score",
        "coupon_frequency",
        "wider_uncertainty",
    }
    assert required.issubset(panel.columns)
    assert set(panel["segment"]).issubset({"otc", "capital_market"})
    assert set(panel["yield_tier"]).issubset({"A", "B"})
    # OTC reported yields become targets; capital rows have no reported yield.
    otc = panel[panel["segment"] == "otc"]
    cap = panel[panel["segment"] == "capital_market"]
    assert otc["target_yield_pct"].notna().all()
    assert cap["target_yield_pct"].isna().all()
    assert panel["benchmark_source"].eq(BENCHMARK_AAA_CURVE).all()
    assert load_gsec(Path("data/external/gsec.csv")) is None


def test_liquidity_score_bounds_and_monotonicity() -> None:
    days = pd.Series([0.0, 20.0, 100.0, np.nan])
    counts = pd.Series([20.0, 10.0, 0.0, 0.0])
    sizes = pd.Series([1e8, 1e6, 1e4, np.nan])
    never = pd.Series([0, 0, 0, 1])
    score = liquidity_score(days, counts, sizes, never)
    assert score.between(0.0, 1.0).all()
    assert score.iloc[0] > score.iloc[1] > score.iloc[2]
    assert score.iloc[3] == 0.0


def test_feature_columns_exclude_identifiers_and_target(sample_result: LoadResult) -> None:
    panel = build_panel(sample_result.trades, sample_result.bond_master)
    cols = feature_columns(panel)
    assert "target_yield_pct" not in cols
    assert "isin" not in cols
    assert "segment" in cols and "yield_tier" in cols
    assert "liquidity_score" in cols


def test_build_panel_is_deterministic(sample_result: LoadResult) -> None:
    a = build_panel(sample_result.trades, sample_result.bond_master)
    b = build_panel(sample_result.trades, sample_result.bond_master)
    pd.testing.assert_frame_equal(a, b)
