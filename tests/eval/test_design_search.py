"""Design-search invariants: stale-bucket selection and a cold-start model blind to history."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.eval.test_harness import synthetic_world
from yubi_valuation.eval.leak_guard import allow_folds
from yubi_valuation.eval.model_fit import (
    design_defaults,
    fit_and_calibrate,
    predict_yields,
    prepare_otc_panel,
)
from yubi_valuation.eval.regimes import (
    REGIME_COLD_START,
    REGIME_STALE,
    cold_start_isins,
    simulate_never_traded,
)
from yubi_valuation.eval.rolling_origin import select_config
from yubi_valuation.models.gbm import GBMConfig

OWN_HISTORY = (
    "last_yield_pct",
    "days_since_last_trade",
    "days_since_last_yield",
    "last_trade_size",
    "own_yield_vol_bps",
    "n_trades_5d",
    "n_trades_10d",
    "n_trades_20d",
    "prior_trade_count",
    "liquidity_score",
    "spread_to_benchmark_bps",
    "spread_to_rating_curve_bps",
    "market_implied_spread_bps",
    "carry_anchor_pct",
)


def test_select_config_ranks_by_stale_buckets_not_overall() -> None:
    """Config ``a`` wins overall, ``b`` wins on 4+ day rows: ``b`` must be chosen."""
    n_fresh, n_stale = 900, 100
    y = np.full(n_fresh + n_stale, 8.0)
    bucket = np.array(["1d"] * n_fresh + ["4_10d"] * (n_stale // 2) + ["10plus"] * (n_stale // 2))
    fresh = bucket == "1d"
    pooled = pd.DataFrame(
        {
            "target_yield_pct": y,
            "staleness_bucket": bucket,
            "pred_b1": y + 0.30,
            "pred_b3": y + 1.00,
            "pred_anchor": y + 0.30,
            "pred_a": y + np.where(fresh, 0.01, 0.50),
            "pred_b": y + np.where(fresh, 0.10, 0.20),
        }
    )
    configs = (GBMConfig(name="a"), GBMConfig(name="b"))
    chosen, table = select_config(pooled, configs=configs)
    by = table.set_index("candidate")
    assert by.loc["a", "mae_all_bps"] < by.loc["b", "mae_all_bps"]
    assert by.loc["b", "mae_stale_bps"] < by.loc["a", "mae_stale_bps"]
    assert chosen.name == "b"
    assert bool(by.loc["b", "selected"]) and not bool(by.loc["a", "selected"])
    # References are scored on the same rows but can never be selected.
    assert set(by.index[by["role"] == "reference"]) == {"B1", "B3", "anchor"}
    assert int(by.loc["b", "n_stale"]) == n_stale
    assert (table["ranked_by"] == "mae_stale_bps").all()


def test_select_config_falls_back_to_overall_mae_without_stale_rows() -> None:
    y = np.full(50, 8.0)
    pooled = pd.DataFrame(
        {
            "target_yield_pct": y,
            "staleness_bucket": ["1d"] * 50,
            "pred_b1": y + 0.3,
            "pred_b3": y + 1.0,
            "pred_anchor": y + 0.3,
            "pred_a": y + 0.2,
            "pred_b": y + 0.1,
        }
    )
    chosen, table = select_config(pooled, configs=(GBMConfig(name="a"), GBMConfig(name="b")))
    assert chosen.name == "b"
    assert (table["ranked_by"] == "mae_all_bps").all()


def test_simulate_never_traded_blanks_every_own_history_column() -> None:
    panel, _trades, _master = synthetic_world(n_days=18, n_bonds=30)
    frame, _split = prepare_otc_panel(panel, n_test=5, n_calibration=5)
    traded = frame[frame["never_traded"] == 0]
    assert traded["last_yield_pct"].notna().any() and traded["carry_anchor_pct"].notna().any()
    # The synthetic panel carries a subset of the real columns; add the rest so every
    # own-history column of the real panel is exercised.
    traded = traded.assign(
        days_since_last_yield=traded["days_since_last_trade"],
        own_yield_vol_bps=12.0,
        prior_trade_count=7.0,
        spread_to_benchmark_bps=40.0,
        spread_to_rating_curve_bps=15.0,
        market_implied_spread_bps=55.0,
        market_implied_credit_tier=2.0,
        wider_uncertainty=False,
    )
    masked = simulate_never_traded(traded)
    assert (masked["never_traded"] == 1).all()
    blank = [c for c in OWN_HISTORY if not c.startswith("n_trades")]
    blank = [c for c in blank if c not in ("prior_trade_count", "liquidity_score")]
    for col in (*blank, "market_implied_credit_tier", "coupon_frequency"):
        assert masked[col].isna().all(), col
    for col in ("n_trades_5d", "n_trades_10d", "n_trades_20d", "prior_trade_count"):
        assert (masked[col] == 0).all(), col
    assert (masked["liquidity_score"] == 0).all()
    assert (masked["liquidity_bucket"] == masked["liquidity_bucket"].iloc[0]).all()
    assert (masked["yield_tier"] == "B").all()
    assert masked["wider_uncertainty"].all()
    # The input frame is not modified.
    assert traded["last_yield_pct"].notna().any()


def test_cold_start_model_cannot_see_the_bond_own_history() -> None:
    """Corrupting own-history inputs moves the STALE model's output but not COLD-START's."""
    panel, _trades, _master = synthetic_world(n_days=18, n_bonds=30)
    frame, split = prepare_otc_panel(panel, n_test=5, n_calibration=5)
    test = frame[(frame["fold"] == "test") & (frame["segment"] == "otc")]
    cold = cold_start_isins(test["isin"])
    with allow_folds("train", "calibration"):
        pre = frame[frame["fold"].isin(("train", "calibration"))].copy()
        bundle = fit_and_calibrate(pre, split, cold, design=design_defaults())

    rows = test[test["target_yield_pct"].notna() & (test["never_traded"] == 0)].copy()
    assert len(rows) > 0
    wrecked = rows.copy()
    present = [c for c in OWN_HISTORY if c in wrecked.columns]
    assert {"last_yield_pct", "carry_anchor_pct", "days_since_last_trade"} <= set(present)
    for col in present:
        wrecked[col] = wrecked[col].astype(float) + 3.0

    cold_model = bundle.by_regime[REGIME_COLD_START]
    y_a, s_a = predict_yields(cold_model, rows)
    y_b, s_b = predict_yields(cold_model, wrecked)
    pd.testing.assert_series_equal(y_a, y_b)
    pd.testing.assert_series_equal(s_a, s_b)

    stale_model = bundle.by_regime[REGIME_STALE]
    y_c, _ = predict_yields(stale_model, rows)
    y_d, _ = predict_yields(stale_model, wrecked)
    assert not np.allclose(y_c.to_numpy(), y_d.to_numpy())
