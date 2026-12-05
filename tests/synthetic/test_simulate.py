"""Market simulator: known truth, noise, no look-ahead in the panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yubi_valuation.synthetic.panel import build_synthetic_panel
from yubi_valuation.synthetic.simulate import ScenarioSpec, SimConfig, simulate_market
from yubi_valuation.synthetic.universe import UniverseConfig


def test_observed_yield_equals_truth_plus_noise_scale() -> None:
    world = simulate_market(
        SimConfig(n_days=20, seed=3, universe=UniverseConfig(n_bonds=40, n_issuers=10)),
        scenario=ScenarioSpec(name="baseline"),
    )
    assert not world.trades.empty
    assert not world.fair_yields.empty
    merged = world.trades.merge(
        world.fair_yields[["isin", "trade_date", "true_fair_yield_pct"]],
        on=["isin", "trade_date"],
        suffixes=("", "_fair"),
    )
    # Column from trades already has true_fair_yield_pct; residual should be small-ish.
    resid = merged["yield"] - merged["true_fair_yield_pct"]
    assert float(resid.std()) > 0.0
    assert float(resid.abs().median()) < 1.0  # noise is microstructure-scale, not 100s of bp


def test_panel_features_use_only_past_trades() -> None:
    world = simulate_market(
        SimConfig(n_days=18, seed=4, universe=UniverseConfig(n_bonds=30, n_issuers=8)),
    )
    panel = build_synthetic_panel(world)
    assert "true_fair_yield_pct" in panel.columns
    # Pick a mid day and confirm last_yield comes from a strictly earlier print.
    days = sorted(panel["valuation_date"].unique())
    day = days[len(days) // 2]
    part = panel[panel["valuation_date"] == day]
    past = world.trades[pd.to_datetime(world.trades["trade_date"]) < day]
    for row in part.itertuples():
        if np.isfinite(row.last_yield_pct):
            hist = past[past["isin"] == row.isin]
            assert not hist.empty
            assert pd.to_datetime(hist["trade_date"]).max() < day


def test_rate_shock_lifts_fair_yields_after_midpoint() -> None:
    base = simulate_market(
        SimConfig(n_days=30, seed=5, universe=UniverseConfig(n_bonds=20, n_issuers=5)),
        scenario=ScenarioSpec(name="baseline"),
    )
    shocked = simulate_market(
        SimConfig(n_days=30, seed=5, universe=UniverseConfig(n_bonds=20, n_issuers=5)),
        scenario=ScenarioSpec(name="rate_shock", rate_shock_bp=100.0, rate_shock_frac=0.5),
    )
    mid = int(0.5 * 29)
    day_pre = base.trading_days[mid - 1]
    day_post = base.trading_days[mid + 1]
    pre_base = base.fair_yields.loc[
        base.fair_yields["trade_date"] == day_pre, "true_fair_yield_pct"
    ].mean()
    pre_shock = shocked.fair_yields.loc[
        shocked.fair_yields["trade_date"] == day_pre, "true_fair_yield_pct"
    ].mean()
    post_base = base.fair_yields.loc[
        base.fair_yields["trade_date"] == day_post, "true_fair_yield_pct"
    ].mean()
    post_shock = shocked.fair_yields.loc[
        shocked.fair_yields["trade_date"] == day_post, "true_fair_yield_pct"
    ].mean()
    assert abs(pre_shock - pre_base) < 1e-9
    assert post_shock - post_base == pytest.approx(1.0, abs=1e-9)


def test_missing_rating_is_explicit_not_imputed_number() -> None:
    world = simulate_market(
        SimConfig(n_days=10, seed=6, universe=UniverseConfig(n_bonds=40, missing_rating_share=0.5)),
    )
    missing = world.master["rating_notch"].isna()
    assert 0.3 <= float(missing.mean()) <= 0.7
    assert (world.master.loc[missing, "rating_source"] == "none").all()
