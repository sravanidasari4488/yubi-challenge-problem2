"""NSDL trade-count calibration helpers."""

from __future__ import annotations

import numpy as np
import pytest

from yubi_valuation.data.parse import isin_check_digit_ok
from yubi_valuation.synthetic.calibrate import (
    assign_illiquidity_classes,
    default_nsdl_calibration,
    empirical_trade_distribution,
    summarise_match,
)
from yubi_valuation.synthetic.simulate import ScenarioSpec, SimConfig, simulate_market
from yubi_valuation.synthetic.universe import UniverseConfig, make_isin


def test_make_isin_passes_checksum() -> None:
    isin = make_isin("S0001A07")
    assert len(isin) == 12
    assert isin_check_digit_ok(isin)


def test_default_calibration_shares_sum_to_one() -> None:
    cal = default_nsdl_calibration(window_days=31)
    assert float(cal.class_shares.sum()) == pytest.approx(1.0)
    assert len(cal.daily_lambda) == len(cal.class_shares)
    assert np.all(cal.daily_lambda > 0)


def test_assign_classes_respects_shares() -> None:
    cal = default_nsdl_calibration()
    classes = assign_illiquidity_classes(5_000, cal, seed=0)
    shares = np.bincount(classes, minlength=len(cal.class_shares)) / 5_000
    assert np.allclose(shares, cal.class_shares, atol=0.03)


def test_empirical_distribution_and_match_table() -> None:
    world = simulate_market(
        SimConfig(n_days=31, seed=2, universe=UniverseConfig(n_bonds=120, n_issuers=30)),
        scenario=ScenarioSpec(name="baseline"),
    )
    emp = empirical_trade_distribution(world.trades)
    assert emp["n_bonds"] > 0
    assert isinstance(emp["days_traded"], dict)
    match = summarise_match(world.trades)
    assert set(match["measure"]) == {"days_traded", "trades_per_bond"}
    # Median days traded should be in a plausible band around the NSDL target (~5).
    p50 = float(
        match.loc[(match["measure"] == "days_traded") & (match["stat"] == "p50"), "simulated"].iloc[
            0
        ]
    )
    assert 2.0 <= p50 <= 14.0
