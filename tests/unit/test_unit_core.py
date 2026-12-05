"""UNIT: focused checks for pricing, loading, features and conformal maths."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.data.html_fixtures import make_isin
from yubi_valuation.data.loader import load_directory
from yubi_valuation.data.parse import isin_check_digit_ok, parse_number
from yubi_valuation.features.liquidity import liquidity_score
from yubi_valuation.pricing import (
    Bond,
    Compounding,
    DayCount,
    TimeBasis,
    YieldConvention,
    price_from_yield,
    year_fraction,
)
from yubi_valuation.uncertainty.conformal import conformal_quantile, normalised_scores


@pytest.mark.unit
def test_unit_daycount_act365f_year_fraction() -> None:
    frac = year_fraction(dt.date(2026, 1, 1), dt.date(2026, 7, 2), DayCount.ACT_365F)
    assert frac == pytest.approx(182 / 365.0)


@pytest.mark.unit
def test_unit_bond_par_on_coupon_date_street() -> None:
    bond = Bond(dt.date(2030, 6, 15), 0.08, 2, DayCount.THIRTY_360_US)
    settle = dt.date(2026, 6, 15)
    street = YieldConvention(Compounding.PERIODIC, TimeBasis.PERIOD)
    assert price_from_yield(bond, 0.08, settle, convention=street) == pytest.approx(100.0, abs=1e-9)


@pytest.mark.unit
def test_unit_loader_sample_has_trades_and_master(sample_dir: Path) -> None:
    result = load_directory(sample_dir)
    assert len(result.trades) > 0
    assert len(result.bond_master) > 0
    assert "isin" in result.trades.columns


@pytest.mark.unit
def test_unit_parse_number_and_isin_checksum() -> None:
    assert parse_number("1,234.5") == pytest.approx(1234.5)
    good = make_isin("UNIT00001")
    assert isin_check_digit_ok(good)
    bad = good[:-1] + ("0" if good[-1] != "0" else "1")
    assert not isin_check_digit_ok(bad)


@pytest.mark.unit
def test_unit_liquidity_score_in_unit_interval() -> None:
    score = liquidity_score(
        days_since_last_trade=pd.Series([1.0, 20.0, 100.0, np.nan]),
        n_trades_20d=pd.Series([20.0, 5.0, 0.0, 0.0]),
        last_trade_size=pd.Series([1e8, 1e6, 0.0, 0.0]),
        never_traded=pd.Series([0, 0, 0, 1]),
    )
    assert len(score) == 4
    assert float(score.min()) >= 0.0
    assert float(score.max()) <= 1.0
    assert float(score.iloc[-1]) == 0.0


@pytest.mark.unit
def test_unit_conformal_quantile_rank_formula() -> None:
    scores = np.arange(1.0, 11.0)
    assert conformal_quantile(scores, 0.1) == pytest.approx(10.0)
    assert conformal_quantile(scores, 0.5) == pytest.approx(6.0)


@pytest.mark.unit
def test_unit_normalised_scores_divide_by_sigma() -> None:
    scores = normalised_scores(
        np.array([1.0, 2.0]),
        np.array([0.0, 0.0]),
        np.array([2.0, 4.0]),
    )
    assert scores == pytest.approx(np.array([0.5, 0.5]))
