"""EDGE: empty / thin / absurd / holiday / huge-batch inputs."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from tests.data.html_fixtures import make_isin
from yubi_valuation.data import ratings
from yubi_valuation.data.parse import isin_check_digit_ok
from yubi_valuation.engine.policy import AbstentionPolicy, decide_status
from yubi_valuation.engine.types import ReasonCode, ValuationStatus
from yubi_valuation.pricing import Bond, InvalidInputError, price_from_yield, yield_from_price
from yubi_valuation.pricing.holidays import BusinessDayConvention, HolidayCalendar
from yubi_valuation.uncertainty.conformal import conformal_quantile, predict_interval


@pytest.mark.edge
def test_edge_empty_dataframe_groupby_safe() -> None:
    empty = pd.DataFrame({"isin": pd.Series(dtype=str), "num_trades": pd.Series(dtype=float)})
    totals = empty.groupby("isin")["num_trades"].sum()
    assert len(totals) == 0


@pytest.mark.edge
def test_edge_single_trade_world_policy_still_decides() -> None:
    status, reason, _ = decide_status(
        unsupported=False,
        unsupported_reason="",
        peer_count=0,
        days_to_maturity=3.0,
        days_since_last_trade=None,
        never_traded=True,
        width_bps=50.0,
        policy=AbstentionPolicy(min_peers=5),
    )
    assert status is ValuationStatus.ABSTAIN
    assert reason is ReasonCode.INSUFFICIENT_PEERS


@pytest.mark.edge
def test_edge_duplicate_isins_in_master_frame() -> None:
    isin = make_isin("DUP000001")
    master = pd.DataFrame(
        {
            "isin": [isin, isin],
            "coupon_pct": [7.0, 9.0],
            "is_supported": [True, True],
            "maturity_date": [pd.Timestamp("2030-01-01"), pd.Timestamp("2031-01-01")],
        }
    )
    by = master.set_index("isin")
    assert len(by.loc[isin]) == 2


@pytest.mark.edge
def test_edge_bond_maturing_tomorrow_near_maturity_abstain() -> None:
    status, reason, _ = decide_status(
        unsupported=False,
        unsupported_reason="",
        peer_count=20,
        days_to_maturity=1 / 365.0,
        days_since_last_trade=1.0,
        never_traded=False,
        width_bps=40.0,
        policy=AbstentionPolicy(near_maturity_days=7),
    )
    assert status is ValuationStatus.ABSTAIN
    assert reason is ReasonCode.NEAR_MATURITY


@pytest.mark.edge
def test_edge_leap_day_maturity_prices() -> None:
    bond = Bond(dt.date(2028, 2, 29), 0.08, 2)
    settle = dt.date(2026, 3, 1)
    price = price_from_yield(bond, 0.08, settle)
    assert np.isfinite(price)
    back = yield_from_price(bond, price, settle)
    assert abs(back - 0.08) < 1e-8


@pytest.mark.edge
def test_edge_negative_and_absurd_yields() -> None:
    bond = Bond(dt.date(2030, 6, 15), 0.09, 1)
    settle = dt.date(2026, 6, 15)
    p_neg = price_from_yield(bond, -0.02, settle)
    p_hi = price_from_yield(bond, 0.55, settle)
    assert p_neg > 100.0
    assert p_hi < 50.0


@pytest.mark.edge
def test_edge_missing_rating_is_explicit_none_notch() -> None:
    parsed = ratings.parse_rating("-")
    assert parsed.notch is None
    assert parsed.label is None


@pytest.mark.edge
def test_edge_unknown_rating_string_does_not_become_grade_a() -> None:
    parsed = ratings.parse_rating("a rating of something")
    assert parsed.notch is None
    assert parsed.label != "A"


@pytest.mark.edge
def test_edge_as_of_on_holiday_rolls_preceding() -> None:
    cal = HolidayCalendar(
        holidays=frozenset({dt.date(2026, 11, 2)}),  # Monday
        name="test",
    )
    sunday = dt.date(2026, 11, 1)
    assert not bool(np.atleast_1d(cal.is_business_day(sunday))[0])
    rolled = cal.adjust(sunday, BusinessDayConvention.PRECEDING)
    assert pd.Timestamp(rolled.item() if hasattr(rolled, "item") else rolled).date() == dt.date(
        2026, 10, 30
    )


@pytest.mark.edge
def test_edge_huge_batch_conformal_interval_vectorised() -> None:
    n = 5_000
    y_hat = np.full(n, 8.5)
    sigma = np.full(n, 0.3)
    q = conformal_quantile(np.abs(np.random.default_rng(0).normal(size=200)), 0.1)
    iv = predict_interval(y_hat, sigma, q, alpha=0.1)
    assert len(iv.lower) == n
    assert np.all(iv.lower <= iv.upper)


@pytest.mark.edge
def test_edge_malformed_isin_checksum() -> None:
    good = make_isin("EDGE00001")
    assert isin_check_digit_ok(good)
    bad = good[:-1] + ("0" if good[-1] != "0" else "1")
    assert not isin_check_digit_ok(bad)


@pytest.mark.edge
def test_edge_invalid_bond_frequency_raises() -> None:
    with pytest.raises(InvalidInputError):
        Bond(dt.date(2030, 1, 1), 0.08, 3)
