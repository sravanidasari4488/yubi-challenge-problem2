"""Credit features without a rating, market-implied tier, and sector keywords."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yubi_valuation.data.loader import LoadResult
from yubi_valuation.features.credit import credit_features, credit_static
from yubi_valuation.features.market import daily_high_grade_curve
from yubi_valuation.features.panel import build_panel
from yubi_valuation.features.sector import SECTOR_OTHER, sector_of


@pytest.mark.parametrize(
    ("name", "sector"),
    [
        ("LIC HOUSING FINANCE LTD", "housing"),
        ("STATE BANK OF INDIA", "bank"),
        ("U.P.POWER CORPORATION LIMITED", "power"),
        ("GODREJ PROPERTIES LIMITED", "real_estate"),
        ("MUTHOOT FINANCE LIMITED", "nbfc"),
        ("SOME UNKNOWN COMPANY PRIVATE LIMITED", "other"),
        ("", "other"),
        (None, "other"),
    ],
)
def test_sector_keywords(name: str | None, sector: str) -> None:
    assert sector_of(name) == sector


def test_credit_static_separates_known_from_imputed(sample_result: LoadResult) -> None:
    master = sample_result.bond_master
    static = credit_static(master)
    # Imputed issuer-peer ratings must not set is_rating_known.
    imputed = master[master["is_rating_imputed"].astype(bool)]
    if len(imputed):
        assert static.loc[imputed["isin"], "is_rating_known"].eq(0).all()
    known = master[master["rating_source"].isin(["secondary_row", "primary_issuance"])]
    if len(known):
        assert static.loc[known["isin"], "is_rating_known"].eq(1).all()
        assert static.loc[known["isin"], "rating_notch"].notna().all()


def test_market_implied_tier_is_as_of_and_defined_without_ratings(
    sample_result: LoadResult,
) -> None:
    trades, master = sample_result.trades, sample_result.bond_master
    curve, _ = daily_high_grade_curve(trades, master)
    dates = sorted(pd.to_datetime(trades["trade_date"]).unique())
    as_of = pd.Timestamp(dates[-1])
    # Bonds with no known rating.
    static = credit_static(master)
    unrated = static.index[static["is_rating_known"] == 0][:40]
    feats = credit_features(
        pd.Series(unrated, index=pd.RangeIndex(len(unrated))),
        trades,
        master,
        curve,
        as_of,
    )
    assert feats["is_rating_known"].eq(0).all()
    assert feats["rating_notch"].isna().all()
    # At least some unrated bonds get a market-implied tier from past yields.
    assert feats["market_implied_credit_tier"].notna().any()
    assert (
        feats["credit_feature_note"]
        .isin(["no_rating_market_implied_only", "no_rating_no_spread"])
        .all()
    )
    # Truncating at as_of must not change the tier.
    past = trades[pd.to_datetime(trades["trade_date"]) < as_of]
    curve2, _ = daily_high_grade_curve(past, master)
    again = credit_features(
        pd.Series(unrated, index=pd.RangeIndex(len(unrated))),
        past,
        master,
        curve2,
        as_of,
    )
    np.testing.assert_allclose(
        feats["market_implied_spread_bps"].to_numpy(dtype=float, na_value=np.nan),
        again["market_implied_spread_bps"].to_numpy(dtype=float, na_value=np.nan),
        equal_nan=True,
    )


def test_panel_works_when_rating_is_missing_and_says_so(sample_result: LoadResult) -> None:
    panel = build_panel(sample_result.trades, sample_result.bond_master)
    unrated = panel[panel["is_rating_known"] == 0]
    assert len(unrated) > 0
    assert (
        unrated["credit_feature_note"]
        .isin(["no_rating_market_implied_only", "no_rating_no_spread"])
        .all()
    )
    # Features used by the model are still populated for most unrated rows.
    assert unrated["residual_tenor_years"].notna().all()
    assert unrated["liquidity_score"].between(0.0, 1.0).all()
    assert set(panel["sector"]).issubset(
        {
            "housing",
            "bank",
            "power",
            "infrastructure",
            "real_estate",
            "nbfc",
            "manufacturing",
            "telecom",
            "oil_gas",
            SECTOR_OTHER,
        }
    )
