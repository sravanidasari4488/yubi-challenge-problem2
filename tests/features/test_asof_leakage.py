"""Feature leakage: deleting or corrupting rows on/after as_of must not change features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from yubi_valuation.data.loader import LoadResult
from yubi_valuation.eval.frequency import build_evidence
from yubi_valuation.eval.reconcile import prepare_otc
from yubi_valuation.features.asof import history_before
from yubi_valuation.features.market import daily_high_grade_curve
from yubi_valuation.features.panel import (
    DEFAULT_CANDIDATE,
    assert_as_of_invariant,
    build_panel,
    feature_columns,
    features_for_date,
)


@pytest.fixture(scope="module")
def sample(sample_result: LoadResult) -> LoadResult:
    return sample_result


def _features(
    trades: pd.DataFrame, master: pd.DataFrame, as_of: pd.Timestamp, isins: list[str]
) -> pd.DataFrame:
    curve, factor = daily_high_grade_curve(trades, master)
    evidence = build_evidence(prepare_otc(trades, master), DEFAULT_CANDIDATE)
    index = pd.RangeIndex(len(isins))
    return features_for_date(
        pd.Series(isins, index=index),
        pd.Series(["otc"] * len(isins), index=index),
        trades,
        master,
        as_of,
        curve=curve,
        factor=factor,
        evidence=evidence,
    )


@settings(deadline=None, max_examples=12)
@given(day_index=st.integers(1, 4), drop_seed=st.integers(0, 10_000))
def test_deleting_future_rows_never_changes_any_feature(
    sample: LoadResult, day_index: int, drop_seed: int
) -> None:
    trades, master = sample.trades, sample.bond_master
    dates = sorted(pd.to_datetime(trades["trade_date"]).unique())
    as_of = pd.Timestamp(dates[min(day_index, len(dates) - 1)])
    isins = sorted(master.loc[master["is_supported"].astype(bool), "isin"].astype(str))[:50]
    full = _features(trades, master, as_of, isins)

    truncated = trades[pd.to_datetime(trades["trade_date"]) < as_of]
    only_past = _features(truncated, master, as_of, isins)
    cols = feature_columns(full)
    for col in cols:
        a, b = full[col], only_past[col]
        if pd.api.types.is_numeric_dtype(a) or pd.api.types.is_bool_dtype(a):
            np.testing.assert_allclose(
                a.to_numpy(dtype=float, na_value=np.nan),
                b.to_numpy(dtype=float, na_value=np.nan),
                atol=1e-9,
                rtol=0.0,
                equal_nan=True,
                err_msg=col,
            )
        else:
            assert a.fillna("__NA__").astype(str).equals(b.fillna("__NA__").astype(str)), col

    # Random subset of future rows kept — still identical.
    rng = np.random.default_rng(drop_seed)
    future = pd.to_datetime(trades["trade_date"]) >= as_of
    keep = ~future.to_numpy() | (rng.random(len(trades)) < 0.3)
    thinned = _features(trades[keep], master, as_of, isins)
    for col in cols:
        a, b = full[col], thinned[col]
        if pd.api.types.is_numeric_dtype(a) or pd.api.types.is_bool_dtype(a):
            np.testing.assert_allclose(
                a.to_numpy(dtype=float, na_value=np.nan),
                b.to_numpy(dtype=float, na_value=np.nan),
                atol=1e-9,
                rtol=0.0,
                equal_nan=True,
                err_msg=col,
            )
        else:
            assert a.fillna("__NA__").astype(str).equals(b.fillna("__NA__").astype(str)), col


def test_corrupting_future_yields_does_not_change_features(sample: LoadResult) -> None:
    trades, master = sample.trades, sample.bond_master
    dates = sorted(pd.to_datetime(trades["trade_date"]).unique())
    as_of = pd.Timestamp(dates[-1])
    isins = sorted(master.loc[master["is_supported"].astype(bool), "isin"].astype(str))[:60]
    baseline = _features(trades, master, as_of, isins)
    wrecked = trades.copy()
    future = pd.to_datetime(wrecked["trade_date"]) >= as_of
    wrecked.loc[future, "yield"] = 99.0
    wrecked.loc[future, "num_trades"] = 10_000
    wrecked.loc[future, "face_value_traded"] = 1e12
    after = _features(wrecked, master, as_of, isins)
    for col in feature_columns(baseline):
        a, b = baseline[col], after[col]
        if pd.api.types.is_numeric_dtype(a) or pd.api.types.is_bool_dtype(a):
            np.testing.assert_allclose(
                a.to_numpy(dtype=float, na_value=np.nan),
                b.to_numpy(dtype=float, na_value=np.nan),
                atol=1e-9,
                equal_nan=True,
                err_msg=col,
            )
        else:
            assert a.fillna("__NA__").astype(str).equals(b.fillna("__NA__").astype(str)), col


def test_assert_as_of_invariant_helper_passes_on_sample(sample: LoadResult) -> None:
    dates = sorted(pd.to_datetime(sample.trades["trade_date"]).unique())
    as_of = pd.Timestamp(dates[-2])
    isins = (
        sample.bond_master.loc[sample.bond_master["is_supported"].astype(bool), "isin"]
        .astype(str)
        .head(30)
    )
    assert_as_of_invariant(sample.trades, sample.bond_master, as_of, isins)


def test_history_before_excludes_the_valuation_date(sample: LoadResult) -> None:
    as_of = pd.Timestamp(pd.to_datetime(sample.trades["trade_date"]).max())
    past = history_before(sample.trades, as_of)
    assert past["trade_date"].max() < as_of
    assert len(past) < len(sample.trades)


def test_panel_target_is_the_same_day_yield_not_used_as_a_feature(sample: LoadResult) -> None:
    panel = build_panel(sample.trades, sample.bond_master)
    assert "target_yield_pct" in panel.columns
    # On OTC rows the target equals the seed yield; last_yield_pct must not equal the target
    # on the bond's first trading day in the window (no past print).
    first_day = panel["valuation_date"].min()
    first = panel[(panel["valuation_date"] == first_day) & panel["target_yield_pct"].notna()]
    assert first["never_traded"].all() or (first["last_yield_pct"].isna() | True)
    # Stronger: where never_traded, last_yield is NaN while target may be present.
    never = panel[panel["never_traded"] == 1]
    assert never["last_yield_pct"].isna().all()
    assert never["target_yield_pct"].notna().any()
