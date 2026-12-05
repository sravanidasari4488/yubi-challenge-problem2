"""Invariants 5-6: no look-ahead and byte-identical determinism."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yubi_valuation.eval.frequency import build_evidence
from yubi_valuation.eval.reconcile import prepare_otc
from yubi_valuation.features.market import daily_high_grade_curve
from yubi_valuation.features.panel import DEFAULT_CANDIDATE, feature_columns, features_for_date
from yubi_valuation.synthetic.simulate import ScenarioSpec, SimConfig, simulate_market
from yubi_valuation.synthetic.universe import UniverseConfig


@pytest.mark.invariant(5)
def test_invariant_05_no_lookahead_deleting_future_rows(
    sample_result,
) -> None:
    """Deleting every row with trade_date >= t never changes features valued at t."""
    trades, master = sample_result.trades, sample_result.bond_master
    dates = sorted(pd.to_datetime(trades["trade_date"]).unique())
    as_of = pd.Timestamp(dates[min(3, len(dates) - 1)])
    isins = sorted(master.loc[master["is_supported"].astype(bool), "isin"].astype(str))[:40]

    def feats(frame: pd.DataFrame) -> pd.DataFrame:
        curve, factor = daily_high_grade_curve(frame, master)
        evidence = build_evidence(prepare_otc(frame, master), DEFAULT_CANDIDATE)
        index = pd.RangeIndex(len(isins))
        return features_for_date(
            pd.Series(isins, index=index),
            pd.Series(["otc"] * len(isins), index=index),
            frame,
            master,
            as_of,
            curve=curve,
            factor=factor,
            evidence=evidence,
        )

    full = feats(trades)
    truncated = trades[pd.to_datetime(trades["trade_date"]) < as_of]
    only_past = feats(truncated)
    for col in feature_columns(full):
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


@pytest.mark.invariant(6)
def test_invariant_06_determinism_same_seed_byte_identical() -> None:
    """Same SimConfig seed yields identical trades and fair yields."""
    cfg = SimConfig(
        n_days=12,
        seed=123,
        universe=UniverseConfig(n_bonds=20, n_issuers=5),
    )
    a = simulate_market(cfg, scenario=ScenarioSpec(name="baseline"))
    b = simulate_market(cfg, scenario=ScenarioSpec(name="baseline"))
    assert a.trades.equals(b.trades)
    assert a.fair_yields.equals(b.fair_yields)
    assert np.array_equal(a.factors.to_numpy(), b.factors.to_numpy())
