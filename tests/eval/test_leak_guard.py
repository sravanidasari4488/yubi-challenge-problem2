"""Training / calibration must not read TEST-period rows."""

from __future__ import annotations

import pandas as pd
import pytest

from tests.eval.test_harness import synthetic_world
from yubi_valuation.eval.leak_guard import LeakError, allow_folds, assert_no_test_rows
from yubi_valuation.eval.model_fit import fit_and_calibrate, prepare_otc_panel
from yubi_valuation.eval.splits import make_time_split
from yubi_valuation.models.gbm import fit_residual_gbm


def test_assert_no_test_rows_raises_on_test_dates() -> None:
    days = pd.bdate_range("2026-10-01", periods=15, freq="C")
    split = make_time_split(days, n_test=5, n_calibration=5)
    frame = pd.DataFrame({"valuation_date": [split.test_days[0]]})
    with pytest.raises(LeakError):
        assert_no_test_rows(frame, split, context="unit")


def test_allow_folds_rejects_disallowed_role() -> None:
    days = pd.bdate_range("2026-10-01", periods=15, freq="C")
    split = make_time_split(days, n_test=5, n_calibration=5)
    frame = pd.DataFrame({"valuation_date": [split.calibration_days[0]]})
    with allow_folds("train"), pytest.raises(LeakError):
        assert_no_test_rows(frame, split, context="cal_blocked")


def test_fit_residual_gbm_rejects_test_rows() -> None:
    panel, _trades, _master = synthetic_world(n_days=18, n_bonds=30)
    frame, split = prepare_otc_panel(panel, n_test=5, n_calibration=5)
    otc = frame[(frame["segment"] == "otc") & frame["target_yield_pct"].notna()]
    # Poison the train set with a test-dated row.
    poisoned = otc[otc["fold"] == "train"].copy()
    leak = otc[otc["fold"] == "test"].iloc[:1].copy()
    poisoned = pd.concat([poisoned, leak], ignore_index=True)
    with pytest.raises(LeakError):
        fit_residual_gbm(poisoned, split)


def test_fit_and_calibrate_rejects_test_under_allow_folds() -> None:
    panel, _trades, _master = synthetic_world(n_days=18, n_bonds=30)
    frame, split = prepare_otc_panel(panel, n_test=5, n_calibration=5)
    with allow_folds("train", "calibration"), pytest.raises(LeakError):
        fit_and_calibrate(frame, split, cold_start_isins=frozenset())
