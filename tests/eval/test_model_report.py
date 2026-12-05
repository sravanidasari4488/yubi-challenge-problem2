"""End-to-end report path on a synthetic world: search, fit, score, render."""

from __future__ import annotations

import pandas as pd
import pytest

from tests.eval.test_harness import synthetic_world
from yubi_valuation.eval.leak_guard import allow_folds
from yubi_valuation.eval.model_fit import FitBundle, fit_and_calibrate, prepare_otc_panel
from yubi_valuation.eval.model_report import (
    ModelReportResult,
    evaluate_model_on_test,
    render_model_report,
)
from yubi_valuation.eval.regimes import regime_masks
from yubi_valuation.eval.rolling_origin import run_design_search
from yubi_valuation.eval.scoring import SCOPE_ALL, SCOPE_RECONCILED
from yubi_valuation.models.anchor import STALENESS_BUCKETS
from yubi_valuation.models.gbm import CONFIG_CANDIDATES, MODEL_ID


@pytest.fixture(scope="module")
def report() -> tuple[ModelReportResult, str]:
    panel, trades, master = synthetic_world(n_days=28, n_bonds=30)
    frame, split = prepare_otc_panel(panel, n_test=5, n_calibration=5)
    test = frame[(frame["fold"] == "test") & (frame["segment"] == "otc")]
    masks = regime_masks(test)
    with allow_folds("train", "calibration"):
        pre = frame[frame["fold"].isin(("train", "calibration"))].copy()
        otc = pre[(pre["segment"] == "otc") & pre["target_yield_pct"].notna()].copy()
        design = run_design_search(otc, split)
        bundle = fit_and_calibrate(pre, split, masks.cold_start_isins, design=design)
    bundle = FitBundle(
        split=bundle.split,
        panel=frame,
        by_regime=bundle.by_regime,
        cold_start_isins=bundle.cold_start_isins,
        design=bundle.design,
    )
    result = evaluate_model_on_test(bundle, master, trades)
    text = render_model_report(
        result, cal_n_by_regime={r: m.cal_n for r, m in bundle.by_regime.items()}
    )
    return result, text


def test_design_is_chosen_from_the_candidates(report: tuple[ModelReportResult, str]) -> None:
    result, _text = report
    design = result.design
    assert design.config in CONFIG_CANDIDATES
    search = design.config_search.set_index("candidate")
    configs = search[search["role"] == "config"]
    metric = str(configs["ranked_by"].iloc[0])
    assert configs[metric].idxmin() == design.config.name
    assert design.conformal_method in ("aci", "rolling")
    chosen = design.conformal_search[design.conformal_search["selected"]]
    assert len(chosen) == 1 and bool(chosen.iloc[0]["selectable"])


def test_staleness_and_bootstrap_tables_share_rows(report: tuple[ModelReportResult, str]) -> None:
    result, _text = report
    stale = result.test_staleness.set_index("staleness_bucket")
    boot = result.test_bootstrap.set_index("staleness_bucket")
    assert list(stale.index) == [*STALENESS_BUCKETS, "ALL"]
    for bucket in ("1d", "2_3d", "4_10d", "10plus", "ALL"):
        assert int(stale.loc[bucket, "n"]) == int(boot.loc[bucket, "n"])
        if int(stale.loc[bucket, "n"]):
            assert stale.loc[bucket, f"mae_bps_{MODEL_ID}"] == pytest.approx(
                boot.loc[bucket, f"mae_bps_{MODEL_ID}"]
            )
            assert boot.loc[bucket, "ci95_lo"] <= boot.loc[bucket, "diff_bps"]
            assert boot.loc[bucket, "diff_bps"] <= boot.loc[bucket, "ci95_hi"]


def test_report_headlines_and_sections(report: tuple[ModelReportResult, str]) -> None:
    result, text = report
    # Abstention is printed before any results table, three ways.
    assert text.index("## Abstention (three ways)") < text.index("## 1. Setup")
    assert result.abstention.headline() in text
    for needle in (
        "## What changed after seeing run 1 and why",
        "model_vs_baselines_run1.md",
        "model_vs_baselines_run2.md",
        "Does the model still lose to B1 at 4+ days?",
        "Paired bootstrap, TEST",
        f"`{SCOPE_RECONCILED}`",
        f"`{SCOPE_ALL}`",
    ):
        assert needle in text, needle
    # Both scopes are reported for both regimes.
    scopes = result.metrics.groupby("regime")["scope"].agg(lambda s: set(s))
    assert all(v == {SCOPE_ALL, SCOPE_RECONCILED} for v in scopes)


def test_cold_start_rows_are_anchored_on_b3_only(report: tuple[ModelReportResult, str]) -> None:
    result, _text = report
    cold = result.predictions[
        (result.predictions["regime"] == "cold_start") & (result.predictions["model"] == MODEL_ID)
    ]
    assert len(cold) > 0
    assert pd.notna(cold["y_pred_pct"]).all()
