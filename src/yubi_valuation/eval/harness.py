r"""Walk-forward evaluation harness for point-estimate baselines.

Pipeline:

1. Build (or accept) an as-of feature panel with ``target_yield_pct``.
2. Cut the ordered trading calendar into TRAIN / CALIBRATION / TEST
   (:mod:`yubi_valuation.eval.splits`). Calibration is not used here.
3. Restrict scoring to OTC rows with a reported target yield (the evaluation target).
4. Run STALE and COLD-START regimes (:mod:`yubi_valuation.eval.regimes`).
5. Fit B2/B3 on TRAIN (excluding cold-start ISINs when scoring cold-start); predict B1/B2/B3.
6. Report yield MAE/RMSE (bps), price MAE/MAPE, sliced by liquidity, rating band and tenor,
   **per segment** and on both scopes (reconciled / all supported) side by side.

No shuffle. Predictions for day :math:`t` never read a row dated on or after :math:`t`.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from yubi_valuation.eval.abstention import AbstentionSummary, abstention_summary
from yubi_valuation.eval.metrics import (
    liquidity_bucket,
    rating_band,
    score_predictions,
)
from yubi_valuation.eval.regimes import (
    REGIME_COLD_START,
    REGIME_STALE,
    REGIMES,
    RegimeMask,
    regime_masks,
)
from yubi_valuation.eval.scoring import SCOPE_ALL, SCOPES
from yubi_valuation.eval.splits import TimeSplit, assign_split_column, make_time_split
from yubi_valuation.features.panel import build_panel
from yubi_valuation.models.baselines import (
    BASELINE_IDS,
    MatrixFit,
    effective_rating_notch,
    fit_matrix,
    predict_baseline,
)


@dataclass(frozen=True)
class HarnessResult:
    """Everything needed to render ``reports/baselines.md``."""

    split: TimeSplit
    regimes: RegimeMask
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    abstention: AbstentionSummary
    panel_rows: int
    otc_test_rows: int


def prepare_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Annotate a feature panel with liquidity/rating slices and scope flags."""
    out = panel.copy()
    out["valuation_date"] = pd.to_datetime(out["valuation_date"])
    out["liquidity_bucket"] = liquidity_bucket(out["liquidity_score"])
    out["rating_band"] = rating_band(effective_rating_notch(out))
    # As-of reconciled proxy: yield_tier A means usable own price-yield history.
    out["reconciled"] = out["yield_tier"].astype(str).eq("A")
    out["supported"] = True  # panel already drops unsupported instruments
    return out


# Back-compat for older call sites.
_prepare_panel = prepare_panel


def _fit_for_regime(train: pd.DataFrame, regime: str, cold_isins: frozenset[str]) -> MatrixFit:
    if regime == REGIME_COLD_START:
        usable = train[~train["isin"].astype(str).isin(cold_isins)]
    else:
        usable = train
    return fit_matrix(usable)


def evaluate_baselines(
    trades: pd.DataFrame,
    master: pd.DataFrame,
    *,
    panel: pd.DataFrame | None = None,
    n_test: int = 5,
    n_calibration: int = 5,
) -> HarnessResult:
    """Run the walk-forward baseline evaluation.

    Args:
        trades: Loader trades table (for abstention headline and optional panel build).
        master: Loader bond master.
        panel: Optional precomputed as-of panel; built from ``trades``/``master`` if omitted.
        n_test: Number of final trading days in TEST.
        n_calibration: Number of days held out for conformal calibration (unused here).
    """
    if panel is None:
        panel = build_panel(trades, master)
    frame = prepare_panel(panel)
    split = make_time_split(frame["valuation_date"], n_test=n_test, n_calibration=n_calibration)
    frame["fold"] = assign_split_column(frame, split)

    # Evaluation target: OTC reported yield.
    otc = frame[(frame["segment"] == "otc") & frame["target_yield_pct"].notna()].copy()
    train = otc[otc["fold"] == "train"]
    test = otc[otc["fold"] == "test"].copy()
    # Calibration must not appear in train or test scoring.
    assert set(train["valuation_date"]).isdisjoint(set(split.calibration_days))
    assert set(test["valuation_date"]).isdisjoint(set(split.calibration_days))

    masks = regime_masks(test)
    metric_rows: list[pd.DataFrame] = []
    pred_rows: list[pd.DataFrame] = []

    for regime in REGIMES:
        mask = masks.stale if regime == REGIME_STALE else masks.cold_start
        subset = test.loc[mask].copy()
        fit = _fit_for_regime(train, regime, masks.cold_start_isins)
        force_b1 = regime == REGIME_COLD_START
        for model_id in BASELINE_IDS:
            pred = predict_baseline(model_id, subset, fit, force_abstain_b1=force_b1)
            pred_rows.append(
                pd.DataFrame(
                    {
                        "isin": subset["isin"].to_numpy(),
                        "valuation_date": subset["valuation_date"].to_numpy(),
                        "segment": subset["segment"].to_numpy(),
                        "regime": regime,
                        "model": model_id,
                        "y_true_pct": subset["target_yield_pct"].to_numpy(dtype=float),
                        "y_pred_pct": pred.to_numpy(dtype=float),
                        "reconciled": subset["reconciled"].to_numpy(),
                    }
                )
            )
            for scope in SCOPES:
                scoped = subset if scope == SCOPE_ALL else subset[subset["reconciled"]]
                scoped_pred = pred.reindex(scoped.index)
                table = score_predictions(
                    scoped,
                    scoped_pred,
                    master,
                    slice_cols=("liquidity_bucket", "rating_band", "tenor_bucket"),
                )
                table.insert(0, "segment", "otc")
                table.insert(1, "scope", scope)
                table.insert(2, "regime", regime)
                table.insert(3, "model", model_id)
                metric_rows.append(table)

    metrics = pd.concat(metric_rows, ignore_index=True) if metric_rows else pd.DataFrame()
    predictions = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    return HarnessResult(
        split=split,
        regimes=masks,
        metrics=metrics,
        predictions=predictions,
        abstention=abstention_summary(trades, master),
        panel_rows=len(frame),
        otc_test_rows=len(test),
    )


def assert_no_future_leak(
    train: pd.DataFrame,
    test: pd.DataFrame,
    calibration_days: tuple[pd.Timestamp, ...],
) -> None:
    """Raise if train dates are not strictly before every test date, or cal sneaks in."""
    if train.empty or test.empty:
        return
    if train["valuation_date"].max() >= test["valuation_date"].min():
        raise AssertionError("train has a date on or after the first test date")
    cal = set(calibration_days)
    if set(train["valuation_date"]) & cal:
        raise AssertionError("calibration rows leaked into train")
    if set(test["valuation_date"]) & cal:
        raise AssertionError("calibration rows leaked into test scoring")
