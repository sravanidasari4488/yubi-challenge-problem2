r"""Train the residual GBM and calibrate Mondrian conformal — never on TEST.

All public entry points call :func:`assert_no_test_rows`. Prefer wrapping callers in
:func:`allow_folds` with ``("train", "calibration")`` so accidental test dates raise.
The final reporting script is the only place that opens the test fold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from yubi_valuation.eval.harness import prepare_panel
from yubi_valuation.eval.leak_guard import assert_no_test_rows
from yubi_valuation.eval.regimes import REGIME_COLD_START, REGIME_STALE
from yubi_valuation.eval.splits import TimeSplit, assign_split_column, make_time_split
from yubi_valuation.models.gbm import (
    ResidualGBM,
    fit_residual_gbm,
    predict_mean,
    predict_sigma,
)
from yubi_valuation.uncertainty.conformal import DEFAULT_ALPHA, normalised_scores
from yubi_valuation.uncertainty.mondrian import (
    MIN_GROUP_SIZE,
    MondrianConformal,
    fit_mondrian,
    mondrian_key,
)

# Extra scale when coupon frequency was a market-wide modal fallback (as-of).
WIDER_UNCERTAINTY_MULT = 1.5


@dataclass
class CalibratedModel:
    """Point model + Mondrian conformal fit for one regime."""

    regime: str
    gbm: ResidualGBM
    conformal: MondrianConformal
    alpha: float = DEFAULT_ALPHA
    cal_n: int = 0
    fallback_groups: list[str] = field(default_factory=list)


@dataclass
class FitBundle:
    """Everything learned from train + calibration (no test)."""

    split: TimeSplit
    panel: pd.DataFrame
    by_regime: dict[str, CalibratedModel]
    cold_start_isins: frozenset[str]


def _scale_sigma(frame: pd.DataFrame, sigma: pd.Series) -> pd.Series:
    """Widen intervals when ``wider_uncertainty`` is set on the as-of frequency row."""
    out = sigma.astype(float).copy()
    if "wider_uncertainty" in frame.columns:
        flag = frame["wider_uncertainty"].fillna(0).astype(float) > 0.5
        out = out.where(~flag, out * WIDER_UNCERTAINTY_MULT)
    return out


def _train_slice(train: pd.DataFrame, regime: str, cold_isins: frozenset[str]) -> pd.DataFrame:
    if regime == REGIME_COLD_START:
        return train[~train["isin"].astype(str).isin(cold_isins)].copy()
    return train.copy()


def _predict_bundle(model: ResidualGBM, frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    y_hat = predict_mean(model, frame)
    sigma = _scale_sigma(frame, predict_sigma(model, frame))
    return y_hat, sigma


def fit_and_calibrate(
    panel: pd.DataFrame,
    split: TimeSplit,
    cold_start_isins: frozenset[str],
    *,
    alpha: float = DEFAULT_ALPHA,
    min_group_size: int = MIN_GROUP_SIZE,
) -> FitBundle:
    """Fit residual GBMs on TRAIN and Mondrian conformal on CALIBRATION only.

    Builds one bundle per regime (STALE uses all train ISINs; COLD-START drops the
    leave-bond-out set). Raises :class:`TestLeakError` if any row is from TEST.
    """
    frame = panel.copy()
    frame["valuation_date"] = pd.to_datetime(frame["valuation_date"])
    if "fold" not in frame.columns:
        frame["fold"] = assign_split_column(frame, split)
    # Reject the whole frame up front so callers cannot smuggle TEST rows in and
    # rely on an internal train/cal filter to hide them.
    assert_no_test_rows(frame, split, context="fit_and_calibrate")

    otc = frame[(frame["segment"] == "otc") & frame["target_yield_pct"].notna()].copy()
    train = otc[otc["fold"] == "train"].copy()
    cal = otc[otc["fold"] == "calibration"].copy()
    assert_no_test_rows(train, split, context="fit_and_calibrate.train")
    assert_no_test_rows(cal, split, context="fit_and_calibrate.calibration")

    by_regime: dict[str, CalibratedModel] = {}
    for regime in (REGIME_STALE, REGIME_COLD_START):
        train_r = _train_slice(train, regime, cold_start_isins)
        assert_no_test_rows(train_r, split, context=f"fit_residual_gbm[{regime}]")
        gbm = fit_residual_gbm(train_r, split)
        y_hat, sigma = _predict_bundle(gbm, cal)
        keys = mondrian_key(cal["liquidity_bucket"], cal["rating_band"], cal["segment"])
        scores = normalised_scores(cal["target_yield_pct"], y_hat, sigma)
        conformal = fit_mondrian(
            scores, keys, alpha=alpha, min_group_size=min_group_size
        )
        by_regime[regime] = CalibratedModel(
            regime=regime,
            gbm=gbm,
            conformal=conformal,
            alpha=alpha,
            cal_n=int(np.isfinite(scores).sum()),
            fallback_groups=list(conformal.fallback_groups),
        )

    return FitBundle(
        split=split,
        panel=frame,
        by_regime=by_regime,
        cold_start_isins=cold_start_isins,
    )


def prepare_otc_panel(
    panel: pd.DataFrame,
    *,
    n_test: int = 5,
    n_calibration: int = 5,
) -> tuple[pd.DataFrame, TimeSplit]:
    """Annotate the panel and cut the time split (does not touch model fitting)."""
    frame = prepare_panel(panel)
    split = make_time_split(frame["valuation_date"], n_test=n_test, n_calibration=n_calibration)
    frame["fold"] = assign_split_column(frame, split)
    return frame, split


def predict_yields(
    fitted: CalibratedModel,
    frame: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Point estimate and positive scale on ``frame`` (any fold; caller controls leakage)."""
    return _predict_bundle(fitted.gbm, frame)
