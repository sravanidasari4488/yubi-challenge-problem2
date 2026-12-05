r"""Train the anchored residual GBM and calibrate uncertainty - never on TEST.

All public entry points call :func:`assert_no_test_rows`. Prefer wrapping callers in
:func:`allow_folds` with ``("train", "calibration")`` so accidental test dates raise.
Design choices (point hyper-parameters, gamma, ``W``, conformal method) come from
:mod:`yubi_valuation.eval.rolling_origin` on pre-test folds only. The final reporting
script is the only place that opens the test fold.

Two models are fitted:

* **STALE**: all TRAIN rows, carry anchor wherever a past yield exists.
* **COLD-START**: TRAIN rows of the bonds that are *not* held out, with every own-history
  column reset by :func:`simulate_never_traded`. The model therefore never sees a bond's
  own prints, in training, calibration or prediction, which is the information set of a
  bond that has never traded. Its anchor is always B3.

The conformal score history handed to the rolling method holds **calibration-fold scores
only** (out of sample for the model). In-sample TRAIN scores are too small and would make
the first test days' intervals too narrow.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from yubi_valuation.eval.harness import prepare_panel
from yubi_valuation.eval.leak_guard import assert_no_test_rows
from yubi_valuation.eval.regimes import REGIME_COLD_START, REGIME_STALE, simulate_never_traded
from yubi_valuation.eval.rolling_origin import (
    WIDER_UNCERTAINTY_MULT,
    SelectedDesign,
    run_design_search,
    scale_sigma,
)
from yubi_valuation.eval.splits import TimeSplit, assign_split_column, make_time_split
from yubi_valuation.models.anchor import COLS, carry_anchor, daily_market_factor
from yubi_valuation.models.gbm import (
    DEFAULT_CONFIG,
    ResidualGBM,
    fit_residual_gbm,
    predict_with_anchors,
)
from yubi_valuation.uncertainty.adaptive import DEFAULT_GAMMA
from yubi_valuation.uncertainty.conformal import DEFAULT_ALPHA, normalised_scores
from yubi_valuation.uncertainty.mondrian import (
    MIN_GROUP_SIZE,
    MondrianConformal,
    fit_mondrian,
    mondrian_key,
)
from yubi_valuation.uncertainty.rolling import DEFAULT_WINDOW, ScoreRecord

__all__ = [
    "WIDER_UNCERTAINTY_MULT",
    "CalibratedModel",
    "FitBundle",
    "design_defaults",
    "fit_and_calibrate",
    "predict_yields",
    "prepare_otc_panel",
    "regime_view",
]


@dataclass
class CalibratedModel:
    """Point model + conformal artefacts for one regime."""

    regime: str
    gbm: ResidualGBM
    conformal: MondrianConformal
    score_history: list[ScoreRecord]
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
    design: SelectedDesign


def regime_view(frame: pd.DataFrame, regime: str) -> pd.DataFrame:
    """Rows as the regime's model is allowed to see them (cold start: no own history)."""
    return simulate_never_traded(frame) if regime == REGIME_COLD_START else frame


def _fit_rows(frame: pd.DataFrame, regime: str, cold_isins: frozenset[str]) -> pd.DataFrame:
    """Fitting rows of a regime: cold start drops the held-out bonds and masks history."""
    if regime == REGIME_COLD_START:
        frame = frame[~frame["isin"].astype(str).isin(cold_isins)]
    return regime_view(frame, regime).copy()


def _predict_bundle(model: ResidualGBM, frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    y_hat, sigma, _ = predict_with_anchors(model, frame)
    return y_hat, scale_sigma(frame, sigma)


def _score_records(
    frame: pd.DataFrame, y_hat: pd.Series, sigma: pd.Series, keys: pd.Series
) -> list[ScoreRecord]:
    scores = normalised_scores(frame["target_yield_pct"], y_hat, sigma)
    out: list[ScoreRecord] = []
    for day, score, key in zip(
        pd.to_datetime(frame["valuation_date"]),
        scores,
        keys.astype(str),
        strict=True,
    ):
        if np.isfinite(score):
            out.append(ScoreRecord(day=pd.Timestamp(day), score=float(score), key=str(key)))
    return out


def fit_and_calibrate(
    panel: pd.DataFrame,
    split: TimeSplit,
    cold_start_isins: frozenset[str],
    *,
    design: SelectedDesign | None = None,
    alpha: float = DEFAULT_ALPHA,
    min_group_size: int = MIN_GROUP_SIZE,
) -> FitBundle:
    """Fit anchored GBMs on TRAIN and calibrate on CALIBRATION (pre-test only)."""
    frame = panel.copy()
    frame["valuation_date"] = pd.to_datetime(frame["valuation_date"])
    if "fold" not in frame.columns:
        frame["fold"] = assign_split_column(frame, split)
    assert_no_test_rows(frame, split, context="fit_and_calibrate")

    otc = frame[(frame["segment"] == "otc") & frame["target_yield_pct"].notna()].copy()
    train = otc[otc["fold"] == "train"].copy()
    cal = otc[otc["fold"] == "calibration"].copy()
    assert_no_test_rows(train, split, context="fit_and_calibrate.train")
    assert_no_test_rows(cal, split, context="fit_and_calibrate.calibration")

    if design is None:
        pretest = otc[otc["fold"].isin(("train", "calibration"))].copy()
        design = run_design_search(pretest, split)

    by_regime: dict[str, CalibratedModel] = {}
    for regime in (REGIME_STALE, REGIME_COLD_START):
        train_r = _fit_rows(train, regime, cold_start_isins)
        cal_r = _fit_rows(cal, regime, cold_start_isins)
        assert_no_test_rows(train_r, split, context=f"fit_residual_gbm[{regime}]")
        gbm = fit_residual_gbm(train_r, split, config=design.config)
        y_hat, sigma = _predict_bundle(gbm, cal_r)
        keys = mondrian_key(cal_r["liquidity_bucket"], cal_r["rating_band"], cal_r["segment"])
        scores = normalised_scores(cal_r["target_yield_pct"], y_hat, sigma)
        conformal = fit_mondrian(scores, keys, alpha=alpha, min_group_size=min_group_size)
        by_regime[regime] = CalibratedModel(
            regime=regime,
            gbm=gbm,
            conformal=conformal,
            score_history=_score_records(cal_r, y_hat, sigma, keys),
            alpha=alpha,
            cal_n=int(np.isfinite(scores).sum()),
            fallback_groups=list(conformal.fallback_groups),
        )

    return FitBundle(
        split=split,
        panel=frame,
        by_regime=by_regime,
        cold_start_isins=cold_start_isins,
        design=design,
    )


def prepare_otc_panel(
    panel: pd.DataFrame,
    *,
    n_test: int = 5,
    n_calibration: int = 5,
) -> tuple[pd.DataFrame, TimeSplit]:
    """Annotate the panel, add the carry anchor and cut the time split (no model fitting).

    ``carry_anchor_pct`` is built here from the factor of every valuation day in the panel.
    A row valued on ``t`` reads factor entries dated at most ``t``, each of which is itself
    an as-of feature (trades strictly before its day), so the column has no look-ahead.
    """
    frame = prepare_panel(panel)
    frame[COLS.carry] = carry_anchor(frame, daily_market_factor(frame))
    split = make_time_split(frame["valuation_date"], n_test=n_test, n_calibration=n_calibration)
    frame["fold"] = assign_split_column(frame, split)
    return frame, split


def predict_yields(
    fitted: CalibratedModel,
    frame: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Point estimate and positive scale on ``frame`` (as the regime's model sees it)."""
    return _predict_bundle(fitted.gbm, regime_view(frame, fitted.regime))


def design_defaults() -> SelectedDesign:
    """Fallback design when search is skipped (tests)."""
    return SelectedDesign(
        config=DEFAULT_CONFIG,
        gamma=DEFAULT_GAMMA,
        window_days=DEFAULT_WINDOW,
        conformal_method="rolling",
        config_search=pd.DataFrame(),
        conformal_search=pd.DataFrame(),
        staleness_mae=pd.DataFrame(),
        bootstrap=pd.DataFrame(),
        notes=["default design (search skipped)"],
    )
