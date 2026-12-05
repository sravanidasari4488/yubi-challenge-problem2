r"""Gradient-boosted residual yield model (LightGBM, pinned, fixed seed).

The point estimate is

.. math:: \hat y = a(x) + g(x)

where :math:`a(x)` is the **anchor** (market-adjusted last yield whenever the bond has a
past reported yield, else B3; see :mod:`yubi_valuation.models.anchor`) and :math:`g(x)` is a
LightGBM regressor trained on the residual :math:`y - a(x)`.

**Monotone constraints** (economically signed; LightGBM ``monotone_constraints``):

* ``rating_notch`` / ``issuer_rating_notch``: higher notch (better credit) -> lower yield (-1)
* ``market_factor_pct``: higher market yield -> higher bond yield (+1)
* ``liquidity_score``: more liquid -> lower yield (-1)
* ``residual_tenor_years``: longer tenor -> higher yield (+1) for this corporate book
* ``days_since_last_trade`` / ``staleness_days``: staler -> higher yield (+1). This sign is
  an assumption about a *residual to a carry anchor*, so it is optional
  (:attr:`GBMConfig.monotone_staleness`) and chosen on pre-test folds.

**Out-of-fold predictions** use expanding-window time-series CV over the fit days: for
each day :math:`t` after a warm-up of ``min_train_days``, fit on days strictly before
:math:`t` and predict day :math:`t`. Never shuffled; seed fixed at :data:`RANDOM_SEED`.
The out-of-fold absolute errors train the scale model :math:`\hat\sigma(x)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd

from yubi_valuation.eval.leak_guard import assert_no_test_rows
from yubi_valuation.eval.splits import TimeSplit
from yubi_valuation.models.anchor import ANCHOR_TYPES, COLS, attach_anchors
from yubi_valuation.models.baselines import MatrixFit, fit_matrix

RANDOM_SEED = 42
MIN_TRAIN_DAYS = 5
MIN_FIT_ROWS = 50
MODEL_ID = "GBM_anchored"
STALENESS_MONOTONE = ("days_since_last_trade", "staleness_days")

# Curated feature list (order is the monotone_constraints order).
NUMERIC_FEATURES: tuple[str, ...] = (
    "residual_tenor_years",
    "coupon_pct",
    "coupon_minus_peer_median_pct",
    "issue_size_cr",
    "is_listed",
    "years_since_issue",
    "last_yield_pct",
    "days_since_last_trade",
    "staleness_days",
    "prior_trade_count",
    "never_traded",
    "last_trade_size",
    "own_yield_vol_bps",
    "n_trades_5d",
    "n_trades_10d",
    "n_trades_20d",
    "rating_notch",
    "is_rating_known",
    "issuer_rating_notch",
    "market_implied_spread_bps",
    "market_implied_credit_tier",
    "peer_median_yield_1d",
    "peer_mean_yield_1d",
    "peer_dispersion_1d",
    "peer_count_1d",
    "peer_median_yield_5d",
    "peer_mean_yield_5d",
    "peer_dispersion_5d",
    "peer_count_5d",
    "spread_to_rating_curve_bps",
    "same_issuer_yield_pct",
    "market_factor_pct",
    "market_factor_chg_1d_bps",
    "market_factor_chg_5d_bps",
    "benchmark_yield_pct",
    "spread_to_benchmark_bps",
    "liquidity_score",
    "coupon_frequency",
    "wider_uncertainty",
    "anchor_yield_pct",
    "anchor_minus_peer_bps",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "tenor_bucket",
    "sector",
    "segment",
    "yield_tier",
    "anchor_type",
)

MONOTONE: dict[str, int] = {
    "residual_tenor_years": 1,
    "rating_notch": -1,
    "issuer_rating_notch": -1,
    "market_factor_pct": 1,
    "liquidity_score": -1,
    "days_since_last_trade": 1,
    "staleness_days": 1,
}

LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "n_estimators": 300,
    "random_state": RANDOM_SEED,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
    "n_jobs": 1,
}


@dataclass(frozen=True)
class GBMConfig:
    """The hyper-parameters left open after fixing the anchor rule.

    Attributes:
        name: Label used in the search table.
        objective: ``regression`` (squared error) or ``huber`` (squared near zero, linear in
            the tails; the metric is MAE and stale residuals are heavy-tailed). LightGBM
            refuses monotone constraints with ``regression_l1``, so plain absolute error
            is not a candidate.
        n_estimators: Number of trees; fewer trees keep the prediction closer to the anchor.
        monotone_staleness: Keep the "staler -> higher yield" constraint on the residual.
    """

    name: str
    objective: str = "regression"
    n_estimators: int = 300
    monotone_staleness: bool = True


DEFAULT_CONFIG = GBMConfig(name="l2_300_mono")
CONFIG_CANDIDATES: tuple[GBMConfig, ...] = (
    DEFAULT_CONFIG,
    GBMConfig(name="l2_300", monotone_staleness=False),
    GBMConfig(name="l2_100", n_estimators=100, monotone_staleness=False),
    GBMConfig(name="huber_300", objective="huber", monotone_staleness=False),
    GBMConfig(name="huber_100", objective="huber", n_estimators=100, monotone_staleness=False),
)


def _category_codes(series: pd.Series, vocabulary: list[str]) -> npt.NDArray[np.float64]:
    """Deterministic codes: vocabulary order, unknown -> -1."""
    index = {v: i for i, v in enumerate(vocabulary)}
    return np.asarray([index.get(str(v), -1) for v in series.fillna("").astype(str)], dtype=float)


def build_vocabularies(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Sorted unique values per categorical column (deterministic)."""
    vocabs: dict[str, list[str]] = {}
    for col in CATEGORICAL_FEATURES:
        if col == "anchor_type":
            vocabs[col] = list(ANCHOR_TYPES)
        elif col in frame.columns:
            vocabs[col] = sorted({str(v) for v in frame[col].fillna("").astype(str).unique()})
        else:
            vocabs[col] = []
    return vocabs


@dataclass
class FeatureSpec:
    """Frozen feature layout for mean and sigma models."""

    numeric: tuple[str, ...] = NUMERIC_FEATURES
    categorical: tuple[str, ...] = CATEGORICAL_FEATURES
    vocabularies: dict[str, list[str]] = field(default_factory=dict)
    monotone_staleness: bool = True

    @property
    def columns(self) -> list[str]:
        """Ordered feature names (numeric then categorical)."""
        return [*self.numeric, *self.categorical]

    def monotone_vector(self) -> list[int]:
        """LightGBM monotone constraint codes aligned with :attr:`columns`."""
        skip = () if self.monotone_staleness else STALENESS_MONOTONE
        return [0 if c in skip else MONOTONE.get(c, 0) for c in self.columns]


def design_matrix(frame: pd.DataFrame, spec: FeatureSpec) -> npt.NDArray[np.float64]:
    """Build a dense float matrix; missing numerics -> NaN (LightGBM handles them)."""
    cols: list[npt.NDArray[np.float64]] = []
    for name in spec.numeric:
        if name in frame.columns:
            cols.append(frame[name].astype(float).to_numpy())
        else:
            cols.append(np.full(len(frame), np.nan))
    for name in spec.categorical:
        vocab = spec.vocabularies.get(name, [])
        if name in frame.columns:
            cols.append(_category_codes(frame[name], vocab))
        else:
            cols.append(np.full(len(frame), -1.0))
    return np.column_stack(cols) if cols else np.zeros((len(frame), 0))


@dataclass
class ResidualGBM:
    """Fitted residual GBM plus the B3 matrix used for anchors without a past yield."""

    baseline: MatrixFit
    mean_model: lgb.LGBMRegressor
    sigma_model: lgb.LGBMRegressor | None
    spec: FeatureSpec
    config: GBMConfig
    oof_predictions: pd.DataFrame
    train_days_used: tuple[pd.Timestamp, ...]


def _fit_lgbm(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    spec: FeatureSpec,
    config: GBMConfig,
    *,
    for_sigma: bool = False,
) -> lgb.LGBMRegressor:
    params = dict(LGBM_PARAMS)
    params["n_estimators"] = config.n_estimators
    if for_sigma:
        # The scale model always regresses |error| with squared loss (conditional mean).
        params["n_estimators"] = min(config.n_estimators, 150)
        params["min_child_samples"] = max(int(params["min_child_samples"]), 50)
    else:
        params["objective"] = config.objective
    params["monotone_constraints"] = spec.monotone_vector()
    model = lgb.LGBMRegressor(**params)
    model.fit(x, y)
    return model


def _residual(anchored: pd.DataFrame) -> pd.Series:
    resid = anchored["target_yield_pct"].astype(float) - anchored[COLS.yield_pct].astype(float)
    return resid.where(np.isfinite(resid))


def _oof_abs_errors(
    usable: pd.DataFrame,
    days: tuple[pd.Timestamp, ...],
    spec: FeatureSpec,
    config: GBMConfig,
    min_train_days: int,
) -> pd.DataFrame:
    """Expanding-window out-of-fold predictions (one row per predicted bond-day)."""
    pieces: list[pd.DataFrame] = []
    for i, day in enumerate(days):
        if i < min_train_days:
            continue
        past = usable[usable["valuation_date"] < day]
        today = usable[usable["valuation_date"] == day]
        if past.empty or today.empty:
            continue
        fold_base = fit_matrix(past)
        past_a = attach_anchors(past, fold_base)
        today_a = attach_anchors(today, fold_base)
        resid = _residual(past_a)
        ok = resid.notna()
        if int(ok.sum()) < MIN_FIT_ROWS:
            continue
        fold = _fit_lgbm(
            design_matrix(past_a.loc[ok], spec), resid.loc[ok].to_numpy(), spec, config
        )
        y_hat = today_a[COLS.yield_pct].to_numpy(dtype=float) + np.asarray(
            fold.predict(design_matrix(today_a, spec)), dtype=float
        )
        y_true = today_a["target_yield_pct"].to_numpy(dtype=float)
        pieces.append(
            pd.DataFrame(
                {
                    "isin": today_a["isin"].to_numpy(),
                    "valuation_date": day,
                    "y_true_pct": y_true,
                    "anchor_pct": today_a[COLS.yield_pct].to_numpy(dtype=float),
                    "y_hat_pct": y_hat,
                    "abs_err": np.abs(y_true - y_hat),
                    "_frame_index": today_a.index.to_numpy(),
                }
            )
        )
    if not pieces:
        return pd.DataFrame(
            columns=["isin", "valuation_date", "y_true_pct", "anchor_pct", "y_hat_pct", "abs_err"]
        )
    return pd.concat(pieces, ignore_index=True)


def fit_residual_gbm(
    train: pd.DataFrame,
    split: TimeSplit,
    *,
    config: GBMConfig = DEFAULT_CONFIG,
    min_train_days: int = MIN_TRAIN_DAYS,
    with_sigma: bool = True,
) -> ResidualGBM:
    """Fit the mean (and optionally the scale) GBM on the given rows; never on TEST rows.

    Args:
        train: OTC rows with a target. ``carry_anchor_pct`` is used when present.
        split: Time split, used only for the leak guard.
        config: Open hyper-parameters (chosen on pre-test folds).
        min_train_days: Warm-up days before the first out-of-fold prediction.
        with_sigma: ``False`` skips the out-of-fold loop and the scale model; used by the
            point-estimate search, where only :func:`predict_mean` is needed.
    """
    assert_no_test_rows(train, split, context="fit_residual_gbm")
    usable = train[train["target_yield_pct"].notna()].copy()
    usable["valuation_date"] = pd.to_datetime(usable["valuation_date"])
    days = tuple(sorted(usable["valuation_date"].unique()))
    if not days:
        raise ValueError("train frame has no rows with a target yield")

    baseline = fit_matrix(usable)
    anchored = attach_anchors(usable, baseline)
    spec = FeatureSpec(
        vocabularies=build_vocabularies(anchored), monotone_staleness=config.monotone_staleness
    )
    resid = _residual(anchored)
    ok = resid.notna()
    if not ok.any():
        raise ValueError("no row has both a target yield and an anchor")
    mean_model = _fit_lgbm(
        design_matrix(anchored.loc[ok], spec), resid.loc[ok].to_numpy(), spec, config
    )

    sigma_model: lgb.LGBMRegressor | None = None
    oof = _oof_abs_errors(usable, days, spec, config, min_train_days) if with_sigma else None
    if with_sigma:
        assert oof is not None
        finite = oof[np.isfinite(oof["abs_err"].to_numpy(dtype=float))] if len(oof) else oof
        if len(finite) >= MIN_FIT_ROWS:
            sigma_x = design_matrix(anchored.loc[list(finite["_frame_index"])], spec)
            sigma_y = finite["abs_err"].to_numpy(dtype=float)
        else:
            # Too little history for out-of-fold errors: fall back to in-sample |residual|.
            in_sample = np.abs(
                resid.loc[ok].to_numpy()
                - np.asarray(mean_model.predict(design_matrix(anchored.loc[ok], spec)), dtype=float)
            )
            sigma_x = design_matrix(anchored.loc[ok], spec)
            sigma_y = in_sample
        sigma_model = _fit_lgbm(sigma_x, sigma_y, spec, config, for_sigma=True)

    return ResidualGBM(
        baseline=baseline,
        mean_model=mean_model,
        sigma_model=sigma_model,
        spec=spec,
        config=config,
        oof_predictions=(
            pd.DataFrame() if oof is None else oof.drop(columns=["_frame_index"], errors="ignore")
        ),
        train_days_used=days,
    )


def predict_with_anchors(
    model: ResidualGBM, frame: pd.DataFrame
) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Return ``(y_hat, sigma, anchored_frame)``; sigma is NaN if no scale model was fitted."""
    anchored = attach_anchors(frame, model.baseline)
    x = design_matrix(anchored, model.spec)
    y_hat = anchored[COLS.yield_pct] + pd.Series(
        np.asarray(model.mean_model.predict(x), dtype=float), index=frame.index
    )
    if model.sigma_model is None:
        sigma = pd.Series(np.nan, index=frame.index, dtype=float)
    else:
        raw = np.asarray(model.sigma_model.predict(x), dtype=float)
        sigma = pd.Series(np.maximum(raw, 1e-4), index=frame.index)
    return y_hat, sigma, anchored


def predict_mean(model: ResidualGBM, frame: pd.DataFrame) -> pd.Series:
    """Point estimate ``anchor(x) + g(x)`` in yield percent."""
    return predict_with_anchors(model, frame)[0]


def predict_sigma(model: ResidualGBM, frame: pd.DataFrame) -> pd.Series:
    r"""Positive scale :math:`\hat\sigma(x)` in yield percent (floored)."""
    if model.sigma_model is None:
        raise ValueError("this model was fitted with with_sigma=False; no scale model exists")
    return predict_with_anchors(model, frame)[1]
