r"""Gradient-boosted residual yield model (LightGBM, pinned, fixed seed).

The point estimate is

.. math:: \hat y = b(x) + g(x)

where :math:`b(x)` is the B3 peer/market matrix baseline (rating x tenor median spread
plus the valuation-day market factor) and :math:`g(x)` is a LightGBM regressor trained on
the residual :math:`y - b(x)`.

**Monotone constraints** (economically signed; LightGBM ``monotone_constraints``):

* ``rating_notch`` / ``issuer_rating_notch``: higher notch (better credit) -> lower yield (-1)
* ``market_factor_pct``: higher market yield -> higher bond yield (+1)
* ``liquidity_score``: more liquid -> lower yield (-1)
* ``days_since_last_trade``: staler -> higher yield (+1)
* ``residual_tenor_years``: longer tenor -> higher yield (+1) for this corporate book

**Out-of-fold predictions** use expanding-window time-series CV over the TRAIN days: for
each day :math:`t` after a warm-up of ``min_train_days``, fit on days strictly before
:math:`t` and predict day :math:`t``. Never shuffled; seed fixed at :data:`RANDOM_SEED`.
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
from yubi_valuation.models.baselines import MatrixFit, fit_matrix, predict_b3

RANDOM_SEED = 42
MIN_TRAIN_DAYS = 5
MODEL_ID = "GBM_residual"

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
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "tenor_bucket",
    "sector",
    "segment",
    "yield_tier",
)

# 1 = increasing in the feature, -1 = decreasing, 0 = unconstrained.
MONOTONE: dict[str, int] = {
    "residual_tenor_years": 1,
    "rating_notch": -1,
    "issuer_rating_notch": -1,
    "market_factor_pct": 1,
    "liquidity_score": -1,
    "days_since_last_trade": 1,
}

LGBM_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "metric": "l2",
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


def _category_codes(series: pd.Series, vocabulary: list[str]) -> npt.NDArray[np.float64]:
    """Deterministic codes: vocabulary order, unknown → -1."""
    index = {v: i for i, v in enumerate(vocabulary)}
    return np.asarray([index.get(str(v), -1) for v in series.fillna("").astype(str)], dtype=float)


def build_vocabularies(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Sorted unique values per categorical column (deterministic)."""
    return {
        col: sorted({str(v) for v in frame[col].fillna("").astype(str).unique()})
        for col in CATEGORICAL_FEATURES
        if col in frame.columns
    }


@dataclass
class FeatureSpec:
    """Frozen feature layout for mean and sigma models."""

    numeric: tuple[str, ...] = NUMERIC_FEATURES
    categorical: tuple[str, ...] = CATEGORICAL_FEATURES
    vocabularies: dict[str, list[str]] = field(default_factory=dict)

    @property
    def columns(self) -> list[str]:
        """Ordered feature names (numeric then categorical)."""
        return [*self.numeric, *self.categorical]

    def monotone_vector(self) -> list[int]:
        """LightGBM monotone constraint codes aligned with :attr:`columns`."""
        return [MONOTONE.get(c, 0) for c in self.columns]


def design_matrix(frame: pd.DataFrame, spec: FeatureSpec) -> npt.NDArray[np.float64]:
    """Build a dense float matrix; missing numerics → NaN (LightGBM handles them)."""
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
    """Fitted residual GBM plus the B3 baseline it residuals against."""

    baseline: MatrixFit
    mean_model: lgb.LGBMRegressor
    sigma_model: lgb.LGBMRegressor
    spec: FeatureSpec
    oof_predictions: pd.DataFrame  # isin, valuation_date, y_true/baseline/y_hat, abs_err
    train_days_used: tuple[pd.Timestamp, ...]


def _fit_lgbm(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    spec: FeatureSpec,
    *,
    for_sigma: bool = False,
) -> lgb.LGBMRegressor:
    params = dict(LGBM_PARAMS)
    if for_sigma:
        # Absolute residuals are non-negative; slightly shallower tree.
        params["n_estimators"] = 200
        params["min_child_samples"] = 50
    # For sigma, staleness still widens |error|; rating quality still narrows it.
    params["monotone_constraints"] = spec.monotone_vector()
    model = lgb.LGBMRegressor(**params)
    model.fit(x, y)
    return model


def _baseline_series(frame: pd.DataFrame, baseline: MatrixFit) -> pd.Series:
    return predict_b3(frame, baseline)


def fit_residual_gbm(
    train: pd.DataFrame,
    split: TimeSplit,
    *,
    min_train_days: int = MIN_TRAIN_DAYS,
) -> ResidualGBM:
    """Fit mean and sigma GBMs on TRAIN only (guarded against test leakage).

    Expanding-window OOF predictions on train days feed the sigma model. The mean model
    is then refit on the full train residual.
    """
    assert_no_test_rows(train, split, context="fit_residual_gbm")
    usable = train[train["target_yield_pct"].notna()].copy()
    usable["valuation_date"] = pd.to_datetime(usable["valuation_date"])
    days = tuple(sorted(usable["valuation_date"].unique()))
    if not days:
        raise ValueError("train frame has no rows with a target yield")

    vocab_frame = usable
    spec = FeatureSpec(vocabularies=build_vocabularies(vocab_frame))
    baseline = fit_matrix(usable)

    # --- expanding-window OOF for the mean residual ---
    oof_rows: list[dict[str, object]] = []
    for i, day in enumerate(days):
        if i < min_train_days:
            continue
        past = usable[usable["valuation_date"].isin(days[:i])]
        today = usable[usable["valuation_date"] == day]
        if past.empty or today.empty:
            continue
        b_past = _baseline_series(past, fit_matrix(past))
        residual_past = past["target_yield_pct"].astype(float) - b_past
        mask = residual_past.notna() & np.isfinite(residual_past)
        if mask.sum() < 50:
            continue
        x_past = design_matrix(past.loc[mask], spec)
        mean_fold = _fit_lgbm(x_past, residual_past.loc[mask].to_numpy(), spec)
        b_today = _baseline_series(today, fit_matrix(past))
        g_today = mean_fold.predict(design_matrix(today, spec))
        y_hat = b_today.to_numpy(dtype=float) + np.asarray(g_today, dtype=float)
        for idx, (_, row) in enumerate(today.iterrows()):
            oof_rows.append(
                {
                    "isin": row["isin"],
                    "valuation_date": day,
                    "y_true_pct": float(row["target_yield_pct"]),
                    "baseline_pct": float(b_today.iloc[idx]),
                    "y_hat_pct": float(y_hat[idx]),
                    "abs_err": abs(float(row["target_yield_pct"]) - float(y_hat[idx])),
                    "_index": idx,
                    "_frame_index": row.name,
                }
            )

    oof = pd.DataFrame(oof_rows)
    # Align OOF rows back to feature rows for sigma training.
    if oof.empty:
        # Degenerate: sigma learns a constant from in-sample absolute residuals.
        b_all = _baseline_series(usable, baseline)
        resid = usable["target_yield_pct"].astype(float) - b_all
        mean_model = _fit_lgbm(
            design_matrix(usable, spec), resid.fillna(0.0).to_numpy(), spec
        )
        abs_err = resid.abs().fillna(resid.abs().median())
        sigma_model = _fit_lgbm(
            design_matrix(usable, spec), abs_err.to_numpy(), spec, for_sigma=True
        )
        return ResidualGBM(
            baseline=baseline,
            mean_model=mean_model,
            sigma_model=sigma_model,
            spec=spec,
            oof_predictions=pd.DataFrame(
                columns=[
                    "isin",
                    "valuation_date",
                    "y_true_pct",
                    "baseline_pct",
                    "y_hat_pct",
                    "abs_err",
                ]
            ),
            train_days_used=days,
        )

    oof_features = usable.loc[list(oof["_frame_index"])].reset_index(drop=True)
    abs_err = oof["abs_err"].to_numpy(dtype=float)
    sigma_ok = np.isfinite(abs_err)
    if not sigma_ok.any():
        raise ValueError("no finite OOF absolute residuals for the sigma model")
    sigma_model = _fit_lgbm(
        design_matrix(oof_features.iloc[sigma_ok], spec),
        abs_err[sigma_ok],
        spec,
        for_sigma=True,
    )

    # Full-train mean model.
    b_all = _baseline_series(usable, baseline)
    resid_all = usable["target_yield_pct"].astype(float) - b_all
    ok = resid_all.notna() & np.isfinite(resid_all)
    mean_model = _fit_lgbm(
        design_matrix(usable.loc[ok], spec), resid_all.loc[ok].to_numpy(), spec
    )
    return ResidualGBM(
        baseline=baseline,
        mean_model=mean_model,
        sigma_model=sigma_model,
        spec=spec,
        oof_predictions=oof.drop(columns=["_index", "_frame_index"], errors="ignore"),
        train_days_used=days,
    )


def predict_mean(model: ResidualGBM, frame: pd.DataFrame) -> pd.Series:
    """Point estimate :math:`b(x) + g(x)` in yield percent."""
    baseline = _baseline_series(frame, model.baseline)
    residual = model.mean_model.predict(design_matrix(frame, model.spec))
    return baseline + pd.Series(np.asarray(residual, dtype=float), index=frame.index)


def predict_sigma(model: ResidualGBM, frame: pd.DataFrame) -> pd.Series:
    r"""Positive scale :math:`\hat\sigma(x)` in yield percent (floored)."""
    raw = np.asarray(model.sigma_model.predict(design_matrix(frame, model.spec)), dtype=float)
    return pd.Series(np.maximum(raw, 1e-4), index=frame.index)
