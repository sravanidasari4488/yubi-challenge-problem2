"""PRE-TEST cold-start leave-ISIN calibration diagnostic (report only).

Compares Mondrian coverage on held-out bonds under two calibration schemes:

* **without** leave-ISIN: conformal scores come from the time-based calibration fold
  (same ISINs as training, other days) — the production path.
* **with** leave-ISIN: conformal scores come from a held-out ISIN group that never
  entered training, with own-history blanked (``simulate_never_traded``).

Scores a final PRE-TEST day only. Does **not** read the TEST fold and does **not**
change the production conformal method.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from yubi_valuation.eval.leak_guard import allow_folds, assert_no_test_rows
from yubi_valuation.eval.model_fit import design_defaults, regime_view
from yubi_valuation.eval.regimes import REGIME_COLD_START, cold_start_isins, simulate_never_traded
from yubi_valuation.eval.rolling_origin import scale_sigma
from yubi_valuation.eval.splits import TimeSplit, assign_split_column
from yubi_valuation.models.gbm import ResidualGBM, fit_residual_gbm, predict_with_anchors
from yubi_valuation.uncertainty.conformal import DEFAULT_ALPHA, normalised_scores
from yubi_valuation.uncertainty.diagnostics import empirical_coverage, mean_width
from yubi_valuation.uncertainty.mondrian import fit_mondrian, mondrian_key, predict_mondrian


@dataclass(frozen=True)
class ColdStartDiagnostic:
    """Coverage with / without leave-ISIN calibration on PRE-TEST folds."""

    n_score: int
    n_cal_without: int
    n_cal_with: int
    n_train_isins: int
    n_holdout_isins: int
    coverage_without: float
    coverage_with: float
    width_bps_without: float
    width_bps_with: float
    alpha: float
    score_day: str
    verdict: str


def _verdict(cov_without: float, cov_with: float, alpha: float) -> str:
    target = 1.0 - alpha
    gap_wo = cov_without - target
    gap_w = cov_with - target
    if not np.isfinite(cov_without) or not np.isfinite(cov_with):
        return "coverage undefined on the PRE-TEST score day"
    if gap_w > gap_wo + 0.02 and gap_w >= -0.05:
        return (
            "leave-ISIN calibration widens / raises coverage toward the nominal target; "
            "production TEST method is unchanged"
        )
    if abs(gap_w - gap_wo) <= 0.02:
        return (
            "leave-ISIN calibration does not materially change PRE-TEST coverage; "
            "production TEST method is unchanged"
        )
    return (
        f"without={cov_without:.3f}, with={cov_with:.3f} vs target {target:.2f}; "
        "production TEST method is unchanged"
    )


def _predict(gbm: ResidualGBM, frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    y_hat, sigma, _ = predict_with_anchors(gbm, frame)
    return y_hat, scale_sigma(frame, sigma)


def run_cold_start_leave_isin_diagnostic(
    pretest: pd.DataFrame,
    split: TimeSplit,
    *,
    alpha: float = DEFAULT_ALPHA,
    holdout_modulus: int = 5,
    holdout_bucket: int = 0,
    min_group_size: int = 25,
) -> ColdStartDiagnostic:
    """Fit a cold-start GBM on PRE-TEST, compare conformal cal schemes on holdout ISINs."""
    frame = pretest.copy()
    frame["valuation_date"] = pd.to_datetime(frame["valuation_date"])
    if "fold" not in frame.columns:
        frame["fold"] = assign_split_column(frame, split)
    assert_no_test_rows(frame, split, context="cold_start_leave_isin_diagnostic")

    otc = frame[(frame["segment"] == "otc") & frame["target_yield_pct"].notna()].copy()
    train = otc[otc["fold"] == "train"].copy()
    cal = otc[otc["fold"] == "calibration"].copy()
    if train.empty or cal.empty:
        raise ValueError("need non-empty train and calibration folds on PRE-TEST")

    all_isins = pd.concat([train["isin"], cal["isin"]], ignore_index=True)
    holdout = cold_start_isins(all_isins, modulus=holdout_modulus, bucket=holdout_bucket)
    if not holdout:
        raise ValueError("empty leave-ISIN holdout set")

    train_fit = train[~train["isin"].astype(str).isin(holdout)].copy()
    if train_fit.empty:
        raise ValueError("no training rows left after leave-ISIN holdout")

    design = design_defaults()
    with allow_folds("train", "calibration"):
        gbm = fit_residual_gbm(
            regime_view(train_fit, REGIME_COLD_START), split, config=design.config
        )

        cal_wo = simulate_never_traded(cal[~cal["isin"].astype(str).isin(holdout)].copy())
        y_wo, sig_wo = _predict(gbm, cal_wo)
        keys_wo = mondrian_key(cal_wo["liquidity_bucket"], cal_wo["rating_band"], cal_wo["segment"])
        scores_wo = normalised_scores(cal_wo["target_yield_pct"], y_wo, sig_wo)
        conf_wo = fit_mondrian(scores_wo, keys_wo, alpha=alpha, min_group_size=min_group_size)

        cal_with = cal[cal["isin"].astype(str).isin(holdout)].copy()
        if cal_with.empty:
            cal_with = train[train["isin"].astype(str).isin(holdout)].copy()
        cal_with = simulate_never_traded(cal_with)
        if cal_with.empty:
            raise ValueError("no leave-ISIN rows available for calibration")
        y_w, sig_w = _predict(gbm, cal_with)
        keys_w = mondrian_key(
            cal_with["liquidity_bucket"], cal_with["rating_band"], cal_with["segment"]
        )
        scores_w = normalised_scores(cal_with["target_yield_pct"], y_w, sig_w)
        conf_with = fit_mondrian(scores_w, keys_w, alpha=alpha, min_group_size=min_group_size)

    score_day = pd.Timestamp(max(split.calibration_days)).normalize()
    score = otc[
        (pd.to_datetime(otc["valuation_date"]) == score_day) & otc["isin"].astype(str).isin(holdout)
    ].copy()
    if score.empty:
        last = pd.to_datetime(otc["valuation_date"]).max()
        score_day = pd.Timestamp(last).normalize()
        score = otc[
            (pd.to_datetime(otc["valuation_date"]) == score_day)
            & otc["isin"].astype(str).isin(holdout)
        ].copy()
    if score.empty:
        raise ValueError("no holdout rows on the PRE-TEST score day")
    score = simulate_never_traded(score)
    y_s, sig_s = _predict(gbm, score)
    keys_s = mondrian_key(score["liquidity_bucket"], score["rating_band"], score["segment"])
    y_true = score["target_yield_pct"].astype(float)

    iv_wo, _ = predict_mondrian(conf_wo, y_s, sig_s, keys_s, alpha=alpha)
    iv_w, _ = predict_mondrian(conf_with, y_s, sig_s, keys_s, alpha=alpha)
    cov_wo = empirical_coverage(y_true, iv_wo.lower, iv_wo.upper)
    cov_w = empirical_coverage(y_true, iv_w.lower, iv_w.upper)
    w_wo = mean_width(iv_wo.lower, iv_wo.upper)
    w_w = mean_width(iv_w.lower, iv_w.upper)

    return ColdStartDiagnostic(
        n_score=len(score),
        n_cal_without=int(np.isfinite(scores_wo).sum()),
        n_cal_with=int(np.isfinite(scores_w).sum()),
        n_train_isins=int(train_fit["isin"].nunique()),
        n_holdout_isins=len(holdout),
        coverage_without=float(cov_wo),
        coverage_with=float(cov_w),
        width_bps_without=float(w_wo * 100.0) if np.isfinite(w_wo) else float("nan"),
        width_bps_with=float(w_w * 100.0) if np.isfinite(w_w) else float("nan"),
        alpha=float(alpha),
        score_day=score_day.date().isoformat(),
        verdict=_verdict(float(cov_wo), float(cov_w), float(alpha)),
    )


def diagnostic_to_dict(result: ColdStartDiagnostic) -> dict[str, object]:
    """JSON-friendly view for embedding in reports."""
    return {
        "n_score": result.n_score,
        "n_cal_without": result.n_cal_without,
        "n_cal_with": result.n_cal_with,
        "n_train_isins": result.n_train_isins,
        "n_holdout_isins": result.n_holdout_isins,
        "coverage_without": result.coverage_without,
        "coverage_with": result.coverage_with,
        "width_bps_without": result.width_bps_without,
        "width_bps_with": result.width_bps_with,
        "alpha": result.alpha,
        "nominal": 1.0 - result.alpha,
        "score_day": result.score_day,
        "verdict": result.verdict,
    }
