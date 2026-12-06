r"""Fit the library model on a synthetic panel and score intervals against *truth*.

Calibration error here means coverage / width / MAE relative to
``true_fair_yield_pct``, not the noisy observed print. That is the point of the
generator: microstructure noise is not mistaken for model error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from yubi_valuation.eval.leak_guard import allow_folds
from yubi_valuation.eval.model_fit import fit_and_calibrate, predict_yields, prepare_otc_panel
from yubi_valuation.eval.regimes import REGIME_STALE
from yubi_valuation.eval.rolling_origin import SelectedDesign
from yubi_valuation.models.baselines import fit_matrix, predict_b1, predict_b3
from yubi_valuation.models.gbm import GBMConfig
from yubi_valuation.synthetic.robust import (
    apply_sigma_floor,
    robust_sigma_floor_pct,
    winsorise_targets_by_peer,
)
from yubi_valuation.uncertainty.adaptive import DEFAULT_GAMMA, apply_aci_path, init_aci
from yubi_valuation.uncertainty.conformal import normalised_scores
from yubi_valuation.uncertainty.diagnostics import empirical_coverage, mean_width
from yubi_valuation.uncertainty.mondrian import fit_mondrian, mondrian_key
from yubi_valuation.uncertainty.rolling import DEFAULT_WINDOW

# Cap normalised conformal scores so a near-zero sigma cannot dominate quantiles.
_MAX_NORMALISED_SCORE = 20.0

# Lean residual-GBM for stress worlds (same architecture, fewer trees).
_STRESS_DESIGN = SelectedDesign(
    config=GBMConfig(
        name="stress_huber_80",
        objective="huber",
        n_estimators=80,
        monotone_staleness=False,
    ),
    gamma=DEFAULT_GAMMA,
    window_days=DEFAULT_WINDOW,
    conformal_method="aci",
    config_search=pd.DataFrame(),
    conformal_search=pd.DataFrame(),
    staleness_mae=pd.DataFrame(),
    bootstrap=pd.DataFrame(),
    notes=["synthetic stress design"],
)


@dataclass(frozen=True)
class TruthEvalResult:
    """Coverage and width of yield intervals vs known fair yields."""

    scenario: str
    n_test: int
    n_covered_truth: int
    coverage_vs_truth: float
    coverage_vs_prints: float
    mean_width_pct: float
    mean_width_bps: float
    mae_vs_truth_bps: float
    mae_vs_prints_bps: float
    b1_mae_vs_truth_bps: float
    b3_mae_vs_truth_bps: float
    share_infinite: float
    day_coverage: pd.DataFrame
    notes: tuple[str, ...]
    alpha_path: tuple[float, ...]
    robust_train: bool


def evaluate_against_truth(
    panel: pd.DataFrame,
    *,
    scenario: str = "baseline",
    n_test: int = 5,
    n_calibration: int = 5,
    alpha: float = 0.10,
    gamma: float = 0.1,
    min_group_size: int = 20,
    robust_train: bool = True,
) -> TruthEvalResult:
    """Walk-forward fit on TRAIN/CAL, ACI on TEST, score vs ``true_fair_yield_pct``.

    Nominal coverage target is ``1 - alpha`` (default 90%). Conformal scores are fit on
    noisy prints; intervals are scored on fair yield. That print/truth gap is intentional
    for the generator — see the stress section of ``reports/benchmarks.md``.

    When ``robust_train`` is True (default), train/cal print targets are winsorised inside
    rating x tenor peer buckets, ``sigma`` is floored by a MAD estimate, and conformal
    scores are capped before refitting Mondrian — so adversarial fat-fingers / near-zero
    sigma cannot explode widths. Real-data fitting is unchanged.
    """
    if "true_fair_yield_pct" not in panel.columns:
        raise ValueError("panel must carry true_fair_yield_pct")
    frame, split = prepare_otc_panel(panel, n_test=n_test, n_calibration=n_calibration)
    if len(split.train_days) < 3:
        raise ValueError(
            f"need at least 3 train days, found {len(split.train_days)}; "
            "increase n_days or shrink n_test/n_calibration"
        )

    pre = frame[frame["fold"].isin(("train", "calibration"))].copy()
    if robust_train:
        pre = winsorise_targets_by_peer(pre)
    with allow_folds("train", "calibration"):
        bundle = fit_and_calibrate(
            pre,
            split,
            frozenset(),
            design=_STRESS_DESIGN,
            alpha=alpha,
            min_group_size=min_group_size,
        )
    model = bundle.by_regime[REGIME_STALE]
    sigma_floor = 0.0
    if robust_train:
        # Refit Mondrian on MAD-floored sigma + capped scores (stress path only).
        cal = pre[pre["fold"] == "calibration"].copy()
        y_cal, sig_cal = predict_yields(model, cal)
        sigma_floor = robust_sigma_floor_pct(cal)
        sig_cal = apply_sigma_floor(sig_cal, sigma_floor)
        keys_cal = mondrian_key(cal["liquidity_bucket"], cal["rating_band"], cal["segment"])
        scores = normalised_scores(cal["target_yield_pct"], y_cal, sig_cal)
        scores = pd.Series(
            np.minimum(np.asarray(scores, dtype=float), _MAX_NORMALISED_SCORE),
            index=cal.index,
        )
        model.conformal = fit_mondrian(
            scores, keys_cal, alpha=alpha, min_group_size=min_group_size
        )
    test = frame[frame["fold"] == "test"].copy().sort_values("valuation_date")
    if test.empty:
        raise ValueError("empty TEST fold")

    y_hat, sigma = predict_yields(model, test)
    if robust_train and sigma_floor > 0.0:
        sigma = apply_sigma_floor(sigma, sigma_floor)
    keys = mondrian_key(test["liquidity_bucket"], test["rating_band"], test["segment"])
    lo, hi, state = apply_aci_path(
        model.conformal,
        y_hat.reset_index(drop=True),
        sigma.reset_index(drop=True),
        keys.reset_index(drop=True),
        test["true_fair_yield_pct"].reset_index(drop=True),
        days=test["valuation_date"].reset_index(drop=True),
        state=init_aci(alpha=alpha, gamma=gamma),
    )
    truth = test["true_fair_yield_pct"].to_numpy(dtype=float)
    prints = test["target_yield_pct"].to_numpy(dtype=float)
    pred = y_hat.to_numpy(dtype=float)

    # Match empirical_coverage: skip NaN bounds; infinite bounds count as covered.
    ok = np.isfinite(truth) & ~np.isnan(lo) & ~np.isnan(hi)
    n_covered = (
        int(np.sum((truth[ok] >= lo[ok]) & (truth[ok] <= hi[ok]))) if ok.any() else 0
    )
    cov_truth = empirical_coverage(truth, lo, hi)
    cov_prints = empirical_coverage(prints, lo, hi)
    width = mean_width(lo, hi)
    share_inf = float(np.mean(np.isinf(lo) | np.isinf(hi))) if len(lo) else float("nan")

    mae_truth = float(np.nanmean(np.abs(pred - truth)) * 100.0)
    mae_prints = float(np.nanmean(np.abs(pred - prints)) * 100.0)

    train = frame[frame["fold"] == "train"].copy()
    matrix = fit_matrix(train)
    b1 = predict_b1(test).to_numpy(dtype=float)
    b3 = predict_b3(test, matrix).to_numpy(dtype=float)
    b1_mae = float(np.nanmean(np.abs(b1 - truth)) * 100.0)
    b3_mae = float(np.nanmean(np.abs(b3 - truth)) * 100.0)

    day_rows = []
    for day, hist in zip(
        pd.to_datetime(test["valuation_date"]).drop_duplicates(),
        state.history,
        strict=False,
    ):
        day_rows.append(
            {
                "valuation_date": pd.Timestamp(day),
                "miss_rate": hist["miss_rate"],
                "coverage": 1.0 - hist["miss_rate"],
                "alpha_used": hist["alpha_used"],
                "n": hist["n"],
            }
        )
    day_coverage = pd.DataFrame(day_rows)

    notes: list[str] = [
        f"nominal coverage target={1.0 - alpha:.2f} (alpha={alpha:.2f})",
        "conformal calibrated on prints; scored vs fair yield",
    ]
    if robust_train:
        notes.append(
            "robust_train: peer winsorise + MAD sigma floor + capped conformal scores"
        )
    else:
        notes.append("brittle_train: no peer winsorise / no robust scale")
    if not np.isfinite(cov_truth):
        notes.append("coverage undefined (no finite intervals)")
    if share_inf > 0.05:
        notes.append(f"{share_inf:.0%} of intervals were infinite (ACI alpha_t <= 0)")
    if cov_truth < 1.0 - alpha - 0.15:
        notes.append(
            f"coverage vs truth {cov_truth:.2f} below nominal {1.0 - alpha:.2f} "
            f"(print coverage {cov_prints:.2f}; expected print/truth gap)"
        )

    return TruthEvalResult(
        scenario=scenario,
        n_test=len(test),
        n_covered_truth=n_covered,
        coverage_vs_truth=float(cov_truth),
        coverage_vs_prints=float(cov_prints),
        mean_width_pct=float(width) if np.isfinite(width) else float("nan"),
        mean_width_bps=float(width * 100.0) if np.isfinite(width) else float("nan"),
        mae_vs_truth_bps=mae_truth,
        mae_vs_prints_bps=mae_prints,
        b1_mae_vs_truth_bps=b1_mae,
        b3_mae_vs_truth_bps=b3_mae,
        share_infinite=share_inf,
        day_coverage=day_coverage,
        notes=tuple(notes),
        alpha_path=tuple(float(h["alpha_used"]) for h in state.history),
        robust_train=robust_train,
    )
