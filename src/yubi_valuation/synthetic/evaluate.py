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
from yubi_valuation.uncertainty.adaptive import DEFAULT_GAMMA, apply_aci_path, init_aci
from yubi_valuation.uncertainty.diagnostics import empirical_coverage, mean_width
from yubi_valuation.uncertainty.mondrian import mondrian_key
from yubi_valuation.uncertainty.rolling import DEFAULT_WINDOW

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


def evaluate_against_truth(
    panel: pd.DataFrame,
    *,
    scenario: str = "baseline",
    n_test: int = 5,
    n_calibration: int = 5,
    alpha: float = 0.10,
    gamma: float = 0.1,
    min_group_size: int = 20,
) -> TruthEvalResult:
    """Walk-forward fit on TRAIN/CAL, ACI on TEST, score vs ``true_fair_yield_pct``."""
    if "true_fair_yield_pct" not in panel.columns:
        raise ValueError("panel must carry true_fair_yield_pct")
    frame, split = prepare_otc_panel(panel, n_test=n_test, n_calibration=n_calibration)
    if len(split.train_days) < 3:
        raise ValueError(
            f"need at least 3 train days, found {len(split.train_days)}; "
            "increase n_days or shrink n_test/n_calibration"
        )

    with allow_folds("train", "calibration"):
        pre = frame[frame["fold"].isin(("train", "calibration"))].copy()
        bundle = fit_and_calibrate(
            pre,
            split,
            frozenset(),
            design=_STRESS_DESIGN,
            alpha=alpha,
            min_group_size=min_group_size,
        )
    model = bundle.by_regime[REGIME_STALE]
    test = frame[frame["fold"] == "test"].copy().sort_values("valuation_date")
    if test.empty:
        raise ValueError("empty TEST fold")

    y_hat, sigma = predict_yields(model, test)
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

    notes: list[str] = []
    if not np.isfinite(cov_truth):
        notes.append("coverage undefined (no finite intervals)")
    if share_inf > 0.05:
        notes.append(f"{share_inf:.0%} of intervals were infinite (ACI alpha_t ≤ 0)")
    if cov_truth < 1.0 - alpha - 0.15:
        notes.append(f"coverage vs truth {cov_truth:.2f} well below nominal {1.0 - alpha:.2f}")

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
    )
