r"""Calibration diagnostics for conformal prediction intervals.

Reported quantities (yield space unless noted):

* **Empirical coverage** at nominal levels 50 / 80 / 90 / 95 %.
* **Mean interval width** in yield percent (and optionally bps).
* **Winkler (interval) score** at level :math:`1-\alpha`:

  .. math::
     S_\alpha(L,U,y) = (U-L)
     + \tfrac{2}{\alpha}(L-y)_+
     + \tfrac{2}{\alpha}(y-U)_+

* **Pinball loss** averaged at the lower and upper quantiles
  :math:`\tau=\alpha/2` and :math:`\tau=1-\alpha/2`.
* **Conditional coverage** by liquidity bucket and rating band.
* **Calibration curve**: empirical coverage vs nominal level.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

from yubi_valuation.uncertainty.conformal import conformal_quantile, normalised_scores
from yubi_valuation.uncertainty.mondrian import MondrianConformal, predict_mondrian
from yubi_valuation.uncertainty.price_interval import coverage_mask

NOMINAL_LEVELS = (0.50, 0.80, 0.90, 0.95)
MIN_COVERAGE_N = 30
INSUFFICIENT_SAMPLE = "insufficient sample"


def empirical_coverage(
    y_true: npt.NDArray[np.floating] | pd.Series,
    lower: npt.NDArray[np.floating],
    upper: npt.NDArray[np.floating],
) -> float:
    """Fraction of rows whose true value falls inside ``[lower, upper]``.

    Rows with a NaN bound are skipped. Infinite bounds are valid intervals (ACI emits the
    whole real line when its level drops to zero) and count as covered; dropping them would
    hide exactly the rows where the method gave up. See :func:`share_infinite`.
    """
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    ok = np.isfinite(y) & ~np.isnan(lo) & ~np.isnan(hi)
    if not ok.any():
        return float("nan")
    return float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok])))


def share_infinite(
    lower: npt.NDArray[np.floating],
    upper: npt.NDArray[np.floating],
) -> float:
    """Share of non-NaN intervals with an infinite bound (uninformative intervals)."""
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    ok = ~np.isnan(lo) & ~np.isnan(hi)
    if not ok.any():
        return float("nan")
    return float(np.mean(np.isinf(lo[ok]) | np.isinf(hi[ok])))


def mean_width(
    lower: npt.NDArray[np.floating],
    upper: npt.NDArray[np.floating],
) -> float:
    """Mean ``upper - lower`` over finite pairs."""
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    ok = np.isfinite(lo) & np.isfinite(hi)
    if not ok.any():
        return float("nan")
    return float(np.mean(hi[ok] - lo[ok]))


def winkler_score(
    y_true: npt.NDArray[np.floating] | pd.Series,
    lower: npt.NDArray[np.floating],
    upper: npt.NDArray[np.floating],
    *,
    alpha: float,
) -> float:
    """Mean Winkler interval score at miscoverage ``alpha`` (``inf`` if any width is)."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    ok = np.isfinite(y) & ~np.isnan(lo) & ~np.isnan(hi)
    if not ok.any():
        return float("nan")
    y, lo, hi = y[ok], lo[ok], hi[ok]
    width = hi - lo
    below = np.maximum(lo - y, 0.0)
    above = np.maximum(y - hi, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def pinball_loss(
    y_true: npt.NDArray[np.floating] | pd.Series,
    quantile_pred: npt.NDArray[np.floating],
    *,
    tau: float,
) -> float:
    r"""Mean pinball loss :math:`\rho_\tau(y - q) = (y-q)(\tau - 1_{y<q})`."""
    if not 0.0 < tau < 1.0:
        raise ValueError(f"tau must be in (0, 1), got {tau}")
    y = np.asarray(y_true, dtype=float)
    q = np.asarray(quantile_pred, dtype=float)
    ok = np.isfinite(y) & np.isfinite(q)
    if not ok.any():
        return float("nan")
    residual = y[ok] - q[ok]
    return float(np.mean(residual * (tau - (residual < 0).astype(float))))


def interval_pinball(
    y_true: npt.NDArray[np.floating] | pd.Series,
    lower: npt.NDArray[np.floating],
    upper: npt.NDArray[np.floating],
    *,
    alpha: float,
) -> float:
    """Average of pinball at ``alpha/2`` (lower) and ``1 - alpha/2`` (upper)."""
    lo_loss = pinball_loss(y_true, lower, tau=alpha / 2.0)
    hi_loss = pinball_loss(y_true, upper, tau=1.0 - alpha / 2.0)
    if not (np.isfinite(lo_loss) and np.isfinite(hi_loss)):
        return float("nan")
    return 0.5 * (lo_loss + hi_loss)


def summarise_intervals(
    y_true: npt.NDArray[np.floating] | pd.Series,
    lower: npt.NDArray[np.floating],
    upper: npt.NDArray[np.floating],
    *,
    alpha: float,
    group: pd.Series | None = None,
) -> pd.DataFrame:
    """Overall (and optional per-group) coverage / width / Winkler / pinball."""
    rows: list[dict[str, object]] = []

    def one(label: str, mask: npt.NDArray[np.bool_]) -> None:
        if not mask.any():
            rows.append(
                {
                    "group": label,
                    "n": 0,
                    "coverage": np.nan,
                    "mean_width_pct": np.nan,
                    "winkler": np.nan,
                    "pinball": np.nan,
                    "alpha": alpha,
                    "coverage_status": INSUFFICIENT_SAMPLE,
                }
            )
            return
        yt = np.asarray(y_true, dtype=float)[mask]
        lo = np.asarray(lower, dtype=float)[mask]
        hi = np.asarray(upper, dtype=float)[mask]
        n = int(np.isfinite(yt).sum())
        cov = empirical_coverage(yt, lo, hi)
        status = "ok" if n >= MIN_COVERAGE_N else INSUFFICIENT_SAMPLE
        rows.append(
            {
                "group": label,
                "n": n,
                "coverage": cov if status == "ok" else np.nan,
                "coverage_raw": cov,
                "mean_width_pct": mean_width(lo, hi),
                "winkler": winkler_score(yt, lo, hi, alpha=alpha),
                "pinball": interval_pinball(yt, lo, hi, alpha=alpha),
                "alpha": alpha,
                "coverage_status": status,
            }
        )

    finite = np.isfinite(np.asarray(y_true, dtype=float))
    one("ALL", finite)
    if group is not None:
        g = group.astype(str)
        for label in sorted(g.unique()):
            one(str(label), (g == label).to_numpy() & finite)
    return pd.DataFrame(rows)


def coverage_at_levels(
    fitted: MondrianConformal,
    y_true: pd.Series,
    y_hat: pd.Series,
    sigma_hat: pd.Series,
    keys: pd.Series,
    *,
    levels: tuple[float, ...] = NOMINAL_LEVELS,
) -> pd.DataFrame:
    """Empirical coverage and mean width at several nominal confidence levels."""
    rows: list[dict[str, object]] = []
    for level in levels:
        alpha = 1.0 - level
        interval, _ = predict_mondrian(fitted, y_hat, sigma_hat, keys, alpha=alpha)
        rows.append(
            {
                "nominal": level,
                "alpha": alpha,
                "coverage": empirical_coverage(y_true, interval.lower, interval.upper),
                "mean_width_pct": mean_width(interval.lower, interval.upper),
                "winkler": winkler_score(y_true, interval.lower, interval.upper, alpha=alpha),
                "pinball": interval_pinball(y_true, interval.lower, interval.upper, alpha=alpha),
                "n": int(np.isfinite(y_true.to_numpy(dtype=float)).sum()),
            }
        )
    return pd.DataFrame(rows)


def calibration_curve_from_scores(
    scores: npt.NDArray[np.floating],
    eval_scores: npt.NDArray[np.floating],
    *,
    levels: tuple[float, ...] = NOMINAL_LEVELS,
) -> pd.DataFrame:
    """Pooled (non-Mondrian) calibration curve from normalised scores."""
    rows = []
    for level in levels:
        alpha = 1.0 - level
        q = conformal_quantile(scores, alpha)
        covered = np.asarray(eval_scores, dtype=float) <= q
        finite = np.isfinite(eval_scores)
        cov = float(np.mean(covered[finite])) if finite.any() else float("nan")
        rows.append({"nominal": level, "empirical": cov, "q": q})
    return pd.DataFrame(rows)


def plot_calibration_curve(
    curve: pd.DataFrame,
    path: Path,
    *,
    title: str = "Conformal calibration curve",
) -> Path:
    """Write a nominal-vs-empirical coverage figure to ``path`` (PNG)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.5", label="ideal")
    ax.plot(
        curve["nominal"].to_numpy(dtype=float),
        curve["empirical"].to_numpy(dtype=float),
        marker="o",
        color="#1f4e79",
        label="empirical",
    )
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage")
    ax.set_title(title)
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def residual_scale_frame(
    y_true: pd.Series,
    y_hat: pd.Series,
    sigma_hat: pd.Series,
) -> pd.DataFrame:
    """Helper: true, pred, sigma, normalised score."""
    return pd.DataFrame(
        {
            "y_true": y_true.to_numpy(dtype=float),
            "y_hat": y_hat.to_numpy(dtype=float),
            "sigma": sigma_hat.to_numpy(dtype=float),
            "score": normalised_scores(y_true, y_hat, sigma_hat),
            "covered_unit": coverage_mask(
                y_true,
                y_hat.to_numpy(dtype=float) - sigma_hat.to_numpy(dtype=float),
                y_hat.to_numpy(dtype=float) + sigma_hat.to_numpy(dtype=float),
            ),
        },
        index=y_true.index,
    )
