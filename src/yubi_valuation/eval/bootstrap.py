r"""Paired bootstrap for the MAE difference between two predictors on the same rows.

For bond-day rows :math:`i = 1..n` let :math:`d_i = |y_i - \hat y^{A}_i| - |y_i - \hat y^{B}_i|`
in bps. The statistic is :math:`\bar d = \mathrm{MAE}_A - \mathrm{MAE}_B` (negative means A
is better). Because both errors are taken on the *same* row, resampling rows with
replacement and recomputing :math:`\bar d` keeps the pairing; the 95 % interval is the
2.5 / 97.5 percentile of the bootstrap means. The difference is called significant when
the interval excludes zero.

Bond-days of one ISIN are not independent, so the row bootstrap is optimistic. A second
interval resamples whole ISINs (cluster bootstrap): with per-ISIN sums :math:`S_g` and
counts :math:`n_g` the statistic is :math:`\sum S_g / \sum n_g` over the resampled ISINs.
Both intervals are reported; the cluster interval is the conservative one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from yubi_valuation.eval.metrics import yield_errors_bps

N_BOOT = 2000
BOOT_SEED = 42
CI_LEVEL = 0.95
_CHUNK = 200


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and percentile interval of a mean paired difference."""

    n: int
    diff: float
    lower: float
    upper: float

    @property
    def significant(self) -> bool:
        """True when the interval excludes zero."""
        return bool(np.isfinite(self.lower) and np.isfinite(self.upper)) and (
            self.lower > 0.0 or self.upper < 0.0
        )


def _percentiles(means: npt.NDArray[np.float64], level: float) -> tuple[float, float]:
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return float(lo), float(hi)


def paired_bootstrap(
    diff: npt.NDArray[np.floating],
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    level: float = CI_LEVEL,
) -> BootstrapCI:
    """Row bootstrap of the mean of paired differences ``diff``."""
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    n = int(d.size)
    if n == 0:
        return BootstrapCI(0, float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for start in range(0, n_boot, _CHUNK):
        stop = min(start + _CHUNK, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = d[idx].mean(axis=1)
    lo, hi = _percentiles(means, level)
    return BootstrapCI(n, float(d.mean()), lo, hi)


def cluster_bootstrap(
    diff: npt.NDArray[np.floating],
    groups: npt.NDArray[np.object_] | pd.Series,
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    level: float = CI_LEVEL,
) -> BootstrapCI:
    """Bootstrap that resamples whole groups (ISINs) instead of rows."""
    d = np.asarray(diff, dtype=float)
    g = np.asarray(groups).astype(str)
    ok = np.isfinite(d)
    d, g = d[ok], g[ok]
    n = int(d.size)
    if n == 0:
        return BootstrapCI(0, float("nan"), float("nan"), float("nan"))
    codes, _ = pd.factorize(g, sort=True)
    sums = np.bincount(codes, weights=d)
    counts = np.bincount(codes).astype(float)
    k = sums.size
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for start in range(0, n_boot, _CHUNK):
        stop = min(start + _CHUNK, n_boot)
        idx = rng.integers(0, k, size=(stop - start, k))
        means[start:stop] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = _percentiles(means, level)
    return BootstrapCI(n, float(d.mean()), lo, hi)


def _verdict(ci: BootstrapCI, model: str, base: str) -> str:
    if not ci.significant:
        return "not significant"
    return f"{model} better" if ci.upper < 0.0 else f"{base} better"


def mae_difference_table(
    frame: pd.DataFrame,
    *,
    model_col: str,
    base_col: str,
    model_name: str,
    base_name: str,
    bucket_col: str,
    buckets: tuple[str, ...],
    y_true_col: str = "target_yield_pct",
    isin_col: str = "isin",
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> pd.DataFrame:
    """Paired bootstrap of ``MAE(model) - MAE(base)`` in bps, per bucket and overall.

    Only rows where both predictions and the target are finite are used (the pairing needs
    both). Buckets with no such row (for example never-traded bonds against B1) are listed
    with ``n = 0``.
    """
    err_m = np.abs(yield_errors_bps(frame[y_true_col], frame[model_col]))
    err_b = np.abs(yield_errors_bps(frame[y_true_col], frame[base_col]))
    diff = np.asarray(err_m - err_b, dtype=float)
    isins = frame[isin_col].astype(str).to_numpy()
    bucket = frame[bucket_col].astype(str).to_numpy()
    rows: list[dict[str, object]] = []
    for label in (*buckets, "ALL"):
        mask = np.isfinite(diff) if label == "ALL" else np.isfinite(diff) & (bucket == label)
        row_ci = paired_bootstrap(diff[mask], n_boot=n_boot, seed=seed)
        clu_ci = cluster_bootstrap(diff[mask], isins[mask], n_boot=n_boot, seed=seed)
        rows.append(
            {
                "staleness_bucket": label,
                "n": row_ci.n,
                "n_isins": len(set(isins[mask])),
                f"mae_bps_{model_name}": float(np.mean(err_m[mask])) if mask.any() else np.nan,
                f"mae_bps_{base_name}": float(np.mean(err_b[mask])) if mask.any() else np.nan,
                "diff_bps": row_ci.diff,
                "ci95_lo": row_ci.lower,
                "ci95_hi": row_ci.upper,
                "verdict": _verdict(row_ci, model_name, base_name) if row_ci.n else "n/a",
                "cluster_ci95_lo": clu_ci.lower,
                "cluster_ci95_hi": clu_ci.upper,
                "cluster_verdict": _verdict(clu_ci, model_name, base_name) if clu_ci.n else "n/a",
            }
        )
    return pd.DataFrame(rows)
