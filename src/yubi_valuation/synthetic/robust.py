"""Train-time robustness helpers for synthetic stress (adversarial contamination).

Winsorises observed print targets inside peer buckets and floors the conformal scale
with a robust MAD estimate. Used only on the synthetic stress fit path — not on the
real-data point model or conformal method.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PEER_KEYS = ("rating_band", "tenor_bucket")
DEFAULT_MAD_K = 3.0
DEFAULT_HARD_CAP_PCT = 2.0  # ±200 bps from peer median
DEFAULT_MAD_FLOOR_BPS = 5.0


def winsorise_targets_by_peer(
    frame: pd.DataFrame,
    *,
    target_col: str = "target_yield_pct",
    mad_k: float = DEFAULT_MAD_K,
    hard_cap_pct: float = DEFAULT_HARD_CAP_PCT,
    fold_col: str = "fold",
    train_folds: tuple[str, ...] = ("train", "calibration"),
) -> pd.DataFrame:
    """Clip ``target_col`` on train/cal rows to a robust peer band (rating x tenor).

    For each peer bucket, clip to ``median ± min(mad_k * 1.4826 * MAD, hard_cap_pct)``.
    TEST rows are left untouched. Sparse buckets fall back to the global train/cal band.
    """
    if target_col not in frame.columns:
        raise ValueError(f"missing target column {target_col!r}")
    out = frame.copy()
    if fold_col in out.columns:
        mask = out[fold_col].isin(train_folds)
    else:
        mask = pd.Series(True, index=out.index)
    work = out.loc[mask, target_col].astype(float)
    finite = work[np.isfinite(work)]
    if finite.empty:
        return out

    def _band(vals: pd.Series) -> tuple[float, float]:
        ok = vals[np.isfinite(vals)]
        med = float(np.nanmedian(ok.to_numpy(dtype=float)))
        mad = float(np.nanmedian(np.abs(ok.to_numpy(dtype=float) - med)))
        half = min(mad_k * 1.4826 * mad if np.isfinite(mad) else hard_cap_pct, hard_cap_pct)
        half = max(half, 0.25)  # at least ±25 bps of room
        return med - half, med + half

    g_lo, g_hi = _band(finite)
    keys = [k for k in PEER_KEYS if k in out.columns]
    if not keys:
        out.loc[mask, target_col] = work.clip(lower=g_lo, upper=g_hi)
        return out

    clipped = work.copy()
    for _, idx in out.loc[mask].groupby(keys, dropna=False).groups.items():
        idx = list(idx)
        vals = work.loc[idx]
        ok = vals[np.isfinite(vals)]
        lo, hi = _band(ok) if len(ok) >= 5 else (g_lo, g_hi)
        clipped.loc[idx] = vals.clip(lower=lo, upper=hi)
    out.loc[mask, target_col] = clipped
    return out


def robust_sigma_floor_pct(
    frame: pd.DataFrame,
    *,
    target_col: str = "target_yield_pct",
    peer_median_col: str | None = None,
    mad_floor_bps: float = DEFAULT_MAD_FLOOR_BPS,
) -> float:
    """MAD-based floor for ``sigma`` in yield percent (never below ``mad_floor_bps``).

    Uses absolute deviation of the target from a peer median when available, else from
    the global median of the target.
    """
    y = frame[target_col].astype(float)
    if peer_median_col and peer_median_col in frame.columns:
        centre = frame[peer_median_col].astype(float)
        dev = (y - centre).abs()
    else:
        med = float(np.nanmedian(y.to_numpy(dtype=float)))
        dev = (y - med).abs()
    mad = float(np.nanmedian(dev.to_numpy(dtype=float)))
    # Normal consistency constant for Gaussian MAD → sigma.
    sigma = 1.4826 * mad if np.isfinite(mad) else mad_floor_bps / 100.0
    return max(sigma, mad_floor_bps / 100.0)


def apply_sigma_floor(sigma: pd.Series, floor_pct: float) -> pd.Series:
    """Elementwise ``max(sigma, floor_pct)`` with NaNs preserved."""
    out = sigma.astype(float).copy()
    ok = np.isfinite(out.to_numpy(dtype=float))
    out.loc[ok] = np.maximum(out.loc[ok].to_numpy(dtype=float), float(floor_pct))
    return out
