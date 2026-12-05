r"""Yield and price metrics for the walk-forward harness.

Yields in the panel are **percent** (``9.25`` = 9.25 % p.a.). Errors in basis points:

.. math:: e^{\text{bps}}_i = 100\,(\hat y_i - y_i)

so 0.01 percentage points = 1 bp. MAE / RMSE are the mean absolute and root-mean-square
of :math:`e^{\text{bps}}`.

Price metrics convert each yield to a clean price per 100 face with the library default
convention (:func:`yubi_valuation.pricing.price_from_yield_batch`):

.. math::
    \text{MAE}_\text{price} = \tfrac1n\sum |\hat P_i - P_i|,\qquad
    \text{MAPE}_\text{price} = \tfrac1n\sum \frac{|\hat P_i - P_i|}{|P_i|}

Rows with a missing prediction, missing target, or a price that cannot be formed (e.g.
matured bond) are counted in ``n_missing`` and excluded from the averages.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt
import pandas as pd

from yubi_valuation.pricing import DEFAULT_DAY_COUNT, price_from_yield_batch

PCT_TO_BPS = 100.0
LIQUIDITY_EDGES = (1.0 / 3.0, 2.0 / 3.0)
LIQUIDITY_LABELS = ("low", "mid", "high")


def yield_errors_bps(
    y_true_pct: npt.NDArray[np.floating] | pd.Series,
    y_pred_pct: npt.NDArray[np.floating] | pd.Series,
) -> npt.NDArray[np.float64]:
    """Signed yield error in bps from percent quotes."""
    return np.asarray(
        (np.asarray(y_pred_pct, dtype=float) - np.asarray(y_true_pct, dtype=float)) * PCT_TO_BPS,
        dtype=np.float64,
    )


def summarise_yield_errors(err_bps: npt.NDArray[np.floating]) -> dict[str, float]:
    """MAE and RMSE in bps; empty input → NaN metrics."""
    err = np.asarray(err_bps, dtype=float)
    err = err[np.isfinite(err)]
    if err.size == 0:
        return {"n": 0.0, "mae_bps": np.nan, "rmse_bps": np.nan}
    return {
        "n": float(err.size),
        "mae_bps": float(np.mean(np.abs(err))),
        "rmse_bps": float(np.sqrt(np.mean(err**2))),
    }


def liquidity_bucket(score: pd.Series) -> pd.Series:
    """Map ``liquidity_score`` in [0, 1] to low / mid / high."""
    s = score.astype(float)
    out = pd.Series(LIQUIDITY_LABELS[2], index=s.index, dtype="string")
    out[s < LIQUIDITY_EDGES[0]] = LIQUIDITY_LABELS[0]
    out[(s >= LIQUIDITY_EDGES[0]) & (s < LIQUIDITY_EDGES[1])] = LIQUIDITY_LABELS[1]
    out[s.isna()] = "unknown"
    return out


def rating_band(notch: pd.Series) -> pd.Series:
    """Coarse rating band from an effective notch series."""

    def band(n: float) -> str:
        if not np.isfinite(n):
            return "NR"
        n_i = int(n)
        if n_i >= 16:
            return "AA_plus"
        if n_i >= 12:
            return "A"
        if n_i >= 9:
            return "BBB"
        return "sub_BBB"

    return notch.astype(float).map(band).astype("string")


def prices_from_yields(
    frame: pd.DataFrame,
    yield_pct: pd.Series,
    master: pd.DataFrame,
) -> npt.NDArray[np.float64]:
    """Clean price per 100 face for each row; NaN where the yield or schedule is unusable."""
    info = master.set_index("isin")
    maturity = frame["isin"].map(info["maturity_date"])
    coupon = frame["coupon_pct"].astype(float) / 100.0
    freq = frame["coupon_frequency"].fillna(1).astype(int)
    settle = pd.to_datetime(frame["valuation_date"])
    y = yield_pct.astype(float) / 100.0
    out = np.full(len(frame), np.nan)
    mat = pd.to_datetime(maturity)
    ok = (
        y.notna()
        & mat.notna()
        & coupon.notna()
        & settle.notna()
        & (mat > settle)
        & np.isfinite(y.to_numpy(dtype=float))
        & (y.to_numpy(dtype=float) > -0.99)
    )
    if not ok.any():
        return out
    prices = price_from_yield_batch(
        mat[ok].to_numpy(dtype="datetime64[D]"),
        settle[ok].to_numpy(dtype="datetime64[D]"),
        coupon[ok].to_numpy(dtype=float),
        y[ok].to_numpy(dtype=float),
        freq[ok].to_numpy(dtype=int),
        day_count=DEFAULT_DAY_COUNT,
    )
    out[ok.to_numpy()] = np.asarray(prices, dtype=float)
    return out


def summarise_price_errors(
    p_true: npt.NDArray[np.floating], p_pred: npt.NDArray[np.floating]
) -> dict[str, float]:
    """MAE (rupees per 100) and MAPE of price."""
    a = np.asarray(p_true, dtype=float)
    b = np.asarray(p_pred, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 1e-12)
    if not mask.any():
        return {"n_price": 0.0, "mae_price": np.nan, "mape_price": np.nan}
    diff = np.abs(b[mask] - a[mask])
    return {
        "n_price": float(mask.sum()),
        "mae_price": float(np.mean(diff)),
        "mape_price": float(np.mean(diff / np.abs(a[mask]))),
    }


def score_predictions(
    frame: pd.DataFrame,
    y_pred_pct: pd.Series,
    master: pd.DataFrame,
    *,
    slice_cols: Iterable[str] = (),
) -> pd.DataFrame:
    """Metrics overall and optionally per slice column.

    ``frame`` must carry ``target_yield_pct``, ``isin``, ``valuation_date``,
    ``coupon_pct``, ``coupon_frequency``, and any requested slice columns.
    """
    if frame.empty:
        return pd.DataFrame(
            [
                {
                    "slice": "ALL",
                    "slice_value": "ALL",
                    "n_rows": 0.0,
                    "n_missing_pred": 0.0,
                    "n": 0.0,
                    "mae_bps": np.nan,
                    "rmse_bps": np.nan,
                    "n_price": 0.0,
                    "mae_price": np.nan,
                    "mape_price": np.nan,
                }
            ]
        )

    pred = y_pred_pct.reindex(frame.index).astype(float)
    true = frame["target_yield_pct"].astype(float)
    has = true.notna() & pred.notna()
    scored = frame.loc[has].copy()
    pred_s = pred.loc[scored.index]
    err = (
        yield_errors_bps(scored["target_yield_pct"], pred_s)
        if len(scored)
        else np.array([], dtype=float)
    )
    p_true = (
        prices_from_yields(scored, scored["target_yield_pct"], master)
        if len(scored)
        else np.array([], dtype=float)
    )
    p_pred = (
        prices_from_yields(scored, pred_s, master) if len(scored) else np.array([], dtype=float)
    )

    rows: list[dict[str, object]] = []

    def add(slice_name: str, slice_value: str, member: pd.Series) -> None:
        # ``member`` is a boolean series over ``frame.index``.
        n_rows = float(member.sum())
        scored_member = (
            member.loc[scored.index].to_numpy(dtype=bool) if len(scored) else np.array([])
        )
        y = summarise_yield_errors(err[scored_member] if len(err) else err)
        p = summarise_price_errors(
            p_true[scored_member] if len(p_true) else p_true,
            p_pred[scored_member] if len(p_pred) else p_pred,
        )
        rows.append(
            {
                "slice": slice_name,
                "slice_value": slice_value,
                "n_rows": n_rows,
                "n_missing_pred": float(n_rows - y["n"]),
                **y,
                **p,
            }
        )

    add("ALL", "ALL", pd.Series(True, index=frame.index))
    for col in slice_cols:
        if col not in frame.columns:
            continue
        for value, part in frame.groupby(col, dropna=False):
            member = frame.index.to_series().isin(part.index)
            add(col, str(value), member)
    return pd.DataFrame(rows)
