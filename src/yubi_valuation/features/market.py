r"""Daily market backdrop and the same-tenor high-grade curve.

**In-sample AAA/AA curve.** For each calendar day :math:`d` and tenor bucket :math:`k`,

.. math::
    c_{d,k} = \operatorname{median}_{i \in L_{d,k}}^{\text{VW}}\, y_{i,d}

where :math:`L_{d,k}` is the set of OTC prints that day of bonds rated AAA or AA
(``rating_notch >= 16``), with a reported yield, not a yield outlier, and residual tenor in
bucket :math:`k`. The volume weight is ``num_trades``. Empty cells are filled by the day's
cross-bucket median, then by the previous day's curve (no future days).

**Market factor.** The day's liquid high-grade yield:

.. math:: m_d = \operatorname{median}_{i \in L_d}^{\text{VW}}\, y_{i,d}

with 1-day and 5-day changes :math:`m_d - m_{d-1}`, :math:`m_d - m_{d-5}` over the trading
calendar of the loaded window.

**G-sec (optional).** If ``data/external/gsec.csv`` (or a path passed in) exists with columns
``date, tenor_years, yield_pct``, the benchmark is the G-sec yield at the bond's residual
tenor (linearly interpolated in tenor on that date) and ``spread_to_benchmark_bps`` is to it.
Otherwise the benchmark is the in-sample AAA/AA curve and the documentation / ``benchmark_source``
column say so.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from yubi_valuation.features.asof import history_before, require_as_of
from yubi_valuation.features.tenor import residual_tenor_years, tenor_bucket

HIGH_GRADE_MIN_NOTCH = 16  # AA and above (AA=16, AA+=17, AAA=18)
DEFAULT_GSEC_PATH = Path("data/external/gsec.csv")
BENCHMARK_GSEC = "gsec"
BENCHMARK_AAA_CURVE = "in_sample_aaa_curve"


def _vw_median(yields: pd.Series, weights: pd.Series) -> float:
    """Volume-weighted median: the smallest value whose cumulative weight reaches half."""
    if yields.empty:
        return float("nan")
    order = yields.argsort()
    y = yields.iloc[order].to_numpy(dtype=float)
    w = weights.iloc[order].to_numpy(dtype=float)
    total = w.sum()
    if total <= 0 or not np.isfinite(total):
        return float(np.median(y))
    cum = np.cumsum(w)
    return float(y[cum >= 0.5 * total][0])


def _prepare_otc(trades: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """OTC rows with a reported yield, joined to rating and maturity."""
    otc = trades[(trades["segment"] == "otc") & trades["yield_is_reported"].astype(bool)].copy()
    info = master[["isin", "rating_notch", "maturity_date", "is_supported"]]
    out = otc.merge(info, on="isin", how="left")
    out["trade_date"] = pd.to_datetime(out["trade_date"])
    out["maturity_date"] = pd.to_datetime(out["maturity_date"])
    out["yield_pct"] = out["yield"].astype(float)
    out["num_trades"] = out["num_trades"].astype(float)
    out = out[~out["is_yield_outlier"].astype(bool)]
    return out


def daily_high_grade_curve(
    trades: pd.DataFrame, master: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    """Per-day tenor-bucket curve and the market factor series.

    Returns:
        ``(curve, factor)`` where ``curve`` has index ``(trade_date, tenor_bucket)`` and
        column ``yield_pct``, and ``factor`` is indexed by ``trade_date``.
    """
    rows = _prepare_otc(trades, master)
    high = rows[rows["rating_notch"].fillna(0).astype(float) >= HIGH_GRADE_MIN_NOTCH]
    if high.empty:
        # Fall back to all supported OTC yields so a rating-sparse sample still has a curve.
        high = rows[rows["is_supported"].fillna(False).astype(bool)]
    records: list[dict[str, object]] = []
    factors: dict[pd.Timestamp, float] = {}
    for day, part in high.groupby("trade_date", sort=True):
        tenor = residual_tenor_years(part["maturity_date"], day)
        buckets = tenor_bucket(tenor)
        part = part.assign(tenor_bucket=buckets)
        factors[pd.Timestamp(day)] = _vw_median(part["yield_pct"], part["num_trades"])
        for bucket, group in part.groupby("tenor_bucket"):
            records.append(
                {
                    "trade_date": pd.Timestamp(day),
                    "tenor_bucket": str(bucket),
                    "yield_pct": _vw_median(group["yield_pct"], group["num_trades"]),
                }
            )
    curve = pd.DataFrame(records)
    if curve.empty:
        curve = pd.DataFrame(columns=["trade_date", "tenor_bucket", "yield_pct"])
        return curve.set_index(["trade_date", "tenor_bucket"]), pd.Series(dtype=float)
    curve = curve.set_index(["trade_date", "tenor_bucket"]).sort_index()
    # Fill empty buckets within a day by that day's factor, then forward-fill across days.
    dates = sorted(curve.index.get_level_values(0).unique())
    bucket_names: list[str] = list(
        dict.fromkeys([*tenor_bucket(np.array([0.5, 2.0, 4.0, 7.0, 12.0])), "unknown"])
    )
    filled = []
    prev: dict[str, float] = {}
    for day in dates:
        day_map = {}
        for bucket in bucket_names:
            key = (day, bucket)
            if key in curve.index and np.isfinite(curve.loc[key, "yield_pct"]):
                day_map[bucket] = float(curve.loc[key, "yield_pct"])
            elif np.isfinite(factors.get(day, np.nan)):
                day_map[bucket] = float(factors[day])
            elif bucket in prev:
                day_map[bucket] = prev[bucket]
        for bucket, value in day_map.items():
            filled.append({"trade_date": day, "tenor_bucket": bucket, "yield_pct": value})
        prev = day_map
    out = pd.DataFrame(filled).set_index(["trade_date", "tenor_bucket"]).sort_index()
    return out, pd.Series(factors).sort_index()


def load_gsec(path: Path | None = None) -> pd.DataFrame | None:
    """Load a G-sec file if present; columns ``date, tenor_years, yield_pct``. Else ``None``."""
    target = path if path is not None else DEFAULT_GSEC_PATH
    if not target.is_file():
        return None
    frame = pd.read_csv(target)
    need = {"date", "tenor_years", "yield_pct"}
    missing = need - set(frame.columns)
    if missing:
        raise ValueError(f"{target}: missing columns {sorted(missing)}")
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    return frame.sort_values(["date", "tenor_years"], kind="stable").reset_index(drop=True)


def _gsec_at(gsec: pd.DataFrame, as_of: pd.Timestamp, tenor: float) -> float:
    """G-sec yield at ``tenor`` on the latest date strictly before ``as_of`` (interpolated)."""
    past = gsec[gsec["date"] < as_of]
    if past.empty or not np.isfinite(tenor):
        return float("nan")
    day = past[past["date"] == past["date"].max()]
    xs = day["tenor_years"].to_numpy(dtype=float)
    ys = day["yield_pct"].to_numpy(dtype=float)
    if xs.size == 1:
        return float(ys[0])
    return float(np.interp(tenor, xs, ys))


def curve_yield_for(
    curve: pd.DataFrame,
    as_of: pd.Timestamp | str,
    tenor_buckets: pd.Series,
) -> pd.Series:
    """Same-tenor curve yield as of the last day strictly before ``as_of``."""
    t = require_as_of(as_of)
    if curve.empty:
        return pd.Series(np.nan, index=tenor_buckets.index, dtype=float)
    past_dates = curve.index.get_level_values(0).unique()
    past_dates = past_dates[past_dates < t]
    if len(past_dates) == 0:
        return pd.Series(np.nan, index=tenor_buckets.index, dtype=float)
    day = past_dates.max()
    day_curve = curve.xs(day, level=0)["yield_pct"]
    return tenor_buckets.map(day_curve).astype(float)


def market_features(
    isins: pd.Series,
    master: pd.DataFrame,
    curve: pd.DataFrame,
    factor: pd.Series,
    as_of: pd.Timestamp | str,
    *,
    gsec: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Market backdrop features for each ISIN of ``isins``, as of ``as_of``.

    Columns: ``market_factor_pct``, ``market_factor_chg_1d_bps``, ``market_factor_chg_5d_bps``,
    ``benchmark_yield_pct``, ``spread_to_benchmark_bps``, ``benchmark_source``.
    """
    t = require_as_of(as_of)
    past = factor[factor.index < t]
    out = pd.DataFrame(index=isins.index)
    if past.empty:
        out["market_factor_pct"] = np.nan
        out["market_factor_chg_1d_bps"] = np.nan
        out["market_factor_chg_5d_bps"] = np.nan
    else:
        level = float(past.iloc[-1])
        out["market_factor_pct"] = level
        out["market_factor_chg_1d_bps"] = (
            (level - float(past.iloc[-2])) * 100.0 if len(past) >= 2 else np.nan
        )
        out["market_factor_chg_5d_bps"] = (
            (level - float(past.iloc[-6])) * 100.0 if len(past) >= 6 else np.nan
        )

    info = master.set_index("isin")
    mat = isins.map(info["maturity_date"])
    tenor = residual_tenor_years(mat, t)
    buckets = pd.Series(tenor_bucket(tenor), index=isins.index)
    aaa = curve_yield_for(curve, t, buckets)

    if gsec is not None:
        bench = np.array([_gsec_at(gsec, t, float(x)) for x in tenor], dtype=float)
        source = BENCHMARK_GSEC
        # Fall back per-row to the AAA curve when the G-sec file has no past date.
        use_aaa = ~np.isfinite(bench)
        bench = np.where(use_aaa, aaa.to_numpy(), bench)
        sources = np.where(use_aaa, BENCHMARK_AAA_CURVE, BENCHMARK_GSEC)
    else:
        bench = aaa.to_numpy(dtype=float)
        source = BENCHMARK_AAA_CURVE
        sources = np.full(len(isins), source, dtype=object)

    out["benchmark_yield_pct"] = bench
    # Spread needs the bond's own last yield; filled later by panel from history features.
    # Here we only store the benchmark; panel computes spread_to_benchmark_bps.
    out["benchmark_source"] = sources
    out["tenor_bucket"] = buckets.to_numpy()
    out["residual_tenor_years"] = tenor
    return out


def market_curve_history(
    trades: pd.DataFrame, master: pd.DataFrame, as_of: pd.Timestamp | str
) -> tuple[pd.DataFrame, pd.Series]:
    """Curve and factor built from trades strictly before ``as_of`` (as-of safe rebuild)."""
    t = require_as_of(as_of)
    past = history_before(trades, t)
    return daily_high_grade_curve(past, master)
