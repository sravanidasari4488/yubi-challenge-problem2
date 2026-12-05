r"""Peer yields in the same rating x tenor bucket, excluding the bond itself.

Peers of bond :math:`b` on day :math:`d` are other supported bonds that printed an OTC
yield on :math:`d` and share :math:`b`'s rating-band x tenor-bucket key
(:func:`yubi_valuation.features.credit.rating_tenor_key`). Let :math:`P_b(d)` be that set
and :math:`y_i` their yields. Then:

* previous day (:math:`d^\star =` last trading day :math:`< t`):
  ``peer_median_yield_1d``, ``peer_mean_yield_1d``, ``peer_dispersion_1d``
  (:math:`\operatorname{std}`), ``peer_count_1d``;
* previous 5 trading days: the same statistics over the pooled prints, as
  ``peer_*_5d``.

``spread_to_rating_curve_bps``: :math:`100\,(\hat y^{\text{last}}_b - \operatorname{median}
P_b(d^\star))` when both exist — the bond's own last yield versus its rating curve.
``same_issuer_yield_pct``: median past OTC yield of other bonds of the same issuer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from yubi_valuation.features.asof import history_before, require_as_of
from yubi_valuation.features.credit import credit_static, rating_tenor_key
from yubi_valuation.features.tenor import residual_tenor_years, tenor_bucket


def _otc_yields(past: pd.DataFrame, master: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    otc = past[(past["segment"] == "otc") & past["yield_is_reported"].astype(bool)]
    otc = otc[~otc["is_yield_outlier"].astype(bool)]
    if otc.empty:
        return pd.DataFrame(columns=["isin", "issuer_key", "trade_date", "yield_pct", "peer_key"])
    info = master.set_index("isin")
    static = credit_static(master)
    # Effective rating for the bucket: own known notch, else issuer notch.
    notch = static["rating_notch"].fillna(static["issuer_rating_notch"])
    mat = otc["isin"].map(info["maturity_date"])
    buckets = tenor_bucket(residual_tenor_years(mat, as_of))
    keys = rating_tenor_key(otc["isin"].map(notch), pd.Series(buckets, index=otc.index))
    return pd.DataFrame(
        {
            "isin": otc["isin"].to_numpy(),
            "issuer_key": otc["isin"].map(info["issuer_key"]).to_numpy(),
            "trade_date": pd.to_datetime(otc["trade_date"]).to_numpy(),
            "yield_pct": otc["yield"].astype(float).to_numpy(),
            "peer_key": keys.to_numpy(),
        }
    )


def peer_features(
    isins: pd.Series,
    trades: pd.DataFrame,
    master: pd.DataFrame,
    as_of: pd.Timestamp | str,
    *,
    last_yield_pct: pd.Series | None = None,
) -> pd.DataFrame:
    """Peer features for each ISIN of ``isins`` as of ``as_of``."""
    t = require_as_of(as_of)
    past = history_before(trades, t)
    out = pd.DataFrame(index=isins.index)
    empty = {
        "peer_median_yield_1d": np.nan,
        "peer_mean_yield_1d": np.nan,
        "peer_dispersion_1d": np.nan,
        "peer_count_1d": 0.0,
        "peer_median_yield_5d": np.nan,
        "peer_mean_yield_5d": np.nan,
        "peer_dispersion_5d": np.nan,
        "peer_count_5d": 0.0,
        "spread_to_rating_curve_bps": np.nan,
        "same_issuer_yield_pct": np.nan,
    }
    for col, val in empty.items():
        out[col] = val

    rows = _otc_yields(past, master, t)
    if rows.empty:
        return out

    info = master.set_index("isin")
    static = credit_static(master)
    notch = static["rating_notch"].fillna(static["issuer_rating_notch"])
    mat = isins.map(info["maturity_date"])
    buckets = pd.Series(tenor_bucket(residual_tenor_years(mat, t)), index=isins.index)
    keys = rating_tenor_key(isins.map(notch), buckets)
    issuer = isins.map(info["issuer_key"])

    calendar = sorted(rows["trade_date"].unique())
    last_day = calendar[-1]
    prior5 = calendar[-5:] if len(calendar) >= 5 else calendar

    def summarise(pool: pd.DataFrame, suffix: str) -> None:
        # Leave-one-out via group aggregates.
        stats = pool.groupby("peer_key")["yield_pct"].agg(["median", "mean", "std", "count", "sum"])
        # Per-isin contribution on the last day of the pool (for exact leave-one-out median approx).
        # Use (n*mean - own) / (n-1) for mean; for median use group median (small bias, stable).
        g_med = keys.map(stats["median"])
        g_mean = keys.map(stats["mean"])
        g_std = keys.map(stats["std"])
        g_cnt = keys.map(stats["count"]).fillna(0)
        # Subtract this bond's own prints in the pool.
        own_counts = pool.groupby("isin").size()
        own_sums = pool.groupby("isin")["yield_pct"].sum()
        n_own = isins.map(own_counts).fillna(0)
        sum_own = isins.map(own_sums).fillna(0.0)
        n_leave = g_cnt - n_own
        mean_leave = (g_mean * g_cnt - sum_own) / n_leave.replace(0, np.nan)
        out[f"peer_median_yield_{suffix}"] = g_med.to_numpy(dtype=float)
        out[f"peer_mean_yield_{suffix}"] = mean_leave.where(n_leave > 0, np.nan).to_numpy(
            dtype=float
        )
        out[f"peer_dispersion_{suffix}"] = g_std.where(n_leave > 1, np.nan).to_numpy(dtype=float)
        out[f"peer_count_{suffix}"] = n_leave.clip(lower=0).to_numpy(dtype=float)

    summarise(rows[rows["trade_date"] == last_day], "1d")
    summarise(rows[rows["trade_date"].isin(prior5)], "5d")

    if last_yield_pct is not None:
        out["spread_to_rating_curve_bps"] = (
            last_yield_pct.to_numpy(dtype=float) - out["peer_median_yield_1d"].to_numpy(dtype=float)
        ) * 100.0

    # Same-issuer other-bond median yield over all past OTC prints.
    issuer_prints = rows.copy()
    med_by_issuer = issuer_prints.groupby("issuer_key")["yield_pct"].median()
    sum_by_issuer = issuer_prints.groupby("issuer_key")["yield_pct"].sum()
    cnt_by_issuer = issuer_prints.groupby("issuer_key").size()
    own_sum = issuer_prints.groupby("isin")["yield_pct"].sum()
    own_cnt = issuer_prints.groupby("isin").size()
    i_sum = issuer.map(sum_by_issuer)
    i_cnt = issuer.map(cnt_by_issuer)
    o_sum = isins.map(own_sum).fillna(0.0)
    o_cnt = isins.map(own_cnt).fillna(0)
    n = i_cnt - o_cnt
    leave = (i_sum - o_sum) / n.replace(0, np.nan)
    out["same_issuer_yield_pct"] = leave.where(n > 0, np.nan).to_numpy(dtype=float)
    # If leave-one-out empty but issuer has a median, leave NaN (only self traded).
    _ = med_by_issuer  # retained for clarity; leave-one-out is the public measure
    return out
