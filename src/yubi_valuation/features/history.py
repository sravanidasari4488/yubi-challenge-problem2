r"""Own-bond trading history, strictly before ``as_of``.

Let :math:`H_b(t) = \{d : d < t\}` be the bond's past trading days (any segment). Then:

* ``last_yield_pct``: yield of the most recent OTC print with a reported yield in
  :math:`H_b(t)` (NaN if none).
* ``days_since_last_trade``: :math:`t - d^\star` in calendar days, where :math:`d^\star` is
  the latest day in :math:`H_b(t)`; NaN and ``never_traded = 1`` when :math:`H_b` is empty.
* ``n_trades_5d``, ``n_trades_10d``, ``n_trades_20d``: sum of ``num_trades`` over past
  prints whose trade date falls in the last 5 / 10 / 20 *trading days of the window*
  strictly before :math:`t`.
* ``last_trade_size``: ``face_value_traded`` of the most recent print.
* ``own_yield_vol_bps``: sample standard deviation of past reported OTC yields, in bps
  (:math:`100 \cdot \operatorname{std}(y)`); NaN with fewer than 2 prints.
* ``days_since_last_yield``: calendar days since the print that ``last_yield_pct`` comes
  from. It can exceed ``days_since_last_trade`` when the latest print was on the capital
  market segment, which reports no yield. NaN if the bond has no past reported yield.
* ``prior_trade_count``: sum of ``num_trades`` over every print in :math:`H_b(t)`; 0 if
  never traded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from yubi_valuation.features.asof import history_before, require_as_of

WINDOWS = (5, 10, 20)


def _trading_days(dates: pd.Series) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(pd.to_datetime(dates).unique()))


def own_history_features(
    isins: pd.Series,
    trades: pd.DataFrame,
    as_of: pd.Timestamp | str,
) -> pd.DataFrame:
    """Own-history features for each ISIN of ``isins`` as of ``as_of``."""
    t = require_as_of(as_of)
    past = history_before(trades, t)
    out = pd.DataFrame(index=isins.index)
    out["isin"] = isins.to_numpy()

    if past.empty:
        out["last_yield_pct"] = np.nan
        out["days_since_last_trade"] = np.nan
        out["never_traded"] = np.int8(1)
        out["last_trade_size"] = np.nan
        out["own_yield_vol_bps"] = np.nan
        out["days_since_last_yield"] = np.nan
        out["prior_trade_count"] = 0.0
        for w in WINDOWS:
            out[f"n_trades_{w}d"] = 0.0
        return out.drop(columns=["isin"])

    past = past.copy()
    past["trade_date"] = pd.to_datetime(past["trade_date"])
    calendar = _trading_days(past["trade_date"])
    # Trading-day windows: the last w sessions before t that appear in the loaded data.
    prior = calendar[calendar < t]
    window_start = {
        w: (prior[-w] if len(prior) >= w else prior[0] if len(prior) else t) for w in WINDOWS
    }

    # Last trade (any segment).
    last_idx = past.groupby("isin")["trade_date"].idxmax()
    last = past.loc[last_idx.values]
    last_by = last.set_index("isin")
    out["days_since_last_trade"] = isins.map(
        (t - last_by["trade_date"]).dt.days.astype(float)
    ).to_numpy()
    out["last_trade_size"] = isins.map(last_by["face_value_traded"].astype(float)).to_numpy()
    out["never_traded"] = isins.map(lambda i: 0 if i in last_by.index else 1).astype(np.int8)

    # Last reported OTC yield.
    otc = past[(past["segment"] == "otc") & past["yield_is_reported"].astype(bool)]
    if otc.empty:
        out["last_yield_pct"] = np.nan
        out["own_yield_vol_bps"] = np.nan
        out["days_since_last_yield"] = np.nan
    else:
        last_y_idx = otc.groupby("isin")["trade_date"].idxmax()
        last_y = otc.loc[last_y_idx.values].set_index("isin")
        out["last_yield_pct"] = isins.map(last_y["yield"].astype(float)).to_numpy()
        out["days_since_last_yield"] = isins.map(
            (t - last_y["trade_date"]).dt.days.astype(float)
        ).to_numpy(dtype=float)
        vol = otc.groupby("isin")["yield"].std() * 100.0  # percent → bps
        counts = otc.groupby("isin")["yield"].size()
        vol = vol.where(counts >= 2)
        out["own_yield_vol_bps"] = isins.map(vol).to_numpy(dtype=float)

    for w in WINDOWS:
        start = window_start[w]
        recent = past[past["trade_date"] >= start]
        counts = recent.groupby("isin")["num_trades"].sum()
        out[f"n_trades_{w}d"] = isins.map(counts).fillna(0.0).to_numpy(dtype=float)

    totals = past.groupby("isin")["num_trades"].sum()
    out["prior_trade_count"] = isins.map(totals).fillna(0.0).to_numpy(dtype=float)

    # Bonds never seen: days_since / size stay NaN; never_traded already 1.
    missing = out["never_traded"] == 1
    out.loc[missing, "days_since_last_trade"] = np.nan
    out.loc[missing, "last_trade_size"] = np.nan
    return out.drop(columns=["isin"])
