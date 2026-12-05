r"""Static bond attributes as of the valuation date.

* ``residual_tenor_years``: :math:`\max(0,(M-t)/365)`.
* ``coupon_pct``: annual coupon in percent.
* ``coupon_minus_peer_median_pct``: coupon minus the median coupon of other bonds in the same
  sector x tenor bucket (static peer set; no yields, so no look-ahead beyond ``as_of``'s
  tenor).
* ``issue_size_cr``: issue size in rupees crore (NaN if unknown).
* ``issuer_key``, ``sector``, ``is_listed`` (1 / 0 / NaN if listing unknown).
* ``years_since_issue``: :math:`\max(0,(t - I)/365)` when ``issue_date`` is known.
* ``segment``, ``yield_tier``: venue and A/B trust tier (see panel).
"""

from __future__ import annotations

import pandas as pd

from yubi_valuation.features.asof import require_as_of
from yubi_valuation.features.sector import sector_series
from yubi_valuation.features.tenor import residual_tenor_years, tenor_bucket


def static_features(
    isins: pd.Series,
    master: pd.DataFrame,
    as_of: pd.Timestamp | str,
) -> pd.DataFrame:
    """Static features for each ISIN of ``isins`` as of ``as_of``."""
    t = require_as_of(as_of)
    info = master.set_index("isin")
    out = pd.DataFrame(index=isins.index)
    out["isin"] = isins.to_numpy()
    mat = isins.map(info["maturity_date"])
    tenor = residual_tenor_years(mat, t)
    out["residual_tenor_years"] = tenor
    out["tenor_bucket"] = tenor_bucket(tenor)
    out["coupon_pct"] = isins.map(info["coupon_pct"]).astype(float)
    out["issue_size_cr"] = isins.map(info["issue_size_cr"]).astype(float)
    out["issuer_key"] = isins.map(info["issuer_key"]).astype("string")
    issuer_name = isins.map(info["issuer"])
    out["sector"] = sector_series(issuer_name).to_numpy()
    listing = isins.map(info["listing_status"])
    out["is_listed"] = listing.map({"listed": 1, "unlisted": 0}).astype("Float64")
    issue = pd.to_datetime(isins.map(info["issue_date"]))
    years = (t - issue).dt.days / 365.0
    out["years_since_issue"] = years.clip(lower=0).to_numpy(dtype=float)

    # Peer-median coupon in sector x tenor, excluding self.
    peers = master[["isin", "coupon_pct", "issuer", "maturity_date"]].copy()
    peers["sector"] = sector_series(peers["issuer"])
    peers["tenor_bucket"] = tenor_bucket(residual_tenor_years(peers["maturity_date"], t))
    peers["coupon_pct"] = peers["coupon_pct"].astype(float)
    # Group median including self, then leave-one-out: (n*med - own) / (n-1).
    peers["bucket"] = peers["sector"].astype(str) + "|" + peers["tenor_bucket"].astype(str)
    stats = peers.groupby("bucket")["coupon_pct"].agg(["median", "count", "sum"])
    key = out["sector"].astype(str) + "|" + out["tenor_bucket"].astype(str)
    med = key.map(stats["median"])
    cnt = key.map(stats["count"])
    total = key.map(stats["sum"])
    own = out["coupon_pct"]
    leave = (total - own) / (cnt - 1)
    out["coupon_minus_peer_median_pct"] = own - leave.where(cnt > 1, med)
    return out
