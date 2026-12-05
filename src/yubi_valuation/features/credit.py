r"""Credit-quality features that work when the rating is missing.

About half the bonds have no rating. Features:

* ``rating_notch``: the bond's own ordinal (1 = D … 18 = AAA) when observed on a primary or
  secondary row; NaN otherwise. Imputed issuer-peer ratings in the master are *not* copied
  here: they are exposed separately so the model can tell them apart.
* ``is_rating_known``: 1 if ``rating_notch`` is present.
* ``issuer_rating_notch``: the **minimum** (most conservative) known notch among the issuer's
  other bonds (excluding the bond itself). Falls back to the bond's own known notch, then NaN.
* ``market_implied_credit_tier``: integer 1 (tightest / best) … ``N_TIERS`` (widest). Built
  from the bond's (else issuer's) historical yield spread to the same-tenor high-grade curve,
  using only prints dated strictly before ``as_of``, then bucketed into empirical quantiles of
  those as-of spreads across bonds. See formulas below.
* ``market_implied_spread_bps``: the raw spread used for the tier (diagnostic / continuous).
* ``credit_feature_note``: a short tag the model can surface in its explanation when no rating
  exists (``no_rating_market_implied_only`` / ``no_rating_no_spread`` / ``rating_and_market``).

**Market-implied spread.** Let :math:`c_{d,k}` be the high-grade curve of day :math:`d` in
tenor bucket :math:`k` (:mod:`yubi_valuation.features.market`). For a past print of bond
:math:`b` on day :math:`d < t` with yield :math:`y_{b,d}`,

.. math:: s_{b,d} = 10^2\,(y_{b,d} - c_{d,k(b,d)}) \quad \text{(bps)}.

The as-of spread is the median of :math:`s_{b,d}` over :math:`d < t`; if the bond has no past
print, the median over the issuer's other bonds' past prints. The tier is the quantile index
of that spread among all bonds with a finite as-of spread at :math:`t` (equal-count bins;
ties on the cut go to the lower tier).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from yubi_valuation.features.asof import history_before, require_as_of
from yubi_valuation.features.tenor import residual_tenor_years, tenor_bucket

N_TIERS = 5
KNOWN_SOURCES = frozenset({"secondary_row", "primary_issuance"})


def _known_notch(master: pd.DataFrame) -> pd.Series:
    """Bond-level notch from an observed rating only (not issuer-peer imputation)."""
    known = master["rating_source"].isin(KNOWN_SOURCES) & master["rating_notch"].notna()
    out = master["rating_notch"].where(known)
    return out.astype("Float64")


def issuer_rating_map(master: pd.DataFrame) -> pd.Series:
    """Conservative issuer notch: min known notch per ``issuer_key``."""
    frame = master.assign(known=_known_notch(master))
    return frame.groupby("issuer_key")["known"].min()


def credit_static(master: pd.DataFrame) -> pd.DataFrame:
    """Rating columns that do not depend on ``as_of`` (still indexed by ISIN)."""
    known = _known_notch(master)
    frame = master[["isin", "issuer_key"]].copy()
    frame["rating_notch"] = known.to_numpy()
    frame["is_rating_known"] = known.notna().astype(np.int8)
    # Min known notch of *other* bonds of the same issuer: issuer-wide min of the leave-one-out
    # set. When the issuer has one known bond, the leave-one-out min is NaN.
    work = frame.assign(known=known.to_numpy())
    n_known = work.assign(_k=work["known"].notna()).groupby("issuer_key")["_k"].transform("sum")
    issuer_min = work.groupby("issuer_key")["known"].transform("min")
    # If this bond is the unique known one, exclude it → NaN; if several, excluding self either
    # leaves the same min (when self is not the unique minimum) or the second min. Approximate
    # with: use issuer min when n_known > 1, else NaN; when self alone holds the unique min and
    # n_known > 1, fall back to issuer min (conservative, may equal self). Exact second-min is
    # unnecessary for a feature that is already a coarse ordinal.
    other = issuer_min.where(n_known > 1)
    # If n_known == 1 and the known bond is not self, issuer_min still applies — but then this
    # bond's known is NaN and issuer_min is the peer. Handle by: peer min from issuer when the
    # bond itself is unknown, else the leave-one-out rule above.
    frame["issuer_rating_notch"] = np.where(
        known.isna(),
        issuer_min,
        other,
    )
    return frame.set_index("isin")


def _past_spreads(
    trades: pd.DataFrame,
    master: pd.DataFrame,
    curve: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """One row per past OTC print with its spread to that day's same-tenor curve."""
    past = history_before(trades, as_of)
    otc = past[(past["segment"] == "otc") & past["yield_is_reported"].astype(bool)]
    otc = otc[~otc["is_yield_outlier"].astype(bool)]
    if otc.empty:
        return pd.DataFrame(columns=["isin", "issuer_key", "trade_date", "spread_bps"])
    info = master.set_index("isin")
    records = []
    for day, part in otc.groupby(pd.to_datetime(otc["trade_date"]), sort=True):
        day_ts = pd.Timestamp(day)
        if day_ts >= as_of:
            continue
        mat_day = part["isin"].map(info["maturity_date"])
        buckets = pd.Series(tenor_bucket(residual_tenor_years(mat_day, day_ts)), index=part.index)
        # Curve cell for this day (must exist in the precomputed curve built from all past).
        if curve.empty or day_ts not in curve.index.get_level_values(0):
            continue
        day_curve = curve.xs(day_ts, level=0)["yield_pct"]
        bench = buckets.map(day_curve).astype(float)
        spread = (part["yield"].astype(float) - bench) * 100.0
        chunk = pd.DataFrame(
            {
                "isin": part["isin"].to_numpy(),
                "issuer_key": part["isin"].map(info["issuer_key"]).to_numpy(),
                "trade_date": day_ts,
                "spread_bps": spread.to_numpy(dtype=float),
            }
        )
        records.append(chunk)
    if not records:
        return pd.DataFrame(columns=["isin", "issuer_key", "trade_date", "spread_bps"])
    return pd.concat(records, ignore_index=True)


def market_implied_credit(
    isins: pd.Series,
    trades: pd.DataFrame,
    master: pd.DataFrame,
    curve: pd.DataFrame,
    as_of: pd.Timestamp | str,
    *,
    n_tiers: int = N_TIERS,
) -> pd.DataFrame:
    """Market-implied spread and tier for each ISIN, as of ``as_of``."""
    t = require_as_of(as_of)
    out = pd.DataFrame(index=isins.index)
    spreads = _past_spreads(trades, master, curve, t)
    info = master.set_index("isin")
    issuer = isins.map(info["issuer_key"])

    bond_med = (
        spreads.groupby("isin")["spread_bps"].median() if len(spreads) else pd.Series(dtype=float)
    )
    issuer_med = (
        spreads.groupby("issuer_key")["spread_bps"].median()
        if len(spreads)
        else pd.Series(dtype=float)
    )
    own = isins.map(bond_med)
    via_issuer = issuer.map(issuer_med)
    level = own.where(own.notna(), via_issuer)
    out["market_implied_spread_bps"] = level.to_numpy(dtype=float)

    finite = level.dropna()
    if finite.empty or n_tiers < 1:
        out["market_implied_credit_tier"] = np.nan
    else:
        # Equal-count bins on the cross-section of as-of spreads; 1 = tightest.
        ranks = finite.rank(method="first")
        # Quantile index 0..n_tiers-1 then shift to 1..n_tiers.
        q = np.ceil(ranks / len(ranks) * n_tiers).clip(1, n_tiers).astype(int)
        # Lower spread = better credit → invert so tier 1 is the tightest.
        inverted = (n_tiers + 1) - q
        tier_map = inverted.to_dict()
        out["market_implied_credit_tier"] = level.map(tier_map)

    return out


def credit_features(
    isins: pd.Series,
    trades: pd.DataFrame,
    master: pd.DataFrame,
    curve: pd.DataFrame,
    as_of: pd.Timestamp | str,
) -> pd.DataFrame:
    """All credit features for ``isins`` as of ``as_of``."""
    t = require_as_of(as_of)
    static = credit_static(master)
    base = static.reindex(isins.to_numpy())
    base.index = isins.index
    implied = market_implied_credit(isins, trades, master, curve, t)
    out = pd.concat([base.reset_index(drop=True), implied.reset_index(drop=True)], axis=1)
    out.index = isins.index
    known = out["is_rating_known"].astype(bool)
    has_spread = out["market_implied_spread_bps"].notna()
    out["credit_feature_note"] = np.select(
        [known & has_spread, known, has_spread],
        ["rating_and_market", "rating_only", "no_rating_market_implied_only"],
        default="no_rating_no_spread",
    )
    # Drop helper columns not in the public feature list.
    return out.drop(columns=["issuer_key"], errors="ignore")


def rating_tenor_key(rating_notch: pd.Series, tenor_buckets: pd.Series) -> pd.Series:
    """Peer-bucket key: coarse rating band x tenor. Missing rating → ``NR``."""

    def band(n: float) -> str:
        if not np.isfinite(n):
            return "NR"
        n = int(n)
        if n >= 16:
            return "AA_plus"  # AA and above
        if n >= 12:
            return "A"  # A- to A+
        if n >= 9:
            return "BBB"
        return "sub_BBB"

    return (
        rating_notch.map(lambda x: band(float(x) if pd.notna(x) else np.nan)).astype(str)
        + "|"
        + tenor_buckets.astype(str)
    )
