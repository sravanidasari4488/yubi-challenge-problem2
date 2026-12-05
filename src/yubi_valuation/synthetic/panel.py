r"""Build an as-of evaluation panel from a :class:`SyntheticWorld`.

Every feature on valuation day :math:`t` uses trades with ``trade_date < t`` only.
The panel carries both the noisy observed target (``target_yield_pct``) and the
known fair yield (``true_fair_yield_pct``) so calibration error can be measured
against truth rather than against microstructure noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from yubi_valuation.synthetic.simulate import SyntheticWorld


def _tenor_bucket(years: float) -> str:
    if years < 1.0:
        return "0_1"
    if years < 3.0:
        return "1_3"
    if years < 5.0:
        return "3_5"
    if years < 10.0:
        return "5_10"
    return "10plus"


def build_synthetic_panel(world: SyntheticWorld) -> pd.DataFrame:
    """One row per (isin, trade_date) that printed, with as-of features and truth."""
    trades = world.trades.copy()
    trades["trade_date"] = pd.to_datetime(trades["trade_date"])
    master = world.master.set_index("isin", drop=False)
    fair = world.fair_yields.copy()
    fair["trade_date"] = pd.to_datetime(fair["trade_date"])
    fair_map = fair.set_index(["isin", "trade_date"])["true_fair_yield_pct"]

    # Market factor = AAA-tenor-ish NS level each day (β0 + a short loading).
    factors = world.factors.copy()
    factors["trade_date"] = pd.to_datetime(factors["trade_date"])
    market = {
        pd.Timestamp(r.trade_date): float(r.beta0) + 0.25 * float(r.beta1)
        for r in factors.itertuples()
    }

    # Aggregate to one print per (isin, day): volume-weighted yield.
    g = (
        trades.groupby(["isin", "trade_date"], sort=True)
        .agg(
            target_yield_pct=("yield", "mean"),
            num_trades=("num_trades", "sum"),
            face_value_traded=("face_value_traded", "sum"),
        )
        .reset_index()
    )
    # Panel rows only on the simulation calendar; pre-window prints stay in ``g``
    # so as-of history (e.g. a 90-day-old last yield) still sees them.
    calendar = set(pd.Timestamp(d) for d in world.trading_days)

    rows: list[dict[str, object]] = []
    for day, part in g.groupby("trade_date", sort=True):
        day_ts = pd.Timestamp(day)
        if day_ts not in calendar:
            continue
        past = g[g["trade_date"] < day_ts]
        last = past.sort_values("trade_date").groupby("isin").tail(1).set_index("isin")
        last_day = past.groupby("isin")["trade_date"].max()
        counts_5 = (
            past[past["trade_date"] >= day_ts - pd.Timedelta(days=5)]
            .groupby("isin")["num_trades"]
            .sum()
        )
        counts_10 = (
            past[past["trade_date"] >= day_ts - pd.Timedelta(days=10)]
            .groupby("isin")["num_trades"]
            .sum()
        )
        counts_20 = (
            past[past["trade_date"] >= day_ts - pd.Timedelta(days=20)]
            .groupby("isin")["num_trades"]
            .sum()
        )
        prior = past.groupby("isin")["num_trades"].sum()
        # Peer median by rating band x tenor bucket (as-of).
        peer_y: dict[tuple[str, str], float] = {}
        if not past.empty:
            tmp = past.copy()
            tmp["rating_notch"] = tmp["isin"].map(master["rating_notch"])
            as_of_day = day_ts

            def _peer_tenor(i: str, *, _day: pd.Timestamp = as_of_day) -> str:
                if i not in master.index:
                    return "3_5"
                years = max(
                    0.05,
                    (pd.Timestamp(master.loc[i, "maturity_date"]) - _day).days / 365.25,
                )
                return _tenor_bucket(years)

            tmp["tenor_bucket"] = tmp["isin"].map(_peer_tenor)

            def _band(n: float) -> str:
                if not np.isfinite(n):
                    return "NR"
                if n >= 16:
                    return "AA_plus"
                if n >= 12:
                    return "A"
                if n >= 9:
                    return "BBB"
                return "sub_BBB"

            tmp["rating_band"] = tmp["rating_notch"].map(_band)
            peer_y = (
                tmp.groupby(["rating_band", "tenor_bucket"])["target_yield_pct"].median().to_dict()
            )

        mkt = market[day_ts]
        for row in part.itertuples(index=False):
            isin = str(row.isin)
            if isin not in master.index:
                continue
            bond = master.loc[isin]
            tenor = max(
                0.05,
                (pd.Timestamp(bond["maturity_date"]) - day_ts).days / 365.25,
            )
            bucket = _tenor_bucket(tenor)
            notch = float(bond["rating_notch"]) if np.isfinite(bond["rating_notch"]) else np.nan
            if np.isfinite(notch):
                if notch >= 16:
                    band = "AA_plus"
                elif notch >= 12:
                    band = "A"
                elif notch >= 9:
                    band = "BBB"
                else:
                    band = "sub_BBB"
            else:
                band = "NR"
            peer = peer_y.get((band, bucket), np.nan)
            days_since = (
                float((day_ts - pd.Timestamp(last_day[isin])).days)
                if isin in last_day.index
                else np.nan
            )
            last_y = float(last.loc[isin, "target_yield_pct"]) if isin in last.index else np.nan
            last_sz = float(last.loc[isin, "face_value_traded"]) if isin in last.index else np.nan
            n5 = float(counts_5.get(isin, 0.0))
            n10 = float(counts_10.get(isin, 0.0))
            n20 = float(counts_20.get(isin, 0.0))
            prior_n = float(prior.get(isin, 0.0))
            fresh = float(np.exp(-days_since / 20.0)) if np.isfinite(days_since) else 0.0
            count_s = min(1.0, n20 / 20.0)
            size_s = min(1.0, np.log1p(last_sz if np.isfinite(last_sz) else 0.0) / np.log1p(1e8))
            liq = (fresh + count_s + size_s) / 3.0 if np.isfinite(days_since) else 0.0
            truth = fair_map.get((isin, day_ts), np.nan)
            issuer_notch = (
                float(
                    master.loc[master["issuer_key"] == bond["issuer_key"], "rating_notch"]
                    .dropna()
                    .median()
                )
                if bond["issuer_key"] in set(master["issuer_key"])
                else notch
            )
            rows.append(
                {
                    "isin": isin,
                    "valuation_date": day_ts,
                    "segment": "otc",
                    "target_yield_pct": float(row.target_yield_pct),
                    "true_fair_yield_pct": float(truth) if np.isfinite(truth) else np.nan,
                    "last_yield_pct": last_y,
                    "days_since_last_trade": days_since,
                    "days_since_last_yield": days_since,
                    "never_traded": int(not np.isfinite(days_since)),
                    "n_trades_5d": n5,
                    "n_trades_10d": n10,
                    "n_trades_20d": n20,
                    "prior_trade_count": prior_n,
                    "last_trade_size": last_sz,
                    "liquidity_score": float(liq),
                    "own_yield_vol_bps": np.nan,
                    "rating_notch": notch,
                    "is_rating_known": int(np.isfinite(notch)),
                    "issuer_rating_notch": (
                        float(issuer_notch) if np.isfinite(issuer_notch) else np.nan
                    ),
                    "market_implied_spread_bps": np.nan,
                    "market_implied_credit_tier": 0.0,
                    "tenor_bucket": bucket,
                    "residual_tenor_years": tenor,
                    "coupon_pct": float(bond["coupon_pct"]),
                    "coupon_minus_peer_median_pct": 0.0,
                    "issue_size_cr": float(bond["issue_size_cr"]),
                    "is_listed": int(str(bond["listing_status"]) == "listed"),
                    "years_since_issue": max(
                        0.0,
                        (day_ts - pd.Timestamp(bond["issue_date"])).days / 365.25,
                    ),
                    "coupon_frequency": 1,
                    "wider_uncertainty": 0.0,
                    "market_factor_pct": mkt,
                    "market_factor_chg_1d_bps": 0.0,
                    "market_factor_chg_5d_bps": 0.0,
                    "benchmark_yield_pct": mkt,
                    "spread_to_benchmark_bps": (float(row.target_yield_pct) - mkt) * 100.0,
                    "spread_to_rating_curve_bps": 0.0,
                    "peer_median_yield_1d": peer,
                    "peer_mean_yield_1d": peer,
                    "peer_dispersion_1d": np.nan,
                    "peer_count_1d": 5.0,
                    "peer_median_yield_5d": peer,
                    "peer_mean_yield_5d": peer,
                    "peer_dispersion_5d": np.nan,
                    "peer_count_5d": 5.0,
                    "same_issuer_yield_pct": np.nan,
                    "yield_tier": "A",
                    "sector": str(bond.get("sector", "other")),
                    "exchange": "NSE",
                    "num_trades": float(row.num_trades),
                    "illiquidity_class": int(bond["illiquidity_class"]),
                }
            )
    return pd.DataFrame(rows)
