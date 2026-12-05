"""Plain-English explanations from LightGBM ``pred_contrib`` and peer prints."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from yubi_valuation.engine.types import ComparableBond, Explanation, FeatureContribution
from yubi_valuation.eval.metrics import rating_band
from yubi_valuation.features.asof import history_before, require_as_of
from yubi_valuation.features.sector import sector_of, sector_series
from yubi_valuation.features.tenor import residual_tenor_years, tenor_bucket
from yubi_valuation.models.gbm import ResidualGBM, design_matrix

FEATURE_LABELS: dict[str, str] = {
    "anchor_yield_pct": "the market-adjusted last-yield anchor",
    "anchor_minus_peer_bps": "how far the anchor sits from the peer-bucket yield",
    "staleness_days": "days since the last reported yield",
    "days_since_last_trade": "days since the last trade",
    "prior_trade_count": "lifetime trade count",
    "last_yield_pct": "the bond's last reported yield",
    "liquidity_score": "liquidity",
    "market_factor_pct": "the high-grade market factor",
    "market_factor_chg_1d_bps": "the 1-day market-factor move",
    "market_factor_chg_5d_bps": "the 5-day market-factor move",
    "rating_notch": "the bond rating",
    "issuer_rating_notch": "the issuer rating",
    "is_rating_known": "whether a rating is known",
    "residual_tenor_years": "residual tenor",
    "coupon_pct": "the coupon",
    "peer_median_yield_1d": "yesterday's peer-bucket median yield",
    "peer_median_yield_5d": "the 5-day peer-bucket median yield",
    "peer_count_5d": "the number of peers in the bucket",
    "spread_to_benchmark_bps": "spread to the AAA curve",
    "spread_to_rating_curve_bps": "spread to the rating curve",
    "same_issuer_yield_pct": "other bonds of the same issuer",
    "own_yield_vol_bps": "the bond's own yield volatility",
    "never_traded": "whether the bond has ever traded",
    "wider_uncertainty": "uncertain coupon-frequency history",
    "segment": "the trading venue",
    "yield_tier": "the yield-tier flag",
    "sector": "the issuer sector",
    "tenor_bucket": "the tenor bucket",
    "anchor_type": "whether the anchor is carry or B3",
}


def _english(feature: str, contrib_pct: float) -> str:
    """One sentence for a residual contribution in yield percent."""
    label = FEATURE_LABELS.get(feature, feature.replace("_", " "))
    bps = contrib_pct * 100.0
    direction = "higher" if bps > 0 else "lower"
    return f"{label} pulls the yield {direction} by {abs(bps):.1f} bps"


def _top_contributions(
    row: npt.NDArray[np.floating],
    names: list[str],
    *,
    top_k: int = 5,
) -> list[FeatureContribution]:
    """Top ``top_k`` contributions from one ``pred_contrib`` row."""
    n_feat = min(len(names), row.shape[0])
    vals = row[:n_feat]
    order = np.argsort(-np.abs(vals))
    out: list[FeatureContribution] = []
    for idx in order[:top_k]:
        contrib = float(vals[idx])
        if not np.isfinite(contrib) or abs(contrib) < 1e-8:
            continue
        name = names[idx]
        out.append(
            FeatureContribution(
                feature=name,
                contribution_bps=contrib * 100.0,
                text=_english(name, contrib),
            )
        )
    return out


def feature_contributions(
    model: ResidualGBM,
    anchored: pd.DataFrame,
    *,
    top_k: int = 5,
) -> list[FeatureContribution]:
    """Top ``top_k`` LightGBM residual contributions via ``pred_contrib`` (no extra dep)."""
    if anchored.empty:
        return []
    raw, names = pred_contrib_matrix(model, anchored)
    return _top_contributions(raw[0], names, top_k=top_k)


def last_prints_asof(
    trades: pd.DataFrame,
    master: pd.DataFrame,
    as_of: pd.Timestamp | str,
) -> pd.DataFrame:
    """Last OTC reported print per ISIN strictly before ``as_of`` (reuse across a batch)."""
    t = require_as_of(as_of)
    past = history_before(trades, t)
    otc = past[(past["segment"] == "otc") & past["yield_is_reported"].astype(bool)]
    if otc.empty:
        return pd.DataFrame()
    info = master.set_index("isin")
    last_idx = otc.groupby("isin", sort=False)["trade_date"].idxmax()
    last = otc.loc[last_idx.values].copy()
    last["maturity_date"] = last["isin"].map(info["maturity_date"])
    last["issuer"] = last["isin"].map(info["issuer"])
    last["rating_notch"] = last["isin"].map(info["rating_notch"])
    last["tenor_bucket"] = tenor_bucket(residual_tenor_years(last["maturity_date"], t))
    last["rating_band"] = rating_band(last["rating_notch"])
    last["sector"] = sector_series(last["issuer"])
    last["days_since"] = (t - pd.to_datetime(last["trade_date"])).dt.days.astype(float)
    last["yield_pct"] = last["yield"].astype(float)
    return last.reset_index(drop=True)


def comparable_bonds(
    isin: str,
    trades: pd.DataFrame,
    master: pd.DataFrame,
    as_of: pd.Timestamp | str,
    *,
    n: int = 5,
    row: pd.Series | None = None,
    last_prints: pd.DataFrame | None = None,
) -> list[ComparableBond]:
    """3-5 most comparable bonds: same rating band, tenor bucket and sector when possible."""
    t = require_as_of(as_of)
    info = master.set_index("isin")
    if isin not in info.index:
        return []

    subject_sector = str(row["sector"]) if row is not None and "sector" in row.index else ""
    if not subject_sector and "issuer" in info.columns:
        subject_sector = sector_of(str(info.loc[isin, "issuer"]))

    if row is not None and "tenor_bucket" in row.index:
        subject_tenor = str(row["tenor_bucket"])
    else:
        mat = info.loc[isin, "maturity_date"]
        subject_tenor = str(tenor_bucket(residual_tenor_years(pd.Series([mat]), t))[0])

    if row is not None and "rating_notch" in row.index:
        subject_band = str(rating_band(pd.Series([row["rating_notch"]])).iloc[0])
    else:
        notch = float(info.loc[isin, "rating_notch"]) if "rating_notch" in info.columns else np.nan
        subject_band = str(rating_band(pd.Series([notch])).iloc[0])

    subject_yield = (
        float(row["last_yield_pct"])
        if row is not None and "last_yield_pct" in row.index and np.isfinite(row["last_yield_pct"])
        else float("nan")
    )

    last = last_prints if last_prints is not None else last_prints_asof(trades, master, t)
    if last.empty:
        return []
    pool_src = last[last["isin"].astype(str) != str(isin)]
    if pool_src.empty:
        return []

    same_rt = (pool_src["rating_band"].astype(str) == subject_band) & (
        pool_src["tenor_bucket"].astype(str) == subject_tenor
    )
    pool = pool_src.loc[same_rt] if same_rt.any() else pool_src
    same_sector = pool["sector"].astype(str) == subject_sector
    if same_sector.any():
        pool = pool.loc[same_sector]

    pool = pool.copy()
    pool["yield_gap"] = (
        (pool["yield_pct"] - subject_yield).abs() if np.isfinite(subject_yield) else 0.0
    )
    pool = pool.sort_values(["days_since", "yield_gap", "isin"], kind="mergesort").head(n)
    return [
        ComparableBond(
            isin=str(r["isin"]),
            last_yield_pct=float(r["yield_pct"]),
            days_since_last_trade=float(r["days_since"]),
            sector=str(r["sector"]),
            rating_band=str(r["rating_band"]),
            tenor_bucket=str(r["tenor_bucket"]),
        )
        for _, r in pool.iterrows()
    ]


def _summary(contribs: list[FeatureContribution], comps: list[ComparableBond]) -> str:
    parts = [c.text for c in contribs[:3]]
    if comps:
        peer_bits = ", ".join(
            f"{c.isin} last {c.last_yield_pct:.2f}% ({c.days_since_last_trade:.0f}d ago)"
            for c in comps[:3]
        )
        parts.append(f"Closest peers: {peer_bits}.")
    return " ".join(parts) if parts else "No dominant feature contributions."


def build_explanation(
    model: ResidualGBM,
    anchored: pd.DataFrame,
    trades: pd.DataFrame,
    master: pd.DataFrame,
    as_of: pd.Timestamp | str,
    *,
    top_k: int = 5,
    n_peers: int = 5,
    last_prints: pd.DataFrame | None = None,
    contrib_row: npt.NDArray[np.floating] | None = None,
    contrib_names: list[str] | None = None,
) -> Explanation:
    """Combine residual contributions and comparable prints into one explanation."""
    row = anchored.iloc[0]
    isin = str(row["isin"])
    if contrib_row is not None and contrib_names is not None:
        contribs = _top_contributions(contrib_row, contrib_names, top_k=top_k)
    else:
        contribs = feature_contributions(model, anchored, top_k=top_k)
    comps = comparable_bonds(
        isin, trades, master, as_of, n=n_peers, row=row, last_prints=last_prints
    )
    return Explanation(
        contributions=tuple(contribs),
        comparables=tuple(comps),
        summary=_summary(contribs, comps),
    )


def build_explanations_batch(
    model: ResidualGBM,
    anchored: pd.DataFrame,
    trades: pd.DataFrame,
    master: pd.DataFrame,
    as_of: pd.Timestamp | str,
    *,
    top_k: int = 5,
    n_peers: int = 5,
) -> list[Explanation]:
    """One ``pred_contrib`` + one peer-print scan for the whole batch."""
    if anchored.empty:
        return []
    raw, names = pred_contrib_matrix(model, anchored)
    prints = last_prints_asof(trades, master, as_of)
    peer_cache: dict[str, list[ComparableBond]] = {}
    out: list[Explanation] = []
    for i in range(len(anchored)):
        row = anchored.iloc[i]
        isin = str(row["isin"])
        contribs = _top_contributions(raw[i], names, top_k=top_k)
        if isin not in peer_cache:
            peer_cache[isin] = comparable_bonds(
                isin, trades, master, as_of, n=n_peers, row=row, last_prints=prints
            )
        comps = peer_cache[isin]
        out.append(
            Explanation(
                contributions=tuple(contribs),
                comparables=tuple(comps),
                summary=_summary(contribs, comps),
            )
        )
    return out


def pred_contrib_matrix(
    model: ResidualGBM, anchored: pd.DataFrame
) -> tuple[npt.NDArray[np.float64], list[str]]:
    """Raw ``pred_contrib`` matrix and feature names (for batch / tests)."""
    x = design_matrix(anchored, model.spec)
    raw = np.asarray(model.mean_model.predict(x, pred_contrib=True), dtype=float)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    return raw, list(model.spec.columns)
