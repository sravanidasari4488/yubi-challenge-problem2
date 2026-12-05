"""Infer and validate the face value behind capital-market prices.

Capital-market (exchange) prices are quoted **per bond**, not per 100 (values such as
1 004, 10 350, 107 347, 1 000 000), so the denomination ``F`` must be recovered::

    price_per_100 = 100 * price_per_bond / F

Evidence, strongest first (every capital-market face value is flagged *inferred*):

1. ``otc_description_tag``: the OTC table writes the denomination into the instrument
   description (``... NCD 13AG27 FVRS1LAC`` = face Rs 1 lakh; ``FVRS10000``;
   ``FVRS6250`` for a part-redeemed bond). The tag nearest in time for the same ISIN is
   used if it implies a plausible price. On the 21 Oct - 4 Dec 2026 data it agrees with
   the independent price-ratio evidence on 98.5 % of same-day pairs.
2. ``otc_price_ratio``: if the same ISIN also traded OTC that day at ``p_otc`` per 100,
   then ``F ~ 100 * price_per_bond / p_otc``, snapped to the nearest standard
   denomination if within a factor of 1.43 of it.
3. ``price_band``: otherwise ``F`` is the standard denomination nearest to the price in
   log terms, ``F = argmin_k |ln(price_per_bond / F_k)|``, applied with the ISIN's median
   price so one ISIN keeps one denomination. This assumes a bond trades within a factor
   of sqrt(10) ~ 3.16 of par, so it is **ambiguous** when the implied price per 100 lies
   outside ``[40, 250]``; those rows are flagged, not dropped.

``face_value_validated`` is true when the implied price per 100 is plausible
(``[20, 300]``) and the evidence is not an ambiguous price band.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Final

import numpy as np
import pandas as pd

from yubi_valuation.data import schema

STANDARD_FACES: Final[tuple[float, ...]] = (
    100.0,
    1_000.0,
    10_000.0,
    100_000.0,
    1_000_000.0,
    10_000_000.0,
)
PLAUSIBLE_PRICE_PER_100: Final[tuple[float, float]] = (20.0, 300.0)
UNAMBIGUOUS_PRICE_PER_100: Final[tuple[float, float]] = (40.0, 250.0)
RATIO_SNAP_TOLERANCE: Final[float] = 1.43  # ~ 1 / 0.7

SOURCE_TAG: Final[str] = "otc_description_tag"
SOURCE_RATIO: Final[str] = "otc_price_ratio"
SOURCE_BAND: Final[str] = "price_band"
SOURCE_UNAVAILABLE: Final[str] = "unavailable"

_TAG = re.compile(r"FVRS\s*(\d+(?:\.\d+)?)\s*(LAC|LACS|LAKH|LAKHS|CR|CRORE|CRS)?", re.IGNORECASE)
_TAG_MULTIPLIER: Final[dict[str, float]] = {
    "LAC": schema.LAKH,
    "LACS": schema.LAKH,
    "LAKH": schema.LAKH,
    "LAKHS": schema.LAKH,
    "CR": schema.CRORE,
    "CRS": schema.CRORE,
    "CRORE": schema.CRORE,
}


def parse_face_tag(description: str | None) -> float | None:
    """Face value in rupees from an ``FVRS...`` token in an instrument description.

    ``FVRS1LAC`` is 100 000, ``FVRS10000`` is 10 000, ``FVRS1CR`` is 10 000 000.
    Returns ``None`` if there is no tag or it is not positive.
    """
    if not description:
        return None
    match = _TAG.search(description)
    if not match:
        return None
    unit = match.group(2)
    value = float(match.group(1)) * (_TAG_MULTIPLIER[unit.upper()] if unit else 1.0)
    return value if value > 0 else None


def nearest_standard_face(price_per_bond: float) -> float:
    """Standard denomination closest to ``price_per_bond`` in log distance."""
    if not price_per_bond > 0 or not math.isfinite(price_per_bond):
        raise ValueError(f"price per bond must be positive and finite, got {price_per_bond!r}")
    return min(STANDARD_FACES, key=lambda f: abs(math.log(price_per_bond / f)))


def price_per_100(price_per_bond: float, face_value: float) -> float:
    """Clean price per 100 face value implied by a per-bond price: ``100 * P / F``."""
    return 100.0 * price_per_bond / face_value


@dataclass
class FaceValueStats:
    """Counts describing how the denominations were obtained and how well they agree."""

    rows: int = 0
    by_source: dict[str, int] = field(default_factory=dict)
    tag_rejected_implausible: int = 0
    cross_checked_pairs: int = 0
    cross_check_agree: int = 0
    ambiguous_rows: int = 0
    not_validated_rows: int = 0


def infer_capital_faces(
    capital: pd.DataFrame, otc: pd.DataFrame
) -> tuple[pd.DataFrame, FaceValueStats]:
    """Face value for every capital-market row.

    Args:
        capital: Columns ``isin``, ``trade_date`` (datetime64) and ``wap`` (price per bond).
        otc: Columns ``isin``, ``trade_date`` (datetime64), ``wap`` (price per 100) and
            ``face_tag`` (rupees or NaN), used only as evidence for the capital rows.

    Returns:
        ``(frame, stats)`` where ``frame`` has the index of ``capital`` and columns
        ``face_value_per_bond``, ``face_value_source``, ``face_value_evidence``,
        ``face_value_validated``, ``face_value_ambiguous`` and ``price_per_100``.
    """
    stats = FaceValueStats(rows=len(capital))
    cap = capital[["isin", "trade_date", "wap"]].copy()
    cap["trade_date"] = pd.to_datetime(cap["trade_date"]).astype("datetime64[ns]")
    cap["isin"] = cap["isin"].astype("string")
    cap["_pos"] = np.arange(len(cap))
    # An empty or all-NaN OTC side (a quiet day, a stress set) must not break the merges:
    # force the dtypes the as-of and equality joins below need.
    otc = otc[["isin", "trade_date", "wap", "face_tag"]].copy()
    otc["trade_date"] = pd.to_datetime(otc["trade_date"]).astype("datetime64[ns]")
    otc["isin"] = otc["isin"].astype("string")
    otc["wap"] = otc["wap"].astype("float64")
    otc["face_tag"] = otc["face_tag"].astype("float64")

    evidence = (
        otc.groupby(["isin", "trade_date"], sort=True)
        .agg(otc_price=("wap", "median"), face_tag=("face_tag", "first"))
        .reset_index()
    )

    # 1) nearest-in-time OTC description tag for the same ISIN
    tags = evidence.dropna(subset=["face_tag"])[["isin", "trade_date", "face_tag"]]
    cap_sorted = cap.sort_values("trade_date", kind="stable")
    tag_sorted = tags.sort_values("trade_date", kind="stable")
    merged = pd.merge_asof(
        cap_sorted, tag_sorted, on="trade_date", by="isin", direction="nearest"
    ).sort_values("_pos")
    face = merged["face_tag"].to_numpy(dtype=float)
    implied = 100.0 * merged["wap"].to_numpy(dtype=float) / face
    lo, hi = PLAUSIBLE_PRICE_PER_100
    tag_ok = np.isfinite(face) & (implied >= lo) & (implied <= hi)
    stats.tag_rejected_implausible = int((np.isfinite(face) & ~tag_ok).sum())
    source = np.where(tag_ok, SOURCE_TAG, SOURCE_UNAVAILABLE).astype(object)
    face = np.where(tag_ok, face, np.nan)

    # 2) same-day OTC price ratio snapped to a standard denomination
    same_day = cap.merge(
        evidence[["isin", "trade_date", "otc_price", "face_tag"]],
        on=["isin", "trade_date"],
        how="left",
    ).sort_values("_pos")
    raw_ratio = (
        100.0 * same_day["wap"].to_numpy(dtype=float) / same_day["otc_price"].to_numpy(dtype=float)
    )
    snapped = np.full(len(cap), np.nan)
    for i, value in enumerate(raw_ratio):
        if np.isfinite(value) and value > 0:
            candidate = nearest_standard_face(value)
            if 1.0 / RATIO_SNAP_TOLERANCE <= value / candidate <= RATIO_SNAP_TOLERANCE:
                snapped[i] = candidate
    tag_for_pair = same_day["face_tag"].to_numpy(dtype=float)
    pair = np.isfinite(raw_ratio) & np.isfinite(tag_for_pair) & (raw_ratio > 0)
    pair_ratio = raw_ratio / np.where(pair, tag_for_pair, 1.0)
    agree = pair & (pair_ratio >= 1.0 / RATIO_SNAP_TOLERANCE) & (pair_ratio <= RATIO_SNAP_TOLERANCE)
    stats.cross_checked_pairs = int(pair.sum())
    stats.cross_check_agree = int(agree.sum())
    cross_checked = tag_ok & agree
    use_ratio = (source == SOURCE_UNAVAILABLE) & np.isfinite(snapped)
    source = np.where(use_ratio, SOURCE_RATIO, source)
    face = np.where(use_ratio, snapped, face)

    # 3) price band, one denomination per ISIN (from its median price)
    remaining = source == SOURCE_UNAVAILABLE
    if remaining.any():
        median_price = cap.loc[remaining, ["isin", "wap"]].groupby("isin")["wap"].median().to_dict()
        isins = cap["isin"].to_numpy()
        for pos in np.flatnonzero(remaining):
            reference = median_price[isins[pos]]
            if reference > 0:
                face[pos] = nearest_standard_face(reference)
                source[pos] = SOURCE_BAND

    wap = cap["wap"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_100 = np.where(np.isfinite(face), 100.0 * wap / face, np.nan)
    band_lo, band_hi = UNAMBIGUOUS_PRICE_PER_100
    ambiguous = (source == SOURCE_BAND) & ~((per_100 >= band_lo) & (per_100 <= band_hi))
    validated = np.isfinite(per_100) & (per_100 >= lo) & (per_100 <= hi) & ~ambiguous
    evidence_label = np.select(
        [cross_checked, source == SOURCE_TAG, source == SOURCE_RATIO, source == SOURCE_BAND],
        ["tag+price_ratio", "tag", "price_ratio", "price_band"],
        default="none",
    )

    stats.by_source = {str(k): int(v) for k, v in pd.Series(source).value_counts().items()}
    stats.ambiguous_rows = int(ambiguous.sum())
    stats.not_validated_rows = int((~validated).sum())
    frame = pd.DataFrame(
        {
            "face_value_per_bond": face,
            "face_value_source": source,
            "face_value_evidence": evidence_label,
            "face_value_validated": validated,
            "face_value_ambiguous": ambiguous,
            "price_per_100": per_100,
        },
        index=capital.index,
    )
    return frame, stats
