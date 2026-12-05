r"""Yields for the capital-market table, with a trust tier per row.

The capital-market segment reports a price per bond and a yield that is always zero, so the
yield must be computed from the price with the convention found in
:mod:`yubi_valuation.eval.reconcile`. That convention is only *verified* against bonds that
also have OTC prints with a reported yield. Each capital row therefore gets a tier:

* ``A_verified``: the bond reconciles on the OTC segment (gap within the tolerance) and its
  face value was validated.
* ``B_convention_only``: a supported bond with a validated face value but no OTC yield to
  check against.

The coupon frequency of *every* row is inferred as of the row's trade date from OTC prints
strictly before it (:mod:`yubi_valuation.eval.frequency`). A bond with no usable earlier
history gets the modal frequency and ``wider_uncertainty = True``; a wrong assumption costs
the error measured by ``frequency_error`` in the reconciliation. The tier itself is a
full-sample label of the bond (an in-sample diagnostic, not an as-of one).
* ``C_bond_not_reconciling``: the bond has OTC prints and the convention failed on them.
  The computed yield is kept for inspection but must not be used as a target.
* ``D_unusable``: no yield should be computed from this row: unsupported instrument,
  ambiguous or unvalidated face value, price outlier, or matured.

Cross-check: where the same bond has a reported OTC yield on the same day, the gap
:math:`g = 10^4(\hat y_\text{capital} - y_\text{OTC})` is recorded and split exactly into

.. math:: g = \underbrace{10^4(\hat y_\text{capital} - \hat y_\text{OTC})}_{\text{price effect}}
          + \underbrace{10^4(\hat y_\text{OTC} - y_\text{OTC})}_{\text{convention effect}}

where :math:`\hat y_\text{OTC}` is the yield *computed* from the OTC price. The convention
effect is the reconciliation gap of that bond-day; the price effect is the genuine difference
between the capital-market and OTC prices.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from yubi_valuation.eval.frequency import FrequencyEvidence, frequency_for_rows
from yubi_valuation.eval.reconcile import Candidate, implied_yields

TIER_A = "A_verified"
TIER_B = "B_convention_only"
TIER_C = "C_bond_not_reconciling"
TIER_D = "D_unusable"
TIERS = (TIER_A, TIER_B, TIER_C, TIER_D)


def capital_yields(
    trades: pd.DataFrame,
    master: pd.DataFrame,
    otc_rows: pd.DataFrame,
    bonds: pd.DataFrame,
    cand: Candidate,
    evidence: FrequencyEvidence,
) -> pd.DataFrame:
    """Compute yields and trust tiers for every capital-market row.

    Args:
        trades: The loader's ``trades`` table.
        master: The loader's ``bond_master`` table.
        otc_rows: ``rows`` from :func:`yubi_valuation.eval.reconcile.evaluate`.
        bonds: ``bonds`` from the same call (status and inferred frequency per ISIN).
        cand: The convention to price with.
        evidence: Per-row frequency evidence from OTC; frequencies are inferred as of each
            row's trade date from earlier evidence only.

    Returns:
        One row per capital-market trade row with ``model_yield_pct``, ``frequency``,
        ``frequency_source``, ``frequency_reason``, ``wider_uncertainty``, ``trust_tier``,
        ``tier_reason`` and the same-day OTC cross-check.
    """
    cap = trades[trades["segment"] == "capital_market"]
    info = master[["isin", "coupon_pct", "maturity_date", "is_supported", "unsupported_reason"]]
    merged = cap.merge(info, on="isin", how="left")
    frame = pd.DataFrame(
        {
            "isin": merged["isin"].astype(str),
            "trade_date": pd.to_datetime(merged["trade_date"]),
            "exchange": merged["exchange"].astype(str),
            "price": merged["price"].astype(float),
            "num_trades": merged["num_trades"].astype(float),
            "coupon": merged["coupon_pct"].astype(float) / 100.0,
            "maturity": pd.to_datetime(merged["maturity_date"]),
            "supported": merged["is_supported"].fillna(False).astype(bool),
            "unsupported_reason": merged["unsupported_reason"].fillna("").astype(str),
            "face_validated": merged["face_value_validated"].astype(bool),
            "face_ambiguous": merged["face_value_ambiguous"].astype(bool),
            "price_outlier": merged["is_price_outlier"].astype(bool),
        }
    )
    frame = frame.sort_values(["isin", "trade_date", "exchange"], kind="stable").reset_index(
        drop=True
    )

    status = bonds.set_index("isin")["status"]
    on_otc = frame["isin"].isin(bonds["isin"])
    reconciles = frame["isin"].map(status).eq("reconciles")
    inferred = frequency_for_rows(evidence, frame["isin"], frame["trade_date"])
    frame["frequency"] = inferred["frequency"].astype("int64")
    frame["frequency_source"] = inferred["source"]
    frame["frequency_reason"] = inferred["reason"]
    frame["wider_uncertainty"] = inferred["wider_uncertainty"].astype(bool)

    attempt = frame["supported"] & frame["coupon"].notna() & frame["maturity"].notna()
    work = frame[attempt].reset_index(drop=True)
    yields = np.full(len(frame), np.nan)
    yields[attempt.to_numpy()] = implied_yields(
        work, work["frequency"].to_numpy(dtype=np.int64), cand
    )
    frame["model_yield_pct"] = yields * 100.0

    reason = pd.Series("", index=frame.index, dtype="object")
    first_reason = frame["unsupported_reason"].str.split(";").str[0]
    reason = reason.mask(~frame["supported"], "unsupported:" + first_reason)
    reason = reason.mask((reason == "") & frame["face_ambiguous"], "face_value_ambiguous")
    reason = reason.mask((reason == "") & ~frame["face_validated"], "face_value_not_validated")
    reason = reason.mask((reason == "") & frame["price_outlier"], "price_outlier")
    reason = reason.mask((reason == "") & frame["model_yield_pct"].isna(), "no_yield_for_price")
    unusable = reason != ""
    tier = np.select(
        [unusable, reconciles, on_otc],
        [TIER_D, TIER_A, TIER_C],
        default=TIER_B,
    )
    frame["trust_tier"] = tier
    frame["tier_reason"] = np.where(
        unusable,
        reason,
        np.select(
            [reconciles, on_otc],
            ["bond reconciles on OTC", "bond has OTC prints that do not reconcile"],
            default="no OTC yield to verify against; modal frequency assumed",
        ),
    )

    frame.loc[unusable, "model_yield_pct"] = np.nan

    otc = otc_rows[otc_rows["reported_yield"].notna() & otc_rows["model_yield"].notna()]
    otc = otc.assign(weight=np.maximum(otc["num_trades"], 1.0))
    for column in ("reported_yield", "model_yield", "price"):
        otc = otc.assign(**{f"w_{column}": otc[column] * otc["weight"]})
    sums = otc.groupby(["isin", "trade_date"])[
        ["weight", "w_reported_yield", "w_model_yield", "w_price"]
    ].sum()
    day = pd.DataFrame(
        {
            "otc_same_day_yield_pct": sums["w_reported_yield"] / sums["weight"] * 100.0,
            "otc_same_day_model_yield_pct": sums["w_model_yield"] / sums["weight"] * 100.0,
            "otc_same_day_price": sums["w_price"] / sums["weight"],
        }
    ).reset_index()
    frame = frame.merge(day, on=["isin", "trade_date"], how="left")
    cap_y = frame["model_yield_pct"]
    frame["gap_vs_otc_bps"] = (cap_y - frame["otc_same_day_yield_pct"]) * 100.0
    frame["price_effect_bps"] = (cap_y - frame["otc_same_day_model_yield_pct"]) * 100.0
    frame["convention_effect_bps"] = (
        frame["otc_same_day_model_yield_pct"] - frame["otc_same_day_yield_pct"]
    ) * 100.0
    frame["price_gap"] = frame["price"] - frame["otc_same_day_price"]
    return frame.drop(
        columns=[
            "coupon",
            "maturity",
            "supported",
            "unsupported_reason",
            "face_validated",
            "face_ambiguous",
            "price_outlier",
        ]
    )
