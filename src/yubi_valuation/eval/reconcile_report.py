r"""Run the pricing reconciliation and write ``docs/pricing_reconciliation.md``.

Usage::

    python -m yubi_valuation.eval.reconcile_report --processed data/processed \
        --report docs/pricing_reconciliation.md

Reads ``trades.csv`` and ``bond_master.csv`` from ``--processed`` (made by
``python -m yubi_valuation load``) and writes, next to them:

* ``yield_targets.csv``: OTC rows of reconciling bonds (the only rows fit to be yield targets);
* ``yield_reconciliation_bonds.csv``: every OTC bond with its status and exclusion reason;
* ``capital_yields.csv``: capital-market rows with computed yields and trust tiers.

The report contains no timestamps; identical inputs give identical bytes.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from yubi_valuation.data.loader import read_bond_master, read_trades
from yubi_valuation.eval.abstention import AbstentionSummary, abstention_summary
from yubi_valuation.eval.capital_yields import TIER_A, TIER_B, TIER_C, TIER_D, TIERS, capital_yields
from yubi_valuation.eval.frequency import build_evidence
from yubi_valuation.eval.reconcile import (
    DEFAULT_FREQUENCY,
    FREQUENCY_PARSIMONY_BPS,
    MIN_DAYS_TO_MATURITY,
    RECONCILE_TOL_BPS,
    ROW_FLAG_BPS,
    SAMPLE_MODULUS,
    TIE_TOLERANCE_BPS,
    Candidate,
    Reconciliation,
    Selection,
    bond_gap_table,
    evaluate,
    make_candidate,
    prepare_otc,
    select_convention,
)
from yubi_valuation.pricing import Compounding, DayCount, TimeBasis


def _table(frame: pd.DataFrame, floats: dict[str, str] | None = None) -> str:
    formats = floats or {}
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    lines = [header, rule]
    for i in range(len(frame)):
        cells = []
        for col in frame.columns:
            value = frame[col].iloc[i]
            if col in formats and pd.notna(value):
                cells.append(format(float(value), formats[col]))
            elif isinstance(value, bool | np.bool_):
                cells.append(str(bool(value)))
            elif isinstance(value, float | np.floating):
                cells.append("" if pd.isna(value) else f"{value:,.2f}")
            elif isinstance(value, int | np.integer):
                cells.append(f"{int(value):,}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _error_row(label: str, gaps: pd.Series) -> dict[str, object]:
    a = gaps.abs().dropna()
    if a.empty:
        return {
            "scope": label,
            "rows": 0,
            "median_bps": np.nan,
            "p90_bps": np.nan,
            "p99_bps": np.nan,
            "within_1bp": np.nan,
            "within_5bp": np.nan,
        }
    return {
        "scope": label,
        "rows": int(a.size),
        "median_bps": float(a.median()),
        "p90_bps": float(a.quantile(0.9)),
        "p99_bps": float(a.quantile(0.99)),
        "within_1bp": float((a <= 1).mean()),
        "within_5bp": float((a <= 5).mean()),
    }


def _describe(cand: Candidate) -> str:
    conv = cand.convention
    times = (
        "fractional coupon periods"
        if conv.time_basis is TimeBasis.PERIOD
        else f"year fractions under {conv.time_day_count.value}"
    )
    return (
        f"{conv.compounding.value} compounding; {'clean' if cand.clean else 'dirty'} price; "
        f"cash-flow times as {times}; accrued interest under {cand.day_count.value}; "
        f"settlement T+{cand.settle_lag} business days; payment dates "
        f"{'adjusted to the next weekday' if cand.calendar else 'unadjusted'}"
    )


def _section_summary(
    sel: Selection, rec: Reconciliation, n_otc: int, abstention: AbstentionSummary
) -> str:
    bonds = rec.bonds
    ok = bonds[bonds["status"] == "reconciles"]
    t = rec.targets
    solved = rec.rows["gap_bps"].abs().dropna()
    return (
        "## 1. Result\n\n"
        f"**Abstention (headline): the engine {abstention.headline()}**\n\n"
        f"**Convention that minimises the gap:** {_describe(rec.candidate)}.\n\n"
        "In words: the reported OTC yield is an *effective annual* yield. It is the rate that "
        "discounts every remaining cash flow by :math:`(1+y)^{-t}`, with :math:`t` the actual "
        "days from the trade date to the payment date divided by 365 (spreadsheet "
        "``XIRR``), and the quoted price is the **clean** price (dirty minus accrued, with "
        "accrued :math:`= c \\times \\text{days since last coupon}/365`). "
        "Coupon dates are the maturity's anniversaries stepped back by the coupon frequency, "
        "**not** moved for weekends or holidays.\n\n"
        "| measure | value |\n|---|---|\n"
        f"| OTC rows with a reported yield | {n_otc:,} |\n"
        f"| rows for which a yield could be solved (supported bonds) | {solved.size:,} |\n"
        f"| median / p90 absolute gap, all solved rows | {solved.median():.2f} / "
        f"{solved.quantile(0.9):.2f} bps |\n"
        f"| bonds reconciling (median gap <= {RECONCILE_TOL_BPS:g} bps) | {len(ok):,} of "
        f"{len(bonds):,} OTC bonds |\n"
        f"| rows kept as yield targets | {len(t):,} |\n"
        f"| median / p90 absolute gap, target rows | {t['gap_bps'].abs().median():.2f} / "
        f"{t['gap_bps'].abs().quantile(0.9):.2f} bps |\n"
        f"| coupon frequency | not in the data; inferred per bond (section 3); for capital "
        f"rows inferred as of the trade date from earlier OTC prints only |\n\n"
    )


def _section_search(sel: Selection) -> str:
    s1_raw, s2_raw = sel.stage1, sel.stage2
    s1 = s1_raw.copy()
    s2 = s2_raw.head(8).copy()
    s2["within_0.05bp"] = s2["within_0.05bp"] * 100
    s1["bonds_reconciling"] = s1["bonds_reconciling"] * 100
    clean = s1_raw[s1_raw["price"] == "clean"]
    annual = float(clean[clean["compounding"] == "annual"]["bonds_reconciling"].max()) * 100
    periodic = float(clean[clean["compounding"] == "periodic"]["bonds_reconciling"].max()) * 100
    dirty = float(s1_raw[s1_raw["price"] == "dirty"]["bonds_reconciling"].max()) * 100
    frac = s2_raw[s2_raw["cash_flow_times"] == "year fractions"]
    periods = s2_raw[s2_raw["cash_flow_times"] == "periods"]
    unadjusted = s2_raw[~s2_raw["payments_adjusted"]]
    adjusted = s2_raw[s2_raw["payments_adjusted"]]
    best = s2_raw.iloc[0]
    lag_medians = (
        unadjusted[
            (unadjusted["day_count"] == best["day_count"])
            & (unadjusted["cash_flow_times"] == best["cash_flow_times"])
        ]
        .sort_values("settle_lag")["median_gap_bps"]
        .tolist()
    )
    lag_text = ", ".join(f"T+{i} {v:.3f}" for i, v in enumerate(lag_medians))
    return (
        "## 2. How the convention was found\n\n"
        "Nothing was assumed. Candidates were scored on a deterministic sample of well-behaved "
        f"bonds (SHA-1 bucket of the ISIN, 1 in {SAMPLE_MODULUS}): fixed coupon, more than "
        f"{MIN_DAYS_TO_MATURITY} days to maturity, no price or yield outlier. "
        f"{sel.sample_bonds:,} bonds were in the sample. Coupon frequency (1, 2, 4 or 12) is "
        "not reported, so every bond was scored at its best frequency.\n\n"
        "**Stage 1: structure.** Share of sampled bonds whose median absolute gap is within "
        f"{RECONCILE_TOL_BPS:g} bps.\n\n"
        + _table(
            s1.rename(columns={"bonds_reconciling": "bonds_reconciling_%"}),
            {"bonds_reconciling_%": ".1f", "median_best_gap_bps": ".2f"},
        )
        + f"\nAnnual compounding reconciles up to {annual:.0f} % of bonds, periodic "
        f"compounding at the coupon frequency up to {periodic:.0f} %: the yield compounds "
        "**annually**, even for bonds that pay several coupons a year. Clean prices reconcile "
        f"and dirty prices at most {dirty:.0f} %: the quoted price is **clean**. The two time "
        "bases are close in this stage because it only asks whether a bond is within "
        f"{RECONCILE_TOL_BPS:g} bps; stage 2 uses a sharper test.\n\n"
        f"**Stage 2: calendar.** {sel.reconciling_in_sample:,} sampled bonds reconcile in "
        "stage 1. Among them, only *single-trade* rows (``num_trades == 1``) are used: there "
        "the reported yield is that one trade's yield, so the gap is not diluted by "
        "averaging. Score = median absolute gap in bps (best eight of "
        f"{len(s2_raw)} shown).\n\n"
        + _table(
            s2.rename(columns={"within_0.05bp": "within_0.05bp_%"}),
            {"median_gap_bps": ".3f", "within_0.05bp_%": ".1f"},
        )
        + f"\nCandidates within {TIE_TOLERANCE_BPS:g} bps of the best are tied: "
        + "; ".join(sel.tied)
        + ". A tie is broken by a fixed prior (unadjusted payments, then 30/360 before ACT, "
        "then the smaller settlement lag), not by chance.\n\n"
        f"Reading the table: the best year-fraction time basis has a median gap of "
        f"{frac['median_gap_bps'].min():.3f} bps against {periods['median_gap_bps'].min():.3f} "
        f"for fractional coupon periods; moving payment dates for weekends gives "
        f"{adjusted['median_gap_bps'].min():.3f} at best against "
        f"{unadjusted['median_gap_bps'].min():.3f} unadjusted, so the reported yields use "
        f"the scheduled dates. For the winning day count the settlement lag gives "
        f"{lag_text} (median gap in bps).\n\n"
    )


def _section_frequency(rec: Reconciliation) -> str:
    ok = rec.bonds[rec.bonds["status"] == "reconciles"]
    counts = ok["inferred_frequency"].value_counts().sort_index()
    table = pd.DataFrame(
        {
            "coupons_per_year": counts.index.astype(int),
            "bonds": counts.to_numpy(),
            "share": (counts / counts.sum() * 100).to_numpy(),
        }
    )
    err = rec.frequency_error
    wrong = err[err > FREQUENCY_PARSIMONY_BPS]
    return (
        "## 3. Coupon frequency\n\n"
        "The extract has no coupon frequency. It is inferred per bond as the smallest of "
        f"1, 2, 4, 12 whose median gap is within {FREQUENCY_PARSIMONY_BPS:g} bps of the best. "
        "Distribution among reconciling bonds:\n\n"
        + _table(table, {"share": ".1f"})
        + f"\nIf the default of {DEFAULT_FREQUENCY} coupon a year were assumed for every "
        f"reconciling bond instead, the median absolute error would be {err.median():.2f} bps "
        f"and the p90 {err.quantile(0.9):.1f} bps; for the {len(wrong):,} bonds where it is "
        f"wrong ({len(wrong) / max(len(err), 1):.0%} of them) the median error is "
        f"{wrong.median():.1f} bps. **Frequency, not day count, is the dominant source of "
        "yield error.** It is inferred from reported yields, so it is look-ahead for any "
        "backtest: infer it as of the valuation date.\n\n"
    )


def _outlier_text(rec: Reconciliation) -> str:
    """Where do the odd prices (clean price outside 50-150) sit?"""
    rows = rec.rows
    status = rows["isin"].map(rec.bonds.set_index("isin")["status"])
    out = rows[rows["price_outlier"]]
    st = status[rows["price_outlier"]]
    category = np.where(
        ~out["supported"],
        "unsupported instrument",
        np.where(st == "reconciles", "reconciling bond", "non-reconciling bond"),
    )
    table = (
        out.assign(category=category)
        .groupby("category")
        .agg(
            rows=("isin", "size"),
            bonds=("isin", "nunique"),
            median_abs_gap_bps=("abs_gap_bps", "median"),
        )
        .reset_index()
        .sort_values("rows", ascending=False)
    )
    n_ok = int((category == "reconciling bond").sum())
    return (
        f"**Odd prices.** {len(out):,} OTC rows have a clean price outside 50-150. "
        f"{n_ok:,} of them belong to bonds that reconcile; the rest sit in instruments the "
        "master already abstains on or in bonds that do not reconcile (a price far from par "
        "usually means part-paid, amortised or deep-discount paper, for which a bullet "
        "schedule is wrong):\n\n" + _table(table, {"median_abs_gap_bps": ".1f"}) + "\n"
    )


def _section_errors(rec: Reconciliation) -> str:
    rows = rec.rows
    bonds = rec.bonds.set_index("isin")
    status = rows["isin"].map(bonds["status"])
    recon_rows = rows[status == "reconciles"]
    other = rows[(status == "excluded") & rows["gap_bps"].notna()]
    entries = [
        _error_row("all solved rows", rows["gap_bps"]),
        _error_row("rows of reconciling bonds", recon_rows["gap_bps"]),
        _error_row("rows of non-reconciling supported bonds", other["gap_bps"]),
    ]
    years = recon_rows["days_to_maturity"] / 365.0
    buckets = pd.cut(years, [0, 0.5, 1, 2, 3, 5, 10, 1000])
    for interval, group in recon_rows.groupby(buckets, observed=True):
        entries.append(_error_row(f"reconciling, maturity {interval}y", group["gap_bps"]))
    for freq, group in recon_rows.groupby("frequency"):
        entries.append(_error_row(f"reconciling, {int(freq)} coupon(s) a year", group["gap_bps"]))
    table = pd.DataFrame(entries)
    table["within_1bp"] *= 100
    table["within_5bp"] *= 100
    return (
        "## 4. Size of the gap\n\n"
        "Absolute gap :math:`|\\hat y - y_\\text{reported}|` in bps, where :math:`\\hat y` is "
        "solved from the reported price (Newton with bracketed bisection, tolerance 1e-12).\n\n"
        + _table(
            table.rename(columns={"within_1bp": "within_1bp_%", "within_5bp": "within_5bp_%"}),
            {
                "median_bps": ".2f",
                "p90_bps": ".2f",
                "p99_bps": ".1f",
                "within_1bp_%": ".1f",
                "within_5bp_%": ".1f",
            },
        )
        + "\nA given price error moves the yield more when the duration is small, which is "
        "consistent with the larger gaps at short maturities.\n\n" + _outlier_text(rec)
    )


def _alternatives_text(rec: Reconciliation) -> str:
    """Re-test the unexplained exclusions under other global conventions."""
    bonds = rec.bonds
    open_reasons = ("structural_offset", "dispersed_gap", "single_print_uncorroborated")
    isins = set(bonds.loc[bonds["reason"].isin(open_reasons), "isin"])
    sub = rec.rows[rec.rows["isin"].isin(isins) & rec.rows["coupon"].notna()]
    sub = sub.reset_index(drop=True)
    variants = {
        "periodic compounding": make_candidate(
            DayCount.ACT_365F, Compounding.PERIODIC, TimeBasis.DAY_COUNT, True, 0
        ),
        "coupon periods on 30/360": make_candidate(
            DayCount.THIRTY_360_US, Compounding.ANNUAL, TimeBasis.PERIOD, True, 0
        ),
        "dirty price": make_candidate(
            DayCount.ACT_365F, Compounding.ANNUAL, TimeBasis.DAY_COUNT, False, 0
        ),
    }
    shares = {
        name: float((bond_gap_table(sub, cand).min(axis=1) <= RECONCILE_TOL_BPS).mean())
        for name, cand in variants.items()
    }
    listed = "; ".join(f"{name} {share:.0%}" for name, share in shares.items())
    return (
        f"The {len(isins):,} bonds whose cause is not already known from the bond master "
        "(structural offset, dispersed gap, single print) were re-tested under other global "
        f"conventions, each at the best coupon frequency; share that would reconcile: {listed}. "
        "So no alternative convention rescues them. Their issuers (see the table below) are "
        "largely small finance and microfinance lenders; monthly or quarterly amortisation "
        "would explain a one-signed offset, but the extract cannot show it"
    )


def _section_excluded(rec: Reconciliation) -> str:
    bonds = rec.bonds
    rows = rec.rows
    row_counts = rows["isin"].map(bonds.set_index("isin")["reason"]).value_counts()
    ex = bonds[bonds["status"] == "excluded"]
    by_reason = ex.groupby("reason").agg(bonds=("isin", "size"), rows=("n_rows", "sum"))
    by_reason = by_reason.sort_values(["bonds", "rows"], ascending=False).reset_index()
    explanations = {
        "structural_offset": (
            "Gap has one sign (>= 80 % of rows) and moves by <= "
            f"{ROW_FLAG_BPS:g} bps between rows: the cash flows differ from the master "
            "(typically amortisation, a call or put, a wrong coupon, or irregular coupon dates)."
        ),
        "dispersed_gap": "Gap changes sign or size from day to day: averaged trades or bad prints.",
        "single_print_uncorroborated": (
            "Only one row; a structural cause cannot be told from a bad print."
        ),
        "short_dated_under_90_days": (
            f"Every print is within {MIN_DAYS_TO_MATURITY} days of maturity, where the yield is "
            "hypersensitive to rounding and stub conventions."
        ),
        "matured_at_settlement": "Maturity on or before the settlement date.",
        "no_yield_reproduces_price": "No admissible yield reproduces the price.",
    }
    table = by_reason.copy()
    table["explanation"] = [
        explanations.get(r, "Instrument the pricer abstains on (bond master rule).")
        for r in table["reason"]
    ]
    top = (
        ex[~ex["reason"].str.startswith("unsupported")]
        .sort_values(["n_trades", "isin"], ascending=[False, True])
        .head(20)[
            [
                "isin",
                "issuer",
                "reason",
                "coupon_pct",
                "maturity",
                "inferred_frequency",
                "median_gap_bps",
                "n_rows",
            ]
        ]
        .copy()
    )
    top["maturity"] = pd.to_datetime(top["maturity"]).dt.strftime("%Y-%m-%d")
    top["issuer"] = top["issuer"].str.slice(0, 38)
    return (
        "## 5. Bonds that do not reconcile\n\n"
        f"{len(ex):,} of {len(bonds):,} OTC bonds are excluded from the yield targets, "
        f"carrying {int(row_counts.drop('', errors='ignore').sum()):,} OTC rows. "
        "Every one is listed with its reason in "
        "`data/processed/yield_reconciliation_bonds.csv`.\n\n"
        + _table(table)
        + "\n"
        + _alternatives_text(rec)
        + "\n\n"
        "Largest non-reconciling bonds by number of trades (supported instruments only):\n\n"
        + _table(top, {"coupon_pct": ".2f", "median_gap_bps": ".1f"})
        + "\n"
    )


def _section_targets(rec: Reconciliation, n_otc: int) -> str:
    rows = rec.rows
    bonds = rec.bonds.set_index("isin")
    reason = rows["isin"].map(bonds["reason"])
    status = rows["isin"].map(bonds["status"])
    in_targets = len(rec.targets)
    unsolved = int(((status == "reconciles") & rows["gap_bps"].isna()).sum())
    table = pd.DataFrame(
        [
            {"step": "OTC rows with a reported yield", "rows": n_otc},
            {
                "step": "- excluded: bond does not reconcile (any reason, section 5)",
                "rows": int((status == "excluded").sum()),
            },
            {"step": "- excluded: reconciling bond, row has no solvable yield", "rows": unsolved},
            {"step": "= rows kept as yield targets", "rows": in_targets},
        ]
    )
    check = n_otc - int((status == "excluded").sum()) - unsolved
    assert check == in_targets, "target reconciliation does not add up"
    flagged = int(rec.targets["row_gap_flag"].sum())
    del reason
    return (
        "## 6. Yield targets and the exclusion log\n\n"
        + _table(table)
        + f"\nThe row count reconciles exactly ({n_otc:,} - excluded = {in_targets:,}). "
        f"Inside the kept rows, {flagged:,} ({flagged / max(in_targets, 1):.1%}) have an "
        f"individual gap above {ROW_FLAG_BPS:g} bps and carry `row_gap_flag = True` in "
        "`data/processed/yield_targets.csv`; they are kept (their bond reconciles) but a "
        "model may want to down-weight them. Nothing is excluded silently: the bond-level "
        "log is `yield_reconciliation_bonds.csv`, with `status` and `reason`.\n\n"
    )


def _section_capital(rec: Reconciliation) -> str:
    cap = rec.capital
    rows = []
    for tier in TIERS:
        part = cap[cap["trust_tier"] == tier]
        same_day = part[part["gap_vs_otc_bps"].notna()]
        rows.append(
            {
                "tier": tier,
                "rows": len(part),
                "share_%": len(part) / max(len(cap), 1) * 100,
                "bonds": part["isin"].nunique(),
                "with_same_day_otc": len(same_day),
                "median_abs_price_gap": float(same_day["price_gap"].abs().median())
                if len(same_day)
                else np.nan,
                "median_abs_gap_bps": float(same_day["gap_vs_otc_bps"].abs().median())
                if len(same_day)
                else np.nan,
                "p90_abs_gap_bps": float(same_day["gap_vs_otc_bps"].abs().quantile(0.9))
                if len(same_day)
                else np.nan,
                "median_abs_convention_bps": float(same_day["convention_effect_bps"].abs().median())
                if len(same_day)
                else np.nan,
            }
        )
    d_reasons = cap[cap["trust_tier"] == TIER_D]["tier_reason"].value_counts().reset_index()
    d_reasons.columns = ["reason", "rows"]
    err = rec.frequency_error
    a_rows = cap[(cap["trust_tier"] == TIER_A) & cap["gap_vs_otc_bps"].notna()]
    conv_share = float(
        a_rows["convention_effect_bps"].abs().median() / a_rows["gap_vs_otc_bps"].abs().median()
    )
    return (
        "## 7. How far to trust capital-market yields\n\n"
        "Capital rows report a yield of 0 (never a measurement), so every capital yield is "
        "*computed* from the price per 100 with the convention above. Whether that is "
        "trustworthy depends on three things: the convention (verified above on OTC), the "
        "coupon frequency (inferred, not reported) and the face value (inferred, not reported, "
        "which changes the price per 100). Each row gets a tier "
        "(`data/processed/capital_yields.csv`):\n\n"
        f"* **{TIER_A}**: the bond reconciles on OTC and its face value is validated. The "
        "convention is verified for this bond.\n"
        f"* **{TIER_B}**: supported, face validated, but no OTC yield to check the frequency "
        f"against; the frequency is the modal one of earlier OTC bonds and the row is flagged "
        f"`wider_uncertainty`. Expected "
        f"error from that assumption alone: median {err.median():.1f} bps, p90 "
        f"{err.quantile(0.9):.0f} bps (measured on reconciling OTC bonds).\n"
        f"* **{TIER_C}**: the bond has OTC prints and the convention failed on them. Do not "
        "use.\n"
        f"* **{TIER_D}**: unsupported instrument, ambiguous or unvalidated face value, price "
        "outlier or matured. No yield is computed (`model_yield_pct` is empty).\n\n"
        + _table(
            pd.DataFrame(rows),
            {
                "share_%": ".1f",
                "median_abs_price_gap": ".2f",
                "median_abs_gap_bps": ".1f",
                "p90_abs_gap_bps": ".0f",
                "median_abs_convention_bps": ".2f",
            },
        )
        + "\nCross-check against OTC: for a capital row whose bond also traded OTC the same "
        "day, `gap = capital-computed yield - OTC reported yield` splits exactly into a "
        "*price effect* (capital price vs OTC price, both converted with the same convention) "
        "and a *convention effect* (the OTC reconciliation gap of that bond-day). "
        "`median_abs_convention_bps` is the second part; "
        "`median_abs_price_gap` is the capital-minus-OTC price difference in points per 100. "
        f"For tier A the median convention effect is {conv_share:.1%} of the median gap.\n\n"
        "**Reading this.** The convention is not what separates capital yields from OTC "
        "yields: its share of the gap is the small `median_abs_convention_bps`. What "
        "separates them is that the two venues print *different prices* for the same bond on "
        "the same day (the `median_abs_price_gap` column), and a price difference of that size "
        "is a yield difference of tens of bps at these durations. A capital yield is therefore "
        "a correct yield *of the capital price*, but it is not an unbiased estimate of the "
        "yield the OTC market would print.\n\n"
        "Why capital rows are `D_unusable`:\n\n" + _table(d_reasons) + "\n"
        "**Decision.** (1) Capital yields in tier A are trustworthy as yields of capital "
        "prices; do not pool them with OTC yields as one target without a venue term or a "
        "wider noise variance. (2) Tier B yields carry the extra frequency uncertainty above "
        "and no verification: use only as soft targets with that uncertainty added. (3) Tiers "
        "C and D are excluded from targets.\n\n"
    )


def _section_caveats() -> str:
    return (
        "## 8. Caveats\n\n"
        "* **Look-ahead.** The convention and the per-bond frequencies in sections 2, 3 and "
        "the OTC targets were chosen on the whole 21 Oct - 4 Dec window: that is a "
        "reconciliation diagnostic, not a backtest. Frequencies used to compute capital-market "
        "yields are inferred as of each row's trade date from strictly earlier OTC prints "
        "(`yubi_valuation.eval.frequency`; a bond with no usable history gets the modal "
        "frequency and `wider_uncertainty = True`). The tier label is a full-sample property of "
        "the bond.\n"
        "* **Averaged yields.** The reported yield is a weighted average over a day's trades "
        "that may be at different prices; averaging in price and in yield differs slightly, "
        "which sets a floor of a few tenths of a bp on multi-trade rows.\n"
        "* **Holiday calendar.** The bundled Indian calendar is a stub of fixed-date holidays. "
        "It is not used by the chosen convention (payment dates are unadjusted), and the "
        "settlement lag is evaluated on weekdays only.\n"
        "* **Coupon schedule.** Dates are generated backwards from maturity. Bonds whose "
        "coupon dates are not anniversaries of maturity, and amortising bonds, appear as "
        "non-reconciling.\n"
    )


def render_report(
    rec: Reconciliation, sel: Selection, n_otc: int, abstention: AbstentionSummary
) -> str:
    """Render ``docs/pricing_reconciliation.md`` (deterministic, no timestamps)."""
    return (
        "# Pricing reconciliation\n\n"
        "Generated by `python -m yubi_valuation.eval.reconcile_report`. Every number is "
        "computed from the loaded files; regenerate rather than edit.\n\n"
        "Question: for OTC bonds that report both a Weighted Average Price and a Weighted "
        "Average Yield, which price-yield convention turns one into the other? A first check "
        "with a textbook convention (30/360, semi-annual compounding, clean price) gave gaps "
        "of hundreds of bps; this report finds the convention empirically and says which "
        "bonds still do not reconcile.\n\n"
        + _section_summary(sel, rec, n_otc, abstention)
        + _section_search(sel)
        + _section_frequency(rec)
        + _section_errors(rec)
        + _section_excluded(rec)
        + _section_targets(rec, n_otc)
        + _section_capital(rec)
        + _section_caveats()
    )


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")


def run(processed: Path, report: Path) -> Reconciliation:
    """Run the full reconciliation and write the report and CSV files."""
    trades = read_trades(processed / "trades.csv")
    master = read_bond_master(processed / "bond_master.csv")
    otc = prepare_otc(trades, master)
    sel = select_convention(otc)
    rows, bonds, targets, freq_error = evaluate(otc, sel.chosen)
    evidence = build_evidence(otc, sel.chosen)
    capital = capital_yields(trades, master, rows, bonds, sel.chosen, evidence)
    rec = Reconciliation(sel.chosen, rows, bonds, targets, capital, freq_error)

    out_bonds = bonds.copy()
    out_bonds["maturity"] = pd.to_datetime(out_bonds["maturity"]).dt.strftime("%Y-%m-%d")
    _write_csv(out_bonds.sort_values("isin"), processed / "yield_reconciliation_bonds.csv")
    _write_csv(targets, processed / "yield_targets.csv")
    out_cap = capital.copy()
    out_cap["trade_date"] = out_cap["trade_date"].dt.strftime("%Y-%m-%d")
    _write_csv(out_cap, processed / "capital_yields.csv")

    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        render_report(rec, sel, len(otc), abstention_summary(trades, master)),
        encoding="utf-8",
        newline="\n",
    )
    return rec


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(prog="yubi_valuation.eval.reconcile_report")
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--report", type=Path, default=Path("docs/pricing_reconciliation.md"))
    args = parser.parse_args(argv)
    for name in ("trades.csv", "bond_master.csv"):
        if not (args.processed / name).is_file():
            print(
                f"error: {args.processed / name} not found; run "
                "`python -m yubi_valuation load --raw data/raw --out data/processed` first",
            )
            return 2
    rec = run(args.processed, args.report)
    ok = int((rec.bonds["status"] == "reconciles").sum())
    print(
        f"convention: {_describe(rec.candidate)}\n"
        f"{ok} of {len(rec.bonds)} OTC bonds reconcile; {len(rec.targets)} target rows; "
        f"report -> {args.report}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
