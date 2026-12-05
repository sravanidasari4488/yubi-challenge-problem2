r"""Reconcile the pricing library against the reported OTC yields.

The OTC segment reports both a weighted average price :math:`P` (clean, per 100) and a
weighted average yield :math:`y_\text{rep}`. For every OTC row this module solves the yield
:math:`\hat y` that reproduces :math:`P` under a candidate convention and measures

.. math:: \text{gap} = 10^4\,(\hat y - y_\text{rep}) \quad \text{(basis points)}.

The convention is **found empirically** in two stages on a deterministic sample of bonds
that look easy (fixed coupon, more than 90 days to maturity, no price or yield outlier):

1. *Structure*: compounding (effective annual vs coupon-frequency), clean vs dirty price and
   the time basis of the cash flows. Score = share of bonds whose median absolute gap is
   within :data:`RECONCILE_TOL_BPS`, each bond taking its best coupon frequency.
2. *Calendar*: day count, settlement lag (T+0/T+1/T+2) and time basis. Score = median
   absolute gap on the bonds that reconcile. Candidates within :data:`TIE_TOLERANCE_BPS` of
   the best are *tied*; the tie is broken by a fixed prior (FIMMDA's 30/360, T+0, fractional
   periods), never by a coin flip.

Coupon frequency is not in the data, so it is inferred per bond: the smallest of 1, 2, 4, 12
whose median gap is within :data:`FREQUENCY_PARSIMONY_BPS` of the best.

A bond *reconciles* if its median absolute gap is at most :data:`RECONCILE_TOL_BPS`. Bonds
that do not are excluded from the yield targets and logged with a reason.

Everything is deterministic: the sample is chosen by a SHA-1 bucket of the ISIN.
"""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from yubi_valuation.pricing import (
    BusinessDayConvention,
    Compounding,
    DayCount,
    HolidayCalendar,
    TimeBasis,
    YieldConvention,
    yield_from_price_batch,
)

RECONCILE_TOL_BPS = 5.0
"""A bond reconciles if its median absolute gap is at most this many bps."""

ROW_FLAG_BPS = 25.0
"""A row of a reconciling bond is flagged if its own absolute gap exceeds this."""

TIE_TOLERANCE_BPS = 0.05
"""Candidates whose median gap is within this of the best are considered tied."""

FREQUENCY_PARSIMONY_BPS = 0.5
"""The smallest frequency within this of the best median gap is preferred."""

FREQUENCIES = (1, 2, 4, 12)
MIN_DAYS_TO_MATURITY = 90
SAMPLE_MODULUS = 3
SAMPLE_ROWS_PER_BOND = 12
CHUNK_ROWS = 3000
DEFAULT_FREQUENCY = 1

FloatArray = npt.NDArray[np.float64]

DAY_COUNT_PRIOR = (
    DayCount.THIRTY_360_US,
    DayCount.THIRTY_360_EU,
    DayCount.THIRTY_360_ISDA,
    DayCount.ACT_365F,
    DayCount.ACT_ACT_ISDA,
    DayCount.ACT_ACT_ICMA,
)
"""Day counts in order of prior preference (30/360 is FIMMDA's corporate-bond basis)."""


@dataclass(frozen=True)
class Candidate:
    """A pricing convention to test.

    Attributes:
        day_count: Day count for accrued interest and the coupon-period fraction.
        convention: Yield convention.
        clean: True if the reported price is clean.
        settle_lag: Settlement lag in business days after the trade date.
        calendar: Calendar used to move payment dates (``None``: unadjusted).
        business_day: Business-day convention used with ``calendar``.
    """

    day_count: DayCount
    convention: YieldConvention
    clean: bool = True
    settle_lag: int = 0
    calendar: HolidayCalendar | None = None
    business_day: BusinessDayConvention = BusinessDayConvention.FOLLOWING

    @property
    def label(self) -> str:
        """Short human-readable description."""
        basis = "period" if self.convention.time_basis is TimeBasis.PERIOD else "daycount"
        price = "clean" if self.clean else "dirty"
        return (
            f"{self.convention.compounding.value}, {price}, {basis}, "
            f"{self.day_count.value}, T+{self.settle_lag}"
        )


@dataclass(frozen=True)
class Selection:
    """Result of the two-stage convention search.

    Attributes:
        chosen: The selected candidate.
        stage1: Structure candidates with their scores.
        stage2: Calendar candidates with their scores (best first).
        tied: Labels of the stage-2 candidates tied with the best.
        sample_bonds: Number of bonds in the search sample.
        reconciling_in_sample: Bonds of the sample that reconcile under the stage-1 winner.
    """

    chosen: Candidate
    stage1: pd.DataFrame
    stage2: pd.DataFrame
    tied: list[str]
    sample_bonds: int
    reconciling_in_sample: int


@dataclass(frozen=True)
class Reconciliation:
    """Full reconciliation output.

    Attributes:
        candidate: The convention used.
        rows: One row per OTC trade row with a reported yield, with its gap where solvable.
        bonds: One row per bond with status and reason.
        targets: The rows kept as yield targets (bonds that reconcile).
        capital: Capital-market rows with computed yield and trust tier.
        frequency_error: Absolute gap in bps of a wrong default frequency, per reconciling bond.
    """

    candidate: Candidate
    rows: pd.DataFrame
    bonds: pd.DataFrame
    targets: pd.DataFrame
    capital: pd.DataFrame
    frequency_error: pd.Series


def _bucket(isin: str, modulus: int) -> int:
    return int(hashlib.sha1(isin.encode("ascii")).hexdigest(), 16) % modulus


def prepare_otc(trades: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """OTC rows with a reported yield, joined to the bond master.

    Output columns: ``isin, trade_date, exchange, price, reported_yield`` (decimal),
    ``num_trades, coupon`` (decimal), ``maturity, supported, unsupported_reason, issuer,
    price_outlier, yield_outlier``. Sorted by ``isin, trade_date, exchange``.
    """
    otc = trades[(trades["segment"] == "otc") & trades["yield_is_reported"].astype(bool)]
    info = master[
        ["isin", "issuer", "coupon_pct", "maturity_date", "is_supported", "unsupported_reason"]
    ]
    merged = otc.merge(info, on="isin", how="left")
    out = pd.DataFrame(
        {
            "isin": merged["isin"].astype(str),
            "trade_date": pd.to_datetime(merged["trade_date"]),
            "exchange": merged["exchange"].astype(str),
            "price": merged["price"].astype(float),
            "reported_yield": merged["yield"].astype(float) / 100.0,
            "num_trades": merged["num_trades"].astype(float),
            "coupon": merged["coupon_pct"].astype(float) / 100.0,
            "maturity": pd.to_datetime(merged["maturity_date"]),
            "supported": merged["is_supported"].fillna(False).astype(bool),
            "unsupported_reason": merged["unsupported_reason"].fillna("").astype(str),
            "issuer": merged["issuer"].fillna("").astype(str),
            "price_outlier": merged["is_price_outlier"].astype(bool),
            "yield_outlier": merged["is_yield_outlier"].astype(bool),
        }
    )
    return out.sort_values(["isin", "trade_date", "exchange"], kind="stable").reset_index(drop=True)


def _settle(trade_dates: pd.Series, lag: int) -> npt.NDArray[np.datetime64]:
    days = trade_dates.to_numpy().astype("datetime64[D]")
    return HolidayCalendar.weekends_only().add_business_days(days, lag)


def implied_yields(
    rows: pd.DataFrame, frequency: npt.NDArray[np.int64], candidate: Candidate
) -> FloatArray:
    """Yield (decimal) that reproduces each row's price; NaN where none exists.

    Rows are solved in chunks sorted by maturity so the cash-flow grid stays narrow. Rows
    with a missing coupon or maturity, a maturity on or before settlement, or a
    non-positive price are NaN.
    """
    n = len(rows)
    out = np.full(n, np.nan)
    settle = _settle(rows["trade_date"], candidate.settle_lag)
    maturity = rows["maturity"].to_numpy().astype("datetime64[D]")
    coupon = rows["coupon"].to_numpy(dtype=float)
    price = rows["price"].to_numpy(dtype=float)
    valid = (
        np.isfinite(coupon)
        & ~np.isnat(maturity)
        & (maturity > settle)
        & (price > 0)
        & np.isfinite(price)
    )
    order = np.flatnonzero(valid)
    order = order[np.argsort(maturity[order], kind="stable")]
    for freq in FREQUENCIES:
        idx_all = order[frequency[order] == freq]
        for start in range(0, idx_all.size, CHUNK_ROWS):
            idx = idx_all[start : start + CHUNK_ROWS]
            out[idx] = yield_from_price_batch(
                maturity[idx],
                settle[idx],
                coupon[idx],
                price[idx],
                freq,
                day_count=candidate.day_count,
                convention=candidate.convention,
                clean=candidate.clean,
                calendar=candidate.calendar,
                business_day=candidate.business_day,
                on_fail="nan",
            )
    return out


def gap_bps(
    rows: pd.DataFrame, frequency: int | npt.NDArray[np.int64], cand: Candidate
) -> FloatArray:
    r"""Signed gap :math:`10^4(\hat y - y_\text{rep})` for every row under one convention."""
    freq = np.broadcast_to(np.asarray(frequency, dtype=np.int64), (len(rows),))
    reported = rows["reported_yield"].to_numpy(dtype=float)
    return np.asarray((implied_yields(rows, freq, cand) - reported) * 1e4, dtype=np.float64)


def bond_gap_table(rows: pd.DataFrame, cand: Candidate) -> pd.DataFrame:
    """Median absolute gap per bond for each coupon frequency (columns 1, 2, 4, 12)."""
    columns = {}
    for freq in FREQUENCIES:
        gap = np.abs(gap_bps(rows, freq, cand))
        columns[freq] = pd.Series(gap, index=rows["isin"].to_numpy())
    frame = pd.DataFrame(columns)
    return frame.groupby(level=0).median()


def choose_frequency(table: pd.DataFrame) -> pd.Series:
    """Smallest frequency whose median gap is within the parsimony band of the best."""
    best = table.min(axis=1)
    chosen = pd.Series(DEFAULT_FREQUENCY, index=table.index, dtype="int64")
    for freq in reversed(FREQUENCIES):
        ok = table[freq] <= best + FREQUENCY_PARSIMONY_BPS
        chosen[ok] = freq
    return chosen


def easy_bonds(otc: pd.DataFrame) -> pd.DataFrame:
    """Rows of well-behaved bonds: fixed coupon, more than 90 days to maturity, no outliers."""
    days = (otc["maturity"] - otc["trade_date"]).dt.days
    easy = (
        otc["supported"]
        & (otc["coupon"] > 0)
        & (days > MIN_DAYS_TO_MATURITY)
        & ~otc["price_outlier"]
        & ~otc["yield_outlier"]
    )
    frame = otc[easy]
    keep = frame["isin"].map(lambda s: _bucket(s, SAMPLE_MODULUS) == 0)
    return frame[keep].reset_index(drop=True)


def make_candidate(
    day_count: DayCount,
    compounding: Compounding,
    basis: TimeBasis,
    clean: bool,
    settle_lag: int,
    adjust_payments: bool = False,
) -> Candidate:
    """Build a candidate; with ``DAY_COUNT`` time the cash-flow times use the same day count.

    ``ACT_ACT_ICMA`` cannot measure time between arbitrary dates, so ``ACT_ACT_ISDA`` stands
    in for it there. ``adjust_payments`` moves payment dates to the next weekday.
    """
    time_dc = DayCount.ACT_ACT_ISDA if day_count is DayCount.ACT_ACT_ICMA else day_count
    return Candidate(
        day_count,
        YieldConvention(compounding, basis, time_dc),
        clean,
        settle_lag,
        HolidayCalendar.weekends_only() if adjust_payments else None,
        BusinessDayConvention.FOLLOWING,
    )


def select_convention(otc: pd.DataFrame) -> Selection:
    """Run the two-stage convention search (module docstring)."""
    sample = easy_bonds(otc)
    capped = sample.groupby("isin").head(SAMPLE_ROWS_PER_BOND).reset_index(drop=True)

    stage1_rows = []
    for compounding, clean, basis in itertools.product(
        (Compounding.ANNUAL, Compounding.PERIODIC),
        (True, False),
        (TimeBasis.PERIOD, TimeBasis.DAY_COUNT),
    ):
        day_count = DayCount.THIRTY_360_US if basis is TimeBasis.PERIOD else DayCount.ACT_365F
        cand = make_candidate(day_count, compounding, basis, clean, 0)
        best = bond_gap_table(capped, cand).min(axis=1)
        stage1_rows.append(
            {
                "compounding": compounding.value,
                "price": "clean" if clean else "dirty",
                "cash_flow_times": "periods, 30/360" if basis is TimeBasis.PERIOD else "ACT/365F",
                "bonds_reconciling": float((best <= RECONCILE_TOL_BPS).mean()),
                "median_best_gap_bps": float(best.median()),
            }
        )
    stage1 = pd.DataFrame(stage1_rows).sort_values(
        ["bonds_reconciling", "median_best_gap_bps"], ascending=[False, True], kind="stable"
    )
    top = stage1.iloc[0]
    compounding = Compounding(top["compounding"])
    clean = top["price"] == "clean"

    reference = make_candidate(DayCount.ACT_365F, compounding, TimeBasis.DAY_COUNT, clean, 0)
    table = bond_gap_table(capped, reference)
    frequency = choose_frequency(table)
    reconciling = table.index[table.min(axis=1) <= RECONCILE_TOL_BPS]
    prints = sample[sample["isin"].isin(reconciling) & (sample["num_trades"] == 1)]
    prints = prints.reset_index(drop=True)
    freq_row = prints["isin"].map(frequency).to_numpy(dtype=np.int64)

    stage2_rows = []
    for dc, lag, basis, adjust in itertools.product(
        DAY_COUNT_PRIOR, (0, 1, 2), (TimeBasis.PERIOD, TimeBasis.DAY_COUNT), (False, True)
    ):
        cand = make_candidate(dc, compounding, basis, clean, lag, adjust)
        gap = np.abs(implied_yields(prints, freq_row, cand) - prints["reported_yield"]) * 1e4
        stage2_rows.append(
            {
                "day_count": dc.value,
                "cash_flow_times": "periods" if basis is TimeBasis.PERIOD else "year fractions",
                "settle_lag": lag,
                "payments_adjusted": adjust,
                "median_gap_bps": float(np.nanmedian(gap)),
                "within_0.05bp": float(np.nanmean(gap <= 0.05)),
                "_prior": (
                    int(adjust),
                    DAY_COUNT_PRIOR.index(dc),
                    lag,
                    0 if basis is TimeBasis.PERIOD else 1,
                ),
                "_dc": dc,
                "_basis": basis,
            }
        )
    stage2 = pd.DataFrame(stage2_rows).sort_values("median_gap_bps", kind="stable")
    best_gap = float(stage2["median_gap_bps"].iloc[0])
    tied = stage2[stage2["median_gap_bps"] <= best_gap + TIE_TOLERANCE_BPS]
    pick = tied.loc[min(tied.index, key=lambda i: tied.loc[i, "_prior"])]
    chosen = make_candidate(
        pick["_dc"],
        compounding,
        pick["_basis"],
        clean,
        int(pick["settle_lag"]),
        bool(pick["payments_adjusted"]),
    )
    labels = [
        f"{r.day_count}, {r.cash_flow_times}, T+{r.settle_lag}"
        f"{', adjusted' if r.payments_adjusted else ''}"
        for r in tied.itertuples(index=False)
    ]
    return Selection(
        chosen=chosen,
        stage1=stage1.reset_index(drop=True),
        stage2=stage2.drop(columns=["_prior", "_dc", "_basis"]).reset_index(drop=True),
        tied=labels,
        sample_bonds=int(sample["isin"].nunique()),
        reconciling_in_sample=len(reconciling),
    )


def _first_reason(text: str) -> str:
    return text.split(";")[0] if text else ""


def _bond_reason(
    stats: pd.Series,
    reconciles: bool,
    supported: bool,
    unsupported: str,
) -> str:
    """Why a bond does not reconcile (empty if it does); first matching rule wins."""
    if reconciles:
        return ""
    if not supported:
        return f"unsupported_instrument:{_first_reason(unsupported) or 'unknown'}"
    if stats["n_solved"] == 0:
        return "matured_at_settlement" if stats["all_matured"] else "no_yield_reproduces_price"
    if stats["max_days_to_maturity"] <= MIN_DAYS_TO_MATURITY:
        return "short_dated_under_90_days"
    if stats["n_solved"] == 1:
        return "single_print_uncorroborated"
    if stats["sign_share"] >= 0.8 and stats["gap_std_bps"] <= ROW_FLAG_BPS:
        return "structural_offset"
    return "dispersed_gap"


def evaluate(
    otc: pd.DataFrame, cand: Candidate
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Score every OTC row and bond under ``cand``.

    Returns ``(rows, bonds, targets, frequency_error)``:

    * ``rows``: ``otc`` plus ``frequency``, ``model_yield``, ``gap_bps`` (signed), ``abs_gap_bps``.
    * ``bonds``: one row per ISIN with ``inferred_frequency``, gap statistics, ``status``
      (``reconciles`` / ``excluded``) and ``reason``.
    * ``targets``: the rows of reconciling bonds (reported yield and model yield in percent),
      with ``row_gap_flag`` where the row's own gap exceeds :data:`ROW_FLAG_BPS`.
    * ``frequency_error``: for reconciling bonds, the median absolute gap in bps if the
      default frequency had been assumed instead of the inferred one.
    """
    rows = otc.copy()
    solvable = rows["supported"] & rows["coupon"].notna() & rows["maturity"].notna()
    work = rows[solvable].reset_index(drop=True)
    table = bond_gap_table(work, cand)
    freq_by_bond = choose_frequency(table)
    work_freq = work["isin"].map(freq_by_bond).to_numpy(dtype=np.int64)
    rows["frequency"] = DEFAULT_FREQUENCY
    rows.loc[solvable, "frequency"] = work_freq
    rows["frequency"] = rows["frequency"].astype("int64")
    yld = np.full(len(rows), np.nan)
    yld[solvable.to_numpy()] = implied_yields(work, work_freq, cand)
    rows["model_yield"] = yld
    rows["gap_bps"] = (rows["model_yield"] - rows["reported_yield"]) * 1e4
    rows["abs_gap_bps"] = rows["gap_bps"].abs()

    settle = pd.to_datetime(_settle(rows["trade_date"], cand.settle_lag))
    rows["days_to_maturity"] = (rows["maturity"] - settle).dt.days

    solved = rows[rows["gap_bps"].notna()]
    grouped = solved.groupby("isin")
    stats = pd.DataFrame(
        {
            "n_solved": grouped.size(),
            "median_abs_gap_bps": grouped["abs_gap_bps"].median(),
            "p90_abs_gap_bps": grouped["abs_gap_bps"].quantile(0.9),
            "median_gap_bps": grouped["gap_bps"].median(),
            "gap_std_bps": grouped["gap_bps"].std().fillna(0.0),
            "sign_share": grouped["gap_bps"].apply(
                lambda g: float(max((g > 0).mean(), (g < 0).mean()))
            ),
        }
    )
    per_bond = rows.groupby("isin")
    bonds = pd.DataFrame(
        {
            "issuer": per_bond["issuer"].first(),
            "n_rows": per_bond.size(),
            "n_trades": per_bond["num_trades"].sum(),
            "coupon_pct": per_bond["coupon"].first() * 100.0,
            "maturity": per_bond["maturity"].first(),
            "supported": per_bond["supported"].first(),
            "unsupported_reason": per_bond["unsupported_reason"].first(),
            "max_days_to_maturity": per_bond["days_to_maturity"].max(),
            "all_matured": per_bond["days_to_maturity"].max() <= 0,
            "inferred_frequency": freq_by_bond.reindex(per_bond.size().index)
            .fillna(DEFAULT_FREQUENCY)
            .astype("int64"),
        }
    ).join(stats)
    bonds["n_solved"] = bonds["n_solved"].fillna(0).astype("int64")
    bonds["reconciles"] = bonds["supported"] & (bonds["median_abs_gap_bps"] <= RECONCILE_TOL_BPS)
    bonds["status"] = np.where(bonds["reconciles"], "reconciles", "excluded")
    bonds["reason"] = [
        _bond_reason(
            rec, bool(rec["reconciles"]), bool(rec["supported"]), str(rec["unsupported_reason"])
        )
        for _, rec in bonds.iterrows()
    ]
    bonds = (
        bonds.drop(columns=["reconciles", "all_matured"]).reset_index().rename_axis(None, axis=1)
    )

    ok_bonds = set(bonds.loc[bonds["status"] == "reconciles", "isin"])
    kept = rows[rows["isin"].isin(ok_bonds) & rows["gap_bps"].notna()].copy()
    targets = pd.DataFrame(
        {
            "isin": kept["isin"],
            "trade_date": kept["trade_date"].dt.strftime("%Y-%m-%d"),
            "exchange": kept["exchange"],
            "price": kept["price"],
            "reported_yield_pct": kept["reported_yield"] * 100.0,
            "model_yield_pct": kept["model_yield"] * 100.0,
            "gap_bps": kept["gap_bps"],
            "frequency": kept["frequency"],
            "num_trades": kept["num_trades"],
            "price_outlier": kept["price_outlier"],
            "row_gap_flag": kept["abs_gap_bps"] > ROW_FLAG_BPS,
        }
    ).reset_index(drop=True)

    reconciling_index = sorted(ok_bonds)
    frequency_error = table.reindex(reconciling_index)[DEFAULT_FREQUENCY].dropna()
    return rows, bonds, targets, frequency_error
