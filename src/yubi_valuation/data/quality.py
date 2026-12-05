r"""Render ``docs/data_quality.md`` from a :class:`~yubi_valuation.data.loader.LoadResult`.

The report is a pure function of the loaded data (no timestamps, sorted everywhere), so the
committed file only changes when the data or the loader changes. Every figure is computed,
none is typed in.

Liquidity definitions used below (all over the files that were loaded):

* *bond-day*: one ISIN on one trade date, summed over segments and exchanges;
* *trades per bond* = :math:`\\sum_{d} n_{i,d}` with :math:`n_{i,d}` the portal's
  ``No. of Trades`` for ISIN ``i`` on day ``d``;
* *concentration*: share of all trades held by the top :math:`q` fraction of bonds.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from yubi_valuation.data import parse, schema
from yubi_valuation.data.loader import LoadResult

TOP_SHARES: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25)
QUANTILES: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)
DAYS_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("1", 1, 1),
    ("2", 2, 2),
    ("3-5", 3, 5),
    ("6-10", 6, 10),
    ("11-20", 11, 20),
    ("21+", 21, 10_000),
)
TRADES_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("1", 1, 1),
    ("2", 2, 2),
    ("3-5", 3, 5),
    ("6-20", 6, 20),
    ("21-100", 21, 100),
    ("101+", 101, 10**9),
)
PARTIAL_DAY_FRACTION = 0.75  # a segment with < 75 % of its median daily rows marks a partial day


def _pct(x: float, digits: int = 1) -> str:
    return "n/a" if x != x else f"{100.0 * x:.{digits}f}%"


def _md_table(frame: pd.DataFrame) -> str:
    """GitHub-flavoured markdown table (no index)."""
    if frame.empty:
        return "_(none)_\n"
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(_cell(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def _cell(value: object) -> str:
    if isinstance(value, pd.Timestamp):
        return str(value.strftime("%Y-%m-%d"))
    if value is None or (isinstance(value, float) and value != value):
        return ""
    if isinstance(value, float):
        return f"{value:,.2f}" if abs(value) < 1e6 else f"{value:,.0f}"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    return str(value).replace("|", "\\|")


def _bucketise(values: pd.Series, buckets: Sequence[tuple[str, int, int]]) -> pd.DataFrame:
    total = len(values)
    rows = []
    for label, lo, hi in buckets:
        n = int(((values >= lo) & (values <= hi)).sum())
        rows.append(
            {"bucket": label, "bonds": n, "share": _pct(n / total if total else float("nan"))}
        )
    return pd.DataFrame(rows)


def _quantile_row(values: pd.Series) -> dict[str, float]:
    return {f"p{int(q * 100)}": float(values.quantile(q)) for q in QUANTILES} | {
        "mean": float(values.mean())
    }


# --- sections ---------------------------------------------------------------------------
def _section_days(result: LoadResult) -> str:
    days = result.day_stats.copy()
    out = ["## 1. Rows per day\n"]
    if days.empty:
        return "\n".join([*out, "_no days loaded_\n"])
    medians = {
        "capital": float(days["capital_rows"].median()),
        "otc": float(days["otc_rows"].median()),
    }
    partial_capital = days["capital_rows"] < PARTIAL_DAY_FRACTION * medians["capital"]
    partial_otc = days["otc_rows"] < PARTIAL_DAY_FRACTION * medians["otc"]
    days["flag"] = np.select(
        [partial_capital & partial_otc, partial_capital, partial_otc],
        ["PARTIAL (both)", "PARTIAL (capital)", "PARTIAL (otc)"],
        default="",
    )
    shown = days[
        [
            "report_date",
            "capital_rows",
            "otc_rows",
            "primary_rows",
            "exact_duplicates",
            "continuation_rows_repaired",
            "flag",
        ]
    ].rename(columns={"continuation_rows_repaired": "repairs", "exact_duplicates": "dups"})
    out.append(_md_table(shown))
    out.append(
        f"\n{len(days)} files; median rows per day: capital {medians['capital']:,.0f}, OTC "
        f"{medians['otc']:,.0f}. A segment is marked PARTIAL when a day has fewer than "
        f"{PARTIAL_DAY_FRACTION:.0%} of its median.\n"
    )
    dates = pd.to_datetime(days["report_date"]).dropna()  # an empty day has no title date
    if dates.empty:
        out.append("\nNo file carried a report date, so calendar gaps cannot be assessed.\n")
        return "\n".join(out)
    expected = pd.bdate_range(dates.min(), dates.max())
    missing = sorted(set(expected) - set(dates))
    weekend = sorted(d for d in dates if d.day_of_week >= 5)
    out.append(
        "\n**Calendar gaps** (weekdays between the first and last file with no file; some are "
        "market holidays, which the loader cannot tell apart from missing downloads): "
        + (", ".join(d.strftime("%Y-%m-%d (%a)") for d in missing) or "none")
        + ".\n"
    )
    if weekend:
        out.append(
            "\nFiles dated on a weekend: "
            + ", ".join(d.strftime("%Y-%m-%d") for d in weekend)
            + ".\n"
        )
    notes = days.loc[days["notes"].astype(str).str.len() > 0, ["report_date", "notes"]]
    if not notes.empty:
        out.append("\nParser notes:\n\n" + _md_table(notes))
    return "\n".join(out)


def _section_exclusions(result: LoadResult) -> str:
    log = result.log.to_frame()
    out = ["## 2. Exclusions, repairs, imputations and flags\n"]
    out.append(
        "Nothing is dropped silently. `excluded` rows are removed from the output tables; "
        "`flagged` rows stay in with a flag column; `repaired` and `imputed` values are marked "
        "as such in the output. Rows with count 0 are checks that ran and found nothing.\n"
    )
    shown = log[log["count"] > 0].drop(columns=["examples"], errors="ignore")
    out.append(_md_table(shown.reset_index(drop=True)))
    zero = log[log["count"] == 0]
    out.append(
        f"\n{len(zero)} further checks found nothing: "
        + ", ".join(f"`{r.table}/{r.reason}`" for r in zero.itertuples())
        + ".\n"
    )
    raw_sec = len(result.raw_secondary)
    kept = len(result.trades)
    excl = int(
        log[(log["kind"] == "excluded") & log["table"].str.startswith("secondary")]["count"].sum()
    )
    out.append(
        f"\n**Reconciliation (secondary):** {raw_sec:,} raw rows - {excl:,} excluded = "
        f"{raw_sec - excl:,} rows; trades table has {kept:,}"
        + (" (equal)." if raw_sec - excl == kept else " (**MISMATCH**).")
        + "\n"
    )
    return "\n".join(out)


def _missing_table(
    raw: pd.DataFrame, fields: Sequence[str], zero_fields: Sequence[str]
) -> pd.DataFrame:
    rows = []
    n = len(raw)
    for field in fields:
        column = raw[field]
        missing = column.map(parse.is_missing)
        zero = pd.Series(False, index=raw.index)
        if field in zero_fields:
            values, _ = parse.numbers(column)
            zero = values == 0.0
        rows.append(
            {
                "field": field,
                "missing": int(missing.sum()),
                "missing %": _pct(missing.mean() if n else float("nan")),
                "zero %": _pct(zero.mean() if n else float("nan")) if field in zero_fields else "",
            }
        )
    return pd.DataFrame(rows)


def _section_missing(result: LoadResult) -> str:
    out = ["## 3. Missing values per field (raw rows, before exclusions)\n"]
    sec_fields = [
        "listing_status", "issuer_name", "issue_description", "coupon_pct", "maturity_date",
        "credit_rating", "num_trades", "trade_value_lacs", "last_price", "wap", "wavg_yield",
        "remarks",
    ]  # fmt: skip
    zero_fields = ["coupon_pct", "last_price", "wap", "wavg_yield", "trade_value_lacs"]
    for kind, title in (
        (schema.TABLE_CAPITAL, "Secondary, capital market"),
        (schema.TABLE_OTC, "Secondary, OTC incl. RFQ"),
    ):
        raw = result.raw_secondary
        raw = raw[raw["segment"] == kind] if not raw.empty else raw
        out.append(f"\n### {title} ({len(raw):,} rows)\n")
        if len(raw):
            out.append(_missing_table(raw, sec_fields, zero_fields))
    pri = result.raw_primary
    out.append(f"\n### Primary issuance ({len(pri):,} rows)\n")
    if len(pri):
        pri_fields = [
            "issuer_name", "offer_type", "issue_type", "issue_size_cr", "issue_price", "issue_date",
            "maturity_date", "coupon_pct", "mode_of_issue", "rating_agency", "rating",
        ]  # fmt: skip
        out.append(_missing_table(pri, pri_fields, ["coupon_pct", "issue_size_cr", "issue_price"]))
    out.append(
        "\nA coupon of 0 is **not** treated as missing or as a zero-coupon bond: it is ambiguous "
        "(see `docs/data_dictionary.md`, trap 5) and resolved per ISIN in `coupon_flag`.\n"
    )
    return "\n".join(x if isinstance(x, str) else _md_table(x) for x in out)


def _section_duplicates(result: LoadResult) -> str:
    t = result.trades
    log = result.log
    out = ["## 4. Duplicates\n"]
    exact = {
        table: log.count("excluded", "exact_duplicate_row", table)
        for table in ("secondary:capital", "secondary:otc", "primary")
    }
    out.append(
        "Exact duplicates (every raw cell identical, same day and table) are removed once: "
        + ", ".join(f"{table}: {n:,}" for table, n in exact.items())
        + ".\n"
    )
    key = ["isin", "trade_date", "segment", "exchange", "price", "face_value_traded"]
    remaining = int(t.duplicated(subset=key).sum())
    out.append(
        f"\nAfter cleaning, rows sharing (isin, trade_date, segment, exchange, price, face value "
        f"traded): **{remaining:,}**.\n"
    )
    per_cell = t.groupby(["isin", "trade_date", "segment", "exchange"]).size()
    out.append(
        f"\n(isin, trade_date, segment, exchange) cells holding more than one row: "
        f"**{int((per_cell > 1).sum()):,}**. The portal reports one volume-weighted row per bond "
        "per venue per day, so any such cell would be a repeat to investigate.\n"
    )
    per_bond_day = t.groupby(["isin", "trade_date"]).size()
    out.append(
        f"\nBond-days that appear in both segments or on both exchanges: "
        f"{int((per_bond_day > 1).sum()):,} of {len(per_bond_day):,}.\n"
    )
    return "\n".join(out)


def _section_outliers(result: LoadResult) -> str:
    t = result.trades
    lo, hi = schema.PRICE_PAR_BAND
    out = ["## 5. Outliers (flagged, never dropped)\n"]
    rows = []
    for segment, group in t.groupby("segment"):
        rows.append(
            {
                "segment": segment,
                "rows": len(group),
                f"price/100 outside [{lo:g}, {hi:g}]": int(group["is_price_outlier"].sum()),
                f"yield < {schema.YIELD_MIN_PCT:g} or > {schema.YIELD_MAX_PCT:g}": int(
                    group["is_yield_outlier"].sum()
                ),
                "yield missing": int(group["yield"].isna().sum()),
            }
        )
    out.append(_md_table(pd.DataFrame(rows)))
    flagged = t[t["is_price_outlier"]]
    if len(flagged):
        by = flagged.groupby(["segment", "face_value_source"]).size().rename("rows").reset_index()
        out.append("\nPrice outliers by face-value source:\n\n" + _md_table(by))
        out.append(
            "\nCapital-market price outliers inferred from the price band alone are expected: "
            "the band snaps an off-par bond to the nearest standard face value, so a bond "
            "trading at a deep discount or premium can land outside the band and is flagged "
            "rather than silently corrected.\n"
        )
    yo = t[t["is_yield_outlier"]][["isin", "trade_date", "segment", "price", "yield"]]
    out.append("\nYield outliers:\n\n" + _md_table(yo.head(25).reset_index(drop=True)))
    return "\n".join(out)


def _bond_activity(t: pd.DataFrame) -> pd.DataFrame:
    bond_day = t.groupby(["isin", "trade_date"], as_index=False).agg(
        trades=("num_trades", "sum"), face=("face_value_traded", "sum")
    )
    return bond_day.groupby("isin").agg(
        days=("trade_date", "nunique"),
        trades=("trades", "sum"),
        face=("face", "sum"),
    )


def _section_liquidity(result: LoadResult) -> str:
    t = result.trades
    out = ["## 6. Liquidity: how thinly do these bonds trade?\n"]
    if t.empty:
        return "\n".join([*out, "_no trades_\n"])
    bond_day = t.groupby(["isin", "trade_date"], as_index=False)["num_trades"].sum()
    activity = _bond_activity(t)
    n_bonds = len(activity)
    out.append(f"{n_bonds:,} distinct bonds traded over {t['trade_date'].nunique()} trade dates.\n")

    one = int((activity["trades"] == 1).sum())
    out.append(
        f"\n**Bonds with exactly one trade in the whole window:** {one:,} "
        f"({_pct(one / n_bonds)}). Bonds that traded on a single day: "
        f"{int((activity['days'] == 1).sum()):,} ({_pct((activity['days'] == 1).mean())}).\n"
    )
    out.append("\n**Trades per bond-day** (what a one-day-ahead model sees):\n\n")
    bd = bond_day["num_trades"]
    shares = pd.DataFrame(
        [
            {"statistic": "bond-days", "value": f"{len(bd):,}"},
            {"statistic": "exactly 1 trade", "value": _pct((bd == 1).mean())},
            {"statistic": "1 or 2 trades", "value": _pct((bd <= 2).mean())},
            {"statistic": "10 or more trades", "value": _pct((bd >= 10).mean())},
            {"statistic": "median / mean", "value": f"{bd.median():.0f} / {bd.mean():.1f}"},
        ]
    )
    out.append(_md_table(shares))
    out.append("\n**Days traded per bond:**\n\n")
    out.append(_md_table(_bucketise(activity["days"], DAYS_BUCKETS)))
    out.append("\n**Total trades per bond:**\n\n")
    out.append(_md_table(_bucketise(activity["trades"], TRADES_BUCKETS)))
    out.append("\n**Quantiles:**\n\n")
    quant = pd.DataFrame(
        [
            {"measure": "days traded per bond", **_quantile_row(activity["days"])},
            {"measure": "trades per bond", **_quantile_row(activity["trades"])},
        ]
    )
    out.append(_md_table(quant))

    ranked = activity.sort_values(["trades", "face"], ascending=False, kind="mergesort")
    total_trades = float(ranked["trades"].sum())
    total_face = float(ranked["face"].sum())
    rows = []
    for q in TOP_SHARES:
        k = max(1, int(np.ceil(q * n_bonds)))
        top = ranked.head(k)
        rows.append(
            {
                "top share of bonds": _pct(q, 0),
                "bonds": k,
                "share of trades": _pct(float(top["trades"].sum()) / total_trades),
                "share of face traded": _pct(float(top["face"].sum()) / total_face),
            }
        )
    out.append(
        "\n**Concentration** (bonds ranked by trade count):\n\n" + _md_table(pd.DataFrame(rows))
    )
    by_seg = []
    for segment, group in t.groupby("segment"):
        a = _bond_activity(group)
        by_seg.append(
            {
                "segment": segment,
                "bonds": len(a),
                "bonds with 1 trade": _pct(float((a["trades"] == 1).mean())),
                "median days traded": float(a["days"].median()),
                "median trades": float(a["trades"].median()),
            }
        )
    out.append("\n**By segment:**\n\n" + _md_table(pd.DataFrame(by_seg)))
    return "\n".join(out)


def _section_ratings(result: LoadResult) -> str:
    m, t = result.bond_master, result.trades
    out = ["## 7. Rating coverage\n"]
    if m.empty:
        return "\n".join([*out, "_no bonds_\n"])
    traded = m[m["isin"].isin(set(t["isin"]))]
    by_source = traded.groupby("rating_source").size().rename("bonds").reset_index()
    by_source["share"] = [_pct(b / len(traded)) for b in by_source["bonds"]]
    weights = t.merge(m[["isin", "rating_source"]], on="isin", how="left")
    day_share = weights.groupby("rating_source").size()
    by_source["trade rows share"] = [
        _pct(day_share.get(s, 0) / len(t)) for s in by_source["rating_source"]
    ]
    out.append(f"Traded bonds: {len(traded):,}. Source of the rating used:\n\n")
    out.append(_md_table(by_source))
    imputed = int(traded["is_rating_imputed"].sum())
    out.append(
        f"\nOnly `issuer_peer` ratings are imputed ({imputed:,} traded bonds): the floor of the "
        "median notch of rated sibling ISINs of the same issuer cluster, never rounded up, "
        "structured/defaulted peers excluded, `is_rating_imputed = True`. "
        "`rating_source_date` is the first date the evidence appeared, so a backtest can refuse "
        "to use a rating before it existed.\n"
    )
    dist = (
        (
            traded.dropna(subset=["rating"])
            .groupby(["rating_notch", "rating"])
            .size()
            .rename("bonds")
        )
        .reset_index()
        .sort_values("rating_notch", ascending=False)
    )
    out.append(
        "\nRating distribution (traded, rated bonds):\n\n" + _md_table(dist[["rating", "bonds"]])
    )
    return "\n".join(out)


def _section_faces(result: LoadResult) -> str:
    s = result.face_stats
    out = ["## 8. Capital-market face value (inferred, never reported)\n"]
    src = pd.DataFrame(
        [
            {"source": k, "rows": v, "share": _pct(v / s.rows if s.rows else float("nan"))}
            for k, v in sorted(s.by_source.items())
        ]
    )
    out.append(_md_table(src))
    agree = s.cross_check_agree / s.cross_checked_pairs if s.cross_checked_pairs else float("nan")
    out.append(
        f"\nCross-check: for {s.cross_checked_pairs:,} capital rows with an independent same-day "
        f"OTC price-ratio estimate, the chosen face agreed on {s.cross_check_agree:,} "
        f"({_pct(agree)}). Rows with an ambiguous price band: {s.ambiguous_rows:,}; rows whose "
        f"face is not validated: {s.not_validated_rows:,}; OTC tags rejected as implausible: "
        f"{s.tag_rejected_implausible:,}.\n"
    )
    return "\n".join(out)


def _section_unsupported(result: LoadResult) -> str:
    m, t = result.bond_master, result.trades
    out = ["## 9. Instruments the pricer must abstain on\n"]
    if m.empty:
        return "\n".join([*out, "_no bonds_\n"])
    traded_isins = set(t["isin"])
    traded = m[m["isin"].isin(traded_isins)]
    out.append(
        f"Supported (no abstention reason): {int(m['is_supported'].sum()):,} of {len(m):,} bonds; "
        f"{int(traded['is_supported'].sum()):,} of {len(traded):,} traded bonds "
        f"({_pct(float(traded['is_supported'].mean()))}).\n\n"
    )
    weights = t.merge(m[["isin", "is_supported"]], on="isin", how="left")
    out.append(
        f"Share of trade rows on supported bonds: "
        f"{_pct(float(weights['is_supported'].mean()))}.\n\n"
    )
    counts: dict[str, list[int]] = {}
    for isin, reason in zip(m["isin"], m["unsupported_reason"], strict=True):
        if reason is None or reason != reason:
            continue
        for r in str(reason).split(";"):
            entry = counts.setdefault(r, [0, 0])
            entry[0] += 1
            entry[1] += int(isin in traded_isins)
    rows = [
        {"reason": r, "bonds": a, "of which traded": b}
        for r, (a, b) in sorted(counts.items(), key=lambda kv: (-kv[1][0], kv[0]))
    ]
    out.append(_md_table(pd.DataFrame(rows)))
    by_type = m.groupby("instrument_type").size().rename("bonds").reset_index()
    out.append("\nInstrument types:\n\n" + _md_table(by_type))
    flags = m.groupby("coupon_flag").size().rename("bonds").reset_index()
    out.append("\nCoupon resolution:\n\n" + _md_table(flags))
    out.append(
        "\nCallable, putable and floating-rate bonds cannot be identified from this extract (no "
        "call/put/benchmark fields; the descriptions are bare coupon-and-maturity strings), so "
        "those reasons only fire when the text says so. Their reason codes exist so the same "
        "pipeline abstains correctly on richer feeds.\n"
    )
    return "\n".join(out)


ZERO_COUPON_PRICE_TOLERANCE = 0.03  # |price - ZCB price| / ZCB price below this is "consistent"
ZERO_COUPON_MIN_YEARS = 0.05


def zero_coupon_consistency(trades: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    r"""Per OTC row of a coupon-0-unconfirmed bond: price relative to a zero-coupon price.

    With reported yield :math:`y` (annual compounding) and :math:`T` years to maturity, a
    zero-coupon bond must trade at :math:`P_{zcb} = 100 / (1 + y)^T`. The row is
    *consistent* when :math:`|P - P_{zcb}| / P_{zcb} <` ``ZERO_COUPON_PRICE_TOLERANCE``.
    A coupon-bearing bond priced near par sits far above :math:`P_{zcb}`, which is the
    pattern this exposes. Only OTC rows can be tested (capital-market yields are not
    reported).

    A row is only *informative* if the test could have rejected a par bond, i.e. if
    :math:`100 / P_{zcb} - 1 = (1+y)^T - 1` exceeds the tolerance. Short-dated or low-yield
    rows fail that and are excluded: counting them would call near-par bonds "consistent"
    with zero-coupon merely because the two prices are close.
    """
    zero = master.loc[master["coupon_flag"] == "zero_unconfirmed", ["isin", "maturity_date"]].copy()
    zero["maturity_ts"] = pd.to_datetime(zero["maturity_date"], errors="coerce")
    otc = trades[(trades["segment"] == schema.SEGMENT_OTC) & trades["yield"].notna()]
    rows = otc.merge(zero[["isin", "maturity_ts"]], on="isin")
    rows = rows[rows["maturity_ts"].notna() & (rows["maturity_ts"].dt.year < 2070)]
    years = (rows["maturity_ts"] - rows["trade_date"]).dt.days / 365.0
    rows = rows.assign(years=years)
    rows = rows[rows["years"] > ZERO_COUPON_MIN_YEARS].copy()
    zcb = 100.0 / (1.0 + rows["yield"] / 100.0) ** rows["years"]
    rows = rows[100.0 / zcb - 1.0 > ZERO_COUPON_PRICE_TOLERANCE].copy()
    zcb = zcb[rows.index]
    rows["relative_gap"] = (rows["price"] - zcb) / zcb
    rows["consistent"] = rows["relative_gap"].abs() < ZERO_COUPON_PRICE_TOLERANCE
    return rows[["isin", "trade_date", "price", "yield", "years", "relative_gap", "consistent"]]


def _section_zero_coupon(result: LoadResult) -> str:
    out = ["## 10. Is a coupon of 0 really a zero-coupon bond?\n"]
    rows = zero_coupon_consistency(result.trades, result.bond_master)
    if rows.empty:
        return "\n".join([*out, "_no testable rows_\n"])
    per_bond = rows.groupby("isin")["consistent"].mean()
    out.append(
        f"{int((result.bond_master['coupon_flag'] == 'zero_unconfirmed').sum()):,} bonds only ever "
        "show coupon 0. Testing every informative OTC print of those bonds (reported yield, "
        "maturity known, long enough for the test to reject a par bond) against the "
        "zero-coupon price "
        r"$100/(1+y)^T$ at the print's own reported yield "
        f"(tolerance {ZERO_COUPON_PRICE_TOLERANCE:.0%}):\n\n"
    )
    table = pd.DataFrame(
        [
            {"measure": "testable OTC rows", "value": f"{len(rows):,}"},
            {"measure": "testable bonds", "value": f"{len(per_bond):,}"},
            {
                "measure": "rows consistent with a zero-coupon price",
                "value": _pct(float(rows["consistent"].mean())),
            },
            {
                "measure": "rows priced >3% above the zero-coupon price",
                "value": _pct(float((rows["relative_gap"] > ZERO_COUPON_PRICE_TOLERANCE).mean())),
            },
            {
                "measure": "median relative gap to zero-coupon price",
                "value": _pct(float(rows["relative_gap"].median())),
            },
            {
                "measure": "bonds with >= 80% consistent rows",
                "value": _pct(float((per_bond >= 0.8).mean())),
            },
        ]
    )
    out.append(_md_table(table))
    out.append(
        "\nA coupon-bearing bond near par trades far above its zero-coupon price, so a coupon "
        "of 0 in the table is mostly a *missing* coupon, not a zero-coupon bond. These bonds "
        "stay flagged `zero_coupon_ambiguous` and the pricer abstains until it can solve an "
        "implied coupon from price, yield and maturity.\n"
    )
    return "\n".join(out)


def render_report(result: LoadResult) -> str:
    """Return the full data-quality report as markdown (deterministic)."""
    header = (
        "# Data quality report\n\n"
        "Generated by `python -m yubi_valuation.data.loader --report`. Every number below is "
        "computed from the loaded files; regenerate rather than edit.\n\n"
    )
    sections = [
        _section_days(result),
        _section_exclusions(result),
        _section_missing(result),
        _section_duplicates(result),
        _section_outliers(result),
        _section_liquidity(result),
        _section_ratings(result),
        _section_faces(result),
        _section_unsupported(result),
        _section_zero_coupon(result),
    ]
    return header + "\n".join(sections).rstrip() + "\n"
