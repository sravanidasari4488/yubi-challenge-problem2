"""Load the daily NSDL Trade Repository reports into two tidy tables.

Outputs (see ``docs/data_dictionary.md`` for every field):

* ``trades``: one row per (ISIN, trade date, segment, exchange). ``price`` is always the
  clean price per 100 face value; ``yield`` is only filled where the portal reported it.
* ``bond_master``: one row per ISIN, with ratings recovered across days and tables and an
  ``unsupported_reason`` for instruments the pricer must abstain on.

Per-segment conventions that the loader normalises (verified on the 21 Oct - 4 Dec 2026
files):

=================  ===============================  ===============================
                    Capital market (exchange)         OTC incl. RFQ
=================  ===============================  ===============================
price              per bond (1 004 ... 1 108 000)    per 100 face
yield              always 0 (not reported)           reported
Total Trade Value  cash consideration (lakhs)        face value traded (lakhs)
rating             ~9 % of rows                      ~0 %
=================  ===============================  ===============================

Capital-market prices are converted to per-100 with a face value inferred and validated in
:mod:`yubi_valuation.data.face_value`; the yield is left empty for the pricing core to
compute from price. Nothing is dropped silently: every exclusion, flag, repair and
imputation lands in the :class:`~yubi_valuation.data.exclusions.ExclusionLog`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from yubi_valuation.data import face_value, master, parse, schema
from yubi_valuation.data.errors import DataLoadError
from yubi_valuation.data.exclusions import ExclusionLog
from yubi_valuation.data.html_tables import RawDay, discover_files, read_day

SECONDARY_REASONS: tuple[str, ...] = (
    "exact_duplicate_row",
    "invalid_isin",
    "unparseable_trade_date",
    "trade_date_not_report_date",
    "non_positive_num_trades",
    "unparseable_or_non_positive_price",
    "unparseable_or_non_positive_trade_value",
)
PRIMARY_REASONS: tuple[str, ...] = ("exact_duplicate_row", "invalid_isin")


@dataclass
class LoadResult:
    """Everything produced by one load, kept in memory for the quality report."""

    trades: pd.DataFrame
    bond_master: pd.DataFrame
    log: ExclusionLog
    day_stats: pd.DataFrame
    raw_secondary: pd.DataFrame  # all parsed rows as raw strings, before any exclusion
    raw_primary: pd.DataFrame
    face_stats: face_value.FaceValueStats


@dataclass
class _DayCounts:
    """Row counts for one daily file (one row of ``daily_counts.csv``)."""

    source_file: str
    report_date: date | None
    notes: str = ""
    capital_rows: int = 0
    otc_rows: int = 0
    primary_rows: int = 0
    exact_duplicates: int = 0
    continuation_rows_repaired: int = 0
    malformed_rows: int = 0


_DAY_COLUMNS: tuple[str, ...] = (
    "source_file",
    "report_date",
    "capital_rows",
    "otc_rows",
    "primary_rows",
    "exact_duplicates",
    "continuation_rows_repaired",
    "malformed_rows",
    "notes",
)


class _Excluder:
    """Counts exclusions per ``(table, reason)`` across files and flushes them to the log."""

    def __init__(self) -> None:
        self._count: dict[tuple[str, str], int] = defaultdict(int)
        self._examples: dict[tuple[str, str], list[str]] = defaultdict(list)

    def record(self, table: str, reason: str, keys: pd.Series, labels: pd.Series) -> None:
        n = int(keys.sum())
        self._count[(table, reason)] += n
        if n and len(self._examples[(table, reason)]) < 5:
            self._examples[(table, reason)].extend(labels[keys].head(5).astype(str))

    def flush(self, log: ExclusionLog, tables_reasons: dict[str, tuple[str, ...]]) -> None:
        for table, reasons in tables_reasons.items():
            for reason in reasons:
                log.add(
                    "excluded",
                    table,
                    reason,
                    self._count.get((table, reason), 0),
                    self._examples.get((table, reason), [])[:5],
                )


def _parse_title_date(day: RawDay) -> date | None:
    return parse.parse_date(day.report_date) if day.report_date else None


def _standardise_secondary(
    raw: pd.DataFrame, kind: str, day: RawDay, excluder: _Excluder
) -> pd.DataFrame:
    """Typed, validated rows of one capital-market or OTC table (exclusions applied)."""
    table = f"secondary:{kind}"
    report_date = _parse_title_date(day)

    duplicate = raw.duplicated(keep="first")
    excluder.record(table, "exact_duplicate_row", duplicate, raw["isin"] + " " + raw["trade_date"])
    df = raw.loc[~duplicate].copy()

    out = pd.DataFrame(index=df.index)
    out["isin"] = df["isin"].map(parse.clean_isin)
    out["trade_date"], _ = parse.dates(df["trade_date"])
    out["segment"] = schema.SEGMENT_CAPITAL if kind == schema.TABLE_CAPITAL else schema.SEGMENT_OTC
    out["exchange"] = df["exchange"].str.strip().str.upper()
    out["listing_raw"] = df["listing_status"].str.strip()
    out["issuer_name"] = df["issuer_name"].str.strip()
    out["description"] = df["issue_description"].str.strip()
    out["coupon_pct"], _ = parse.numbers(df["coupon_pct"])
    out["maturity_date"], _ = parse.dates(df["maturity_date"])
    out["rating_text"] = df["credit_rating"].str.strip()
    out["num_trades"], _ = parse.numbers(df["num_trades"])
    out["value_lacs"], _ = parse.numbers(df["trade_value_lacs"])
    out["last_price"], _ = parse.numbers(df["last_price"])
    out["wap"], _ = parse.numbers(df["wap"])
    out["wavg_yield"], _ = parse.numbers(df["wavg_yield"])
    out["remarks"] = df["remarks"].str.strip()
    out["source_file"] = day.source_file

    label = df["isin"] + " " + df["trade_date"]
    live = pd.Series(True, index=out.index)
    checks: list[tuple[str, pd.Series]] = [
        ("invalid_isin", out["isin"].isna()),
        ("unparseable_trade_date", out["trade_date"].isna()),
        (
            "trade_date_not_report_date",
            out["trade_date"].map(
                lambda d: report_date is not None and d is not None and d != report_date
            ),
        ),
        (
            "non_positive_num_trades",
            ~((out["num_trades"] >= 1) & (out["num_trades"] == out["num_trades"].round())),
        ),
        ("unparseable_or_non_positive_price", ~(out["wap"] > 0)),
        ("unparseable_or_non_positive_trade_value", ~(out["value_lacs"] > 0)),
    ]
    for reason, failed in checks:
        hit = failed.astype(bool) & live
        excluder.record(table, reason, hit, label)
        live &= ~hit
    out = out.loc[live].copy()
    out["num_trades"] = out["num_trades"].astype("int64")
    return out


def _standardise_primary(raw: pd.DataFrame, day: RawDay, excluder: _Excluder) -> pd.DataFrame:
    """Typed rows of one primary-issuance table (exclusions applied)."""
    duplicate = raw.duplicated(keep="first")
    excluder.record("primary", "exact_duplicate_row", duplicate, raw["isin"])
    df = raw.loc[~duplicate].copy()

    out = pd.DataFrame(index=df.index)
    out["isin"] = df["isin"].map(parse.clean_isin)
    out["issuer_name"] = df["issuer_name"].str.strip()
    out["offer_type"] = df["offer_type"].str.strip()
    out["issue_type"] = df["issue_type"].str.strip()
    out["issue_size_cr"], _ = parse.numbers(df["issue_size_cr"])
    out["issue_price"], _ = parse.numbers(df["issue_price"])
    out["issue_date"], _ = parse.dates(df["issue_date"])
    out["maturity_date"], _ = parse.dates(df["maturity_date"])
    out["coupon_pct"], _ = parse.numbers(df["coupon_pct"])
    out["mode_of_issue"] = df["mode_of_issue"].str.strip()
    out["rating_agency"] = df["rating_agency"].str.strip()
    out["rating"] = df["rating"].str.strip()
    out["report_date"] = _parse_title_date(day)
    out["source_file"] = day.source_file

    bad = out["isin"].isna()
    excluder.record("primary", "invalid_isin", bad, df["isin"])
    return out.loc[~bad].copy()


def _to_datetime(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values.map(lambda d: pd.Timestamp(d) if d is not None else pd.NaT))


def _build_trades(
    secondary: pd.DataFrame, log: ExclusionLog
) -> tuple[pd.DataFrame, face_value.FaceValueStats]:
    """Combine both segments into the ``trades`` table with face values and flags."""
    sec = secondary.copy()
    sec["trade_ts"] = _to_datetime(sec["trade_date"])
    cap = sec[sec["segment"] == schema.SEGMENT_CAPITAL].copy()
    otc = sec[sec["segment"] == schema.SEGMENT_OTC].copy()
    otc["face_tag"] = otc["description"].map(face_value.parse_face_tag)

    cap_faces, face_stats = face_value.infer_capital_faces(
        cap.assign(trade_date=cap["trade_ts"])[["isin", "trade_date", "wap"]],
        otc.assign(trade_date=otc["trade_ts"])[["isin", "trade_date", "wap", "face_tag"]],
    )

    # Capital market: price per bond -> per 100; Total Trade Value is cash consideration.
    cap_face = cap_faces["face_value_per_bond"]
    cap_trades = pd.DataFrame(
        {
            "isin": cap["isin"],
            "trade_date": cap["trade_ts"],
            "segment": cap["segment"],
            "exchange": cap["exchange"],
            "price": cap_faces["price_per_100"],
            "last_price": 100.0 * cap["last_price"] / cap_face,
            "yield": np.nan,  # the portal prints 0 here: not a yield
            "yield_is_reported": False,
            "num_trades": cap["num_trades"],
            "consideration_inr": cap["value_lacs"] * schema.LAKH,
            "face_value_per_bond": cap_face,
            "face_value_inferred": True,
            "face_value_source": cap_faces["face_value_source"],
            "face_value_evidence": cap_faces["face_value_evidence"],
            "face_value_validated": cap_faces["face_value_validated"],
            "face_value_ambiguous": cap_faces["face_value_ambiguous"],
            "price_as_reported": cap["wap"],
            "source_file": cap["source_file"],
        }
    )
    cap_trades["face_value_traded"] = cap_trades["consideration_inr"] / cap_trades["price"] * 100.0

    # OTC: price already per 100; Total Trade Value is face value traded.
    reported = otc["wavg_yield"].where(otc["wavg_yield"] != 0.0)
    otc_trades = pd.DataFrame(
        {
            "isin": otc["isin"],
            "trade_date": otc["trade_ts"],
            "segment": otc["segment"],
            "exchange": otc["exchange"],
            "price": otc["wap"],
            "last_price": otc["last_price"],
            "yield": reported,
            "yield_is_reported": reported.notna(),
            "num_trades": otc["num_trades"],
            "face_value_traded": otc["value_lacs"] * schema.LAKH,
            "face_value_per_bond": otc["face_tag"],
            "face_value_inferred": False,
            "face_value_source": np.where(
                otc["face_tag"].notna(), face_value.SOURCE_TAG, face_value.SOURCE_UNAVAILABLE
            ),
            "face_value_evidence": np.where(otc["face_tag"].notna(), "tag", "none"),
            "face_value_validated": otc["face_tag"].notna(),
            "face_value_ambiguous": False,
            "price_as_reported": otc["wap"],
            "source_file": otc["source_file"],
        }
    )
    otc_trades["consideration_inr"] = otc_trades["face_value_traded"] * otc_trades["price"] / 100.0

    trades = pd.concat([cap_trades, otc_trades], ignore_index=True)
    lo, hi = schema.PRICE_PAR_BAND
    trades["is_yield_outlier"] = trades["yield"].notna() & (
        (trades["yield"] < schema.YIELD_MIN_PCT) | (trades["yield"] > schema.YIELD_MAX_PCT)
    )
    trades["is_price_outlier"] = trades["price"].notna() & (
        (trades["price"] < lo) | (trades["price"] > hi)
    )
    trades = trades.sort_values(
        ["trade_date", "segment", "isin", "exchange", "price"], kind="mergesort"
    ).reset_index(drop=True)
    trades = trades.loc[:, list(schema.TRADES_COLUMNS)]

    n_cap = len(cap_trades)
    log.add(
        "flagged",
        "trades",
        "capital_market_yield_not_reported",
        n_cap,
        note="portal prints 0.0000 on every capital-market row; left empty, not used as a yield",
    )
    zero_otc = int((otc["wavg_yield"] == 0.0).sum())
    log.add("flagged", "trades", "otc_yield_zero_treated_as_missing", zero_otc)
    log.add("flagged", "trades", "otc_yield_missing", int((otc["wavg_yield"].isna()).sum()))
    log.add(
        "flagged",
        "trades",
        "yield_outlier",
        int(trades["is_yield_outlier"].sum()),
        trades.loc[trades["is_yield_outlier"], "isin"],
        note=f"yield < {schema.YIELD_MIN_PCT} or > {schema.YIELD_MAX_PCT} % (kept, flagged)",
    )
    log.add(
        "flagged",
        "trades",
        "price_outlier",
        int(trades["is_price_outlier"].sum()),
        trades.loc[trades["is_price_outlier"], "isin"],
        note=f"price per 100 outside {lo:g}-{hi:g} (kept, flagged)",
    )
    for source, count in sorted(face_stats.by_source.items()):
        log.add(
            "imputed",
            "trades",
            f"capital_face_value:{source}",
            count,
            note="face value is never reported for capital-market rows; every one is inferred",
        )
    log.add("flagged", "trades", "capital_face_value_ambiguous", face_stats.ambiguous_rows)
    log.add("flagged", "trades", "capital_face_value_not_validated", face_stats.not_validated_rows)
    log.add(
        "flagged",
        "trades",
        "capital_face_tag_rejected_implausible",
        face_stats.tag_rejected_implausible,
    )
    log.add(
        "flagged",
        "trades",
        "otc_face_value_unavailable",
        int(otc["face_tag"].isna().sum()),
        note="OTC description carries no FVRS tag",
    )
    return trades, face_stats


def load_files(paths: Sequence[Path]) -> LoadResult:
    """Load the given daily files (any order; results are sorted deterministically)."""
    log = ExclusionLog()
    excluder = _Excluder()
    secondary_parts: list[pd.DataFrame] = []
    primary_parts: list[pd.DataFrame] = []
    raw_secondary: list[pd.DataFrame] = []
    raw_primary: list[pd.DataFrame] = []
    day_counts: list[_DayCounts] = []
    unreadable: list[str] = []

    for path in sorted(paths, key=lambda p: p.name):
        try:
            day = read_day(path)
        except DataLoadError as exc:
            unreadable.append(f"{path.name}: {exc}")
            continue
        counts = _DayCounts(
            source_file=day.source_file,
            report_date=_parse_title_date(day),
            notes="; ".join(day.notes),
        )
        for kind, table in day.tables.items():
            setattr(counts, f"{kind}_rows", len(table.frame))
            counts.exact_duplicates += int(table.frame.duplicated().sum())
            counts.continuation_rows_repaired += table.continuation_rows_repaired
            counts.malformed_rows += len(table.malformed_rows)
            if kind == schema.TABLE_PRIMARY:
                raw_primary.append(
                    table.frame.assign(report_date=day.report_date, source_file=day.source_file)
                )
                primary_parts.append(_standardise_primary(table.frame, day, excluder))
            else:
                raw_secondary.append(
                    table.frame.assign(
                        segment=kind, report_date=day.report_date, source_file=day.source_file
                    )
                )
                secondary_parts.append(_standardise_secondary(table.frame, kind, day, excluder))
        day_counts.append(counts)

    log.add("excluded", "files", "unreadable_file", len(unreadable), unreadable)
    log.add(
        "excluded",
        "files",
        "empty_day_no_tables",
        sum(1 for d in day_counts if not (d.capital_rows or d.otc_rows or d.primary_rows)),
    )
    repaired = sum(d.continuation_rows_repaired for d in day_counts)
    log.add(
        "repaired",
        "primary",
        "continuation_rows_completed_from_row_above",
        repaired,
        note="rating continuation rows (agency, rating only); broken rowspan ignored",
    )
    log.add(
        "excluded",
        "secondary",
        "malformed_row_width",
        sum(d.malformed_rows for d in day_counts),
    )
    excluder.flush(
        log,
        {
            f"secondary:{schema.TABLE_CAPITAL}": SECONDARY_REASONS,
            f"secondary:{schema.TABLE_OTC}": SECONDARY_REASONS,
            "primary": PRIMARY_REASONS,
        },
    )

    secondary = (
        pd.concat(secondary_parts, ignore_index=True) if secondary_parts else _empty_secondary()
    )
    primary = pd.concat(primary_parts, ignore_index=True) if primary_parts else _empty_primary()
    trades, face_stats = _build_trades(secondary, log)
    bond_master = master.build_bond_master(secondary, primary, trades, log)

    day_stats = pd.DataFrame([asdict(d) for d in day_counts], columns=list(_DAY_COLUMNS))
    if not day_stats.empty:
        day_stats = day_stats.sort_values("report_date", kind="mergesort").reset_index(drop=True)
    return LoadResult(
        trades=trades,
        bond_master=bond_master,
        log=log,
        day_stats=day_stats,
        raw_secondary=pd.concat(raw_secondary, ignore_index=True)
        if raw_secondary
        else pd.DataFrame(),
        raw_primary=pd.concat(raw_primary, ignore_index=True) if raw_primary else pd.DataFrame(),
        face_stats=face_stats,
    )


def load_directory(directory: Path) -> LoadResult:
    """Load every daily report in ``directory``.

    Raises:
        DataLoadError: if the directory is missing or contains no report files.
    """
    files = discover_files(directory)
    if not files:
        raise DataLoadError(
            f"no daily report files (*.xls / *.html) found in {directory}; "
            "put the NSDL Trade Repository downloads there or point --raw at data/sample"
        )
    return load_files(files)


def _empty_secondary() -> pd.DataFrame:
    columns = [
        "isin", "trade_date", "segment", "exchange", "listing_raw", "issuer_name", "description",
        "coupon_pct", "maturity_date", "rating_text", "num_trades", "value_lacs", "last_price",
        "wap", "wavg_yield", "remarks", "source_file",
    ]  # fmt: skip
    return pd.DataFrame({c: pd.Series(dtype="object") for c in columns})


def _empty_primary() -> pd.DataFrame:
    columns = [
        "isin", "issuer_name", "offer_type", "issue_type", "issue_size_cr", "issue_price",
        "issue_date", "maturity_date", "coupon_pct", "mode_of_issue", "rating_agency", "rating",
        "report_date", "source_file",
    ]  # fmt: skip
    return pd.DataFrame({c: pd.Series(dtype="object") for c in columns})


# --- output ----------------------------------------------------------------------------
def _write_csv(frame: pd.DataFrame, path: Path) -> str:
    """Write ``frame`` deterministically (LF, ISO dates, fixed float format); return sha256."""
    frame.to_csv(
        path, index=False, lineterminator="\n", float_format="%.10g", date_format="%Y-%m-%d"
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_outputs(result: LoadResult, out_dir: Path) -> dict[str, str]:
    """Write the four CSV tables and ``manifest.json`` into ``out_dir``.

    Files: ``trades.csv``, ``bond_master.csv``, ``exclusions.csv``, ``daily_counts.csv``.
    Returns ``{file: sha256}``; identical input gives identical bytes.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    digests = {
        "trades.csv": _write_csv(result.trades, out_dir / "trades.csv"),
        "bond_master.csv": _write_csv(result.bond_master, out_dir / "bond_master.csv"),
        "exclusions.csv": _write_csv(result.log.to_frame(), out_dir / "exclusions.csv"),
        "daily_counts.csv": _write_csv(result.day_stats, out_dir / "daily_counts.csv"),
    }
    manifest = {
        "rows": {
            "trades": len(result.trades),
            "bond_master": len(result.bond_master),
            "days": len(result.day_stats),
        },
        "sha256": digests,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return digests


def read_trades(path: Path) -> pd.DataFrame:
    """Read ``trades.csv`` back with proper dtypes."""
    frame = pd.read_csv(
        path,
        parse_dates=["trade_date"],
        dtype={"isin": "string", "segment": "string", "exchange": "string"},
    )
    return frame


def read_bond_master(path: Path) -> pd.DataFrame:
    """Read ``bond_master.csv`` back with proper dtypes (dates stay ISO strings)."""
    return pd.read_csv(path, dtype={"isin": "string", "rating_notch": "Int64"})


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m yubi_valuation.data.loader --raw DIR --out DIR [--report FILE]``."""
    parser = argparse.ArgumentParser(
        prog="yubi_valuation.data.loader", description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--raw", type=Path, required=True, help="directory of daily .xls/.html reports"
    )
    parser.add_argument("--out", type=Path, required=True, help="directory for the output tables")
    parser.add_argument("--report", type=Path, help="write the data-quality report (markdown) here")
    args = parser.parse_args(argv)
    try:
        result = load_directory(args.raw)
    except DataLoadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write_outputs(result, args.out)
    if args.report is not None:
        from yubi_valuation.data import quality

        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(quality.render_report(result), encoding="utf-8", newline="\n")
    print(
        f"loaded {len(result.day_stats)} day(s): {len(result.trades)} trade rows, "
        f"{len(result.bond_master)} bonds -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
