"""Cut a small, committed sample out of the raw daily reports.

``data/raw/`` is git-ignored (it is large and licensed), but ``make run`` must work offline on
a fresh clone, so a few days are committed under ``data/sample/``. The sample keeps the
original NSDL HTML structure and cell text per row (re-serialised by lxml, so quoting differs
from the download), including the broken ``rowspan`` markup, so it exercises exactly the
parser that the full data goes through.

Selection rules (all deterministic, none uses the data values):

* the last ``days`` report dates (by the date in the table titles);
* a secondary-table row is kept iff ``int(sha1(isin).hexdigest(), 16) % modulus == 0``. The
  decision depends on the ISIN only, so a bond keeps *all* its rows on *all* sample days
  and in *both* segments, which keeps the face-value cross-check and rating recovery working;
* every primary-issuance row is kept (they are few and carry the ratings).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from lxml import html

from yubi_valuation.data import schema
from yubi_valuation.data.errors import DataLoadError
from yubi_valuation.data.html_tables import (
    classify_title,
    discover_files,
    element_text,
    normalise_header,
    read_day,
    row_cells,
    split_table,
)
from yubi_valuation.data.parse import parse_date

DEFAULT_DAYS = 5
DEFAULT_MODULUS = 4
SAMPLE_PATTERN = "TradeRepository_{date}.xls"


@dataclass(frozen=True)
class SampleSummary:
    """What :func:`build_sample` wrote."""

    files: tuple[str, ...]
    rows_kept: int
    rows_seen: int


def isin_selected(isin: str, modulus: int = DEFAULT_MODULUS) -> bool:
    r"""True iff the ISIN falls in the sample: :math:`H(\text{isin}) \bmod m = 0`.

    ``H`` is SHA-1 read as a big integer; ``m`` is ``modulus``. About ``1/m`` of ISINs are
    selected, independent of price, rating or issuer.
    """
    if modulus < 1:
        raise ValueError(f"modulus must be >= 1, got {modulus}")
    return int(hashlib.sha1(isin.strip().upper().encode("ascii")).hexdigest(), 16) % modulus == 0


def _filter_document(text: str, modulus: int) -> tuple[str, int, int]:
    """Drop unselected secondary rows from one file's HTML; return ``(html, kept, seen)``."""
    document = html.fromstring(text)
    kept = seen = 0
    for table in document.iter("table"):
        title, header, _, body_rows = split_table(table)
        kind = classify_title(title)
        if kind is None or kind == schema.TABLE_PRIMARY:
            continue
        mapping = schema.HEADERS_BY_TABLE[kind]
        canonical = [mapping.get(normalise_header(h)) for h in header]
        if "isin" not in canonical:
            raise DataLoadError(f"'{kind}' table has no ISIN column; header was {header}")
        index = canonical.index("isin")
        for row in body_rows:
            cells = row_cells(row)
            seen += 1
            if index < len(cells) and isin_selected(element_text(cells[index]), modulus):
                kept += 1
            else:
                row.getparent().remove(row)
    return html.tostring(document, encoding="unicode"), kept, seen


def build_sample(
    raw_dir: Path,
    out_dir: Path,
    days: int = DEFAULT_DAYS,
    modulus: int = DEFAULT_MODULUS,
) -> SampleSummary:
    """Write the sample files; return what was written.

    Raises:
        DataLoadError: if ``raw_dir`` has no readable report with a date in its titles.
    """
    if days < 1:
        raise ValueError(f"days must be >= 1, got {days}")
    dated: dict[str, Path] = {}
    for path in discover_files(raw_dir):
        report = read_day(path)
        if report.report_date is not None and report.tables:
            parsed = parse_date(report.report_date)
            if parsed is not None:
                dated.setdefault(parsed.isoformat(), path)
    if not dated:
        raise DataLoadError(f"no dated daily reports found in {raw_dir}")
    chosen = sorted(dated)[-days:]

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob(SAMPLE_PATTERN.format(date="*")):
        stale.unlink()
    written: list[str] = []
    total_kept = total_seen = 0
    for day in chosen:
        text = dated[day].read_text(encoding="utf-8-sig")
        filtered, kept, seen = _filter_document(text, modulus)
        name = SAMPLE_PATTERN.format(date=day)
        (out_dir / name).write_text(filtered, encoding="utf-8", newline="\n")
        written.append(name)
        total_kept += kept
        total_seen += seen
    return SampleSummary(tuple(written), total_kept, total_seen)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m yubi_valuation.data.sample --raw DIR --out DIR``."""
    parser = argparse.ArgumentParser(prog="yubi_valuation.data.sample", description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/sample"))
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    parser.add_argument("--modulus", type=int, default=DEFAULT_MODULUS)
    args = parser.parse_args(argv)
    try:
        summary = build_sample(args.raw, args.out, args.days, args.modulus)
    except DataLoadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"wrote {len(summary.files)} sample file(s) to {args.out}: kept "
        f"{summary.rows_kept:,} of {summary.rows_seen:,} secondary rows"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
