"""Extract the three tables from one daily NSDL Trade Repository file.

The files carry an ``.xls`` extension but are HTML: a ``<div>`` holding three
``<table>`` elements, each starting with a one-cell title row
(``... for 04-Dec-2026``) followed by the real header row. Two defects in the
markup are handled here, and counted rather than hidden:

* **Broken ``rowspan``.** In the primary-issuance table a bond with several
  ratings is written as one full row (``rowspan=N`` on the first cells) followed by
  2-cell continuation rows holding only ``(rating agency, rating)``. In 7 of the
  31 files ``N`` exceeds the number of continuation rows, and ``pandas.read_html``
  then spills the spanned cells into the wrong rows and widens the table to 24 or
  35 columns. The continuation rows themselves are reliable, so ``rowspan`` is
  ignored and each continuation row is completed from the full row above it.
* **Type inference.** Cells mix numbers, ``-`` and text, and the primary table uses
  Indian digit grouping (``1,00,000``). Every cell is therefore read as a raw
  string (``converters=str``) and parsed explicitly downstream, where failures
  can be counted.

``pandas.read_html`` remains the cell-extraction engine; ``lxml`` (already a
pinned dependency of pandas' HTML reader) only normalises the structure first.
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from lxml import etree, html

from yubi_valuation.data import schema
from yubi_valuation.data.errors import DataLoadError

_WHITESPACE = re.compile(r"\s+")


@dataclass
class RawTable:
    """One extracted table: raw strings under canonical column names, plus repair counts."""

    kind: str
    title: str
    frame: pd.DataFrame
    continuation_rows_repaired: int = 0
    malformed_rows: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class RawDay:
    """All tables of one daily file."""

    source_file: str
    report_date: str | None
    tables: dict[str, RawTable]
    notes: list[str] = field(default_factory=list)


def element_text(element: Any) -> str:
    """Whitespace-collapsed text content of an lxml element."""
    return _WHITESPACE.sub(" ", element.text_content()).strip()


def normalise_header(text: str) -> str:
    """Lower-case a header with ``*`` footnote marks and repeated whitespace removed."""
    return _WHITESPACE.sub(" ", text.replace("*", "")).strip().lower()


def classify_title(title: str) -> str | None:
    """Table kind (``capital``/``otc``/``primary``) from its title row, or ``None``."""
    for kind, pattern in schema.TITLE_PATTERNS.items():
        if pattern.search(title):
            return kind
    return None


def row_cells(row: Any) -> list[Any]:
    """The ``<td>``/``<th>`` children of an lxml ``<tr>``."""
    return [c for c in row if isinstance(c.tag, str) and c.tag.lower() in ("td", "th")]


def split_table(table: Any) -> tuple[str, list[str], list[list[str]], list[Any]]:
    """Return ``(title, header, body_cells, body_rows)`` for an lxml ``<table>``.

    The title row has a single header cell; the header row is the next row made only of
    ``<th>`` cells. Everything after it is body.
    """
    rows = [r for r in table.iter("tr")]
    title = ""
    header: list[str] | None = None
    body_rows: list[Any] = []
    for row in rows:
        cells = row_cells(row)
        if header is None:
            if cells and all(c.tag.lower() == "th" for c in cells):
                if len(cells) == 1 and not title:
                    title = element_text(cells[0])
                else:
                    header = [element_text(c) for c in cells]
            continue
        if cells:
            body_rows.append(row)
    if header is None:
        raise DataLoadError("table has no header row of <th> cells")
    body = [[element_text(c) for c in row_cells(r)] for r in body_rows]
    return title, header, body, body_rows


def _build_frame(
    kind: str, header: list[str], body: list[list[str]], source_file: str
) -> tuple[pd.DataFrame, int, list[tuple[int, str]]]:
    """Repair continuation rows, then let ``pandas.read_html`` extract the cells as strings."""
    mapping = schema.HEADERS_BY_TABLE[kind]
    canonical = [mapping.get(normalise_header(h)) for h in header]
    missing = sorted(set(mapping.values()) - {c for c in canonical if c})
    if missing:
        raise DataLoadError(
            f"{source_file}: '{kind}' table is missing expected columns {missing}; "
            f"header row was {header}"
        )
    width = len(header)
    n_rating = len(schema.PRIMARY_PER_RATING_COLUMNS)

    repaired = 0
    malformed: list[tuple[int, str]] = []
    rows: list[list[str]] = []
    parent: list[str] | None = None
    for i, cells in enumerate(body):
        if len(cells) == width:
            rows.append(cells)
            parent = cells
        elif kind == schema.TABLE_PRIMARY and len(cells) == n_rating and parent is not None:
            rows.append([*parent[: width - n_rating], *cells])
            repaired += 1
        else:
            malformed.append((i, f"expected {width} cells, found {len(cells)}"))

    if not rows:
        keep = [c for c in canonical if c]
        return pd.DataFrame({c: pd.Series(dtype="str") for c in keep}), repaired, malformed

    # Re-serialise the repaired rows as a plain table and read it with pandas.
    root = etree.Element("table")
    head = etree.SubElement(etree.SubElement(root, "thead"), "tr")
    for name in header:
        etree.SubElement(head, "th").text = name
    tbody = etree.SubElement(root, "tbody")
    for cells in rows:
        tr = etree.SubElement(tbody, "tr")
        for value in cells:
            etree.SubElement(tr, "td").text = value
    markup = etree.tostring(root, encoding="unicode")
    (frame,) = pd.read_html(
        io.StringIO(markup),
        flavor="lxml",
        header=0,
        converters={i: str for i in range(width)},
        keep_default_na=False,
        na_values=[],
        thousands=None,
    )
    frame.columns = canonical
    frame = frame.loc[:, [c for c in canonical if c]]
    if len(frame) != len(rows):  # pragma: no cover - defensive
        raise DataLoadError(f"{source_file}: pandas returned {len(frame)} rows for {len(rows)}")
    return frame.reset_index(drop=True), repaired, malformed


def parse_html(text: str, source_file: str) -> RawDay:
    """Parse the HTML of one daily report.

    Tables are located by their title row, not by position, so a reordered or
    partial file still parses. A file without any recognised table is an empty day:
    it returns a ``RawDay`` with no tables and a note, rather than failing.

    Raises:
        DataLoadError: if the text is not parseable HTML, or a recognised table lacks
            expected columns.
    """
    if not text.strip():
        return RawDay(source_file, None, {}, ["file is empty"])
    try:
        document = html.fromstring(text)
    except (etree.ParserError, etree.XMLSyntaxError) as exc:
        raise DataLoadError(f"{source_file}: cannot parse as HTML ({exc})") from exc

    tables: dict[str, RawTable] = {}
    notes: list[str] = []
    dates: set[str] = set()
    for element in document.iter("table"):
        try:
            title, header, body, _ = split_table(element)
        except DataLoadError as exc:
            notes.append(f"unrecognised table skipped: {exc}")
            continue
        kind = classify_title(title)
        if kind is None:
            notes.append(f"table with unrecognised title skipped: {title!r}")
            continue
        if kind in tables:
            notes.append(f"duplicate '{kind}' table ignored: {title!r}")
            continue
        match = schema.TITLE_DATE_PATTERN.search(title)
        if match:
            dates.add(match.group(1))
        frame, repaired, malformed = _build_frame(kind, header, body, source_file)
        tables[kind] = RawTable(kind, title, frame, repaired, malformed)

    if len(dates) > 1:
        notes.append(f"table titles disagree on the report date: {sorted(dates)}")
    report_date = sorted(dates)[0] if dates else None
    if not tables:
        notes.append("no recognised tables (empty or non-trading day)")
    return RawDay(source_file, report_date, tables, notes)


def read_day(path: Path) -> RawDay:
    """Read and parse one daily file from disk."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise DataLoadError(f"{path.name}: cannot read file ({exc})") from exc
    return parse_html(text, path.name)


def discover_files(
    directory: Path, suffixes: Iterable[str] = (".xls", ".html", ".htm")
) -> list[Path]:
    """Daily report files in ``directory``, sorted by name for deterministic order."""
    if not directory.is_dir():
        raise DataLoadError(f"data directory not found: {directory}")
    wanted = {s.lower() for s in suffixes}
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in wanted)
