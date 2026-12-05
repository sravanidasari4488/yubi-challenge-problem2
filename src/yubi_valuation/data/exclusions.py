"""Audit log for the data layer: nothing is dropped, changed or guessed without a record.

Each entry says what happened (``kind``), where (``table``), why (``reason``), how many
rows it touched and a few example keys. ``excluded`` rows leave the output tables;
``flagged`` rows stay but carry a marker column; ``repaired`` rows were fixed in place;
``imputed`` values were filled from other evidence.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final, Literal

import pandas as pd

Kind = Literal["excluded", "flagged", "repaired", "imputed"]
KINDS: Final[tuple[str, ...]] = ("excluded", "flagged", "repaired", "imputed")
MAX_EXAMPLES: Final[int] = 5


@dataclass(frozen=True)
class LogEntry:
    """One logged event class."""

    kind: Kind
    table: str
    reason: str
    count: int
    examples: tuple[str, ...] = ()
    note: str = ""


class ExclusionLog:
    """Ordered collection of :class:`LogEntry`, written out with the data and in the report."""

    def __init__(self) -> None:
        """Start with an empty log."""
        self._entries: list[LogEntry] = []

    def add(
        self,
        kind: Kind,
        table: str,
        reason: str,
        count: int,
        examples: Iterable[object] = (),
        note: str = "",
    ) -> None:
        """Record ``count`` rows.

        Zero counts are still stored: "checked, found none" is information, and it keeps
        the report's reason list stable across datasets.
        """
        shown = tuple(str(e) for e in list(examples)[:MAX_EXAMPLES])
        self._entries.append(LogEntry(kind, table, reason, int(count), shown, note))

    @property
    def entries(self) -> tuple[LogEntry, ...]:
        """All entries in the order they were added."""
        """All entries in the order they were added."""
        return tuple(self._entries)

    def count(self, kind: Kind, reason: str, table: str | None = None) -> int:
        """Total rows logged under ``(kind, reason)`` (optionally for one table)."""
        return sum(
            e.count
            for e in self._entries
            if e.kind == kind and e.reason == reason and (table is None or e.table == table)
        )

    def to_frame(self) -> pd.DataFrame:
        """The log as a tidy frame in insertion order."""
        return pd.DataFrame(
            {
                "kind": [e.kind for e in self._entries],
                "table": [e.table for e in self._entries],
                "reason": [e.reason for e in self._entries],
                "count": [e.count for e in self._entries],
                "examples": ["; ".join(e.examples) for e in self._entries],
                "note": [e.note for e in self._entries],
            }
        )
