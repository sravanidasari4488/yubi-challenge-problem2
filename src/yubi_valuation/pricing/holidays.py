r"""Holiday calendars and business-day adjustment.

A :class:`HolidayCalendar` is a weekend mask plus a set of closed dates. Dates that fall on a
closed day are moved by a :class:`BusinessDayConvention`:

* ``FOLLOWING``: the next business day, :math:`d' = \min\{x \ge d : x \text{ open}\}`.
* ``MODIFIED_FOLLOWING``: as ``FOLLOWING``, unless that crosses into the next month, in
  which case ``PRECEDING`` is used.
* ``PRECEDING``: the previous business day, :math:`d' = \max\{x \le d : x \text{ open}\}`.
* ``UNADJUSTED``: :math:`d' = d`.

Indian holidays are not computable from a rule (many follow the lunar calendar and are
announced by the exchanges), so the calendar is data, loaded from a file. The bundled
``calendars/india_stub.csv`` is a **stub**: it lists only the fixed-date holidays and must be
replaced with the exchange holiday list for production use.

File format: one holiday per line, ``YYYY-MM-DD`` optionally followed by a comma and a name.
Blank lines and lines starting with ``#`` are ignored.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from yubi_valuation.pricing.daycount import DateArray, to_dates
from yubi_valuation.pricing.errors import CalendarError, InvalidInputError

INDIA_STUB_PATH = Path(__file__).parent / "calendars" / "india_stub.csv"
"""Bundled stub calendar (fixed-date Indian holidays only)."""

_WEEKDAY_MASKS = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}


class BusinessDayConvention(Enum):
    """How a date that falls on a non-business day is moved."""

    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modifiedfollowing"
    PRECEDING = "preceding"


@dataclass(frozen=True)
class HolidayCalendar:
    """Weekend mask plus a set of closed dates.

    Attributes:
        holidays: Closed dates other than weekends.
        weekend: Weekday numbers (Monday = 0) that are closed. Defaults to Saturday, Sunday.
        name: Label used in messages.
    """

    holidays: frozenset[dt.date] = field(default_factory=frozenset)
    weekend: tuple[int, ...] = (5, 6)
    name: str = "custom"

    def __post_init__(self) -> None:
        """Validate the weekend mask."""
        if any(w not in _WEEKDAY_MASKS for w in self.weekend) or len(set(self.weekend)) > 5:
            raise InvalidInputError(f"weekend must list weekday numbers 0-6, got {self.weekend}")

    @property
    def _weekmask(self) -> str:
        return "".join("0" if i in self.weekend else "1" for i in range(7))

    @property
    def _holiday_array(self) -> DateArray:
        return np.array(sorted(self.holidays), dtype="datetime64[D]")

    @classmethod
    def weekends_only(cls) -> HolidayCalendar:
        """A calendar with Saturday and Sunday closed and no other holidays."""
        return cls(name="weekends-only")

    @classmethod
    def from_dates(cls, dates: Iterable[Any], name: str = "custom") -> HolidayCalendar:
        """Build a calendar from an iterable of dates."""
        items = list(dates)
        days = to_dates(items, "holidays") if items else np.array([], dtype="datetime64[D]")
        return cls(holidays=frozenset(d.item() for d in np.atleast_1d(days)), name=name)

    @classmethod
    def from_file(cls, path: str | Path) -> HolidayCalendar:
        """Load a calendar from a holiday file (format in the module docstring).

        Raises:
            CalendarError: If the file cannot be read or a line is not a valid date.
        """
        file = Path(path)
        try:
            text = file.read_text(encoding="utf-8")
        except OSError as exc:
            raise CalendarError(f"cannot read holiday file {file}: {exc}") from exc
        days: list[dt.date] = []
        for number, raw in enumerate(text.splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            token = line.split(",", 1)[0].strip()
            try:
                days.append(dt.date.fromisoformat(token))
            except ValueError as exc:
                raise CalendarError(
                    f"{file}:{number}: {token!r} is not an ISO date (YYYY-MM-DD)"
                ) from exc
        return cls(holidays=frozenset(days), name=file.stem)

    @classmethod
    def india_stub(cls) -> HolidayCalendar:
        """The bundled stub calendar of fixed-date Indian holidays (not exhaustive)."""
        return cls.from_file(INDIA_STUB_PATH)

    def is_business_day(self, dates: Any) -> np.ndarray[Any, np.dtype[np.bool_]]:
        """True where the date is open: ``busday`` test against the weekend mask and holidays."""
        d = to_dates(dates)
        return np.asarray(np.is_busday(d, weekmask=self._weekmask, holidays=self._holiday_array))

    def adjust(
        self,
        dates: Any,
        convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
    ) -> DateArray:
        """Move dates that fall on closed days according to ``convention``.

        Formula: see the module docstring. Dates already open are returned unchanged.
        """
        d = to_dates(dates)
        if convention is BusinessDayConvention.UNADJUSTED:
            return d
        return np.asarray(
            np.busday_offset(
                d,
                0,
                roll=convention.value,
                weekmask=self._weekmask,
                holidays=self._holiday_array,
            ),
            dtype="datetime64[D]",
        )

    def add_business_days(self, dates: Any, days: int) -> DateArray:
        """Move forward (or back, if negative) by whole business days.

        Formula: roll :math:`d` forward to an open day, then step ``days`` open days. Used
        for settlement lags such as T+1.
        """
        d = to_dates(dates)
        return np.asarray(
            np.busday_offset(
                d, days, roll="forward", weekmask=self._weekmask, holidays=self._holiday_array
            ),
            dtype="datetime64[D]",
        )
