r"""Hard guard: training / tuning / calibration must never read TEST-period rows.

A process-wide allow-list of fold names (``train``, ``calibration``, ``test``) is checked
whenever a frame is passed into a guarded fit or calibrate call. The final reporting script
is the only caller that opens the ``test`` fold. Unit tests flip the allow-list and assert
that a ``TestLeakError`` is raised when test dates sneak in.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from threading import local

import pandas as pd

from yubi_valuation.eval.splits import TimeSplit
from yubi_valuation.features.asof import as_of_timestamp

_state: local = local()


class LeakError(RuntimeError):
    """Raised when a guarded routine sees a valuation date that falls in a forbidden fold."""


# Back-compat alias (avoid a ``Test*`` class name — pytest collects those).
TestLeakError = LeakError


def _allowed() -> frozenset[str] | None:
    """``None`` means unrestricted (default for ad-hoc scripts); a set restricts folds."""
    return getattr(_state, "allowed", None)


@contextmanager
def allow_folds(*folds: str) -> Iterator[None]:
    """Restrict guarded calls to the named folds for the duration of the block."""
    previous = _allowed()
    _state.allowed = frozenset(folds)
    try:
        yield
    finally:
        _state.allowed = previous


def assert_no_test_rows(
    frame: pd.DataFrame,
    split: TimeSplit,
    *,
    date_column: str = "valuation_date",
    context: str = "fit",
) -> None:
    """Raise :class:`TestLeakError` if ``frame`` contains a forbidden fold's dates.

    When the allow-list is unset, only the ``test`` fold is forbidden (safe default for
    training code). When the allow-list is set, every date must map to an allowed fold.
    """
    if frame.empty:
        return
    dates = pd.to_datetime(frame[date_column])
    allowed = _allowed()
    forbidden: list[str] = []
    for d in dates.unique():
        role = split.role_of(pd.Timestamp(d))
        if allowed is None:
            if role == "test":
                forbidden.append(f"{pd.Timestamp(d).date()}({role})")
        elif role not in allowed:
            forbidden.append(f"{pd.Timestamp(d).date()}({role})")
    if forbidden:
        raise LeakError(
            f"{context} saw forbidden valuation dates {forbidden[:5]}"
            f"{'...' if len(forbidden) > 5 else ''}; "
            f"allowed={sorted(allowed) if allowed is not None else ['train', 'calibration']}"
        )


def assert_dates_not_in_test(
    dates: Iterable[pd.Timestamp | str],
    split: TimeSplit,
    *,
    context: str,
) -> None:
    """Raise if any date falls in the test fold."""
    bad = [as_of_timestamp(d) for d in dates if split.role_of(d) == "test"]
    if bad:
        raise LeakError(f"{context} referenced test dates {[d.date() for d in bad[:5]]}")
