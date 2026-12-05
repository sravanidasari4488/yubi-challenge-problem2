r"""Expanding-window, time-ordered walk-forward splits.

Trading days are sorted ascending and never shuffled. With :math:`D` ordered days
:math:`d_1 < \cdots < d_D`:

* **TEST** = the last ``n_test`` days :math:`\{d_{D-n_\text{test}+1},\ldots,d_D\}`
* **CALIBRATION** = the ``n_calibration`` days immediately before TEST
* **TRAIN** = every earlier day

The calibration fold is reserved for conformal calibration and must not be used to fit
point-estimate baselines. Expanding-window means TRAIN grows if the window is rolled
forward; this module exposes one cut of the loaded calendar.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import pandas as pd

from yubi_valuation.features.asof import as_of_timestamp


@dataclass(frozen=True)
class TimeSplit:
    """Disjoint train / calibration / test day sets (time-ordered, never shuffled)."""

    trading_days: tuple[pd.Timestamp, ...]
    train_days: tuple[pd.Timestamp, ...]
    calibration_days: tuple[pd.Timestamp, ...]
    test_days: tuple[pd.Timestamp, ...]

    def role_of(self, day: pd.Timestamp | str) -> str:
        """Return ``train``, ``calibration``, ``test``, or ``unknown``."""
        d = as_of_timestamp(day)
        if d in self.train_days:
            return "train"
        if d in self.calibration_days:
            return "calibration"
        if d in self.test_days:
            return "test"
        return "unknown"


def ordered_trading_days(dates: Iterable[pd.Timestamp | str]) -> tuple[pd.Timestamp, ...]:
    """Unique trading days sorted ascending (deterministic, no shuffle)."""
    days = sorted({as_of_timestamp(d) for d in dates})
    return tuple(days)


def make_time_split(
    dates: Sequence[pd.Timestamp | str] | Iterable[pd.Timestamp | str],
    *,
    n_test: int = 5,
    n_calibration: int = 5,
) -> TimeSplit:
    """Cut the ordered calendar into train / calibration / test.

    Raises:
        ValueError: if ``n_test`` or ``n_calibration`` is negative, or there are fewer
            than ``n_test`` distinct trading days (a test fold is mandatory).
    """
    if n_test < 1:
        raise ValueError(f"n_test must be >= 1, got {n_test}")
    if n_calibration < 0:
        raise ValueError(f"n_calibration must be >= 0, got {n_calibration}")
    days = ordered_trading_days(dates)
    if len(days) < n_test:
        raise ValueError(
            f"need at least {n_test} trading days for the test fold, found {len(days)}"
        )
    test = days[-n_test:]
    rest = days[:-n_test]
    if len(rest) >= n_calibration:
        calibration = rest[-n_calibration:]
        train = rest[:-n_calibration] if n_calibration else rest
    else:
        # Short calendar: give what remains to calibration, leave train empty.
        calibration = rest
        train = ()
    split = TimeSplit(
        trading_days=days,
        train_days=tuple(train),
        calibration_days=tuple(calibration),
        test_days=tuple(test),
    )
    _assert_disjoint(split)
    return split


def _assert_disjoint(split: TimeSplit) -> None:
    sets = (
        set(split.train_days),
        set(split.calibration_days),
        set(split.test_days),
    )
    if len(sets[0] & sets[1]) or len(sets[0] & sets[2]) or len(sets[1] & sets[2]):
        raise AssertionError("train / calibration / test day sets are not disjoint")
    union = sets[0] | sets[1] | sets[2]
    # Days can only be missing when n_test exhausted the calendar into test+partial cal.
    if not union.issubset(set(split.trading_days)):
        raise AssertionError("split days are not a subset of the trading calendar")


def assign_split_column(
    frame: pd.DataFrame, split: TimeSplit, column: str = "valuation_date"
) -> pd.Series:
    """Map each row's date to ``train`` / ``calibration`` / ``test`` / ``unknown``."""
    roles = {d: "train" for d in split.train_days}
    roles.update({d: "calibration" for d in split.calibration_days})
    roles.update({d: "test" for d in split.test_days})
    return pd.to_datetime(frame[column]).map(lambda d: roles.get(as_of_timestamp(d), "unknown"))
