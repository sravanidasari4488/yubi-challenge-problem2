"""Walk-forward splits are time-ordered, disjoint, and never shuffled."""

from __future__ import annotations

import pandas as pd
import pytest

from yubi_valuation.eval.splits import assign_split_column, make_time_split, ordered_trading_days


def test_ordered_trading_days_sorts_and_deduplicates() -> None:
    days = ordered_trading_days(["2026-12-03", "2026-12-01", "2026-12-03", "2026-12-02"])
    assert [d.date().isoformat() for d in days] == [
        "2026-12-01",
        "2026-12-02",
        "2026-12-03",
    ]


def test_make_time_split_is_disjoint_and_contiguous() -> None:
    days = [f"2026-10-{d:02d}" for d in range(1, 21)]  # 20 calendar days as stand-ins
    split = make_time_split(days, n_test=5, n_calibration=5)
    assert len(split.test_days) == 5
    assert len(split.calibration_days) == 5
    assert len(split.train_days) == 10
    assert set(split.train_days).isdisjoint(split.calibration_days)
    assert set(split.train_days).isdisjoint(split.test_days)
    assert set(split.calibration_days).isdisjoint(split.test_days)
    assert split.train_days[-1] < split.calibration_days[0] < split.test_days[0]
    assert split.test_days == split.trading_days[-5:]
    # Reversed input must not change the cut (no shuffle).
    again = make_time_split(list(reversed(days)), n_test=5, n_calibration=5)
    assert again == split


def test_short_calendar_gives_empty_train_but_keeps_test() -> None:
    days = [f"2026-11-{d:02d}" for d in range(10, 18)]  # 8 days
    split = make_time_split(days, n_test=5, n_calibration=5)
    assert len(split.test_days) == 5
    assert len(split.calibration_days) == 3
    assert split.train_days == ()


def test_too_few_days_raises() -> None:
    with pytest.raises(ValueError, match="at least 5 trading days"):
        make_time_split(["2026-12-01", "2026-12-02"], n_test=5)


def test_assign_split_column() -> None:
    split = make_time_split([f"2026-10-{d:02d}" for d in range(1, 16)], n_test=5, n_calibration=5)
    frame = pd.DataFrame({"valuation_date": list(split.trading_days)})
    roles = assign_split_column(frame, split)
    assert list(roles[:5]) == ["train"] * 5
    assert set(roles[roles == "test"]) == {"test"}
    assert (roles == "calibration").sum() == 5
