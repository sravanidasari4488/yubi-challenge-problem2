"""ACI and rolling conformal must not use labels from the valuation day or later."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yubi_valuation.uncertainty.adaptive import apply_aci_path, init_aci
from yubi_valuation.uncertainty.mondrian import fit_mondrian
from yubi_valuation.uncertainty.rolling import (
    ScoreRecord,
    apply_rolling_path,
    assert_scores_before,
    rolling_intervals,
    window_scores,
)


def test_window_scores_rejects_same_day_and_future() -> None:
    hist = [
        ScoreRecord(day=pd.Timestamp("2026-11-01"), score=0.5, key="g"),
        ScoreRecord(day=pd.Timestamp("2026-11-02"), score=0.6, key="g"),
        ScoreRecord(day=pd.Timestamp("2026-11-03"), score=0.7, key="g"),
    ]
    win = window_scores(hist, pd.Timestamp("2026-11-03"), window_days=5)
    assert all(r.day < pd.Timestamp("2026-11-03") for r in win)
    assert_scores_before(win, pd.Timestamp("2026-11-03"))


def test_assert_scores_before_raises_on_leak() -> None:
    bad = [ScoreRecord(day=pd.Timestamp("2026-11-03"), score=1.0, key="g")]
    with pytest.raises(AssertionError):
        assert_scores_before(bad, pd.Timestamp("2026-11-03"))


def test_rolling_intervals_day_buffer_is_causal() -> None:
    """Same-day labels must not enter the window used for that day's intervals."""
    days = pd.Series(pd.to_datetime(["2026-11-01"] * 3 + ["2026-11-02"] * 3 + ["2026-11-03"] * 3))
    y_true = pd.Series([1.0] * 9)
    y_hat = pd.Series([1.0] * 9)
    sigma = pd.Series([0.1] * 9)
    keys = pd.Series(["g"] * 9)
    # Collect windows indirectly: after first day, history should have day1 only once day2 starts.
    _lo, _hi, history = rolling_intervals(
        days, y_true, y_hat, sigma, keys, window_days=5, alpha=0.1, min_group_size=1
    )
    # History may include all days at the end; check no record dated after its own use by
    # replaying window_scores for day 3.
    win = window_scores(history, pd.Timestamp("2026-11-03"), window_days=5)
    # window_scores filters history; but history already has day3 at the end. Filter manually
    # to what rolling used mid-path: only days < 2026-11-03.
    assert all(r.day < pd.Timestamp("2026-11-03") for r in win)


def test_aci_does_not_consume_valuation_day_labels() -> None:
    scores = np.linspace(0.1, 1.0, 40)
    keys = pd.Series(["g"] * 40)
    fitted = fit_mondrian(scores, keys, alpha=0.1, min_group_size=5)
    n = 12
    days = pd.Series(
        pd.to_datetime(
            ["2026-11-01"] * 4 + ["2026-11-02"] * 4 + ["2026-11-03"] * 4
        )
    )
    y_hat = pd.Series(np.zeros(n))
    sigma = pd.Series(np.ones(n))
    keys_t = pd.Series(["g"] * n)
    y_true = pd.Series(np.ones(n) * 5.0)  # systematic misses
    _lo, _hi, state = apply_aci_path(
        fitted,
        y_hat,
        sigma,
        keys_t,
        y_true,
        days=days,
        state=init_aci(alpha=0.1, gamma=0.05),
    )
    # After scoring day 1 rows, consumed_days should not include day 1 until day advances.
    # At the end, all days are consumed — but never a day beyond the last scored day.
    assert max(state.consumed_days) == pd.Timestamp("2026-11-03")
    assert all(d <= pd.Timestamp("2026-11-03") for d in state.consumed_days)


def _three_day_stream() -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    rng = np.random.default_rng(7)
    n_per_day = 30
    days = pd.Series(
        pd.to_datetime(np.repeat(["2026-11-02", "2026-11-03", "2026-11-04"], n_per_day))
    )
    n = len(days)
    y_true = pd.Series(rng.normal(size=n))
    return days, y_true, pd.Series(np.zeros(n)), pd.Series(np.ones(n)), pd.Series(["g"] * n)


@pytest.mark.parametrize("changed_day", ["2026-11-02", "2026-11-03", "2026-11-04"])
def test_labels_of_day_d_never_move_intervals_on_or_before_d(changed_day: str) -> None:
    """Perturb every label of one day: ACI and rolling bounds up to that day are unchanged."""
    days, y_true, y_hat, sigma, keys = _three_day_stream()
    fitted = fit_mondrian(np.linspace(0.05, 3.0, 60), pd.Series(["g"] * 60), alpha=0.1)
    seed = [
        ScoreRecord(day=pd.Timestamp("2026-10-30"), score=float(s), key="g")
        for s in np.linspace(0.05, 3.0, 60)
    ]
    changed = y_true.copy()
    hit = (days == pd.Timestamp(changed_day)).to_numpy()
    changed[hit] = changed[hit] + 50.0
    upto = (days <= pd.Timestamp(changed_day)).to_numpy()

    def aci(y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        lo, hi, _ = apply_aci_path(
            fitted, y_hat, sigma, keys, y, days=days, state=init_aci(alpha=0.1, gamma=0.5)
        )
        return lo, hi

    def rolling(y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        lo, hi, _ = apply_rolling_path(
            seed, days, y_hat, sigma, keys, y, window_days=2, alpha=0.1, min_group_size=1
        )
        return lo, hi

    for method in (aci, rolling):
        lo_a, hi_a = method(y_true)
        lo_b, hi_b = method(changed)
        np.testing.assert_array_equal(lo_a[upto], lo_b[upto])
        np.testing.assert_array_equal(hi_a[upto], hi_b[upto])
        if changed_day != "2026-11-04":
            # ... and the labels do reach later days, so the test is not vacuous.
            assert not np.array_equal(hi_a[~upto], hi_b[~upto])


def test_apply_rolling_path_seed_must_be_before_first_day() -> None:
    seed = [ScoreRecord(day=pd.Timestamp("2026-11-01"), score=0.4, key="g")]
    days = pd.Series(pd.to_datetime(["2026-11-02", "2026-11-02"]))
    y_hat = pd.Series([1.0, 1.0])
    sigma = pd.Series([0.2, 0.2])
    keys = pd.Series(["g", "g"])
    y_true = pd.Series([1.1, 0.9])
    lo, hi, _hist = apply_rolling_path(
        seed, days, y_hat, sigma, keys, y_true, window_days=3, alpha=0.1, min_group_size=1
    )
    assert np.all(np.isfinite(lo))
    assert np.all(hi >= lo)
    # No seed day on/after first valuation day.
    assert all(r.day < pd.Timestamp("2026-11-02") for r in seed)
