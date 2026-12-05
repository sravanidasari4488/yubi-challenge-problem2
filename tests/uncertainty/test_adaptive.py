"""ACI: one step per valuation day, and long-run miscoverage converges to alpha."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yubi_valuation.uncertainty.adaptive import ACIState, apply_aci_path, init_aci
from yubi_valuation.uncertainty.mondrian import MondrianConformal, fit_mondrian, predict_mondrian

ALPHA = 0.1


def _calibration(seed: int = 0, n: int = 500) -> MondrianConformal:
    """Mondrian bag of |N(0, 1)| scores: exact for unit-scale residuals."""
    rng = np.random.default_rng(seed)
    return fit_mondrian(
        np.abs(rng.normal(size=n)), pd.Series(["g"] * n), alpha=ALPHA, min_group_size=5
    )


def _shifted_stream(
    n_days: int, rows_per_day: int, *, shift_day: int, scale_after: float, seed: int = 1
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Residuals are N(0, 1) before ``shift_day`` and N(0, scale_after^2) from it on."""
    rng = np.random.default_rng(seed)
    day_index = np.repeat(np.arange(n_days), rows_per_day)
    scale = np.where(day_index < shift_day, 1.0, scale_after)
    n = day_index.size
    y_true = pd.Series(rng.normal(size=n) * scale)
    days = pd.Series(pd.Timestamp("2026-01-01") + pd.to_timedelta(day_index, unit="D"))
    return y_true, pd.Series(np.zeros(n)), pd.Series(np.ones(n)), pd.Series(["g"] * n), days


def _day_miss_rates(state: ACIState) -> np.ndarray:
    return np.asarray([h["miss_rate"] for h in state.history], dtype=float)


def _alpha_path(state: ACIState) -> np.ndarray:
    return np.asarray([h["alpha_used"] for h in state.history], dtype=float)


def test_misses_lower_alpha_one_step_per_day() -> None:
    fitted = _calibration()
    n = 20
    days = pd.Series(pd.to_datetime(["2026-11-01"] * 10 + ["2026-11-02"] * 10))
    _lo, _hi, final = apply_aci_path(
        fitted,
        pd.Series(np.zeros(n)),
        pd.Series(np.full(n, 0.01)),
        pd.Series(["g"] * n),
        pd.Series(np.full(n, 5.0)),  # every row misses
        days=days,
        state=init_aci(alpha=ALPHA, gamma=0.05),
    )
    # Two days -> two steps of gamma * (alpha - 1); a smaller level means wider intervals.
    assert len(final.history) == 2
    assert final.alpha_t == pytest.approx(ALPHA + 2 * 0.05 * (ALPHA - 1.0))


@pytest.mark.parametrize("gamma", [0.01, 0.05, 0.1])
def test_long_run_miscoverage_converges_to_alpha_under_known_shift(gamma: float) -> None:
    """Scale triples a third of the way in; ACI's day-averaged miss rate still tends to alpha.

    Telescoping the update gives, for any data,
    ``|mean(err) - alpha| <= (max(alpha_1, 1 - alpha_1) + gamma) / (gamma * T)``.
    """
    n_days = 900
    y_true, y_hat, sigma, keys, days = _shifted_stream(
        n_days, 40, shift_day=300, scale_after=3.0
    )
    fitted = _calibration()
    lo, hi, state = apply_aci_path(
        fitted, y_hat, sigma, keys, y_true, days=days, state=init_aci(alpha=ALPHA, gamma=gamma)
    )
    miss = _day_miss_rates(state)
    assert len(miss) == n_days
    bound = (max(ALPHA, 1.0 - ALPHA) + gamma) / (gamma * n_days)
    assert abs(miss.mean() - ALPHA) <= bound + 1e-12
    # The recorded miss rates are the true ones (recomputed from the returned bounds).
    y = y_true.to_numpy()
    outside = ((y < lo) | (y > hi)).reshape(n_days, -1).mean(axis=1)
    np.testing.assert_allclose(outside, miss)
    # The level never leaves [-gamma, 1 + gamma], which is what the bound rests on.
    path = _alpha_path(state)
    assert path.min() >= -gamma - 1e-12
    assert path.max() <= 1.0 + gamma + 1e-12


def test_static_conformal_fails_under_the_same_shift_and_aci_recovers() -> None:
    n_days = 900
    y_true, y_hat, sigma, keys, days = _shifted_stream(
        n_days, 40, shift_day=300, scale_after=3.0
    )
    fitted = _calibration()
    static, _ = predict_mondrian(fitted, y_hat, sigma, keys, alpha=ALPHA)
    y = y_true.to_numpy()
    after = (days >= days.iloc[0] + pd.Timedelta(days=300)).to_numpy()
    static_miss = ((y < static.lower) | (y > static.upper))[after].mean()
    assert static_miss > 4 * ALPHA  # P(|N(0, 9)| > 1.645) is about 0.58

    lo, hi, _ = apply_aci_path(
        fitted, y_hat, sigma, keys, y_true, days=days, state=init_aci(alpha=ALPHA, gamma=0.05)
    )
    # Last third of the stream: ACI has absorbed the shift.
    late = (days >= days.iloc[0] + pd.Timedelta(days=600)).to_numpy()
    aci_miss = ((y < lo) | (y > hi))[late].mean()
    assert abs(aci_miss - ALPHA) < 0.03


def test_gamma_changes_the_path() -> None:
    """Regression for the saturation bug: gamma 0.05 and 0.10 gave identical intervals."""
    y_true, y_hat, sigma, keys, days = _shifted_stream(60, 40, shift_day=10, scale_after=3.0)
    fitted = _calibration()
    paths = {}
    for gamma in (0.05, 0.1):
        lo, _hi, state = apply_aci_path(
            fitted, y_hat, sigma, keys, y_true, days=days, state=init_aci(alpha=ALPHA, gamma=gamma)
        )
        paths[gamma] = (lo, _alpha_path(state))
    assert not np.allclose(paths[0.05][1], paths[0.1][1])
    assert not np.array_equal(paths[0.05][0], paths[0.1][0])


def test_step_size_does_not_depend_on_rows_per_day() -> None:
    """Regression: the old code stepped once per row, so 800 rows a day meant 800 steps."""
    fitted = _calibration()
    base = _shifted_stream(30, 5, shift_day=10, scale_after=3.0)
    y_true, y_hat, sigma, keys, days = base
    _lo, _hi, small = apply_aci_path(
        fitted, y_hat, sigma, keys, y_true, days=days, state=init_aci(alpha=ALPHA, gamma=0.05)
    )
    # Repeat every row 100 times within its day: same daily miss rates, same level path.
    rep = [s.loc[s.index.repeat(100)].reset_index(drop=True) for s in base]
    _lo, _hi, large = apply_aci_path(
        fitted, rep[1], rep[2], rep[3], rep[0], days=rep[4], state=init_aci(alpha=ALPHA, gamma=0.05)
    )
    np.testing.assert_allclose(_alpha_path(small), _alpha_path(large))
    # One-day swings are bounded by gamma, far from the 0 <-> 1 jumps of the bug.
    assert np.abs(np.diff(_alpha_path(large))).max() <= 0.05 + 1e-12


def test_level_at_or_below_zero_gives_unbounded_interval() -> None:
    fitted = _calibration()
    n = 6
    days = pd.Series(pd.to_datetime(["2026-11-01"] * 3 + ["2026-11-02"] * 3))
    lo, hi, state = apply_aci_path(
        fitted,
        pd.Series(np.zeros(n)),
        pd.Series(np.ones(n)),
        pd.Series(["g"] * n),
        pd.Series(np.full(n, 100.0)),  # beyond the largest calibration score
        days=days,
        state=init_aci(alpha=ALPHA, gamma=1.0),
    )
    # Day 1 misses everything: level = 0.1 + 1.0 * (0.1 - 1) < 0, so day 2 is the whole line.
    assert np.isfinite(lo[:3]).all()
    assert np.isneginf(lo[3:]).all() and np.isposinf(hi[3:]).all()
    assert state.history[1]["miss_rate"] == 0.0


def test_row_steps_without_days_also_converge() -> None:
    """Textbook setting: the label arrives before the next prediction (one row per step)."""
    rng = np.random.default_rng(3)
    n = 4000
    scale = np.where(np.arange(n) < 1000, 1.0, 2.5)
    y_true = pd.Series(rng.normal(size=n) * scale)
    gamma = 0.02
    _lo, _hi, state = apply_aci_path(
        _calibration(),
        pd.Series(np.zeros(n)),
        pd.Series(np.ones(n)),
        pd.Series(["g"] * n),
        y_true,
        state=init_aci(alpha=ALPHA, gamma=gamma),
    )
    bound = (max(ALPHA, 1.0 - ALPHA) + gamma) / (gamma * n)
    assert abs(_day_miss_rates(state).mean() - ALPHA) <= bound + 1e-12
