r"""Rolling-window conformal calibration (causal in calendar time).

At valuation day :math:`t`, the calibration bag is the normalised scores from the last
``W`` **labelled** trading days strictly before :math:`t`. No label dated on or after
:math:`t` enters the quantile. That is the exchangeability-free alternative to a single
held-out calibration fold when the market drifts.

Compared with ACI (which keeps a fixed score bag and moves :math:`\alpha_t`), rolling
conformal refreshes the score bag itself. Both are causal; which is sharper is an
empirical choice made on pre-test rolling-origin folds only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from yubi_valuation.uncertainty.conformal import (
    DEFAULT_ALPHA,
    conformal_quantile,
    normalised_scores,
    predict_interval,
)

DEFAULT_WINDOW = 5
W_CANDIDATES: tuple[int, ...] = (3, 5, 7)


@dataclass
class ScoreRecord:
    """One labelled score with its calendar day (for causal windowing)."""

    day: pd.Timestamp
    score: float
    key: str


def assert_scores_before(
    records: list[ScoreRecord],
    valuation_day: pd.Timestamp,
    *,
    context: str = "rolling conformal",
) -> None:
    """Raise if any score's day is on or after ``valuation_day``."""
    bad = [r for r in records if pd.Timestamp(r.day) >= pd.Timestamp(valuation_day)]
    if bad:
        raise AssertionError(
            f"{context}: {len(bad)} score(s) dated on/after {pd.Timestamp(valuation_day).date()}"
        )


def window_scores(
    history: list[ScoreRecord],
    valuation_day: pd.Timestamp,
    *,
    window_days: int,
) -> list[ScoreRecord]:
    """Scores from the last ``window_days`` distinct trading days strictly before ``t``."""
    if window_days < 1:
        raise ValueError(f"window_days must be >= 1, got {window_days}")
    t = pd.Timestamp(valuation_day)
    prior = [r for r in history if pd.Timestamp(r.day) < t]
    assert_scores_before(prior, t)
    days = sorted({pd.Timestamp(r.day) for r in prior})
    if not days:
        return []
    keep = set(days[-window_days:])
    return [r for r in prior if pd.Timestamp(r.day) in keep]


def quantile_from_records(
    records: list[ScoreRecord],
    *,
    alpha: float = DEFAULT_ALPHA,
    key: str | None = None,
    min_group_size: int = 25,
) -> float:
    """Pooled or Mondrian-style quantile from a causal window of scores."""
    if key is None:
        scores = np.asarray([r.score for r in records], dtype=float)
        return conformal_quantile(scores, alpha)
    group = [r.score for r in records if r.key == key]
    if len(group) < min_group_size:
        scores = np.asarray([r.score for r in records], dtype=float)
        return conformal_quantile(scores, alpha)
    return conformal_quantile(np.asarray(group, dtype=float), alpha)


def rolling_intervals(
    days: npt.NDArray[np.datetime64] | pd.Series,
    y_true: pd.Series,
    y_hat: pd.Series,
    sigma_hat: pd.Series,
    keys: pd.Series,
    *,
    window_days: int = DEFAULT_WINDOW,
    alpha: float = DEFAULT_ALPHA,
    min_group_size: int = 25,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], list[ScoreRecord]]:
    """Walk rows in time order from an empty history; see :func:`apply_rolling_path`.

    Rows must be sorted by day. A day's scores join the history only after the whole day
    has been valued, so no row sees a same-day label. Days with no history get NaN bounds.
    """
    return apply_rolling_path(
        [],
        pd.Series(days),
        y_hat,
        sigma_hat,
        keys,
        y_true,
        window_days=window_days,
        alpha=alpha,
        min_group_size=min_group_size,
    )


def apply_rolling_path(
    history_seed: list[ScoreRecord],
    days: pd.Series,
    y_hat: pd.Series,
    sigma_hat: pd.Series,
    keys: pd.Series,
    y_true: pd.Series | None = None,
    *,
    window_days: int = DEFAULT_WINDOW,
    alpha: float = DEFAULT_ALPHA,
    min_group_size: int = 25,
    update_with_labels: bool = True,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], list[ScoreRecord]]:
    """Score a path using a pre-seeded history (e.g. pretest scores before TEST).

    If ``y_true`` is provided and ``update_with_labels``, append causal day-buffered
    scores after each day (for sequential TEST evaluation).
    """
    day_s = pd.to_datetime(days).reset_index(drop=True)
    pred = y_hat.reset_index(drop=True).astype(float)
    sig = sigma_hat.reset_index(drop=True).astype(float)
    key_s = keys.reset_index(drop=True).astype(str)
    y = (
        y_true.reset_index(drop=True).astype(float)
        if y_true is not None
        else pd.Series(np.nan, index=range(len(day_s)))
    )
    if not day_s.is_monotonic_increasing:
        raise ValueError("rows must be sorted by valuation day for rolling conformal")
    history = list(history_seed)
    n = len(day_s)
    lower = np.full(n, np.nan)
    upper = np.full(n, np.nan)
    scores = normalised_scores(y, pred, sig)

    # One window and one quantile per (day, key): every row of a day shares the same
    # past-only score bag, and the day's own scores are appended after the day is done.
    for d, positions in day_s.groupby(day_s, sort=True).groups.items():
        day = pd.Timestamp(d)
        rows = np.asarray(positions, dtype=int)
        window = window_scores(history, day, window_days=window_days)
        assert_scores_before(window, day, context="apply_rolling_path")
        day_keys = key_s.iloc[rows].to_numpy()
        for key in sorted(set(day_keys)):
            q = quantile_from_records(
                window, alpha=alpha, key=str(key), min_group_size=min_group_size
            )
            if not np.isfinite(q):
                continue
            sel = rows[day_keys == key]
            interval = predict_interval(pred.iloc[sel], sig.iloc[sel], q, alpha=alpha)
            lower[sel] = interval.lower
            upper[sel] = interval.upper
        if update_with_labels:
            history.extend(
                ScoreRecord(day=day, score=float(scores[i]), key=str(key_s.iloc[i]))
                for i in rows
                if np.isfinite(scores[i])
            )
    return lower, upper, history
