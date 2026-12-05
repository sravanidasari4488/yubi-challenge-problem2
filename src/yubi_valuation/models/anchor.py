r"""Anchored yield baseline for the residual GBM (no staleness cutoff).

Whenever the bond has a past reported yield, the anchor is that yield moved by the market
factor since the print:

.. math::
   a_b(t) = y_b(d^\star) + \bigl(m_{t^-} - m_{d^\star}\bigr)

where :math:`d^\star < t` is the day of the last reported yield, :math:`m_d` is the
high-grade market factor of day :math:`d` and :math:`t^-` is the last trading day strictly
before :math:`t`. Both factor values are read from the panel column ``market_factor_pct``:
the value on valuation day :math:`v` is :math:`m_{v^-}`, so :math:`m_{d^\star}` is the value
on the first valuation day strictly after :math:`d^\star` (which is at most :math:`t`).
A print from the previous trading day therefore gets a zero adjustment. If either factor is
missing the adjustment is zero (plain carry-forward).

Bonds with no past reported yield (cold start) are anchored on the B3 matrix quote.

Model features written here:

* ``anchor_yield_pct`` and ``anchor_type`` (``carry`` / ``b3``);
* ``staleness_days``: calendar days since the print behind the carry anchor;
* ``anchor_minus_peer_bps``: :math:`100\,(a_b(t) - \text{B3 quote})`, how far the anchor
  sits from its rating x tenor peer bucket (zero by construction for B3-anchored rows).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from yubi_valuation.models.baselines import MatrixFit, predict_b3

ANCHOR_CARRY = "carry"
ANCHOR_B3 = "b3"
ANCHOR_TYPES = (ANCHOR_CARRY, ANCHOR_B3)

STALENESS_BUCKETS = ("1d", "2_3d", "4_10d", "10plus", "never")
# Buckets where carry-forward is weakest; hyper-parameters are chosen on these.
STALE_SELECTION_BUCKETS = ("4_10d", "10plus")


@dataclass(frozen=True)
class AnchorColumns:
    """Column names written onto a panel frame."""

    yield_pct: str = "anchor_yield_pct"
    type_col: str = "anchor_type"
    staleness: str = "staleness_days"
    carry: str = "carry_anchor_pct"
    minus_peer: str = "anchor_minus_peer_bps"
    peer: str = "peer_bucket_yield_pct"


COLS = AnchorColumns()


def daily_market_factor(frame: pd.DataFrame) -> pd.Series:
    """``market_factor_pct`` per valuation day (median across rows; it is constant per day)."""
    return (
        frame.groupby(pd.to_datetime(frame["valuation_date"]))["market_factor_pct"]
        .median()
        .sort_index()
        .astype(float)
    )


def _yield_age_days(frame: pd.DataFrame) -> pd.Series:
    """Days since the print behind ``last_yield_pct`` (falls back to the last trade)."""
    if "days_since_last_yield" in frame.columns:
        return frame["days_since_last_yield"].astype(float)
    return frame["days_since_last_trade"].astype(float)


def carry_anchor(frame: pd.DataFrame, daily_factor: pd.Series | None = None) -> pd.Series:
    """Market-adjusted last yield for every row; NaN where no past yield exists.

    Args:
        frame: Panel rows with ``valuation_date``, ``last_yield_pct``,
            ``days_since_last_yield`` (or ``days_since_last_trade``) and ``market_factor_pct``.
        daily_factor: Valuation day -> ``market_factor_pct``. Defaults to the days present in
            ``frame``. A row valued on ``t`` only reads entries dated at most ``t``.
    """
    t = pd.to_datetime(frame["valuation_date"])
    last_y = frame["last_yield_pct"].astype(float)
    age = _yield_age_days(frame)
    daily = daily_factor if daily_factor is not None else daily_market_factor(frame)
    m_t = frame["market_factor_pct"].astype(float).to_numpy()

    m_last = np.full(len(frame), np.nan)
    has = (last_y.notna() & age.notna()).to_numpy()
    if has.any() and not daily.empty:
        table_days = daily.index.to_numpy(dtype="datetime64[ns]")
        table_vals = daily.to_numpy(dtype=float)
        t_has = t.to_numpy(dtype="datetime64[ns]")[has]
        d_star = t_has - (age.to_numpy()[has] * 86_400e9).astype("timedelta64[ns]")
        pos = np.searchsorted(table_days, d_star, side="right")
        found = pos < len(table_days)
        safe = np.where(found, pos, 0)
        # Never read a factor published after the valuation day.
        usable = found & (table_days[safe] <= t_has)
        m_last[has] = np.where(usable, table_vals[safe], np.nan)

    adjustment = np.nan_to_num(m_t - m_last, nan=0.0)
    values = np.where(has, last_y.to_numpy() + adjustment, np.nan)
    return pd.Series(values, index=frame.index, dtype=float)


def staleness_bucket(days_since: pd.Series, never_traded: pd.Series) -> pd.Series:
    """Map staleness to ``1d`` / ``2_3d`` / ``4_10d`` / ``10plus`` / ``never``."""
    never = never_traded.fillna(0).astype(int).eq(1) | days_since.isna()
    d = days_since.astype(float)
    out = pd.Series(np.full(len(d), "10plus", dtype=object), index=d.index)
    out[d <= 1] = "1d"
    out[(d >= 2) & (d <= 3)] = "2_3d"
    out[(d >= 4) & (d <= 10)] = "4_10d"
    out[d > 10] = "10plus"
    out[never] = "never"
    return out.astype("string")


def attach_anchors(frame: pd.DataFrame, baseline: MatrixFit) -> pd.DataFrame:
    """Return a copy with the anchor columns of :data:`COLS` and ``staleness_bucket``.

    The carry anchor is used on every row where it exists; all other rows use B3. A
    ``carry_anchor_pct`` column already on ``frame`` is trusted (it was built from the full
    as-of factor table); otherwise it is built from the days present in ``frame``.
    """
    out = frame.copy()
    out["valuation_date"] = pd.to_datetime(out["valuation_date"])
    if COLS.carry not in out.columns:
        out[COLS.carry] = carry_anchor(out)
    carry = out[COLS.carry].astype(float)
    b3 = predict_b3(out, baseline).astype(float)
    use_carry: npt.NDArray[np.bool_] = carry.notna().to_numpy()

    out[COLS.peer] = b3
    out[COLS.yield_pct] = carry.where(use_carry, b3)
    out[COLS.type_col] = np.where(use_carry, ANCHOR_CARRY, ANCHOR_B3)
    out[COLS.staleness] = _yield_age_days(out).where(use_carry, np.nan)
    out[COLS.minus_peer] = (out[COLS.yield_pct] - b3) * 100.0
    out["staleness_bucket"] = staleness_bucket(out["days_since_last_trade"], out["never_traded"])
    return out
