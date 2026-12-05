r"""Composite liquidity score in :math:`[0, 1]`.

Three normalised signals, each in :math:`[0, 1]`, combined with equal weights:

.. math::
    L = \tfrac13\, s_{\text{fresh}} + \tfrac13\, s_{\text{count}} + \tfrac13\, s_{\text{size}}

* Freshness: :math:`s_{\text{fresh}} = \exp(-\text{days_since_last_trade}/20)`. Never traded → 0.
* Count: :math:`s_{\text{count}} = \min(1, n_{\text{trades, 20d}} / 20)`.
* Size: :math:`s_{\text{size}} = \min(1, \log(1 + \text{last_trade_size}) / \log(1 + 10^8))`,
  with size in rupees of face value; missing size → 0.

The score is used later for conditional calibration (more liquid → tighter intervals).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SIZE_SCALE = 1e8  # 10 crore face value → score approaches 1
FRESH_HALFLIFE = 20.0
COUNT_SCALE = 20.0


def liquidity_score(
    days_since_last_trade: pd.Series,
    n_trades_20d: pd.Series,
    last_trade_size: pd.Series,
    never_traded: pd.Series,
) -> pd.Series:
    """Composite liquidity in ``[0, 1]`` from staleness, trade count and size."""
    days = days_since_last_trade.astype(float)
    fresh = np.exp(-days.fillna(np.inf) / FRESH_HALFLIFE)
    fresh = fresh.where(never_traded.astype(int) == 0, 0.0)
    count = (n_trades_20d.astype(float).fillna(0.0) / COUNT_SCALE).clip(0.0, 1.0)
    size_raw = last_trade_size.astype(float)
    size = (np.log1p(size_raw.fillna(0.0)) / np.log1p(SIZE_SCALE)).clip(0.0, 1.0)
    size = size.where(size_raw.notna() & (never_traded.astype(int) == 0), 0.0)
    score = (fresh + count + size) / 3.0
    return score.clip(0.0, 1.0).astype(float)
