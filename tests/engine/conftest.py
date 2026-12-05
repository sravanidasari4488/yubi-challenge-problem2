"""Shared fixtures: a small OTC world with valid ISINs and a fitted engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from tests.data.html_fixtures import make_isin
from yubi_valuation.engine import AbstentionPolicy, ValuationEngine
from yubi_valuation.eval.leak_guard import allow_folds
from yubi_valuation.eval.model_fit import design_defaults, fit_and_calibrate, prepare_otc_panel
from yubi_valuation.eval.regimes import REGIME_STALE
from yubi_valuation.features.panel import build_panel
from yubi_valuation.pricing.holidays import HolidayCalendar


@dataclass(frozen=True)
class EngineWorld:
    """Trades, master, fitted engine and a convenient valuation day."""

    trades: pd.DataFrame
    master: pd.DataFrame
    engine: ValuationEngine
    as_of: pd.Timestamp
    isins: tuple[str, ...]


def _build_world(n_bonds: int = 24, n_days: int = 18) -> EngineWorld:
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2026-10-01", periods=n_days, freq="C")
    isins = tuple(make_isin(f"E{i:04d}A07") for i in range(n_bonds))
    master_rows = []
    for i, isin in enumerate(isins):
        master_rows.append(
            {
                "isin": isin,
                "issuer": f"BANK {i // 4} LTD",
                "issuer_key": f"BANK {i // 4}",
                "listing_status": "listed",
                "coupon_pct": float(rng.choice([7.5, 8.5, 9.5])),
                "maturity_date": pd.Timestamp(f"{2030 + (i % 4)}-06-15"),
                "issue_date": pd.Timestamp("2024-01-15"),
                "issue_size_cr": 100.0,
                "rating_notch": float(rng.choice([18, 16, 14])),
                "rating_source": "secondary_row",
                "is_rating_imputed": False,
                "is_supported": True,
                "unsupported_reason": "",
                "instrument_type": "fixed_coupon",
            }
        )
    # One deliberately unsupported bond.
    master_rows[0]["is_supported"] = False
    master_rows[0]["unsupported_reason"] = "callable"
    # One near-maturity bond.
    master_rows[1]["maturity_date"] = days[-1] + pd.Timedelta(days=3)
    master = pd.DataFrame(master_rows)

    trade_rows = []
    for d in days:
        for i, isin in enumerate(isins):
            # Leave bond 2 without any history until late (still has some for peers).
            if i == 2 and d < days[10]:
                continue
            y = 8.0 + 0.04 * i + 0.01 * (d - days[0]).days + float(rng.normal(0, 0.03))
            trade_rows.append(
                {
                    "isin": isin,
                    "trade_date": d,
                    "segment": "otc",
                    "exchange": "NSE",
                    "price": 100.0,
                    "yield": y,
                    "yield_is_reported": True,
                    "num_trades": 3.0,
                    "face_value_traded": 1e7,
                    "is_yield_outlier": False,
                    "is_price_outlier": False,
                }
            )
    trades = pd.DataFrame(trade_rows)
    panel = build_panel(trades, master)
    frame, split = prepare_otc_panel(panel, n_test=3, n_calibration=3)
    with allow_folds("train", "calibration"):
        pre = frame[frame["fold"].isin(("train", "calibration"))].copy()
        bundle = fit_and_calibrate(pre, split, frozenset(), design=design_defaults())
    # Loose peer floor so the happy path is OK; individual tests tighten the policy.
    policy = AbstentionPolicy(min_peers=3, near_maturity_days=7, very_stale_days=10.0)
    engine = ValuationEngine.from_fit(
        trades,
        master,
        bundle.by_regime[REGIME_STALE],
        train_days=split.train_days,
        policy=policy,
        calendar=HolidayCalendar.weekends_only(),
        conformal_method="mondrian",
    )
    as_of = pd.Timestamp(split.calibration_days[-1])
    return EngineWorld(trades=trades, master=master, engine=engine, as_of=as_of, isins=isins)


@pytest.fixture(scope="module")
def world() -> EngineWorld:
    return _build_world()
