"""Input validation: typed errors and weekend / holiday roll-back."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest

from tests.data.html_fixtures import make_isin
from tests.engine.conftest import EngineWorld
from yubi_valuation.engine import (
    AsOfBeforeTrainingError,
    ConfidenceError,
    EmptyHistoryError,
    MalformedIsinError,
    UnknownIsinError,
    ValuationEngine,
    value,
)
from yubi_valuation.eval.leak_guard import allow_folds
from yubi_valuation.eval.model_fit import design_defaults, fit_and_calibrate, prepare_otc_panel
from yubi_valuation.eval.regimes import REGIME_STALE
from yubi_valuation.features.panel import build_panel
from yubi_valuation.pricing.holidays import HolidayCalendar


def test_malformed_isin_pattern(world: EngineWorld) -> None:
    with pytest.raises(MalformedIsinError, match="12-character"):
        world.engine.value("NOTANISIN", world.as_of)


def test_malformed_isin_checksum(world: EngineWorld) -> None:
    good = world.isins[3]
    bad = good[:11] + ("0" if good[11] != "0" else "1")
    with pytest.raises(MalformedIsinError, match="check digit"):
        world.engine.value(bad, world.as_of)


def test_unknown_isin(world: EngineWorld) -> None:
    stranger = make_isin("ZZZZZ9999")
    assert stranger not in set(world.master["isin"])
    with pytest.raises(UnknownIsinError):
        world.engine.value(stranger, world.as_of)


def test_confidence_outside_unit_interval(world: EngineWorld) -> None:
    with pytest.raises(ConfidenceError):
        world.engine.value(world.isins[3], world.as_of, confidence=0.0)
    with pytest.raises(ConfidenceError):
        world.engine.value(world.isins[3], world.as_of, confidence=1.0)
    with pytest.raises(ConfidenceError):
        world.engine.value(world.isins[3], world.as_of, confidence=1.5)


def test_as_of_before_training(world: EngineWorld) -> None:
    early = world.engine.train_days[0] - pd.Timedelta(days=14)
    with pytest.raises(AsOfBeforeTrainingError):
        world.engine.value(world.isins[3], early)


def test_empty_history_raises() -> None:
    days = pd.bdate_range("2026-10-01", periods=16, freq="C")
    isin = make_isin("EMPTY0001")
    master = pd.DataFrame(
        [
            {
                "isin": isin,
                "issuer": "X",
                "issuer_key": "X",
                "listing_status": "listed",
                "coupon_pct": 8.0,
                "maturity_date": pd.Timestamp("2030-01-01"),
                "issue_date": pd.Timestamp("2024-01-01"),
                "issue_size_cr": 10.0,
                "rating_notch": 16.0,
                "rating_source": "secondary_row",
                "is_rating_imputed": False,
                "is_supported": True,
                "unsupported_reason": "",
            }
        ]
    )
    trades = pd.DataFrame(
        [
            {
                "isin": isin,
                "trade_date": d,
                "segment": "otc",
                "yield": 9.0,
                "yield_is_reported": True,
                "num_trades": 1.0,
                "face_value_traded": 1e6,
                "is_yield_outlier": False,
                "is_price_outlier": False,
                "exchange": "NSE",
                "price": 100.0,
            }
            for d in days
        ]
    )
    panel = build_panel(trades, master)
    frame, split = prepare_otc_panel(panel, n_test=3, n_calibration=3)
    with allow_folds("train", "calibration"):
        pre = frame[frame["fold"].isin(("train", "calibration"))].copy()
        bundle = fit_and_calibrate(pre, split, frozenset(), design=design_defaults())
    engine = ValuationEngine.from_fit(
        trades,
        master,
        bundle.by_regime[REGIME_STALE],
        train_days=split.train_days,
        calendar=HolidayCalendar.weekends_only(),
    )
    with pytest.raises(EmptyHistoryError):
        engine.resolve_as_of(days[0])


def test_weekend_rolls_back_and_warns(world: EngineWorld) -> None:
    # Sunday immediately before as_of (as_of is a business day).
    sunday = world.as_of - pd.Timedelta(days=world.as_of.weekday() + 1)
    assert sunday.weekday() == 6
    effective, warnings = world.engine.resolve_as_of(sunday)
    assert effective.weekday() < 5
    assert any("weekend or holiday" in w for w in warnings)
    result = world.engine.value(world.isins[3], sunday)
    assert any("weekend or holiday" in w for w in result.warnings)
    assert result.as_of == sunday.date().isoformat()
    assert result.as_of_effective == effective.date().isoformat()


def test_bond_object_with_isin_attribute(world: EngineWorld) -> None:
    @dataclass
    class BondRef:
        isin: str

    result = world.engine.value(BondRef(world.isins[3]), world.as_of)
    assert result.isin == world.isins[3]


def test_module_level_value_wrapper(world: EngineWorld) -> None:
    result = value(world.isins[3], world.as_of, engine=world.engine)
    assert result.isin == world.isins[3]
