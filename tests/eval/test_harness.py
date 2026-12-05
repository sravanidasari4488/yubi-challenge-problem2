"""Walk-forward harness: no future leak, disjoint folds, regime behaviour."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from yubi_valuation.eval.harness import assert_no_future_leak, evaluate_baselines
from yubi_valuation.eval.regimes import (
    REGIME_COLD_START,
    REGIME_STALE,
    STALE_MIN_DAYS,
    cold_start_isins,
)
from yubi_valuation.eval.splits import make_time_split
from yubi_valuation.models.baselines import (
    B1,
    B2,
    B3,
    fit_matrix,
    predict_b1,
    predict_b2,
    predict_b3,
)


def _isin(i: int) -> str:
    return f"INE{i:04d}A07{i:03d}"


def synthetic_world(
    n_days: int = 20, n_bonds: int = 40
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Panel + trades + master with enough days for train/cal/test."""
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2026-10-01", periods=n_days, freq="C")
    master_rows = []
    for i in range(n_bonds):
        master_rows.append(
            {
                "isin": _isin(i),
                "issuer": f"ISSUER {i // 5}",
                "issuer_key": f"ISSUER {i // 5}",
                "listing_status": "listed",
                "coupon_pct": float(rng.choice([7.5, 8.5, 9.5, 10.5])),
                "maturity_date": f"{2030 + i % 5}-06-15",
                "issue_date": "2024-01-15",
                "issue_size_cr": 100.0,
                "rating_notch": float(rng.choice([18, 16, 14, 10, np.nan])),
                "rating_source": "secondary_row",
                "is_rating_imputed": False,
                "issuer_rating_notch": 16.0,
                "is_supported": True,
                "unsupported_reason": "",
            }
        )
    # Fix rating_source for NaN notches
    for row in master_rows:
        if not np.isfinite(row["rating_notch"]):
            row["rating_source"] = "none"
            row["rating_notch"] = np.nan
    master = pd.DataFrame(master_rows)
    # issuer_rating_notch column isn't on real master — panel carries it as a feature.
    # Build a panel directly (bypass build_panel) so the test stays fast and controlled.
    panel_rows = []
    trade_rows = []
    market = {d: 9.0 + 0.01 * k for k, d in enumerate(days)}
    last_yield: dict[str, float] = {}
    last_day: dict[str, pd.Timestamp] = {}
    for d in days:
        for i in range(n_bonds):
            isin = _isin(i)
            # Bonds 10-19 skip a stretch then reappear on the last days → stale on test.
            if 10 <= i < 20 and days[8] <= d < days[-4]:
                continue
            y = 8.0 + 0.05 * i + 0.02 * (d - days[0]).days + float(rng.normal(0, 0.05))
            last_yield[isin] = y
            last_day[isin] = d
            trade_rows.append(
                {
                    "isin": isin,
                    "trade_date": d,
                    "segment": "otc",
                    "exchange": "NSE",
                    "price": 100.0,
                    "yield": y,
                    "yield_is_reported": True,
                    "num_trades": 2.0,
                    "face_value_traded": 1e7,
                    "is_yield_outlier": False,
                    "is_price_outlier": False,
                }
            )
            notch = master_rows[i]["rating_notch"]
            panel_rows.append(
                {
                    "isin": isin,
                    "valuation_date": d,
                    "segment": "otc",
                    "target_yield_pct": y,
                    "last_yield_pct": np.nan,
                    "days_since_last_trade": np.nan,
                    "never_traded": 0,
                    "n_trades_5d": 5.0,
                    "n_trades_10d": 10.0,
                    "n_trades_20d": 20.0,
                    "last_trade_size": 1e7,
                    "liquidity_score": 0.8,
                    "rating_notch": notch,
                    "is_rating_known": int(np.isfinite(float(notch)) if notch == notch else 0),
                    "issuer_rating_notch": 16.0,
                    "tenor_bucket": "3_5",
                    "residual_tenor_years": 4.0,
                    "coupon_pct": master_rows[i]["coupon_pct"],
                    "coupon_frequency": 1,
                    "market_factor_pct": market[d],
                    "yield_tier": "A",
                    "exchange": "NSE",
                    "num_trades": 2.0,
                }
            )
    # Rebuild last_yield features properly (as-of).
    panel = pd.DataFrame(panel_rows)
    panel = panel[panel["target_yield_pct"].notna()].copy()
    # Fix as-of last yield and days_since / never_traded from the trade tape.
    trades = pd.DataFrame(trade_rows)
    fixed = []
    for d, part in panel.groupby("valuation_date"):
        past = trades[trades["trade_date"] < d]
        last = past.sort_values("trade_date").groupby("isin").tail(1).set_index("isin")
        chunk = part.copy()
        yield_map = last["yield"].to_dict()
        size_map = last["face_value_traded"].to_dict()
        date_map = past.groupby("isin")["trade_date"].max().to_dict()
        chunk["last_yield_pct"] = chunk["isin"].map(yield_map)
        chunk["last_trade_size"] = chunk["isin"].map(size_map)
        day = pd.Timestamp(d)
        chunk["days_since_last_trade"] = [
            float((day - pd.Timestamp(date_map[i])).days) if i in date_map else np.nan
            for i in chunk["isin"]
        ]
        chunk["never_traded"] = chunk["days_since_last_trade"].isna().astype(int)
        chunk["liquidity_score"] = np.where(
            chunk["days_since_last_trade"].fillna(0) >= STALE_MIN_DAYS, 0.2, 0.8
        )
        fixed.append(chunk)
    panel = pd.concat(fixed, ignore_index=True)
    # Minimal trades/master for abstention (all supported).
    trades_full = trades.copy()
    master_out = pd.DataFrame(
        {
            "isin": master["isin"],
            "issuer": master["issuer"],
            "issuer_key": master["issuer_key"],
            "listing_status": master["listing_status"],
            "coupon_pct": master["coupon_pct"],
            "maturity_date": master["maturity_date"],
            "issue_date": master["issue_date"],
            "issue_size_cr": master["issue_size_cr"],
            "rating_notch": master["rating_notch"],
            "rating_source": master["rating_source"],
            "is_rating_imputed": master["is_rating_imputed"],
            "is_supported": True,
            "unsupported_reason": "",
        }
    )
    return panel, trades_full, master_out


def test_folds_are_disjoint_and_train_precedes_test() -> None:
    panel, trades, master = synthetic_world()
    result = evaluate_baselines(trades, master, panel=panel, n_test=5, n_calibration=5)
    split = result.split
    assert set(split.train_days).isdisjoint(split.calibration_days)
    assert set(split.train_days).isdisjoint(split.test_days)
    assert set(split.calibration_days).isdisjoint(split.test_days)
    assert split.train_days[-1] < split.test_days[0]
    train = panel[panel["valuation_date"].isin(split.train_days)]
    test = panel[panel["valuation_date"].isin(split.test_days)]
    assert_no_future_leak(train, test, split.calibration_days)
    # Calibration rows must not appear in predictions.
    assert not set(result.predictions["valuation_date"]).intersection(split.calibration_days)


def test_corrupting_test_and_calibration_targets_does_not_change_b2_fit() -> None:
    panel, _trades, _master = synthetic_world()
    split = make_time_split(panel["valuation_date"], n_test=5, n_calibration=5)
    train = panel[panel["valuation_date"].isin(split.train_days)]
    fit = fit_matrix(train)
    wrecked = panel.copy()
    future = wrecked["valuation_date"].isin(set(split.test_days) | set(split.calibration_days))
    wrecked.loc[future, "target_yield_pct"] = 50.0
    fit2 = fit_matrix(wrecked[wrecked["valuation_date"].isin(split.train_days)])
    pd.testing.assert_series_equal(fit.median_yield.sort_index(), fit2.median_yield.sort_index())
    pd.testing.assert_series_equal(fit.median_spread.sort_index(), fit2.median_spread.sort_index())


def test_b1_is_carry_forward_and_abstains_on_cold_start() -> None:
    panel, trades, master = synthetic_world()
    result = evaluate_baselines(trades, master, panel=panel)
    cold = result.predictions[
        (result.predictions["regime"] == REGIME_COLD_START) & (result.predictions["model"] == B1)
    ]
    assert cold["y_pred_pct"].isna().all()
    stale_b1 = result.predictions[
        (result.predictions["regime"] == REGIME_STALE) & (result.predictions["model"] == B1)
    ]
    # Stale rows have history by construction, so B1 should mostly predict.
    assert stale_b1["y_pred_pct"].notna().mean() > 0.9


def test_cold_start_isins_are_deterministic_and_held_out_of_the_matrix() -> None:
    panel, trades, master = synthetic_world()
    result = evaluate_baselines(trades, master, panel=panel)
    cold = result.regimes.cold_start_isins
    again = cold_start_isins(panel[panel["valuation_date"].isin(result.split.test_days)]["isin"])
    assert cold == again
    # SHA-1 bucket 0 mod 5.
    for isin in cold:
        assert int(hashlib.sha1(isin.encode()).hexdigest(), 16) % 5 == 0
    # B2 fitted without cold ISINs: predictions still finite for cold rows with a rating band.
    cold_b2 = result.predictions[
        (result.predictions["regime"] == REGIME_COLD_START) & (result.predictions["model"] == B2)
    ]
    assert cold_b2["y_pred_pct"].notna().any()


def test_stale_mask_respects_the_day_threshold() -> None:
    panel, trades, master = synthetic_world()
    result = evaluate_baselines(trades, master, panel=panel)
    test = panel[panel["valuation_date"].isin(result.split.test_days)]
    stale_rows = test.loc[result.regimes.stale]
    assert (stale_rows["days_since_last_trade"] >= STALE_MIN_DAYS).all()
    assert (stale_rows["never_traded"] == 0).all()


def test_both_scopes_appear_for_every_model_and_regime() -> None:
    panel, trades, master = synthetic_world()
    result = evaluate_baselines(trades, master, panel=panel)
    keys = result.metrics.groupby(["regime", "model", "scope", "slice"]).size()
    for regime in (REGIME_STALE, REGIME_COLD_START):
        for model in (B1, B2, B3):
            for scope in ("reconciled_only", "all_supported"):
                assert keys.get((regime, model, scope, "ALL"), 0) == 1


def test_b3_equals_spread_plus_market_factor_on_a_controlled_row() -> None:
    train = pd.DataFrame(
        {
            "isin": ["A", "B"],
            "target_yield_pct": [10.0, 12.0],
            "market_factor_pct": [9.0, 9.0],
            "rating_notch": [18.0, 18.0],
            "issuer_rating_notch": [18.0, 18.0],
            "tenor_bucket": ["3_5", "3_5"],
        }
    )
    fit = fit_matrix(train)
    # median yield = 11; median spread = median(1, 3) = 2
    assert fit.median_yield.iloc[0] == pytest.approx(11.0)
    assert fit.median_spread.iloc[0] == pytest.approx(2.0)
    test = pd.DataFrame(
        {
            "rating_notch": [18.0],
            "issuer_rating_notch": [18.0],
            "tenor_bucket": ["3_5"],
            "market_factor_pct": [9.5],
            "last_yield_pct": [10.0],
        }
    )
    assert predict_b2(test, fit).iloc[0] == pytest.approx(11.0)
    assert predict_b3(test, fit).iloc[0] == pytest.approx(2.0 + 9.5)
    assert predict_b1(test).iloc[0] == pytest.approx(10.0)
    assert predict_b1(test, force_abstain=True).isna().all()


def test_report_renderer_includes_abstention_and_both_scopes() -> None:
    from yubi_valuation.eval.baselines_report import render_baselines_report

    panel, trades, master = synthetic_world()
    result = evaluate_baselines(trades, master, panel=panel)
    text = render_baselines_report(result)
    assert text.startswith("# Baseline walk-forward results")
    assert "ABSTAINS" in text
    assert "reconciled_only" in text and "all_supported" in text
    assert "STALE" in text and "COLD-START" in text
    assert B1 in text and B2 in text and B3 in text
