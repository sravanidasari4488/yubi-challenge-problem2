"""Synthetic OTC worlds whose reported yields come from the independent reference pricer."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import numpy as np
import pandas as pd

from tests.pricing import reference as ref

BAD_OFFSET = 0.03  # 300 bps: far beyond any frequency ambiguity
TRADE_OFFSETS = (0, 1, 2, 3, 7, 8)  # Mon-Thu of two consecutive weeks from 2026-11-02 (a Monday)
MONDAY = dt.date(2026, 11, 2)


def isin_of(i: int) -> str:
    """ISIN-shaped identifier of synthetic bond ``i``."""
    return f"INE{i:04d}A07{i:03d}"


def synthetic_otc(
    seed: int,
    *,
    quote: str = "clean",
    n_bonds: int = 90,
    frequencies: Sequence[int] = (1, 2, 4),
) -> pd.DataFrame:
    """OTC rows whose reported yield is the exact yield of the quoted price.

    ``quote`` selects what the price column holds: the clean or the dirty price. Every tenth
    bond reports a yield 300 bps off (an unreconcilable bond); every tenth, offset by five,
    is flagged unsupported. Bond ``i`` has coupon frequency ``frequencies[i % len]``.
    """
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    for i in range(n_bonds):
        freq = frequencies[i % len(frequencies)]
        coupon = float(rng.choice([0.075, 0.085, 0.095, 0.105]))
        maturity = dt.date(
            2028 + int(rng.integers(0, 6)), int(rng.integers(1, 13)), int(rng.integers(1, 29))
        )
        base_yield = float(rng.uniform(0.07, 0.12))
        for offset in TRADE_OFFSETS:
            trade = MONDAY + dt.timedelta(days=offset)
            y = base_yield + float(rng.normal(0.0, 0.0005))
            clean, dirty, _ = ref.xirr_clean_price(
                maturity, trade, coupon, freq, y, accrual="ACT/365F"
            )
            records.append(
                {
                    "isin": isin_of(i),
                    "trade_date": pd.Timestamp(trade),
                    "exchange": "NSE",
                    "price": clean if quote == "clean" else dirty,
                    "reported_yield": y + (BAD_OFFSET if i % 10 == 0 else 0.0),
                    "num_trades": 1.0,
                    "coupon": coupon,
                    "maturity": pd.Timestamp(maturity),
                    "supported": i % 10 != 5,
                    "unsupported_reason": "amortising" if i % 10 == 5 else "",
                    "issuer": "SYNTH",
                    "price_outlier": False,
                    "yield_outlier": False,
                }
            )
    return pd.DataFrame(records)


CAPITAL_DAY = MONDAY + dt.timedelta(days=8)  # the last OTC day: earlier OTC history exists


def synthetic_capital_world() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """OTC world plus capital rows covering every tier; returns trades, master, otc, bad_isin."""
    otc = synthetic_otc(seed=3)
    master_rows: dict[str, dict[str, object]] = {}
    for isin, group in otc.groupby("isin"):
        first = group.iloc[0]
        master_rows[str(isin)] = {
            "isin": str(isin),
            "issuer": "SYNTH",
            "coupon_pct": float(first["coupon"]) * 100.0,
            "maturity_date": pd.Timestamp(first["maturity"]).strftime("%Y-%m-%d"),
            "is_supported": bool(first["supported"]),
            "unsupported_reason": str(first["unsupported_reason"]),
        }
    extra = {
        "INE9001B07001": ("", True),  # supported, no OTC: tier B
        "INE9002B07002": ("amortising", False),  # unsupported: tier D
    }
    for isin, (reason, supported) in extra.items():
        master_rows[isin] = {
            "isin": isin,
            "issuer": "SYNTH",
            "coupon_pct": 9.0,
            "maturity_date": "2031-03-15",
            "is_supported": supported,
            "unsupported_reason": reason,
        }
    master = pd.DataFrame(master_rows.values())
    good, bad = isin_of(1), isin_of(0)
    capital_rows = [
        (good, 99.0, True, False, False),  # reconciling OTC bond: tier A
        (bad, 99.0, True, False, False),  # OTC bond that does not reconcile: tier C
        ("INE9001B07001", 99.0, True, False, False),  # tier B
        ("INE9002B07002", 99.0, True, False, False),  # tier D (unsupported)
        (good, 99.0, False, False, False),  # tier D (face value not validated)
        (good, 99.0, True, True, False),  # tier D (face value ambiguous)
        (good, 99.0, True, False, True),  # tier D (price outlier)
    ]
    trades = pd.DataFrame(
        [
            {
                "isin": isin,
                "segment": "capital_market",
                "exchange": f"X{k}",  # unique per scenario, so rows can be found after sorting
                "trade_date": pd.Timestamp(CAPITAL_DAY),
                "price": price,
                "num_trades": 1.0,
                "face_value_validated": validated,
                "face_value_ambiguous": ambiguous,
                "is_price_outlier": outlier,
            }
            for k, (isin, price, validated, ambiguous, outlier) in enumerate(capital_rows)
        ]
    )
    return trades, master, otc, bad
