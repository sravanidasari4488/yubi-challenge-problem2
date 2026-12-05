r"""Synthetic Indian corporate-bond universe (master book).

ISINs are valid ISO 6166 strings (``IN`` + body + Luhn check digit). About half the
bonds carry a missing rating, matching the real NSDL extract. Tenors, coupons and
issue sizes are drawn from ranges typical of the secondary market.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from yubi_valuation.data.ratings import LABEL_OF


def _isin_check_digit(body11: str) -> str:
    """ISO 6166 check digit over the first 11 characters (same as test fixtures)."""
    digits = "".join(str(int(ch, 36)) for ch in body11)
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 0:
            value *= 2
            value = value // 10 + value % 10
        total += value
    return str((10 - total % 10) % 10)


def make_isin(code: str) -> str:
    """Valid 12-character ISIN from a short body hint."""
    body = ("IN" + code.upper().ljust(9, "0"))[:11]
    return body + _isin_check_digit(body)


# Rating notches used for the synthetic book (skewed toward higher grades like NSDL).
_RATING_NOTCHES = np.asarray([18, 17, 16, 15, 14, 13, 12, 11, 10, 9], dtype=float)
_RATING_WEIGHTS = np.asarray([0.28, 0.04, 0.20, 0.03, 0.08, 0.05, 0.07, 0.05, 0.05, 0.05])
_RATING_WEIGHTS = _RATING_WEIGHTS / _RATING_WEIGHTS.sum()

_SECTORS = (
    "banking",
    "nbfc",
    "infra",
    "energy",
    "manufacturing",
    "realty",
    "psu",
    "other",
)


@dataclass(frozen=True)
class UniverseConfig:
    """Size of the synthetic book."""

    n_bonds: int = 80
    n_issuers: int = 20
    missing_rating_share: float = 0.50
    start: str = "2026-10-01"


def build_universe(
    config: UniverseConfig | None = None,
    *,
    seed: int = 0,
    isin_prefix: str = "S",
) -> pd.DataFrame:
    """One row per bond: master columns plus simulator latents."""
    cfg = config or UniverseConfig()
    rng = np.random.default_rng(seed)
    n = cfg.n_bonds
    issuer_ids = rng.integers(0, cfg.n_issuers, size=n)
    # Illiquidity class assigned later by the calibrator; placeholder -1.
    rating_draw = rng.choice(_RATING_NOTCHES, size=n, p=_RATING_WEIGHTS)
    missing = rng.random(n) < cfg.missing_rating_share
    rating_notch = rating_draw.astype(float)
    rating_notch[missing] = np.nan

    tenors = rng.choice([1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0], size=n)
    coupons = rng.choice([6.5, 7.25, 7.75, 8.25, 8.75, 9.25, 9.75, 10.5], size=n)
    sizes = np.round(rng.lognormal(mean=4.5, sigma=0.9, size=n), 1)  # crores
    sizes = np.clip(sizes, 25.0, 5000.0)
    sectors = rng.choice(_SECTORS, size=n)
    listed = rng.random(n) < 0.7

    start = pd.Timestamp(cfg.start)
    rows = []
    for i in range(n):
        isin = make_isin(f"{isin_prefix}{i:04d}A07")
        maturity = start + pd.Timedelta(days=round(float(tenors[i]) * 365.25) + 15)
        issue = start - pd.Timedelta(days=int(rng.integers(180, 365 * 4)))
        notch = rating_notch[i]
        rating_label = LABEL_OF[int(notch)] if np.isfinite(notch) else ""
        rows.append(
            {
                "isin": isin,
                "issuer": f"ISSUER {issuer_ids[i]:02d} LTD",
                "issuer_key": f"ISSUER {issuer_ids[i]:02d}",
                "issuer_id": int(issuer_ids[i]),
                "listing_status": "listed" if listed[i] else "unlisted",
                "coupon_pct": float(coupons[i]),
                "maturity_date": pd.Timestamp(maturity).normalize(),
                "issue_date": pd.Timestamp(issue).normalize(),
                "issue_size_cr": float(sizes[i]),
                "rating": rating_label,
                "rating_notch": float(notch) if np.isfinite(notch) else np.nan,
                "rating_source": "none" if not np.isfinite(notch) else "secondary_row",
                "is_rating_imputed": False,
                "sector": str(sectors[i]),
                "residual_tenor_years_at_start": float(tenors[i]),
                "is_supported": True,
                "unsupported_reason": "",
                "instrument_type": "fixed_coupon",
                "seen_in": "synthetic",
                "coupon_flag": "ok",
                "coupon_is_ambiguous": False,
                "n_issue_tranches": 1,
                "issue_price": 100.0,
                "mode_of_issue": "private_placement",
                "offer_type": "fresh",
                "rating_agency": "CRISIL" if np.isfinite(notch) else "",
                "rating_outlook": "STABLE" if np.isfinite(notch) else "",
                "rating_n_agencies": 1 if np.isfinite(notch) else 0,
                "rating_is_structured": False,
                "rating_source_date": start,
                "face_value_per_bond": 1_000_000.0,
                "face_value_source": "synthetic",
            }
        )
    return pd.DataFrame(rows)
