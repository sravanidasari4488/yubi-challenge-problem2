r"""Credit spreads, market stress, issuer effects and liquidity premia.

True fair yield of bond :math:`i` on day :math:`t`:

.. math::
   y^\star_{i,t}
   = \operatorname{NS}(\tau_i;\beta_t)
   + s(\text{rating}_i)\,(1 + \kappa\,S_t)
   + u_{\text{issuer}(i)}
   + \ell_i

* :math:`s(\cdot)` is a rating-dependent base spread in percent.
* :math:`S_t` is a latent market-stress factor (AR(1) in [0, 1]-ish units).
* :math:`u_j` is an issuer-level Gaussian random effect.
* :math:`\ell_i` is a liquidity premium that rises with the bond's illiquidity class.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

# Notch -> base credit spread in percent (AAA=18 ... BBB-=9 ...).
# Roughly matches Indian corporate OAS levels vs a high-grade curve.
_BASE_SPREAD_PCT: dict[int, float] = {
    18: 0.35,
    17: 0.45,
    16: 0.55,
    15: 0.70,
    14: 0.95,
    13: 1.20,
    12: 1.55,
    11: 2.00,
    10: 2.50,
    9: 3.20,
    8: 4.20,
    7: 5.20,
    6: 6.50,
    5: 8.00,
    4: 10.0,
    3: 12.0,
    2: 15.0,
    1: 20.0,
}

# Illiquidity class 0 (most liquid) … 5 (rarest) → liquidity premium in percent.
LIQUIDITY_PREMIUM_PCT: tuple[float, ...] = (0.00, 0.05, 0.12, 0.25, 0.45, 0.80)


@dataclass(frozen=True)
class SpreadConfig:
    """Knobs for the credit / stress / liquidity layers."""

    stress_kappa: float = 0.8
    stress_ar: float = 0.85
    stress_shock_sd: float = 0.08
    issuer_effect_sd: float = 0.15  # percent
    missing_rating_spread_pct: float = 1.80


def base_spread_pct(notch: float, config: SpreadConfig | None = None) -> float:
    """Rating base spread in percent; missing rating uses the configured stand-in."""
    cfg = config or SpreadConfig()
    if not np.isfinite(notch):
        return cfg.missing_rating_spread_pct
    key = round(float(notch))
    if key in _BASE_SPREAD_PCT:
        return _BASE_SPREAD_PCT[key]
    # Clamp to scale ends.
    if key >= 18:
        return _BASE_SPREAD_PCT[18]
    if key <= 1:
        return _BASE_SPREAD_PCT[1]
    # Interpolate between neighbours if somehow off-grid.
    lo = max(k for k in _BASE_SPREAD_PCT if k <= key)
    hi = min(k for k in _BASE_SPREAD_PCT if k >= key)
    if lo == hi:
        return _BASE_SPREAD_PCT[lo]
    w = (key - lo) / (hi - lo)
    return (1.0 - w) * _BASE_SPREAD_PCT[lo] + w * _BASE_SPREAD_PCT[hi]


def liquidity_premium_pct(illiquidity_class: int) -> float:
    """Liquidity premium for class ``0..5``."""
    idx = int(np.clip(illiquidity_class, 0, len(LIQUIDITY_PREMIUM_PCT) - 1))
    return LIQUIDITY_PREMIUM_PCT[idx]


def stress_path(
    n_days: int,
    *,
    seed: int,
    config: SpreadConfig | None = None,
    initial: float = 0.2,
) -> npt.NDArray[np.float64]:
    """AR(1) latent market-stress factor, soft-clipped to stay non-negative."""
    cfg = config or SpreadConfig()
    rng = np.random.default_rng(seed)
    out = np.empty(n_days, dtype=np.float64)
    out[0] = max(0.0, initial)
    for t in range(1, n_days):
        nxt = cfg.stress_ar * out[t - 1] + rng.normal(0.0, cfg.stress_shock_sd)
        out[t] = max(0.0, nxt)
    return out


def issuer_effects(
    n_issuers: int,
    *,
    seed: int,
    config: SpreadConfig | None = None,
) -> npt.NDArray[np.float64]:
    """One Gaussian random effect per issuer, in percent."""
    cfg = config or SpreadConfig()
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, cfg.issuer_effect_sd, size=n_issuers)


def fair_yield_pct(
    ns_yield: float,
    rating_notch: float,
    issuer_effect: float,
    illiquidity_class: int,
    stress: float,
    *,
    config: SpreadConfig | None = None,
) -> float:
    """Assemble the true fair yield in percent."""
    cfg = config or SpreadConfig()
    spread = base_spread_pct(rating_notch, cfg) * (1.0 + cfg.stress_kappa * float(stress))
    return float(ns_yield + spread + issuer_effect + liquidity_premium_pct(illiquidity_class))
