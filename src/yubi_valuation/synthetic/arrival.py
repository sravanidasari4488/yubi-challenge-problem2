r"""Poisson trade-arrival process whose rate depends on rating, size and liquidity.

On each trading day :math:`t` for bond :math:`i`,

.. math::
   N_{i,t} \sim \operatorname{Poisson}\bigl(
       \lambda_{c(i)}\,m(\text{rating}_i,\text{size}_i)\,c_t\bigr)

where :math:`c(i)` is the illiquidity class, :math:`m` is the rating/size multiplier,
and :math:`c_t` is an optional global crunch factor (1 in normal markets, 0.2 in an
80% liquidity crunch). Observed yield = true fair yield + microstructure noise whose
scale grows with illiquidity class.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from yubi_valuation.synthetic.calibrate import (
    ArrivalCalibration,
    rating_size_multiplier,
)

# Microstructure noise sd (percent) by illiquidity class.
NOISE_SD_PCT: tuple[float, ...] = (0.02, 0.04, 0.07, 0.12, 0.20, 0.35)


@dataclass(frozen=True)
class ArrivalConfig:
    """Trade-count and noise knobs."""

    noise_sd: tuple[float, ...] = NOISE_SD_PCT
    min_noise_sd: float = 0.015


def noise_sd_for_class(illiquidity_class: int, config: ArrivalConfig | None = None) -> float:
    """Yield noise standard deviation in percent for a liquidity class."""
    cfg = config or ArrivalConfig()
    idx = int(np.clip(illiquidity_class, 0, len(cfg.noise_sd) - 1))
    return max(cfg.min_noise_sd, cfg.noise_sd[idx])


def daily_intensity(
    illiquidity_class: int,
    rating_notch: float,
    issue_size_cr: float,
    calibration: ArrivalCalibration,
    *,
    crunch_factor: float = 1.0,
) -> float:
    """Poisson rate for one bond-day."""
    base = float(calibration.daily_lambda[int(illiquidity_class)])
    mult = rating_size_multiplier(rating_notch, issue_size_cr)
    return max(0.0, base * mult * float(crunch_factor))


def draw_trade_counts(
    intensities: npt.NDArray[np.floating],
    *,
    seed: int,
) -> npt.NDArray[np.int64]:
    """Vectorised Poisson draws for one day across bonds."""
    rng = np.random.default_rng(seed)
    lam = np.asarray(intensities, dtype=float)
    return rng.poisson(lam).astype(np.int64)


def draw_num_trades_on_active_day(
    illiquidity_class: int,
    calibration: ArrivalCalibration,
    *,
    rng: np.random.Generator,
) -> int:
    """Heavy-tailed print count conditional on at least one trade today."""
    mean = float(calibration.trades_per_active_day[int(illiquidity_class)])
    # NegativeBinomial via Gamma-Poisson: keep mean, variance = mean + mean^2 / k
    # with small k for the liquid classes (fatter tail).
    k = 1.5 if illiquidity_class >= 4 else 4.0
    scale = mean / k
    latent = rng.gamma(k, scale)
    return max(1, int(rng.poisson(latent)))


def microstructure_noise(
    illiquidity_class: int,
    *,
    rng: np.random.Generator,
    config: ArrivalConfig | None = None,
    adversarial_scale: float = 1.0,
) -> float:
    """Additive yield noise in percent."""
    sd = noise_sd_for_class(illiquidity_class, config) * float(adversarial_scale)
    return float(rng.normal(0.0, sd))
