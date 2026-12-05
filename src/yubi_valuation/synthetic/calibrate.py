r"""Calibrate synthetic trade-arrival intensity to the real NSDL distribution.

The offline targets below are the published quantiles from ``docs/data_quality.md``
section 6 (31 trading days, 4,088 traded bonds, Oct-Dec 2026 extract). When a real
``trades`` frame is available, :func:`empirical_trade_distribution` recomputes the
same statistics so the generator can re-fit without editing constants by hand.

**Matching procedure** (see also ``docs/synthetic.md``):

1. Bucket bonds by *days traded* using the NSDL share table
   (1 / 2 / 3-5 / 6-10 / 11-20 / 21+).
2. Assign each synthetic bond an illiquidity class with those shares.
3. For class :math:`c` with target mean days-traded :math:`d_c` over a window of
   :math:`T` trading days, set the daily Bernoulli intensity

   .. math:: p_c = 1 - \exp(-\lambda_c),\qquad
             \lambda_c = -\log\bigl(1 - \min(d_c/T, 0.999)\bigr).

4. Conditional on a trade day, draw ``num_trades`` from a NegativeBinomial whose
   mean is scaled so the *unconditional* trades-per-bond quantiles match the NSDL
   table (heavy right tail: top 10% of bonds account for most prints).

Rating and issue-size multipliers tilt :math:`\lambda` without breaking the
marginal days-traded distribution (they re-weight within a class).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

# Published NSDL extract (docs/data_quality.md §6). Shares sum to 1.
NSDL_DAYS_TRADED_SHARES: tuple[tuple[str, float, float], ...] = (
    # (label, share of bonds, representative mean days traded in bucket)
    ("1", 0.199, 1.0),
    ("2", 0.123, 2.0),
    ("3_5", 0.212, 4.0),
    ("6_10", 0.162, 8.0),
    ("11_20", 0.134, 15.0),
    ("21plus", 0.170, 28.0),
)

# Trades-per-bond quantiles from the same section.
NSDL_TRADES_PER_BOND_QUANTILES: dict[str, float] = {
    "p10": 1.0,
    "p25": 3.0,
    "p50": 8.0,
    "p75": 34.25,
    "p90": 151.30,
    "mean": 97.98,
}

# Window length of the published extract.
NSDL_WINDOW_DAYS: int = 31


@dataclass(frozen=True)
class ArrivalCalibration:
    """Per-class daily Poisson rates and conditional trade-count means."""

    class_shares: npt.NDArray[np.float64]
    daily_lambda: npt.NDArray[np.float64]
    trades_per_active_day: npt.NDArray[np.float64]
    window_days: int
    source: str


def _lambda_from_mean_days(mean_days: float, window_days: int) -> float:
    """Daily Poisson rate whose expected active days equals ``mean_days``."""
    p = min(max(mean_days / float(window_days), 1e-6), 0.999)
    return float(-np.log(1.0 - p))


def default_nsdl_calibration(*, window_days: int = NSDL_WINDOW_DAYS) -> ArrivalCalibration:
    """Intensity schedule matched to the published NSDL days-traded table."""
    shares = np.asarray([s for _, s, _ in NSDL_DAYS_TRADED_SHARES], dtype=float)
    shares = shares / shares.sum()
    means = np.asarray([m for _, _, m in NSDL_DAYS_TRADED_SHARES], dtype=float)
    # Rescale means if the simulation window differs from the extract.
    scale = window_days / float(NSDL_WINDOW_DAYS)
    means = np.clip(means * scale, 1.0, float(window_days))
    daily_lambda = np.asarray([_lambda_from_mean_days(m, window_days) for m in means], dtype=float)
    # Conditional mean trades on an active day: choose so E[total trades] ≈
    # NSDL median path for mid classes and a fat tail for the most liquid class.
    # Class 0 (rarest): ~1 trade/day; class 5 (busiest): ~15 trades/day.
    trades_per_active = np.asarray([1.1, 1.3, 1.8, 3.0, 6.0, 18.0], dtype=float)
    return ArrivalCalibration(
        class_shares=shares,
        daily_lambda=daily_lambda,
        trades_per_active_day=trades_per_active,
        window_days=window_days,
        source="docs/data_quality.md§6",
    )


def empirical_trade_distribution(trades: pd.DataFrame) -> dict[str, float | dict[str, float]]:
    """Days-traded and trades-per-bond summary from a real (or synthetic) trades table."""
    if trades.empty:
        raise ValueError("trades frame is empty")
    frame = trades.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    if "num_trades" in frame.columns:
        counts = frame.groupby("isin", sort=False)["num_trades"].sum()
    else:
        counts = frame.groupby("isin", sort=False).size().astype(float)
    days = frame.groupby("isin", sort=False)["trade_date"].nunique()
    qs = (0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 1.0)

    def _q(series: pd.Series) -> dict[str, float]:
        vals = np.quantile(series.to_numpy(dtype=float), qs)
        labels = ("p0", "p10", "p25", "p50", "p75", "p90", "p99", "p100")
        return {lab: float(v) for lab, v in zip(labels, vals, strict=True)}

    return {
        "n_bonds": float(len(counts)),
        "window_days": float(frame["trade_date"].nunique()),
        "days_traded": _q(days),
        "trades_per_bond": _q(counts),
        "mean_days_traded": float(days.mean()),
        "mean_trades_per_bond": float(counts.mean()),
    }


def assign_illiquidity_classes(
    n_bonds: int,
    calibration: ArrivalCalibration,
    *,
    seed: int,
) -> npt.NDArray[np.int64]:
    """Draw an illiquidity class in ``0..K-1`` for each bond (0 = rarest)."""
    rng = np.random.default_rng(seed)
    k = len(calibration.class_shares)
    return rng.choice(k, size=n_bonds, p=calibration.class_shares).astype(np.int64)


def rating_size_multiplier(
    rating_notch: float,
    issue_size_cr: float,
) -> float:
    """Tilt daily intensity: better rating / larger size → more prints."""
    # AAA (~18) -> ~1.4x; BBB (~10) -> ~0.85x; missing rating -> 0.75.
    rating_mult = 0.6 + 0.045 * float(rating_notch) if np.isfinite(rating_notch) else 0.75
    size_mult = float(np.clip(np.log1p(max(issue_size_cr, 1.0)) / np.log1p(500.0), 0.5, 1.6))
    return float(np.clip(rating_mult * size_mult, 0.35, 2.5))


def summarise_match(
    simulated_trades: pd.DataFrame,
    *,
    target: ArrivalCalibration | None = None,
) -> pd.DataFrame:
    """Side-by-side quantiles: simulated vs NSDL target (for docs / reports)."""
    emp = empirical_trade_distribution(simulated_trades)
    _ = target or default_nsdl_calibration()
    rows = []
    for measure, key in (("days_traded", "days_traded"), ("trades_per_bond", "trades_per_bond")):
        sim_raw = emp[key]
        assert isinstance(sim_raw, dict)
        sim = sim_raw
        target_map = (
            {
                "p10": 1.0,
                "p25": 2.0,
                "p50": 5.0,
                "p75": 14.0,
                "p90": 28.3,
                "mean": 9.24,
            }
            if measure == "days_traded"
            else NSDL_TRADES_PER_BOND_QUANTILES
        )
        for q in ("p10", "p25", "p50", "p75", "p90"):
            rows.append(
                {
                    "measure": measure,
                    "stat": q,
                    "simulated": sim.get(q, float("nan")),
                    "nsdl_target": target_map.get(q, float("nan")),
                }
            )
        mean_key = "mean_days_traded" if measure == "days_traded" else "mean_trades_per_bond"
        mean_val = emp[mean_key]
        assert isinstance(mean_val, float)
        rows.append(
            {
                "measure": measure,
                "stat": "mean",
                "simulated": mean_val,
                "nsdl_target": target_map["mean"],
            }
        )
    return pd.DataFrame(rows)
