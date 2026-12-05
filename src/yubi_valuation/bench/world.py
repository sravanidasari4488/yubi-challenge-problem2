"""Synthetic bench world: fitted engine + panel ready for latency / scale / stress."""

from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd

from yubi_valuation.bench.rss import PeakRSSTracker
from yubi_valuation.engine import AbstentionPolicy, ValuationEngine
from yubi_valuation.eval.leak_guard import allow_folds
from yubi_valuation.eval.model_fit import (
    FitBundle,
    design_defaults,
    fit_and_calibrate,
    prepare_otc_panel,
)
from yubi_valuation.eval.regimes import REGIME_STALE, cold_start_isins
from yubi_valuation.pricing.holidays import HolidayCalendar
from yubi_valuation.synthetic.panel import build_synthetic_panel
from yubi_valuation.synthetic.simulate import (
    ScenarioSpec,
    SimConfig,
    SyntheticWorld,
    simulate_market,
)
from yubi_valuation.synthetic.universe import UniverseConfig

BENCH_SEED = 42


@dataclass
class BenchWorld:
    """Everything the SYNTHETIC benchmark script measures against."""

    syn: SyntheticWorld
    panel: pd.DataFrame
    frame: pd.DataFrame
    bundle: FitBundle
    engine: ValuationEngine
    as_of: pd.Timestamp
    isins: tuple[str, ...]
    train_seconds: float
    train_peak_rss_mib: float | None


def build_bench_world(
    *,
    seed: int = BENCH_SEED,
    n_days: int = 28,
    n_bonds: int = 48,
    n_test: int = 4,
    n_calibration: int = 4,
) -> BenchWorld:
    """Simulate, build panel, fit STALE+COLD models, wrap a ValuationEngine."""
    syn = simulate_market(
        SimConfig(
            n_days=n_days,
            seed=seed,
            universe=UniverseConfig(n_bonds=n_bonds, n_issuers=max(8, n_bonds // 4)),
        ),
        scenario=ScenarioSpec(name="baseline"),
    )
    panel = build_synthetic_panel(syn)
    frame, split = prepare_otc_panel(panel, n_test=n_test, n_calibration=n_calibration)
    test_isins = frame.loc[frame["fold"] == "test", "isin"]
    cold = cold_start_isins(test_isins)

    rss = PeakRSSTracker()
    rss.sample()
    t0 = time.perf_counter()
    with allow_folds("train", "calibration"):
        pre = frame[frame["fold"].isin(("train", "calibration"))].copy()
        bundle = fit_and_calibrate(pre, split, cold, design=design_defaults(), min_group_size=15)
    train_seconds = time.perf_counter() - t0
    rss.sample()
    train_peak_rss_mib = rss.peak_mib

    policy = AbstentionPolicy(min_peers=3, near_maturity_days=7, very_stale_days=10.0)
    engine = ValuationEngine.from_fit(
        syn.trades,
        syn.master,
        bundle.by_regime[REGIME_STALE],
        train_days=split.train_days,
        policy=policy,
        calendar=HolidayCalendar.weekends_only(),
        conformal_method="mondrian",
    )
    as_of = pd.Timestamp(split.calibration_days[-1])
    supported = syn.master.loc[syn.master["is_supported"].astype(bool), "isin"].astype(str)
    isins = tuple(supported.tolist())
    annotated = frame.copy()
    return BenchWorld(
        syn=syn,
        panel=panel,
        frame=annotated,
        bundle=bundle,
        engine=engine,
        as_of=as_of,
        isins=isins,
        train_seconds=train_seconds,
        train_peak_rss_mib=train_peak_rss_mib,
    )
