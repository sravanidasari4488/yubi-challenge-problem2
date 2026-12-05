"""Seeded synthetic market generator with known ground-truth fair yields."""

from yubi_valuation.synthetic.calibrate import (
    ArrivalCalibration,
    default_nsdl_calibration,
    empirical_trade_distribution,
    summarise_match,
)
from yubi_valuation.synthetic.evaluate import TruthEvalResult, evaluate_against_truth
from yubi_valuation.synthetic.panel import build_synthetic_panel
from yubi_valuation.synthetic.simulate import (
    ScenarioSpec,
    SimConfig,
    SyntheticWorld,
    simulate_market,
)
from yubi_valuation.synthetic.stress import (
    SCENARIO_ORDER,
    StressCaseResult,
    results_table,
    run_scenario,
    run_stress_suite,
)

__all__ = [
    "SCENARIO_ORDER",
    "ArrivalCalibration",
    "ScenarioSpec",
    "SimConfig",
    "StressCaseResult",
    "SyntheticWorld",
    "TruthEvalResult",
    "build_synthetic_panel",
    "default_nsdl_calibration",
    "empirical_trade_distribution",
    "evaluate_against_truth",
    "results_table",
    "run_scenario",
    "run_stress_suite",
    "simulate_market",
    "summarise_match",
]
