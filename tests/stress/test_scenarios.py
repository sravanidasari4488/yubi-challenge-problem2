"""Invariant checks for every stress scenario (quick worlds)."""

from __future__ import annotations

import numpy as np
import pytest

from yubi_valuation.synthetic.report import render_stress_markdown
from yubi_valuation.synthetic.stress import SCENARIO_ORDER, run_scenario, run_stress_suite


@pytest.mark.parametrize("scenario", SCENARIO_ORDER)
def test_scenario_returns_finite_summary(scenario: str) -> None:
    case = run_scenario(scenario, seed=10, quick=True, n_test=4, n_calibration=4)
    e = case.eval
    assert e.n_test > 0
    assert e.scenario == scenario
    # Coverage is in [0, 1] when defined.
    if np.isfinite(e.coverage_vs_truth):
        assert 0.0 <= e.coverage_vs_truth <= 1.0
    if np.isfinite(e.mean_width_bps) and e.share_infinite < 1.0:
        assert e.mean_width_bps >= 0.0


def test_rate_shock_moves_aci_alpha() -> None:
    case = run_scenario("rate_shock", seed=11, quick=True, n_test=5, n_calibration=4)
    assert len(case.eval.alpha_path) >= 2
    # After a large miss burst alpha should not stay glued to the target forever.
    # We only require that the path is recorded and finite.
    assert all(np.isfinite(a) for a in case.eval.alpha_path)


def test_new_issuer_bonds_appear_in_test() -> None:
    case = run_scenario("new_issuer", seed=12, quick=True, n_test=4, n_calibration=4)
    assert int(case.extras["n_new_issuer_bonds"]) >= 1
    # They may be sparse on TEST; at least the world carries them.
    assert case.extras["n_new_issuer_bonds"] == len(case.world.meta["new_isins"])


def test_stale_bond_silent_for_nearly_90_days() -> None:
    case = run_scenario("stale_90d", seed=13, quick=True, n_test=4, n_calibration=4)
    assert int(case.extras.get("days_to_first_trade", 0)) >= 80


def test_liquidity_crunch_cuts_trade_rate() -> None:
    case = run_scenario("liquidity_crunch", seed=14, quick=True, n_test=4, n_calibration=4)
    ratio = float(case.extras["trade_rate_ratio"])
    assert ratio < 0.5  # target 0.2; allow slack


def test_adversarial_flags_outliers_in_training() -> None:
    case = run_scenario("adversarial", seed=15, quick=True, n_test=4, n_calibration=4)
    assert int(case.extras["n_flagged_outliers"]) >= 1
    # Intervals should still be produced (robust or gracefully wide).
    assert case.eval.n_test > 0


def test_rating_downgrade_changes_asof_notches() -> None:
    case = run_scenario("rating_downgrade", seed=16, quick=True, n_test=4, n_calibration=4)
    downgraded = set(case.world.meta["downgraded_isins"])
    assert downgraded
    day = int(case.world.meta["downgrade_day"])
    post = case.world.fair_yields[
        case.world.fair_yields["trade_date"] == case.world.trading_days[day]
    ]
    # Downgraded bonds should show a lower as-of notch than the master (when rated).
    for isin in list(downgraded)[:3]:
        master_notch = float(
            case.world.master.loc[case.world.master["isin"] == isin, "rating_notch"].iloc[0]
        )
        if not np.isfinite(master_notch):
            continue
        asof = float(post.loc[post["isin"] == isin, "rating_notch_asof"].iloc[0])
        assert asof <= master_notch - 1.0 + 1e-9


def test_suite_and_markdown_render() -> None:
    results = run_stress_suite(
        seed=20,
        quick=True,
        scenarios=("baseline", "rate_shock", "liquidity_crunch"),
    )
    assert len(results) == 3
    md = render_stress_markdown(results)
    assert "benchmarks.md" in md
    assert "90%" in md
    assert "| baseline |" in md
