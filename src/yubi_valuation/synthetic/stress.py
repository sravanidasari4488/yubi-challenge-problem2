r"""Stress-suite runners: scenario → synthetic world → truth-calibrated metrics.

Each scenario is documented in :mod:`yubi_valuation.synthetic.report` /
``reports/stress.md``. Tests under ``tests/stress/`` assert invariants (coverage
drops under a rate shock, ACI alpha falls after misses, new-issuer rows are
present, etc.) rather than brittle point numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from yubi_valuation.synthetic.calibrate import summarise_match
from yubi_valuation.synthetic.evaluate import TruthEvalResult, evaluate_against_truth
from yubi_valuation.synthetic.panel import build_synthetic_panel
from yubi_valuation.synthetic.simulate import (
    ScenarioSpec,
    SimConfig,
    SyntheticWorld,
    simulate_market,
)
from yubi_valuation.synthetic.universe import UniverseConfig

SCENARIO_ORDER: tuple[str, ...] = (
    "baseline",
    "rate_shock",
    "rating_downgrade",
    "new_issuer",
    "stale_90d",
    "liquidity_crunch",
    "adversarial",
)


@dataclass(frozen=True)
class StressCaseResult:
    """One scenario's world summary plus truth-eval metrics."""

    scenario: str
    world: SyntheticWorld
    eval: TruthEvalResult
    extras: dict[str, float | str | int]


def _config_for(scenario: str, *, seed: int, quick: bool) -> tuple[SimConfig, ScenarioSpec]:
    """Sized so pytest stays fast; report generation can pass ``quick=False``.

    ``stale_90d`` uses the same window length as the other scenarios: a single print
    is placed 90 calendar days *before* the window, then the bond is held silent
    until late in the window (see :func:`simulate_market`).
    """
    if quick:
        n_days = 28
        n_bonds = 36
    else:
        n_days = 45
        n_bonds = 60
    sim = SimConfig(
        n_days=n_days,
        seed=seed,
        start="2026-09-01",
        universe=UniverseConfig(n_bonds=n_bonds, n_issuers=max(8, n_bonds // 4)),
    )
    scen = ScenarioSpec(name=scenario)  # type: ignore[arg-type]
    if scenario == "stale_90d":
        scen = replace(scen, stale_silence_days=90)
    return sim, scen


def run_scenario(
    scenario: str,
    *,
    seed: int = 0,
    quick: bool = True,
    n_test: int = 5,
    n_calibration: int = 5,
) -> StressCaseResult:
    """Simulate one named scenario and evaluate intervals against truth."""
    if scenario not in SCENARIO_ORDER:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {SCENARIO_ORDER}")
    sim, scen = _config_for(scenario, seed=seed, quick=quick)
    world = simulate_market(sim, scenario=scen)
    panel = build_synthetic_panel(world)
    # For new_issuer: keep only rows that exist; metrics on the new ISINs are extras.
    result = evaluate_against_truth(
        panel,
        scenario=scenario,
        n_test=n_test,
        n_calibration=n_calibration,
        min_group_size=15,
    )
    extras: dict[str, float | str | int] = {
        "n_bonds": int(world.master["isin"].nunique()),
        "n_trade_rows": len(world.trades),
        "n_panel_rows": len(panel),
    }
    if scenario == "rate_shock" and not result.day_coverage.empty:
        mid = len(result.day_coverage) // 2
        extras["coverage_first_half"] = float(
            result.day_coverage["coverage"].iloc[: max(mid, 1)].mean()
        )
        extras["coverage_second_half"] = float(result.day_coverage["coverage"].iloc[mid:].mean())
        if result.alpha_path:
            extras["alpha_start"] = float(result.alpha_path[0])
            extras["alpha_end"] = float(result.alpha_path[-1])
    if scenario == "new_issuer":
        raw_new = world.meta.get("new_isins")
        new_list = list(raw_new) if isinstance(raw_new, list) else []
        new_isins = {str(x) for x in new_list}
        extras["n_new_issuer_bonds"] = len(new_isins)
        test_days = panel["valuation_date"].drop_duplicates().nlargest(n_test)
        new_rows = panel[panel["isin"].isin(new_isins) & panel["valuation_date"].isin(test_days)]
        extras["n_new_issuer_test_rows"] = len(new_rows)
    if scenario == "stale_90d":
        stale = str(world.meta.get("stale_isin") or "")
        extras["stale_isin"] = stale
        resume_raw = world.meta.get("stale_resume_day")
        resume = int(resume_raw) if isinstance(resume_raw, (int, float)) else 0
        extras["stale_resume_day"] = resume
        stale_trades = world.trades[world.trades["isin"] == stale].copy()
        if not stale_trades.empty:
            stale_trades["trade_date"] = pd.to_datetime(stale_trades["trade_date"])
            ordered = stale_trades.sort_values("trade_date")
            pre = ordered[ordered["trade_date"] < world.trading_days[0]]
            post = ordered[ordered["trade_date"] >= world.trading_days[0]]
            if not pre.empty and not post.empty:
                gap = int((post["trade_date"].iloc[0] - pre["trade_date"].iloc[0]).days)
            elif not post.empty:
                gap = int((post["trade_date"].iloc[0] - world.trading_days[0]).days)
            else:
                gap = 0
            extras["days_to_first_trade"] = gap
    if scenario == "liquidity_crunch":
        crunch_raw = world.meta.get("crunch_day")
        crunch_day = int(crunch_raw) if isinstance(crunch_raw, (int, float)) else 0
        days = world.trading_days
        pre = world.trades[world.trades["trade_date"] < days[crunch_day]]
        post = world.trades[world.trades["trade_date"] >= days[crunch_day]]
        pre_rate = len(pre) / max(crunch_day, 1)
        post_rate = len(post) / max(len(days) - crunch_day, 1)
        extras["trade_rate_pre"] = float(pre_rate)
        extras["trade_rate_post"] = float(post_rate)
        extras["trade_rate_ratio"] = float(post_rate / pre_rate) if pre_rate > 0 else float("nan")
    if scenario == "adversarial":
        extras["n_flagged_outliers"] = int(world.trades["is_yield_outlier"].sum())
    if scenario == "baseline":
        match = summarise_match(world.trades)
        extras["calib_days_p50_sim"] = float(
            match.loc[
                (match["measure"] == "days_traded") & (match["stat"] == "p50"), "simulated"
            ].iloc[0]
        )
        extras["calib_days_p50_target"] = float(
            match.loc[
                (match["measure"] == "days_traded") & (match["stat"] == "p50"), "nsdl_target"
            ].iloc[0]
        )
    return StressCaseResult(scenario=scenario, world=world, eval=result, extras=extras)


def run_stress_suite(
    *,
    seed: int = 0,
    quick: bool = True,
    scenarios: tuple[str, ...] | None = None,
) -> list[StressCaseResult]:
    """Run every (or selected) stress scenario with a shared seed offset."""
    names = scenarios or SCENARIO_ORDER
    out: list[StressCaseResult] = []
    for i, name in enumerate(names):
        out.append(run_scenario(name, seed=seed + 1000 * i, quick=quick))
    return out


def results_table(results: list[StressCaseResult]) -> pd.DataFrame:
    """Flat summary table for ``reports/stress.md``."""
    rows = []
    for r in results:
        e = r.eval
        rows.append(
            {
                "scenario": r.scenario,
                "n_test": e.n_test,
                "coverage_vs_truth": e.coverage_vs_truth,
                "coverage_vs_prints": e.coverage_vs_prints,
                "mean_width_bps": e.mean_width_bps,
                "mae_vs_truth_bps": e.mae_vs_truth_bps,
                "share_infinite": e.share_infinite,
                "notes": "; ".join(e.notes) if e.notes else "",
                **{
                    f"x_{k}": v
                    for k, v in r.extras.items()
                    if not isinstance(v, str) or k == "stale_isin"
                },
            }
        )
    return pd.DataFrame(rows)
