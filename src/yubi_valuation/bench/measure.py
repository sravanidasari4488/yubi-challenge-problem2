"""Latency, throughput, multi-seed stress and 4k/40k scale measurements (SYNTHETIC)."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from yubi_valuation.bench.world import BenchWorld
from yubi_valuation.eval.frequency import build_evidence
from yubi_valuation.eval.reconcile import prepare_otc
from yubi_valuation.eval.regimes import REGIME_STALE
from yubi_valuation.eval.rolling_origin import scale_sigma
from yubi_valuation.features.asof import require_as_of
from yubi_valuation.features.market import daily_high_grade_curve
from yubi_valuation.features.panel import DEFAULT_CANDIDATE, features_for_date
from yubi_valuation.models.anchor import attach_anchors, carry_anchor, daily_market_factor
from yubi_valuation.models.gbm import predict_with_anchors
from yubi_valuation.synthetic.stress import (
    BENCH_N_BONDS,
    BENCH_N_DAYS,
    BENCH_SEEDS,
    MIN_COVERAGE_N,
    SCENARIO_ORDER,
    run_scenario,
)
from yubi_valuation.uncertainty.conformal import DEFAULT_ALPHA
from yubi_valuation.uncertainty.mondrian import mondrian_key, predict_mondrian
from yubi_valuation.uncertainty.wilson import wilson_interval

SINGLE_CALLS = 10_000
BATCH_SIZES = (1, 100, 10_000, 100_000)
SCALE_N_REAL = 4_000
SCALE_N_10X = 40_000
# Soft wall for attempting the 40k feature build before falling back to extrapolation.
SCALE_40K_WALL_S = 180.0
MIN_HEADLINE_N = 30


@dataclass
class LatencyResult:
    """Single-call latency distribution over ``n`` calls (milliseconds)."""

    n: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float


@dataclass
class ThroughputResult:
    """Batch valuations per second at several batch sizes."""

    rows: pd.DataFrame  # batch_size, seconds, valuations_per_sec


@dataclass
class StressBenchResult:
    """Multi-seed stress coverage with Wilson intervals (SYNTHETIC)."""

    table: pd.DataFrame
    n_bonds: int
    n_days: int
    seeds: tuple[int, ...]
    adversarial_compare: pd.DataFrame = field(default_factory=pd.DataFrame)
    cold_start_diagnostic: dict[str, object] = field(default_factory=dict)
    nominal_coverage: float = 1.0 - DEFAULT_ALPHA


@dataclass
class ScaleBreakdown:
    """Where time goes at ~4k and ~40k valuations."""

    table: pd.DataFrame  # stage, n, seconds, share, measured_or_extrapolated
    proposals: tuple[str, ...]
    extrapolated_40k: bool


@dataclass
class BenchMeasurements:
    """All measured SYNTHETIC blocks for the report (no tiny-sample accuracy/cal)."""

    latency: LatencyResult
    throughput: ThroughputResult
    train_seconds: float
    train_peak_rss_mib: float | None
    stress: StressBenchResult
    scale: ScaleBreakdown
    notes: list[str] = field(default_factory=list)


def _cycle_isins(isins: tuple[str, ...], n: int) -> list[str]:
    if not isins:
        raise ValueError("no ISINs available for valuation timing")
    return [isins[i % len(isins)] for i in range(n)]


def measure_single_latency(world: BenchWorld, *, n: int = SINGLE_CALLS) -> LatencyResult:
    """Time ``engine.value`` ``n`` times (milliseconds)."""
    engine = world.engine
    as_of = world.as_of
    isins = _cycle_isins(world.isins, n)
    for warm_isin in world.isins:
        engine.value(warm_isin, as_of)
    times = np.empty(n, dtype=float)
    log_every = max(1, n // 20)
    for i, isin in enumerate(isins):
        t0 = time.perf_counter()
        engine.value(isin, as_of)
        times[i] = (time.perf_counter() - t0) * 1000.0
        if (i + 1) % log_every == 0 or i + 1 == n:
            print(
                f"[bench]   single {i + 1:,}/{n:,} "
                f"(running p50~{float(np.percentile(times[: i + 1], 50)):.1f}ms)",
                flush=True,
            )
    return LatencyResult(
        n=n,
        p50_ms=float(np.percentile(times, 50)),
        p95_ms=float(np.percentile(times, 95)),
        p99_ms=float(np.percentile(times, 99)),
        mean_ms=float(np.mean(times)),
    )


def measure_batch_throughput(
    world: BenchWorld, *, sizes: tuple[int, ...] = BATCH_SIZES
) -> ThroughputResult:
    """Time ``value_batch`` at each batch size; report valuations/sec."""
    rows = []
    engine = world.engine
    as_of = world.as_of
    for size in sizes:
        batch = _cycle_isins(world.isins, size)
        engine.value_batch(batch[: min(10, size)], as_of)
        try:
            t0 = time.perf_counter()
            engine.value_batch(batch, as_of)
            elapsed = time.perf_counter() - t0
            vps = float(size / elapsed) if elapsed > 0 else float("nan")
            note = ""
        except MemoryError as exc:
            elapsed = float("nan")
            vps = float("nan")
            note = f"MemoryError: {exc}"
        rows.append(
            {
                "batch_size": size,
                "seconds": elapsed,
                "valuations_per_sec": vps,
                "note": note,
            }
        )
        print(
            f"[bench]   batch={size:,}: "
            + (f"{vps:.1f} val/s in {elapsed:.2f}s" if np.isfinite(vps) else (note or "failed")),
            flush=True,
        )
    return ThroughputResult(rows=pd.DataFrame(rows))


def _stress_job(args: tuple[str, int, str, bool]) -> dict[str, object]:
    """Picklable worker for multi-process stress runs."""
    scenario, seed, size, robust_train = args
    logging.getLogger("yubi_valuation.uncertainty.mondrian").setLevel(logging.ERROR)
    case = run_scenario(
        scenario, seed=seed, quick=False, size=size, robust_train=robust_train
    )
    e = case.eval
    return {
        "scenario": scenario,
        "seed": seed,
        "n_test": e.n_test,
        "n_covered_truth": e.n_covered_truth,
        "coverage_vs_truth": e.coverage_vs_truth,
        "coverage_vs_prints": e.coverage_vs_prints,
        "mean_width_bps": e.mean_width_bps,
        "mae_vs_truth_bps": e.mae_vs_truth_bps,
        "b1_mae_vs_truth_bps": e.b1_mae_vs_truth_bps,
        "b3_mae_vs_truth_bps": e.b3_mae_vs_truth_bps,
        "robust_train": e.robust_train,
    }


def _adversarial_compare(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean width and coverage before (brittle) and after (robust), same seeds."""
    rows: list[dict[str, object]] = []
    for flag, mode in ((False, "before"), (True, "after")):
        part = raw[(raw["scenario"] == "adversarial") & (raw["robust_train"].astype(bool) == flag)]
        if part.empty:
            continue
        rows.append(
            {
                "mode": mode,
                "n_seeds": int(len(part)),
                "n_test": float(part["n_test"].mean()),
                "coverage_vs_truth": float(part["coverage_vs_truth"].mean()),
                "coverage_vs_prints": float(part["coverage_vs_prints"].mean()),
                "width_bps": float(part["mean_width_bps"].mean()),
                "mae_vs_truth_bps": float(part["mae_vs_truth_bps"].mean()),
            }
        )
    return pd.DataFrame(rows)


def measure_stress(
    *,
    seeds: tuple[int, ...] = BENCH_SEEDS,
    quick: bool = False,
    max_workers: int | None = None,
    world: BenchWorld | None = None,
) -> StressBenchResult:
    """Run each scenario over ``seeds``; aggregate mean±sd and Wilson 95% CI."""
    size = "default" if quick else "bench"
    n_bonds = 36 if quick else BENCH_N_BONDS
    n_days = 28 if quick else BENCH_N_DAYS
    # Suite rows use robust train. Brittle adversarial jobs share the same seeds
    # so the before/after table is not a second sequential pass.
    jobs = [(name, int(seed), size, True) for name in SCENARIO_ORDER for seed in seeds]
    jobs += [("adversarial", int(seed), size, False) for seed in seeds]
    rows: list[dict[str, object]] = []
    if quick or len(jobs) == 1:
        for job in jobs:
            rows.append(_stress_job(job))
            print(f"[bench]   stress {job[0]} seed={job[1]} done", flush=True)
    else:
        workers = max_workers or min(8, len(jobs))
        print(
            f"[bench]   stress suite: {len(jobs)} jobs "
            f"({n_bonds} bonds x {n_days} days, {len(seeds)} seeds, workers={workers})",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_stress_job, job): job for job in jobs}
            for fut in as_completed(futures):
                job = futures[fut]
                row = fut.result()
                rows.append(row)
                cov = float(str(row["coverage_vs_truth"]))
                tag = "" if job[3] else " brittle"
                print(
                    f"[bench]   stress {job[0]} seed={job[1]}{tag} "
                    f"n={row['n_test']} cov={cov:.3f}",
                    flush=True,
                )

    raw = pd.DataFrame(rows)
    agg_rows: list[dict[str, object]] = []
    for scenario in SCENARIO_ORDER:
        part = raw[(raw["scenario"] == scenario) & raw["robust_train"].astype(bool)]
        n_mean = float(part["n_test"].mean()) if len(part) else 0.0
        n_total = int(part["n_test"].sum()) if len(part) else 0
        k_total = int(part["n_covered_truth"].sum()) if len(part) else 0
        insufficient = n_mean < MIN_COVERAGE_N or n_total < MIN_COVERAGE_N
        cov_vals = part["coverage_vs_truth"].astype(float)
        print_cov = (
            float(part["coverage_vs_prints"].astype(float).mean()) if len(part) else float("nan")
        )
        if insufficient:
            cov_mean = float("nan")
            cov_sd = float("nan")
            wilson_lo = float("nan")
            wilson_hi = float("nan")
            status = "insufficient sample"
        else:
            cov_mean = float(cov_vals.mean())
            cov_sd = float(cov_vals.std(ddof=1)) if len(part) > 1 else 0.0
            wilson_lo, wilson_hi = wilson_interval(k_total, n_total)
            status = "ok"
        agg_rows.append(
            {
                "source": "SYNTHETIC",
                "scenario": scenario,
                "n_seeds": len(part),
                "n_test_mean": n_mean,
                "n_test_total": n_total,
                "coverage_mean": cov_mean,
                "coverage_sd": cov_sd,
                "coverage_vs_prints_mean": print_cov,
                "wilson_lo": wilson_lo,
                "wilson_hi": wilson_hi,
                "width_bps_mean": float(part["mean_width_bps"].mean()),
                "model_mae_bps_mean": float(part["mae_vs_truth_bps"].mean()),
                "b1_mae_bps_mean": float(part["b1_mae_vs_truth_bps"].mean()),
                "b3_mae_bps_mean": float(part["b3_mae_vs_truth_bps"].mean()),
                "status": status,
            }
        )

    adv = _adversarial_compare(raw)

    cold_diag: dict[str, object] = {}
    if world is not None:
        try:
            from yubi_valuation.eval.cold_start_diagnostic import (
                diagnostic_to_dict,
                run_cold_start_leave_isin_diagnostic,
            )

            pre = world.frame[world.frame["fold"].isin(("train", "calibration"))].copy()
            diag = run_cold_start_leave_isin_diagnostic(pre, world.bundle.split)
            cold_diag = diagnostic_to_dict(diag)
            print(
                f"[bench]   cold-start leave-ISIN PRE-TEST: "
                f"without={diag.coverage_without:.3f} with={diag.coverage_with:.3f}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 — diagnostic is report-only
            cold_diag = {"error": str(exc)}
            print(f"[bench]   cold-start diagnostic skipped: {exc}", flush=True)

    return StressBenchResult(
        table=pd.DataFrame(agg_rows),
        n_bonds=n_bonds,
        n_days=n_days,
        seeds=seeds,
        adversarial_compare=adv,
        cold_start_diagnostic=cold_diag,
        nominal_coverage=1.0 - DEFAULT_ALPHA,
    )


def measure_scale_breakdown(
    world: BenchWorld,
    *,
    n_real: int = SCALE_N_REAL,
    n_10x: int = SCALE_N_10X,
    wall_s: float = SCALE_40K_WALL_S,
) -> ScaleBreakdown:
    """Time feature / GBM / conformal at ~4k and ~40k; extrapolate 40k if needed."""
    as_of = require_as_of(world.as_of)
    trades, master = world.syn.trades, world.syn.master
    curve, factor = daily_high_grade_curve(trades, master)
    evidence = build_evidence(prepare_otc(trades, master), DEFAULT_CANDIDATE)
    model = world.bundle.by_regime[REGIME_STALE]
    gbm = model.gbm

    def time_stages(n: int) -> dict[str, float]:
        isins = _cycle_isins(world.isins, n)
        index = pd.RangeIndex(n)
        isin_s = pd.Series(isins, index=index, dtype=str)
        seg = pd.Series(["otc"] * n, index=index, dtype=str)

        from yubi_valuation.eval.harness import prepare_panel
        from yubi_valuation.models.anchor import COLS

        t0 = time.perf_counter()
        feats = features_for_date(
            isin_s,
            seg,
            trades,
            master,
            as_of,
            curve=curve,
            factor=factor,
            evidence=evidence,
        )
        feats = prepare_panel(feats)
        feats[COLS.carry] = carry_anchor(feats, daily_market_factor(feats))
        feats = attach_anchors(feats, gbm.baseline)
        t_feat = time.perf_counter() - t0

        t0 = time.perf_counter()
        y_hat, sigma, _ = predict_with_anchors(gbm, feats)
        sigma = scale_sigma(feats, sigma)
        t_gbm = time.perf_counter() - t0

        keys = mondrian_key(feats["liquidity_bucket"], feats["rating_band"], feats["segment"])
        t0 = time.perf_counter()
        predict_mondrian(model.conformal, y_hat, sigma, keys, alpha=DEFAULT_ALPHA)
        t_conf = time.perf_counter() - t0
        return {"features": t_feat, "gbm": t_gbm, "conformal": t_conf}

    # Probe at a mid size to estimate 40k cost before attempting it.
    probe_n = max(500, min(n_real, len(world.isins) * 20))
    print(f"[bench]   scale probe n={probe_n}...", flush=True)
    probe = time_stages(probe_n)
    probe_total = sum(probe.values()) or 1e-9
    est_40k = probe_total * (n_10x / probe_n)
    extrapolated = est_40k > wall_s

    rows: list[dict[str, object]] = []
    measured_ns = [n_real]
    if not extrapolated:
        measured_ns.append(n_10x)

    for n in measured_ns:
        print(f"[bench]   scale measure n={n:,}...", flush=True)
        times = time_stages(n)
        total = sum(times.values()) or 1.0
        for stage, sec in times.items():
            rows.append(
                {
                    "n": n,
                    "stage": stage,
                    "seconds": sec,
                    "share": sec / total,
                    "origin": "measured",
                }
            )

    if extrapolated:
        # Fit per-stage seconds ~ a * n from probe (and measured 4k if present).
        at_4k: dict[str, float] = {
            str(r["stage"]): float(str(r["seconds"]))
            for r in rows
            if int(str(r["n"])) == n_real
        }
        if not at_4k:
            at_4k = {k: v * (n_real / probe_n) for k, v in probe.items()}
            total_4k = sum(at_4k.values()) or 1.0
            for stage, sec in at_4k.items():
                rows.append(
                    {
                        "n": n_real,
                        "stage": stage,
                        "seconds": sec,
                        "share": sec / total_4k,
                        "origin": "measured",
                    }
                )
        scale = n_10x / float(n_real)
        total_ex = sum(at_4k.values()) * scale or 1.0
        for stage, sec in at_4k.items():
            rows.append(
                {
                    "n": n_10x,
                    "stage": stage,
                    "seconds": sec * scale,
                    "share": (sec * scale) / total_ex,
                    "origin": "extrapolated",
                }
            )
        print(
            f"[bench]   40k extrapolated from {n_real} "
            f"(probe est {est_40k:.0f}s > wall {wall_s:.0f}s)",
            flush=True,
        )

    table = pd.DataFrame(rows)
    at_10 = table[table["n"] == n_10x].set_index("stage")["share"]
    proposals: list[str] = []
    if float(at_10.get("features", 0)) >= 0.4:
        proposals.append(
            "Feature building dominates: cache peer-bucket aggregates as-of each day "
            "and reuse them across ISINs; avoid rebuilding the high-grade curve per call."
        )
    if float(at_10.get("gbm", 0)) >= 0.25:
        proposals.append(
            "GBM inference is material: vectorise batches (already the batch path), "
            "keep trees modest, and serve the LightGBM booster behind a warm feature store."
        )
    if float(at_10.get("conformal", 0)) >= 0.15:
        proposals.append(
            "Conformal lookup grows with Mondrian groups: precompute quantile tables per "
            "group and alpha, and fall back to the pooled quantile without re-sorting scores."
        )
    if not proposals:
        proposals.append(
            "No single stage exceeds the share thresholds at 40k; keep batching valuations "
            "and monitor feature build as the book grows."
        )
    proposals.append(
        "Cross-cutting: materialise a daily feature store so single-isin latency skips "
        "peer scans; keep conformal q-tables in memory keyed by Mondrian group."
    )
    if extrapolated:
        proposals.append(
            "40k timings are linear extrapolations from the measured 4k stage times "
            "(feature build was projected above the wall-clock budget)."
        )
    return ScaleBreakdown(table=table, proposals=tuple(proposals), extrapolated_40k=extrapolated)


def run_all_measurements(
    world: BenchWorld,
    *,
    single_calls: int = SINGLE_CALLS,
    batch_sizes: tuple[int, ...] = BATCH_SIZES,
    stress_quick: bool = False,
    stress_seeds: tuple[int, ...] = BENCH_SEEDS,
) -> BenchMeasurements:
    """Execute every SYNTHETIC benchmark block (no tiny-sample accuracy/cal tables)."""
    logging.getLogger("yubi_valuation.uncertainty.mondrian").setLevel(logging.ERROR)
    notes: list[str] = []

    print(f"[bench] single-valuation latency ({single_calls:,} calls)...", flush=True)
    latency = measure_single_latency(world, n=single_calls)
    print(
        f"[bench]   p50={latency.p50_ms:.1f}ms p95={latency.p95_ms:.1f}ms "
        f"p99={latency.p99_ms:.1f}ms",
        flush=True,
    )
    print(f"[bench] batch throughput {batch_sizes}...", flush=True)
    throughput = measure_batch_throughput(world, sizes=batch_sizes)
    print("[bench] stress suite (SYNTHETIC, multi-seed)...", flush=True)
    stress = measure_stress(
        seeds=stress_seeds if not stress_quick else (0,),
        quick=stress_quick,
        world=world,
    )
    print("[bench] scale breakdown at 4k / 40k...", flush=True)
    scale = measure_scale_breakdown(world)
    return BenchMeasurements(
        latency=latency,
        throughput=throughput,
        train_seconds=world.train_seconds,
        train_peak_rss_mib=world.train_peak_rss_mib,
        stress=stress,
        scale=scale,
        notes=notes,
    )
