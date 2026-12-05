"""PNG figures for the SYNTHETIC benchmark report (one shared style)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from yubi_valuation.bench.measure import BenchMeasurements
from yubi_valuation.bench.style import (
    COLOUR_ACCENT,
    COLOUR_IDEAL,
    COLOUR_PRIMARY,
    COLOURS,
    apply_bench_style,
    savefig,
)


def write_all_figures(meas: BenchMeasurements, out_dir: Path) -> dict[str, Path]:
    """Render every SYNTHETIC benchmark figure; return logical name -> path."""
    apply_bench_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    paths["latency"] = _latency(meas, out_dir / "bench_latency.png")
    paths["throughput"] = _throughput(meas, out_dir / "bench_throughput.png")
    paths["stress"] = _stress(meas, out_dir / "bench_stress_coverage.png")
    paths["scale"] = _scale(meas, out_dir / "bench_scale_breakdown.png")
    return paths


def _latency(meas: BenchMeasurements, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    labels = ["p50", "p95", "p99", "mean"]
    vals = [
        meas.latency.p50_ms,
        meas.latency.p95_ms,
        meas.latency.p99_ms,
        meas.latency.mean_ms,
    ]
    ax.bar(labels, vals, color=[COLOUR_PRIMARY, COLOURS[1], COLOUR_ACCENT, COLOURS[3]])
    ax.set_ylabel("Latency (ms)")
    ax.set_title(f"SYNTHETIC single-valuation latency (n={meas.latency.n:,})")
    return savefig(fig, path)


def _throughput(meas: BenchMeasurements, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    t = meas.throughput.rows
    ax.plot(
        t["batch_size"].to_numpy(dtype=float),
        t["valuations_per_sec"].to_numpy(dtype=float),
        marker="o",
        color=COLOUR_PRIMARY,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Valuations / second")
    ax.set_title("SYNTHETIC batch throughput")
    return savefig(fig, path)


def _stress(meas: BenchMeasurements, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    t = meas.stress.table.copy()
    x = np.arange(len(t))
    cov = t["coverage_mean"].to_numpy(dtype=float)
    # Insufficient samples plot as zero-height with hatch annotation via ylim only.
    plot_cov = np.where(np.isfinite(cov), cov, 0.0)
    bars = ax.bar(x, plot_cov, color=COLOUR_PRIMARY)
    for i, row in enumerate(t.itertuples()):
        if str(row.status) != "ok":
            bars[i].set_alpha(0.25)
            ax.text(i, 0.05, "n<100", ha="center", va="bottom", fontsize=7, rotation=90)
        elif np.isfinite(row.wilson_lo) and np.isfinite(row.wilson_hi):
            ax.vlines(i, row.wilson_lo, row.wilson_hi, colors=COLOUR_ACCENT, linewidth=2)
    ax.set_xticks(x)
    ax.set_xticklabels(t["scenario"].astype(str), rotation=30, ha="right")
    ax.axhline(0.9, color=COLOUR_IDEAL, linestyle="--", label="nominal 90%")
    ax.set_ylabel("Coverage vs truth (mean)")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(
        f"SYNTHETIC stress coverage ({meas.stress.n_bonds} bonds x "
        f"{meas.stress.n_days}d, {len(meas.stress.seeds)} seeds)"
    )
    ax.legend()
    return savefig(fig, path)


def _scale(meas: BenchMeasurements, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    t = meas.scale.table
    stages = list(dict.fromkeys(t["stage"].tolist()))
    ns = sorted(t["n"].unique())
    x = np.arange(len(stages))
    width = 0.35
    for i, n in enumerate(ns):
        part = t[t["n"] == n].set_index("stage").reindex(stages)
        origin = str(part["origin"].iloc[0]) if "origin" in part.columns else "measured"
        label = f"n={int(n)}" + (" (extrapolated)" if origin == "extrapolated" else "")
        ax.bar(
            x + (i - 0.5) * width,
            part["seconds"].to_numpy(dtype=float),
            width=width,
            label=label,
            color=COLOURS[i % len(COLOURS)],
            hatch="//" if origin == "extrapolated" else None,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Seconds")
    title = "SYNTHETIC scale: time by stage (4k / 40k)"
    if meas.scale.extrapolated_40k:
        title += " — 40k extrapolated"
    ax.set_title(title)
    ax.legend()
    return savefig(fig, path)
