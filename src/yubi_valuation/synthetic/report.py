r"""Stress markdown helpers (tests) — published stress lives in ``reports/benchmarks.md``.

``make bench`` is the single stress source. This module still exposes
``render_stress_markdown`` for unit tests. A second stress file is not written,
so published numbers cannot disagree with ``reports/benchmarks.md``.
"""

from __future__ import annotations

from pathlib import Path

from yubi_valuation.synthetic.calibrate import (
    NSDL_TRADES_PER_BOND_QUANTILES,
    default_nsdl_calibration,
)
from yubi_valuation.synthetic.stress import StressCaseResult, results_table, run_stress_suite

DEFAULT_REPORT = Path("reports/benchmarks.md")


def _fmt(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "-"
    try:
        import math

        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return "-"
    except Exception:
        pass
    return f"{float(x):.{digits}f}"


def _num(x: object) -> float | None:
    try:
        return float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def render_stress_markdown(results: list[StressCaseResult]) -> str:
    """Compact stress table for tests; production stress is in ``benchmarks.md``."""
    table = results_table(results)
    lines: list[str] = [
        "# Stress suite (test render)",
        "",
        "Published stress metrics live in `reports/benchmarks.md` only.",
        "",
        f"Nominal coverage target: **90%** (alpha=0.10). "
        f"NSDL trades-per-bond p50 reference = "
        f"{NSDL_TRADES_PER_BOND_QUANTILES['p50']:.0f} "
        f"({default_nsdl_calibration().source}).",
        "",
        "| scenario | n_test | cov_vs_truth | cov_vs_prints | width_bps |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in table.itertuples():
        lines.append(
            f"| {r.scenario} | {int(r.n_test)} | {_fmt(float(r.coverage_vs_truth))} | "
            f"{_fmt(float(r.coverage_vs_prints))} | {_fmt(float(r.mean_width_bps), 1)} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_stress_report(
    *,
    path: Path | None = None,
    quick: bool = False,
    seed: int = 0,
) -> Path:
    """Refuse to write a second stress report; point at ``benchmarks.md``."""
    del quick, seed
    target = Path(path) if path is not None else DEFAULT_REPORT
    raise RuntimeError(
        f"Stress metrics are published only in {target}. Run `make bench`. "
        "A second stress file is not written."
    )


def main(argv: list[str] | None = None) -> int:
    """CLI: explain that stress is published via ``make bench``."""
    del argv
    print(
        "Stress metrics are published only in reports/benchmarks.md. "
        "Run: python -m yubi_valuation bench  (or make bench).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
