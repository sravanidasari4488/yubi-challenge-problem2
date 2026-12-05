"""``python -m yubi_valuation.bench`` entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from yubi_valuation.bench.report import DEFAULT_REPORT, run_benchmark


def main(argv: list[str] | None = None) -> int:
    """Parse CLI flags and write ``reports/benchmarks.md``."""
    parser = argparse.ArgumentParser(description="Run valuation benchmarks.")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--single-calls",
        type=int,
        default=10_000,
        help="number of single-valuation timing calls",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="smaller world and fewer calls (smoke / CI)",
    )
    args = parser.parse_args(argv)
    run_benchmark(
        out_dir=args.out,
        report_path=args.report,
        seed=args.seed,
        single_calls=args.single_calls,
        quick=args.quick,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
