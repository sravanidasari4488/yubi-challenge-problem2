"""Command-line entry point behind ``make run``, ``make bench`` and ``make app``.

* ``load``: parse daily NSDL reports into tidy tables (+ optional data-quality report).
* ``run``: end-to-end demo on ``data/sample`` — load, fit, calibrate, value a batch,
  print a results summary (no network).
* ``bench``: SYNTHETIC latency / throughput / multi-seed stress / 4k-40k scale report,
  quoting committed REAL-DATA from ``reports/real_data/``.
* ``real-data``: stamp ``reports/real_data/`` from the full NSDL extract when ``data/raw``
  is present.

* ``app``: launch the Streamlit desk (sample data only).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from yubi_valuation import __version__
from yubi_valuation.data.errors import DataLoadError

DEFAULT_SAMPLE = Path("data/sample")
DEFAULT_RUN_OUT = Path("data/processed/sample")
APP_ENTRY = Path(__file__).resolve().parent / "app" / "streamlit_main.py"


def _cmd_load(args: argparse.Namespace) -> int:
    from yubi_valuation.data import loader

    argv = ["--raw", str(args.raw), "--out", str(args.out)]
    if args.report is not None:
        argv += ["--report", str(args.report)]
    return loader.main(argv)


def _cmd_run(args: argparse.Namespace) -> int:
    from yubi_valuation.app.demo import run_demo

    try:
        run_demo(data=args.data, out=args.out, batch_size=args.batch_size)
    except DataLoadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from yubi_valuation.bench.report import run_benchmark

    run_benchmark(
        out_dir=args.out,
        report_path=args.report,
        seed=args.seed,
        single_calls=args.single_calls,
        quick=args.quick,
    )
    return 0


def _cmd_app(args: argparse.Namespace) -> int:
    """Launch Streamlit against the sample book."""
    port = str(args.port)
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_ENTRY),
        "--server.port",
        port,
        "--server.address",
        args.address,
        "--browser.gatherUsageStats",
        "false",
    ]
    env = os.environ.copy()
    env.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    return int(subprocess.call(cmd, env=env))


def _cmd_real_data(args: argparse.Namespace) -> int:
    from yubi_valuation.bench.real_data import run_real_data

    try:
        run_real_data(
            raw=args.raw,
            processed=args.processed,
            out_dir=args.out,
            source_report=args.source_report,
            seed=args.seed,
            reload=args.reload,
        )
    except FileNotFoundError as exc:
        msg = str(exc).replace("\\", "/").lower()
        if "raw" in msg and ("missing" in msg or "empty" in msg):
            print(f"[real-data] skip: {exc}")
            return 0
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv`` and dispatch to a subcommand.

    Args:
        argv: Arguments without the program name. Defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code: 0 on success, 2 for unreadable input, 1 for a subcommand that
        is not implemented yet.
    """
    parser = argparse.ArgumentParser(
        prog="yubi_valuation", description="Illiquid bond valuation engine."
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    load = subparsers.add_parser("load", help="parse daily reports into tidy tables")
    load.add_argument("--raw", type=Path, default=Path("data/raw"))
    load.add_argument("--out", type=Path, default=Path("data/processed"))
    load.add_argument("--report", type=Path, default=None, help="write data_quality.md here")
    load.set_defaults(handler=_cmd_load)

    run = subparsers.add_parser(
        "run", help="demo: load sample, fit, calibrate, value a batch, print summary"
    )
    run.add_argument("--data", type=Path, default=DEFAULT_SAMPLE)
    run.add_argument("--out", type=Path, default=DEFAULT_RUN_OUT)
    run.add_argument(
        "--batch-size",
        type=int,
        default=12,
        help="max size of the stratified demo batch (default 12)",
    )
    run.set_defaults(handler=_cmd_run)

    bench = subparsers.add_parser(
        "bench", help="SYNTHETIC latency/throughput/stress/scale + quote REAL-DATA"
    )
    bench.add_argument("--out", type=Path, default=Path("reports"))
    bench.add_argument("--report", type=Path, default=Path("reports/benchmarks.md"))
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--single-calls", type=int, default=10_000)
    bench.add_argument(
        "--quick",
        action="store_true",
        help="smaller world / fewer calls for a smoke run",
    )
    bench.set_defaults(handler=_cmd_bench)

    real = subparsers.add_parser(
        "real-data", help="write reports/real_data from full NSDL (skip if no data/raw)"
    )
    real.add_argument("--raw", type=Path, default=Path("data/raw"))
    real.add_argument("--processed", type=Path, default=Path("data/processed"))
    real.add_argument("--out", type=Path, default=Path("reports/real_data"))
    real.add_argument(
        "--source-report",
        type=Path,
        default=Path("reports/model_vs_baselines.md"),
        help="full-data model report to copy accuracy/calibration tables from",
    )
    real.add_argument("--seed", type=int, default=42)
    real.add_argument(
        "--reload",
        action="store_true",
        help="reload data/raw into processed even if trades.csv exists",
    )
    real.set_defaults(handler=_cmd_real_data)

    app = subparsers.add_parser("app", help="launch the Streamlit desk (sample data)")
    app.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8501")))
    app.add_argument("--address", type=str, default="0.0.0.0")
    app.set_defaults(handler=_cmd_app)

    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is not None:
        code: int = handler(args)
        return code
    print(f"yubi_valuation: '{args.command}' is not implemented yet.", file=sys.stderr)
    return 1
