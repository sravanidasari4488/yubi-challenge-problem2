"""Command-line entry point behind ``make run``, ``make bench`` and ``make app``.

Implemented so far:

* ``load``: parse the daily NSDL reports into ``trades.csv`` / ``bond_master.csv`` and,
  optionally, the data-quality report.
* ``run``: the data stage on ``data/sample`` with a printed summary. The pricing,
  uncertainty and evaluation stages are not built yet, so ``run`` says so explicitly and
  does not pretend to have valued anything.

``bench`` and ``app`` are placeholders that exit non-zero, so an unfinished stage can never
look like a successful one.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from yubi_valuation import __version__
from yubi_valuation.data.errors import DataLoadError
from yubi_valuation.data.loader import LoadResult, load_directory, write_outputs
from yubi_valuation.eval.abstention import abstention_summary

DEFAULT_SAMPLE = Path("data/sample")
DEFAULT_RUN_OUT = Path("data/processed/sample")
NOT_IMPLEMENTED: dict[str, str] = {
    "bench": "time the engine on stress workloads",
    "app": "launch the app",
}
PENDING_STAGES = "point-estimate model, uncertainty calibration, evaluation"


def _summary_lines(result: LoadResult) -> list[str]:
    """Plain-text summary of one load: sizes, exclusions, thin trading and abstentions."""
    trades, master = result.trades, result.bond_master
    by_segment = trades.groupby("segment").size().to_dict()
    bond_day = trades.groupby(["isin", "trade_date"])["num_trades"].sum()
    excluded = int(result.log.to_frame().query("kind == 'excluded'")["count"].sum())
    traded = master[master["isin"].isin(set(trades["isin"]))]
    rated = traded["rating_source"] != "none"
    abstention = abstention_summary(trades, master)
    return [
        f"days loaded         : {len(result.day_stats)}",
        f"trade rows          : {len(trades):,} "
        + "("
        + ", ".join(f"{k}: {v:,}" for k, v in sorted(by_segment.items()))
        + ")",
        f"bonds (traded)      : {len(traded):,} of {len(master):,} in bond_master",
        f"rows excluded       : {excluded:,} (every one logged with a reason)",
        f"bond-days, 1-2 trades: {float((bond_day <= 2).mean()):.1%} of {len(bond_day):,}",
        f"rated (any source)  : {float(rated.mean()):.1%} of traded bonds, "
        f"{int(traded['is_rating_imputed'].sum()):,} imputed from issuer peers",
        f"ABSTENTION          : {abstention.headline()}",
    ]


def _cmd_load(args: argparse.Namespace) -> int:
    from yubi_valuation.data import loader

    argv = ["--raw", str(args.raw), "--out", str(args.out)]
    if args.report is not None:
        argv += ["--report", str(args.report)]
    return loader.main(argv)


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        result = load_directory(args.data)
    except DataLoadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    write_outputs(result, args.out)
    print(f"[data] loaded {args.data} -> {args.out}")
    for line in _summary_lines(result):
        print(f"[data]   {line}")
    print(
        f"[run] NOTE: not implemented yet: {PENDING_STAGES}. "
        "No valuations were produced; only the data stage ran."
    )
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

    run = subparsers.add_parser("run", help="run the pipeline on the committed sample")
    run.add_argument("--data", type=Path, default=DEFAULT_SAMPLE)
    run.add_argument("--out", type=Path, default=DEFAULT_RUN_OUT)
    run.set_defaults(handler=_cmd_run)

    for name, summary in NOT_IMPLEMENTED.items():
        subparsers.add_parser(name, help=summary)

    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is not None:
        code: int = handler(args)
        return code
    print(f"yubi_valuation: '{args.command}' is not implemented yet.", file=sys.stderr)
    return 1
