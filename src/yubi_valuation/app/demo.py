"""End-to-end demo used by ``make run`` / ``python -m yubi_valuation run``.

Loads ``data/sample/``, fits the STALE-regime model with design defaults (no
network, no design search), values a small batch, and prints a results summary.
Designed to finish well under three minutes on a laptop.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from yubi_valuation.data.errors import DataLoadError
from yubi_valuation.data.loader import LoadResult, load_directory, write_outputs
from yubi_valuation.engine import ValuationEngine, ValuationStatus
from yubi_valuation.eval.abstention import abstention_summary
from yubi_valuation.pricing.holidays import HolidayCalendar

DEFAULT_SAMPLE = Path("data/sample")
DEFAULT_OUT = Path("data/processed/sample")
DEMO_BATCH_SIZE = 25
DEMO_SEED = 42


@dataclass(frozen=True)
class DemoSummary:
    """Measured timings and headline counts for the demo run."""

    load_seconds: float
    fit_seconds: float
    value_seconds: float
    total_seconds: float
    n_trade_rows: int
    n_bonds: int
    n_days: int
    n_batch: int
    n_ok: int
    n_low: int
    n_abstain: int
    as_of: str


def _summary_lines(result: LoadResult) -> list[str]:
    trades, master = result.trades, result.bond_master
    by_segment = trades.groupby("segment").size().to_dict()
    bond_day = trades.groupby(["isin", "trade_date"])["num_trades"].sum()
    excluded = int(result.log.to_frame().query("kind == 'excluded'")["count"].sum())
    traded = master[master["isin"].isin(set(trades["isin"]))]
    rated = traded["rating_source"] != "none"
    abstention = abstention_summary(trades, master)
    return [
        f"days loaded          : {len(result.day_stats)}",
        f"trade rows           : {len(trades):,} "
        + "("
        + ", ".join(f"{k}: {v:,}" for k, v in sorted(by_segment.items()))
        + ")",
        f"bonds (traded)       : {len(traded):,} of {len(master):,} in bond_master",
        f"rows excluded        : {excluded:,}",
        f"bond-days, 1-2 trades: {float((bond_day <= 2).mean()):.1%} of {len(bond_day):,}",
        f"rated (any source)   : {float(rated.mean()):.1%} of traded bonds",
        f"ABSTENTION           : {abstention.headline()}",
    ]


def _pick_as_of(trades: pd.DataFrame) -> pd.Timestamp:
    """Last sample trading day (always has strictly-earlier history when n_days > 1)."""
    days = sorted(pd.to_datetime(trades["trade_date"]).drop_duplicates())
    if len(days) < 2:
        raise ValueError("sample needs at least two trading days for a demo valuation")
    return pd.Timestamp(days[-1]).normalize()


def _pick_isins(master: pd.DataFrame, trades: pd.DataFrame, *, n: int) -> list[str]:
    """Supported ISINs that traded before the last day, deterministic order."""
    as_of = _pick_as_of(trades)
    past = trades[pd.to_datetime(trades["trade_date"]) < as_of]
    seen = set(past["isin"].astype(str))
    supported = master.loc[master["is_supported"].astype(bool), "isin"].astype(str)
    candidates = sorted(i for i in supported if i in seen)
    if not candidates:
        candidates = sorted(supported.tolist())
    return candidates[:n]


def run_demo(
    *,
    data: Path = DEFAULT_SAMPLE,
    out: Path = DEFAULT_OUT,
    batch_size: int = DEMO_BATCH_SIZE,
    n_test: int = 1,
    n_calibration: int = 1,
) -> DemoSummary:
    """Load → fit → value_batch → print summary. Returns timings for the README clock."""
    logging.getLogger("yubi_valuation.uncertainty.mondrian").setLevel(logging.ERROR)
    t_all = time.perf_counter()

    t0 = time.perf_counter()
    try:
        result = load_directory(data)
    except DataLoadError:
        raise
    write_outputs(result, out)
    load_seconds = time.perf_counter() - t0
    print(f"[run] loaded {data} -> {out} ({load_seconds:.2f}s)", flush=True)
    for line in _summary_lines(result):
        print(f"[run]   {line}", flush=True)

    t0 = time.perf_counter()
    print("[run] fitting STALE model (design_defaults, no design search)...", flush=True)
    engine = ValuationEngine.from_processed(
        out,
        n_test=n_test,
        n_calibration=n_calibration,
        use_design_search=False,
        calendar=HolidayCalendar.weekends_only(),
    )
    fit_seconds = time.perf_counter() - t0
    print(f"[run] fit done in {fit_seconds:.2f}s", flush=True)

    as_of = _pick_as_of(result.trades)
    isins = _pick_isins(result.bond_master, result.trades, n=batch_size)
    t0 = time.perf_counter()
    print(f"[run] valuing {len(isins)} bonds as_of={as_of.date().isoformat()}...", flush=True)
    valued = engine.value_batch(isins, as_of)
    value_seconds = time.perf_counter() - t0

    n_ok = sum(1 for r in valued if r.status is ValuationStatus.OK)
    n_low = sum(1 for r in valued if r.status is ValuationStatus.LOW_CONFIDENCE)
    n_abs = sum(1 for r in valued if r.status is ValuationStatus.ABSTAIN)
    total = time.perf_counter() - t_all

    print("[run] --- results summary ---", flush=True)
    print(f"[run]   as_of              : {as_of.date().isoformat()}", flush=True)
    print(f"[run]   batch size         : {len(valued)}", flush=True)
    print(f"[run]   OK / LOW / ABSTAIN : {n_ok} / {n_low} / {n_abs}", flush=True)
    shown = 0
    for r in valued:
        if r.status is ValuationStatus.ABSTAIN:
            continue
        y = r.fair_yield_pct
        lo, hi = r.yield_interval
        width = r.interval_width_bps
        print(
            f"[run]   {r.isin}  y={y:.3f}%  "
            f"[{lo:.3f}, {hi:.3f}]  width={width:.1f}bps  "
            f"status={r.status.value}  liq={r.liquidity_bucket}",
            flush=True,
        )
        shown += 1
        if shown >= 8:
            break
    if shown == 0:
        for r in valued[:5]:
            print(
                f"[run]   {r.isin}  status={r.status.value}  reason={r.reason_code}",
                flush=True,
            )
    print(
        f"[run] timing: load={load_seconds:.2f}s fit={fit_seconds:.2f}s "
        f"value={value_seconds:.2f}s total={total:.2f}s",
        flush=True,
    )
    return DemoSummary(
        load_seconds=load_seconds,
        fit_seconds=fit_seconds,
        value_seconds=value_seconds,
        total_seconds=total,
        n_trade_rows=len(result.trades),
        n_bonds=int(result.bond_master["isin"].nunique()),
        n_days=len(result.day_stats),
        n_batch=len(valued),
        n_ok=n_ok,
        n_low=n_low,
        n_abstain=n_abs,
        as_of=as_of.date().isoformat(),
    )
