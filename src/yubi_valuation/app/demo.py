"""End-to-end demo used by ``make run`` / ``python -m yubi_valuation run``.

Loads ``data/sample/``, fits the STALE-regime model with design defaults (no
network, no design search), values a stratified batch, prints per-bond status /
reason, then a held-out coverage smoke line on the last sample day.
Designed to finish well under three minutes on a laptop.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from yubi_valuation.data.errors import DataLoadError
from yubi_valuation.data.loader import LoadResult, load_directory, write_outputs
from yubi_valuation.engine import ValuationEngine, ValuationResult, ValuationStatus
from yubi_valuation.engine.policy import decide_status
from yubi_valuation.engine.types import ReasonCode
from yubi_valuation.eval.abstention import abstention_summary
from yubi_valuation.eval.metrics import liquidity_bucket
from yubi_valuation.eval.model_fit import predict_yields, prepare_otc_panel
from yubi_valuation.features.panel import build_panel
from yubi_valuation.pricing.holidays import HolidayCalendar
from yubi_valuation.uncertainty.diagnostics import empirical_coverage
from yubi_valuation.uncertainty.mondrian import mondrian_key, predict_mondrian

DEFAULT_SAMPLE = Path("data/sample")
DEFAULT_OUT = Path("data/processed/sample")
DEMO_BATCH_SIZE = 12
DEMO_SEED = 42
# Calendar days after the first sample print so a bond that only traded that day
# is at least 10 days stale on the demo as-of (VERY_STALE threshold).
_STALE_AGE_DAYS = 10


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
    held_out_n: int
    held_out_coverage: float | None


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


def _sample_days(trades: pd.DataFrame) -> list[pd.Timestamp]:
    days = sorted(pd.to_datetime(trades["trade_date"]).drop_duplicates())
    if len(days) < 2:
        raise ValueError("sample needs at least two trading days for a demo valuation")
    return [pd.Timestamp(d).normalize() for d in days]


def _demo_as_of(trades: pd.DataFrame) -> pd.Timestamp:
    """As-of that makes first-day-only prints 10+ calendar days stale."""
    first = _sample_days(trades)[0]
    return (first + pd.Timedelta(days=_STALE_AGE_DAYS)).normalize()


def _is_rated(master: pd.DataFrame, isin: str) -> bool:
    row = master.set_index("isin").loc[isin]
    return str(row.get("rating_source", "none")) != "none"


def _classify_candidates(
    engine: ValuationEngine,
    master: pd.DataFrame,
    trades: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """Feature + interval screen used only to pick a stratified shortlist."""
    supported = master.loc[master["is_supported"].astype(bool), "isin"].astype(str)
    unsupported = master.loc[~master["is_supported"].astype(bool), "isin"].astype(str)
    past = set(trades.loc[pd.to_datetime(trades["trade_date"]) < as_of, "isin"].astype(str))
    traded = sorted(i for i in supported if i in past)
    cold = sorted(i for i in supported if i not in past)
    # Cap the screen so the demo stays fast; unsupported / cold are fully included up to a cap.
    pool = traded + cold[:80] + sorted(unsupported.tolist())[:40]
    feats = engine._feature_frame(pool, as_of)
    y_hat, sigma = predict_yields(engine.fitted, feats)
    lo, hi = engine._intervals(feats, y_hat, sigma, alpha=0.10)
    rows: list[dict[str, object]] = []
    master_ix = master.set_index("isin")
    for i, isin in enumerate(pool):
        info = master_ix.loc[isin]
        row = feats.iloc[i]
        unsupported_flag = not bool(info.get("is_supported", True))
        mat = pd.Timestamp(info["maturity_date"])
        days_to_mat_years = (mat - as_of).days / 365.0
        peer_count = float(row.get("peer_count_5d", 0.0))
        never = bool(int(row.get("never_traded", 1)))
        raw_since = float(row.get("days_since_last_trade", np.nan))
        days_since = None if never or not np.isfinite(raw_since) else raw_since
        y_lo, y_hi = float(lo[i]), float(hi[i])
        width = (
            float((y_hi - y_lo) * 100.0)
            if np.isfinite(y_lo) and np.isfinite(y_hi)
            else None
        )
        status, reason, _ = decide_status(
            unsupported=unsupported_flag,
            unsupported_reason=str(info.get("unsupported_reason") or ""),
            peer_count=peer_count,
            days_to_maturity=days_to_mat_years,
            days_since_last_trade=days_since,
            never_traded=never,
            width_bps=width,
            policy=engine.policy,
        )
        rows.append(
            {
                "isin": isin,
                "status": status,
                "reason": reason,
                "liquidity_bucket": str(row.get("liquidity_bucket", "unknown")),
                "rated": _is_rated(master, isin),
                "never_traded": never,
                "days_since": days_since,
                "cold_start": never,
            }
        )
    return pd.DataFrame(rows)


def _take_first(
    frame: pd.DataFrame,
    mask: pd.Series,
    *,
    used: set[str],
) -> str | None:
    hits = frame.loc[mask & ~frame["isin"].isin(used), "isin"].astype(str)
    if hits.empty:
        return None
    return str(hits.iloc[0])


def _pick_stratified_isins(
    engine: ValuationEngine,
    master: pd.DataFrame,
    trades: pd.DataFrame,
    as_of: pd.Timestamp,
    *,
    n: int,
) -> list[tuple[str, str]]:
    """Return ``(isin, role)`` pairs for a deliberately mixed demo batch."""
    screen = _classify_candidates(engine, master, trades, as_of)
    used: set[str] = set()
    picked: list[tuple[str, str]] = []

    def add(role: str, mask: pd.Series, *, once: bool = True) -> None:
        if len(picked) >= n:
            return
        if once and any(existing == role for _, existing in picked):
            return
        isin = _take_first(screen, mask, used=used)
        if isin is None:
            return
        used.add(isin)
        picked.append((isin, role))

    # Liquidity × rating (prefer non-abstain where possible).
    for liq in ("high", "mid", "low"):
        for rated, tag in ((True, "rated"), (False, "unrated")):
            add(
                f"{liq}_{tag}",
                (screen["liquidity_bucket"] == liq)
                & (screen["rated"] == rated)
                & (screen["status"] != ValuationStatus.ABSTAIN),
            )

    add(
        "cold_start",
        screen["cold_start"].astype(bool)
        & screen["status"].isin([ValuationStatus.OK, ValuationStatus.LOW_CONFIDENCE]),
    )
    if not any(role == "cold_start" for _, role in picked):
        add("cold_start", screen["cold_start"].astype(bool))

    stale_base = (screen["days_since"].fillna(0) >= _STALE_AGE_DAYS) & ~screen[
        "cold_start"
    ].astype(bool)
    add("stale_10d", stale_base & (screen["reason"] == ReasonCode.VERY_STALE))
    add("stale_10d", stale_base & (screen["status"] != ValuationStatus.ABSTAIN))

    for code in (
        ReasonCode.UNSUPPORTED_INSTRUMENT,
        ReasonCode.INSUFFICIENT_PEERS,
        ReasonCode.INTERVAL_TOO_WIDE,
    ):
        add(
            f"abstain_{code.value}",
            (screen["status"] == ValuationStatus.ABSTAIN) & (screen["reason"] == code),
        )

    # Fill remaining slots with unused OK / LOW rows, then anything left.
    add("fill_ok", screen["status"] == ValuationStatus.OK)
    while len(picked) < n:
        isin = _take_first(screen, pd.Series(True, index=screen.index), used=used)
        if isin is None:
            break
        used.add(isin)
        picked.append((isin, "fill"))
    return picked[:n]


def _held_out_smoke(
    engine: ValuationEngine,
    trades: pd.DataFrame,
    master: pd.DataFrame,
    *,
    n_test: int,
    n_calibration: int,
) -> tuple[int, float | None, str]:
    """Coverage on the last sample day (TEST), model fit on earlier days only."""
    panel = build_panel(trades, master)
    frame, _split = prepare_otc_panel(panel, n_test=n_test, n_calibration=n_calibration)
    test = frame[
        (frame["fold"] == "test")
        & (frame["segment"] == "otc")
        & frame["target_yield_pct"].notna()
    ].copy()
    if test.empty:
        return 0, None, "no TEST rows"
    if "liquidity_bucket" not in test.columns:
        test["liquidity_bucket"] = liquidity_bucket(test["liquidity_score"])
    y_hat, sigma = predict_yields(engine.fitted, test)
    keys = mondrian_key(test["liquidity_bucket"], test["rating_band"], test["segment"])
    interval, _ = predict_mondrian(
        engine.fitted.conformal, y_hat, sigma, keys, alpha=engine.fitted.alpha
    )
    y_true = test["target_yield_pct"].astype(float)
    n = int(np.isfinite(y_true.to_numpy()).sum())
    cov = empirical_coverage(y_true, interval.lower, interval.upper)
    last_day = pd.to_datetime(test["valuation_date"]).max().date().isoformat()
    return n, cov, last_day


def _print_batch_row(result: ValuationResult, role: str) -> None:
    reason = result.reason_code.value if result.reason_code is not None else "-"
    liq = result.liquidity_bucket or "-"
    y = result.fair_yield_pct
    if y is None:
        print(
            f"[run]   {result.isin}  role={role}  status={result.status.value}  "
            f"reason={reason}  liq={liq}",
            flush=True,
        )
        return
    lo, hi = result.yield_interval
    width = result.interval_width_bps
    lo_s = f"{lo:.3f}" if lo is not None else "-"
    hi_s = f"{hi:.3f}" if hi is not None else "-"
    width_s = f"{width:.1f}" if width is not None else "-"
    print(
        f"[run]   {result.isin}  role={role}  y={y:.3f}%  [{lo_s}, {hi_s}]  "
        f"width={width_s}bps  status={result.status.value}  reason={reason}  "
        f"liq={liq}",
        flush=True,
    )


def run_demo(
    *,
    data: Path = DEFAULT_SAMPLE,
    out: Path = DEFAULT_OUT,
    batch_size: int = DEMO_BATCH_SIZE,
    n_test: int = 1,
    n_calibration: int = 1,
) -> DemoSummary:
    """Load → fit → stratified value_batch → coverage smoke → print summary."""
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

    as_of = _demo_as_of(result.trades)
    t0 = time.perf_counter()
    print(
        f"[run] selecting stratified batch (as_of={as_of.date().isoformat()})...",
        flush=True,
    )
    picked = _pick_stratified_isins(
        engine, result.bond_master, result.trades, as_of, n=batch_size
    )
    isins = [isin for isin, _ in picked]
    role_by = {isin: role for isin, role in picked}
    print(f"[run] valuing {len(isins)} bonds...", flush=True)
    valued = engine.value_batch(isins, as_of)
    value_seconds = time.perf_counter() - t0

    n_ok = sum(1 for r in valued if r.status is ValuationStatus.OK)
    n_low = sum(1 for r in valued if r.status is ValuationStatus.LOW_CONFIDENCE)
    n_abs = sum(1 for r in valued if r.status is ValuationStatus.ABSTAIN)

    print("[run] --- results summary ---", flush=True)
    print(f"[run]   as_of              : {as_of.date().isoformat()}", flush=True)
    print(f"[run]   batch size         : {len(valued)}", flush=True)
    print(f"[run]   OK / LOW / ABSTAIN : {n_ok} / {n_low} / {n_abs}", flush=True)
    print("[run]   stratified batch (status + reason):", flush=True)
    for r in valued:
        _print_batch_row(r, role_by.get(r.isin, "—"))

    held_n, held_cov, held_day = _held_out_smoke(
        engine,
        result.trades,
        result.bond_master,
        n_test=n_test,
        n_calibration=n_calibration,
    )
    n_days = len(result.day_stats)
    if held_cov is None:
        print(
            f"[run]   held-out coverage  : unavailable (n={held_n}) on {held_day}; "
            f"{n_days}-day sample smoke test only — not evidence.",
            flush=True,
        )
    else:
        print(
            f"[run]   held-out coverage  : {held_cov:.3f} on last sample day {held_day} "
            f"(n={held_n}; model fit on earlier days only). "
            f"{n_days}-day sample - smoke test, not evidence.",
            flush=True,
        )

    total = time.perf_counter() - t_all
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
        n_days=n_days,
        n_batch=len(valued),
        n_ok=n_ok,
        n_low=n_low,
        n_abstain=n_abs,
        as_of=as_of.date().isoformat(),
        held_out_n=held_n,
        held_out_coverage=held_cov,
    )
