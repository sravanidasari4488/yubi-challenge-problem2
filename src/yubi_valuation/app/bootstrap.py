"""Sample-only engine bootstrap for the Streamlit desk (no NSDL network)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from yubi_valuation.data.loader import load_directory, write_outputs
from yubi_valuation.engine import ValuationEngine
from yubi_valuation.pricing.holidays import HolidayCalendar

REPO_ROOT = Path(__file__).resolve().parents[3]
SAMPLE_DIR = REPO_ROOT / "data" / "sample"
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "sample_app"


@dataclass(frozen=True)
class DeskContext:
    """Cached market + fitted engine for the desk UI."""

    engine: ValuationEngine
    trades: pd.DataFrame
    master: pd.DataFrame
    as_of_default: pd.Timestamp
    isins: tuple[str, ...]
    trading_days: tuple[pd.Timestamp, ...]


def _ensure_processed(sample: Path, processed: Path) -> None:
    processed.mkdir(parents=True, exist_ok=True)
    trades_path = processed / "trades.csv"
    master_path = processed / "bond_master.csv"
    if trades_path.is_file() and master_path.is_file():
        return
    result = load_directory(sample)
    write_outputs(result, processed)


def load_desk_context(
    *,
    sample: Path | None = None,
    processed: Path | None = None,
    n_test: int = 1,
    n_calibration: int = 1,
) -> DeskContext:
    """Load ``data/sample``, fit STALE model with design defaults, return desk context."""
    sample = Path(sample) if sample is not None else SAMPLE_DIR
    processed = Path(processed) if processed is not None else PROCESSED_DIR
    if not sample.is_dir():
        raise FileNotFoundError(
            f"Sample data not found at {sample}. The deployed app ships data/sample/ only."
        )
    _ensure_processed(sample, processed)
    engine = ValuationEngine.from_processed(
        processed,
        n_test=n_test,
        n_calibration=n_calibration,
        use_design_search=False,
        calendar=HolidayCalendar.weekends_only(),
    )
    trades = engine.trades
    master = engine.master
    days = tuple(sorted(pd.to_datetime(trades["trade_date"]).drop_duplicates()))
    if len(days) < 2:
        raise ValueError("sample needs at least two trading days")
    as_of = pd.Timestamp(days[-1]).normalize()
    supported = master.loc[master["is_supported"].astype(bool), "isin"].astype(str)
    past = set(trades.loc[pd.to_datetime(trades["trade_date"]) < as_of, "isin"].astype(str))
    isins = tuple(sorted(i for i in supported if i in past)) or tuple(sorted(supported.tolist()))
    return DeskContext(
        engine=engine,
        trades=trades,
        master=master,
        as_of_default=as_of,
        isins=isins,
        trading_days=days,
    )
