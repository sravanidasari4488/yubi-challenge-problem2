"""REAL-DATA snapshot under ``reports/real_data/`` (from full NSDL, not sample)."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from yubi_valuation.data.loader import load_directory, read_bond_master, read_trades, write_outputs
from yubi_valuation.eval.abstention import abstention_summary

DEFAULT_OUT = Path("reports/real_data")
DEFAULT_RAW = Path("data/raw")
DEFAULT_PROCESSED = Path("data/processed")
DEFAULT_SOURCE_REPORT = Path("reports/model_vs_baselines.md")
BENCH_SEED = 42

# NSDL Trade Repository daily reports used for this challenge.
RAW_DATE_START = "2026-10-21"
RAW_DATE_END = "2026-12-04"
RAW_DOWNLOAD_NOTE = (
    "Place NSDL Trade Repository daily `.xls` reports for secondary trades and "
    "primary issuance covering 21 Oct 2026 through 4 Dec 2026 into `data/raw/` "
    "(git-ignored). Obtain the files from the NSDL Trade Repository portal used "
    "by the challenge organisers; the repo does not ship them."
)


@dataclass(frozen=True)
class RealDataMeta:
    """Provenance stamped beside every real-data artefact."""

    generated_at_utc: str
    git_sha: str
    seed: int
    n_raw_files: int
    n_bonds: int
    n_trade_rows: int
    trade_date_min: str
    trade_date_max: str
    source_report: str
    note: str


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _count_raw_files(raw: Path) -> int:
    if not raw.is_dir():
        return 0
    return sum(1 for p in raw.iterdir() if p.is_file() and not p.name.startswith("."))


def _parse_table_after(text: str, heading: str) -> pd.DataFrame:
    """Parse the first markdown table that follows ``heading``."""
    idx = text.find(heading)
    if idx < 0:
        raise ValueError(f"heading not found: {heading!r}")
    chunk = text[idx:]
    lines = chunk.splitlines()
    table_lines: list[str] = []
    started = False
    for line in lines:
        if line.startswith("|"):
            started = True
            table_lines.append(line)
            continue
        if started:
            break
    if len(table_lines) < 3:
        raise ValueError(f"no markdown table under {heading!r}")
    header = [c.strip() for c in table_lines[0].strip("|").split("|")]
    rows = []
    for line in table_lines[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != len(header):
            continue
        rows.append(dict(zip(header, cells, strict=True)))
    return pd.DataFrame(rows)


def _extract_bootstrap_after(text: str, marker: str) -> pd.DataFrame:
    """Table immediately after a paired-bootstrap prose marker."""
    idx = text.find(marker)
    if idx < 0:
        return pd.DataFrame()
    lines = text[idx:].splitlines()
    table_lines: list[str] = []
    started = False
    for line in lines:
        if line.startswith("|"):
            started = True
            table_lines.append(line)
            continue
        if started:
            break
    if len(table_lines) < 3:
        return pd.DataFrame()
    header = [c.strip() for c in table_lines[0].strip("|").split("|")]
    rows = []
    for line in table_lines[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != len(header):
            continue
        rows.append(dict(zip(header, cells, strict=True)))
    return pd.DataFrame(rows)


def _cold_start_coverage_verdict(text: str) -> str:
    """Pull the cold-start under-coverage paragraph from the coverage check section."""
    marker = "### Coverage check at 90%"
    idx = text.find(marker)
    if idx < 0:
        return ""
    chunk = text[idx:]
    lines = []
    for line in chunk.splitlines()[1:]:
        if line.startswith("## "):
            break
        lines.append(line)
    return "\n".join(lines).strip()


def extract_metrics_from_model_report(report: Path) -> dict[str, object]:
    """Machine-readable subset of the committed real-data model report."""
    text = report.read_text(encoding="utf-8")
    # STALE block ends at COLD-START; accuracy tables live under section 2.
    after_point = text.split("## 2. Point estimate vs B1 / B2 / B3 (TEST)", 1)
    body = after_point[1] if len(after_point) > 1 else text
    parts = body.split("### COLD-START")
    stale_block = parts[0]
    cold_block = parts[1] if len(parts) > 1 else ""
    stale_tbl = _parse_table_after(stale_block, "#### All supported (`all_supported`)")
    cold_tbl = (
        _parse_table_after(cold_block, "#### All supported (`all_supported`)")
        if cold_block
        else pd.DataFrame()
    )
    cal_stale = _parse_table_after(text, "### STALE — coverage by nominal level (`all_supported`)")
    cal_cold = _parse_table_after(
        text, "### COLD-START — coverage by nominal level (`all_supported`)"
    )
    boot_pre = _extract_bootstrap_after(
        text, "Paired bootstrap, pre-test origins:"
    )
    boot_test = _extract_bootstrap_after(text, "Paired bootstrap, TEST:")
    return {
        "stale_all_supported": stale_tbl.to_dict(orient="records"),
        "cold_start_all_supported": cold_tbl.to_dict(orient="records"),
        "stale_calibration_curve": cal_stale.to_dict(orient="records"),
        "cold_start_calibration_curve": cal_cold.to_dict(orient="records"),
        "paired_bootstrap_pretest": boot_pre.to_dict(orient="records"),
        "paired_bootstrap_test": boot_test.to_dict(orient="records"),
        "cold_start_coverage_verdict": _cold_start_coverage_verdict(text),
    }


def render_real_data_summary(meta: RealDataMeta, metrics: dict[str, object]) -> str:
    """Markdown for ``reports/real_data/summary.md``."""
    lines = [
        "# REAL-DATA RESULTS",
        "",
        "Generated by `make real-data` / `python -m yubi_valuation real-data`. "
        "Numbers come from the full NSDL extract (not `data/sample`). "
        "Do not mix these with SYNTHETIC benchmark tables.",
        "",
        "## Provenance",
        "",
        f"- generated_at_utc: `{meta.generated_at_utc}`",
        f"- git_sha: `{meta.git_sha}`",
        f"- seed: `{meta.seed}`",
        f"- n_raw_files: `{meta.n_raw_files}`",
        f"- n_bonds: `{meta.n_bonds:,}`",
        f"- n_trade_rows: `{meta.n_trade_rows:,}`",
        f"- trade_dates: `{meta.trade_date_min}` → `{meta.trade_date_max}`",
        f"- source_report: `{meta.source_report}`",
        f"- note: {meta.note}",
        "",
        "## How to obtain the raw files",
        "",
        RAW_DOWNLOAD_NOTE,
        "",
        f"Challenge window used here: **{RAW_DATE_START}** to **{RAW_DATE_END}**.",
        "",
        "## Abstention",
        "",
    ]
    abs_m = metrics.get("abstention") or {}
    if isinstance(abs_m, dict) and abs_m.get("headline"):
        lines.append(f"**{abs_m['headline']}.**")
    else:
        lines.append("_Abstention headline unavailable in source report._")
    lines += ["", "## STALE — all supported (TEST)", ""]
    stale = metrics.get("stale_all_supported") or []
    if isinstance(stale, list) and stale:
        headers = list(stale[0].keys())
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in stale:
            lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
    lines += ["", "## COLD-START — all supported (TEST)", ""]
    cold = metrics.get("cold_start_all_supported") or []
    if isinstance(cold, list) and cold:
        headers = list(cold[0].keys())
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in cold:
            lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
    lines += ["", "## STALE calibration curve (static Mondrian)", ""]
    cal = metrics.get("stale_calibration_curve") or []
    if isinstance(cal, list) and cal:
        headers = list(cal[0].keys())
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in cal:
            lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")

    def _emit_table(title: str, key: str) -> None:
        lines.append("")
        lines.append(f"## {title}")
        lines.append("")
        rows = metrics.get(key) or []
        if isinstance(rows, list) and rows:
            headers = list(rows[0].keys())
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for row in rows:
                lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
        else:
            lines.append("_Not available in source report._")

    _emit_table(
        "Paired bootstrap — pre-test origins (MAE model − B1)",
        "paired_bootstrap_pretest",
    )
    _emit_table(
        "Paired bootstrap — TEST (MAE model − B1)",
        "paired_bootstrap_test",
    )
    _emit_table(
        "COLD-START calibration curve (static Mondrian)",
        "cold_start_calibration_curve",
    )

    lines += ["", "## Cold-start coverage verdict", ""]
    verdict = metrics.get("cold_start_coverage_verdict") or ""
    if isinstance(verdict, str) and verdict.strip():
        # The cause below was never tested; label it as a hypothesis.
        lines.append(
            verdict.strip().replace(
                "Likely cause:", "Likely cause (untested hypothesis, not verified):"
            )
        )
    else:
        lines.append("_Not available in source report._")
    lines.append("")
    return "\n".join(lines)


def run_real_data(
    *,
    raw: Path = DEFAULT_RAW,
    processed: Path = DEFAULT_PROCESSED,
    out_dir: Path = DEFAULT_OUT,
    source_report: Path = DEFAULT_SOURCE_REPORT,
    seed: int = BENCH_SEED,
    reload: bool = False,
) -> Path:
    """Write ``reports/real_data/{meta.json,metrics.json,summary.md}``.

    Requires ``data/raw``. Uses processed tables (loads from raw if missing or
    ``reload``). Metrics are copied from the committed full-data model report so
    ``make bench`` never recomputes them from the sample.
    """
    raw = Path(raw)
    if not raw.is_dir() or _count_raw_files(raw) == 0:
        raise FileNotFoundError(
            f"{raw} is missing or empty. {RAW_DOWNLOAD_NOTE} "
            f"Expected dates {RAW_DATE_START} to {RAW_DATE_END}."
        )
    processed = Path(processed)
    need_load = reload or not (processed / "trades.csv").is_file()
    if need_load:
        print(f"[real-data] loading {raw} -> {processed}", flush=True)
        result = load_directory(raw)
        write_outputs(result, processed)

    trades = read_trades(processed / "trades.csv")
    master = read_bond_master(processed / "bond_master.csv")
    abstention = abstention_summary(trades, master)
    n_files = _count_raw_files(raw)
    source_report = Path(source_report)
    if not source_report.is_file():
        raise FileNotFoundError(
            f"{source_report} not found. Run "
            "`python -m yubi_valuation.eval.model_report` on the full processed "
            "NSDL extract first, then re-run real-data."
        )
    metrics = extract_metrics_from_model_report(source_report)
    # Prefer live abstention from processed tables when present.
    metrics["abstention"] = {
        "share_bonds_pct": round(100.0 * abstention.bond_share, 1),
        "abstained_bonds": int(abstention.bonds_abstained),
        "total_bonds": int(abstention.bonds_total),
        "headline": abstention.headline(),
    }
    meta = RealDataMeta(
        generated_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_sha=_git_sha(),
        seed=seed,
        n_raw_files=n_files,
        n_bonds=int(abstention.bonds_total),
        n_trade_rows=len(trades),
        trade_date_min=str(pd.to_datetime(trades["trade_date"]).min().date()),
        trade_date_max=str(pd.to_datetime(trades["trade_date"]).max().date()),
        source_report=str(source_report).replace("\\", "/"),
        note=(
            "Accuracy and calibration tables are copied from the full-data "
            "model report; abstention and sizes are measured on processed NSDL tables."
        ),
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(asdict(meta), indent=2) + "\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    summary = render_real_data_summary(meta, metrics)
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(f"[real-data] wrote {out_dir / 'summary.md'} (n_raw_files={n_files})", flush=True)
    return out_dir / "summary.md"


def load_committed_real_data(out_dir: Path = DEFAULT_OUT) -> tuple[RealDataMeta, dict[str, object]]:
    """Read committed real-data artefacts for embedding in benchmarks.md."""
    out_dir = Path(out_dir)
    meta_raw = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    meta = RealDataMeta(**meta_raw)
    return meta, metrics
