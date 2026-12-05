"""Portfolio Batch page."""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from yubi_valuation.app.bootstrap import DeskContext
from yubi_valuation.app.formatters import status_label
from yubi_valuation.engine import EngineError, ValuationStatus


def _read_isin_column(raw: bytes, filename: str) -> tuple[pd.DataFrame | None, str | None]:
    try:
        if filename.lower().endswith(".csv"):
            frame = pd.read_csv(io.BytesIO(raw))
        else:
            return None, "Upload a .csv file."
    except Exception as exc:  # noqa: BLE001 — surface parse errors to the desk
        return None, f"Could not parse CSV: {exc}"
    if frame.empty:
        return None, "CSV is empty."
    cols = {c.lower().strip(): c for c in frame.columns}
    key = None
    for candidate in ("isin", "isins", "bond", "id"):
        if candidate in cols:
            key = cols[candidate]
            break
    if key is None:
        # Single-column file without header: treat first column as ISIN.
        if frame.shape[1] == 1:
            key = frame.columns[0]
        else:
            return None, "CSV needs an `isin` column (or a single column of ISINs)."
    out = pd.DataFrame({"isin": frame[key].astype(str).str.strip().str.upper()})
    out["row"] = range(1, len(out) + 1)
    return out, None


def render_portfolio_batch(ctx: DeskContext) -> None:
    """Upload ISINs, value them, download results + row-level errors."""
    st.markdown('<div class="desk-eyebrow">Portfolio batch</div>', unsafe_allow_html=True)
    st.title("Batch valuation")
    st.markdown(
        '<p class="desk-muted">Upload a CSV of ISINs from the sample book. '
        "Bad rows are reported; they do not crash the run.</p>",
        unsafe_allow_html=True,
    )

    as_of = st.date_input("As-of date", value=ctx.as_of_default.date(), key="batch_asof")
    conf = st.slider("Confidence %", 50, 99, 90, key="batch_conf") / 100.0
    upload = st.file_uploader("CSV of ISINs", type=["csv"])

    example = pd.DataFrame({"isin": list(ctx.isins[:5])})
    st.download_button(
        "Download example CSV",
        data=example.to_csv(index=False).encode("utf-8"),
        file_name="example_isins.csv",
        mime="text/csv",
    )

    if upload is None:
        st.info("Upload a CSV to start.")
        return

    parsed, err = _read_isin_column(upload.getvalue(), upload.name)
    if err or parsed is None:
        st.error(err or "Could not read CSV.")
        return

    rows: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    progress = st.progress(0.0, text="Valuing…")
    n = len(parsed)
    for i, rec in enumerate(parsed.itertuples(index=False), start=1):
        isin = str(rec.isin)
        row_no = int(rec.row)
        if not isin or isin in {"NAN", "NONE", ""}:
            errors.append({"row": row_no, "isin": isin, "error": "empty ISIN"})
            progress.progress(i / n)
            continue
        try:
            result = ctx.engine.value(isin, as_of, confidence=conf)
        except EngineError as exc:
            errors.append({"row": row_no, "isin": isin, "error": str(exc)})
            progress.progress(i / n)
            continue
        rows.append(
            {
                "row": row_no,
                "isin": result.isin,
                "status": status_label(result.status),
                "reason_code": None if result.reason_code is None else result.reason_code.value,
                "fair_yield_pct": result.fair_yield_pct,
                "fair_price_clean": result.fair_price_clean,
                "yield_lo": result.yield_interval[0],
                "yield_hi": result.yield_interval[1],
                "width_bps": result.interval_width_bps,
                "liquidity_bucket": result.liquidity_bucket,
                "as_of_effective": result.as_of_effective,
            }
        )
        progress.progress(i / n)
    progress.empty()

    out = pd.DataFrame(rows)
    err_df = pd.DataFrame(errors)
    n_ok = int((out["status"] == "OK").sum()) if not out.empty else 0
    n_low = int((out["status"] == "LOW CONFIDENCE").sum()) if not out.empty else 0
    n_abs = int((out["status"] == "ABSTAIN").sum()) if not out.empty else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Valued", len(out))
    c2.metric("OK", n_ok)
    c3.metric("Low confidence", n_low)
    c4.metric("Abstained / errors", n_abs + len(err_df))

    if not out.empty:
        st.subheader("Valuations")
        st.dataframe(out, hide_index=True, use_container_width=True)
        st.download_button(
            "Download valuations CSV",
            data=out.to_csv(index=False).encode("utf-8"),
            file_name="valuations.csv",
            mime="text/csv",
        )
    if not err_df.empty:
        st.subheader("Row-level errors")
        st.dataframe(err_df, hide_index=True, use_container_width=True)
        st.download_button(
            "Download error report",
            data=err_df.to_csv(index=False).encode("utf-8"),
            file_name="valuation_errors.csv",
            mime="text/csv",
        )
