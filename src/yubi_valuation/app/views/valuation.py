"""Valuation Card page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from yubi_valuation.app.bootstrap import DeskContext
from yubi_valuation.app.formatters import (
    abstain_fix,
    fmt_bps,
    fmt_price,
    fmt_rupees_per_100,
    fmt_yield,
    status_colour,
    status_label,
)
from yubi_valuation.engine import (
    EmptyHistoryError,
    EngineError,
    MalformedIsinError,
    UnknownIsinError,
    ValuationStatus,
)


def _range_bar(lo: float | None, mid: float | None, hi: float | None) -> None:
    if lo is None or mid is None or hi is None or hi <= lo:
        st.caption("Interval unavailable.")
        return
    span = hi - lo
    left = (mid - lo) / span
    labels_style = "display:flex;justify-content:space-between;font-size:0.75rem;color:#5b6475;"
    track_style = (
        "height:10px;background:#d8dde6;border-radius:2px;position:relative;margin-top:4px;"
    )
    bar_style = "position:absolute;left:0;right:0;top:3px;height:4px;background:#243447;"
    tick_style = (
        f"position:absolute;left:{100 * left:.2f}%;top:-2px;width:2px;height:14px;"
        "background:#c47b2b;"
    )
    st.markdown(
        f"""
        <div style="margin:0.4rem 0 0.2rem 0;">
          <div style="{labels_style}">
            <span>{lo:.3f}%</span><span>{mid:.3f}%</span><span>{hi:.3f}%</span>
          </div>
          <div style="{track_style}">
            <div style="{bar_style}"></div>
            <div style="{tick_style}"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_valuation_card(ctx: DeskContext) -> None:
    """Search / pick an ISIN and show the desk valuation card."""
    st.markdown('<div class="desk-eyebrow">Valuation card</div>', unsafe_allow_html=True)
    st.title("Single-name valuation")
    st.markdown(
        '<p class="desk-muted">Search by ISIN or pick from the sample book. '
        "Intervals update with the confidence slider. Sample market only — no live NSDL.</p>",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([2, 2, 1.2])
    with c1:
        mode = st.radio(
            "Lookup",
            ["Pick from list", "Search ISIN"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with c2:
        as_of_date = st.date_input(
            "As-of date",
            value=ctx.as_of_default.date(),
            min_value=ctx.trading_days[0].date(),
            max_value=ctx.trading_days[-1].date() + pd.Timedelta(days=3),
            help="Weekends roll back to the previous business day.",
        )
    with c3:
        conf_pct = st.slider("Confidence %", min_value=50, max_value=99, value=90, step=1)

    isin: str | None = None
    if mode == "Pick from list":
        isin = st.selectbox("ISIN", options=["", *ctx.isins], index=0)
        if not isin:
            st.info("Select an ISIN from the sample book to value.")
            return
    else:
        query = st.text_input("ISIN search", placeholder="e.g. INE002A08716").strip().upper()
        if not query:
            st.info("Enter an ISIN to search.")
            return
        isin = query

    confidence = conf_pct / 100.0
    try:
        result = ctx.engine.value(isin, as_of_date, confidence=confidence)
    except MalformedIsinError as exc:
        st.error(f"Invalid ISIN format: {exc}")
        return
    except UnknownIsinError as exc:
        st.error(f"Unknown ISIN: {exc}")
        st.caption(
            "The bond is not in the sample master. "
            "Upload a CSV on Portfolio Batch only for sample ISINs."
        )
        return
    except EmptyHistoryError as exc:
        st.warning(str(exc))
        st.caption("Choose a later as-of date so there is trade history strictly before it.")
        return
    except EngineError as exc:
        st.error(str(exc))
        return

    badge = (
        f'<span class="desk-badge" style="background:{status_colour(result.status)};">'
        f"{status_label(result.status)}</span>"
    )
    st.markdown(
        f'<div class="desk-card"><div class="desk-eyebrow">{result.isin}</div>'
        f"<div style='display:flex;gap:0.75rem;align-items:center;flex-wrap:wrap;'>"
        f"{badge}"
        f"<span class='desk-muted'>as-of {result.as_of_effective}"
        f"{' (rolled from ' + result.as_of + ')' if result.as_of != result.as_of_effective else ''}"
        f" · liquidity {result.liquidity_bucket or '—'} · conf {conf_pct}%</span></div></div>",
        unsafe_allow_html=True,
    )

    if result.warnings:
        for w in result.warnings:
            st.caption(f"Note: {w}")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown('<div class="desk-metric-label">Fair yield</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="desk-metric">{fmt_yield(result.fair_yield_pct)}</div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown('<div class="desk-metric-label">Clean price</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="desk-metric">{fmt_price(result.fair_price_clean)}</div>',
            unsafe_allow_html=True,
        )
        st.caption(fmt_rupees_per_100(result.fair_price_clean))
    with m3:
        st.markdown('<div class="desk-metric-label">Dirty / accrued</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="desk-metric">{fmt_price(result.fair_price_dirty)}</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Accrued {fmt_price(result.accrued)}")
    with m4:
        st.markdown('<div class="desk-metric-label">Interval width</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="desk-metric">{fmt_bps(result.interval_width_bps)}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("**Yield confidence interval**")
    _range_bar(result.yield_interval[0], result.fair_yield_pct, result.yield_interval[1])

    if result.status is ValuationStatus.ABSTAIN:
        st.markdown('<div class="desk-card">', unsafe_allow_html=True)
        st.subheader("Abstained")
        reason = result.reason_code.value if result.reason_code else "UNSPECIFIED"
        st.write(f"**Reason:** `{reason}`")
        st.write(abstain_fix(result))
        st.markdown("</div>", unsafe_allow_html=True)
        return

    if result.explanation is not None:
        st.subheader("Why this price")
        st.write(result.explanation.summary)
        if result.explanation.contributions:
            rows = [
                {
                    "feature": c.feature,
                    "contribution_bps": round(c.contribution_bps, 2),
                    "text": c.text,
                }
                for c in result.explanation.contributions
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        if result.explanation.comparables:
            st.subheader("Comparable bonds")
            comps = pd.DataFrame(
                [
                    {
                        "isin": c.isin,
                        "last_yield_pct": c.last_yield_pct,
                        "days_since": c.days_since_last_trade,
                        "sector": c.sector,
                        "rating_band": c.rating_band,
                        "tenor_bucket": c.tenor_bucket,
                    }
                    for c in result.explanation.comparables
                ]
            )
            st.dataframe(comps, hide_index=True, use_container_width=True)
        else:
            st.caption("No peer prints matched the rating / tenor / sector filters before as-of.")
