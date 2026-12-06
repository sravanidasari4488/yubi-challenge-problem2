"""Scenario Lab — rate shock / downgrade what-if on a sample bond."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from yubi_valuation.app.bootstrap import DeskContext
from yubi_valuation.app.formatters import fmt_bps, fmt_price, fmt_yield, status_label
from yubi_valuation.engine import EngineError, ValuationStatus
from yubi_valuation.pricing import Bond, price_from_yield


def _price_at(
    ctx: DeskContext,
    isin: str,
    as_of: pd.Timestamp,
    yield_pct: float,
    coupon_frequency: int = 1,
) -> float | None:
    try:
        row = ctx.master.set_index("isin").loc[isin]
        mat = pd.Timestamp(row["maturity_date"]).date()
        settle = as_of.date()
        if mat <= settle:
            return None
        coupon = float(row["coupon_pct"]) / 100.0
        bond = Bond(maturity=mat, coupon=coupon, frequency=max(int(coupon_frequency), 1))
        return float(price_from_yield(bond, yield_pct / 100.0, settle, clean=True))
    except Exception:
        return None


def render_scenario_lab(ctx: DeskContext) -> None:
    """Apply a rate shock or downgrade and show baseline vs scenario."""
    st.markdown('<div class="desk-eyebrow">Scenario lab</div>', unsafe_allow_html=True)
    st.title("What-if repricing")
    st.markdown(
        '<p class="desk-muted">Start from the live sample valuation, then apply a parallel '
        "rate shock or a synthetic downgrade spread. Intervals widen with the scenario.</p>",
        unsafe_allow_html=True,
    )

    isin = st.selectbox("Bond", options=list(ctx.isins))
    as_of = st.date_input("As-of", value=ctx.as_of_default.date(), key="scen_asof")
    conf = st.slider("Confidence %", 50, 99, 90, key="scen_conf") / 100.0
    scenario = st.radio("Scenario", ["Rate shock", "Downgrade"], horizontal=True)
    if scenario == "Rate shock":
        shock_bps = float(st.slider("Parallel yield shock (bps)", -200, 200, 50, step=5))
        spread_bps = 0.0
        widen_mult = 1.0 + abs(shock_bps) / 400.0
    else:
        shock_bps = 0.0
        spread_bps = float(st.slider("Downgrade spread (bps)", 0, 300, 75, step=5))
        widen_mult = 1.35

    try:
        base = ctx.engine.value(isin, as_of, confidence=conf)
    except EngineError as exc:
        st.error(str(exc))
        return

    if base.status is ValuationStatus.ABSTAIN or base.fair_yield_pct is None:
        st.warning(
            f"Baseline abstained ({base.reason_code}). "
            "Pick another bond — scenarios need a point estimate."
        )
        return

    base_width = base.interval_width_bps or 100.0
    scen_yield = float(base.fair_yield_pct) + (shock_bps + spread_bps) / 100.0
    scen_width = float(base_width) * widen_mult
    half = scen_width / 200.0
    scen_lo, scen_hi = scen_yield - half, scen_yield + half
    as_of_ts = pd.Timestamp(as_of)
    base_px = base.fair_price_clean
    scen_px = _price_at(ctx, isin, as_of_ts, scen_yield)
    base_px_lo = _price_at(
        ctx, isin, as_of_ts, float(base.yield_interval[1] or base.fair_yield_pct)
    )
    base_px_hi = _price_at(
        ctx, isin, as_of_ts, float(base.yield_interval[0] or base.fair_yield_pct)
    )
    scen_px_lo = _price_at(ctx, isin, as_of_ts, scen_hi)
    scen_px_hi = _price_at(ctx, isin, as_of_ts, scen_lo)

    left, right = st.columns(2)
    with left:
        st.markdown("### Baseline")
        st.write(f"Status: **{status_label(base.status)}**")
        st.write(f"Yield: **{fmt_yield(base.fair_yield_pct)}**")
        st.write(f"Clean price: **{fmt_price(base_px)}**")
        st.write(
            f"Interval: {fmt_yield(base.yield_interval[0])} to {fmt_yield(base.yield_interval[1])} "
            f"({fmt_bps(base.interval_width_bps)})"
        )
        if base_px_lo is not None and base_px_hi is not None:
            st.caption(f"Price interval ≈ {fmt_price(base_px_lo)} to {fmt_price(base_px_hi)}")
    with right:
        st.markdown("### Scenario")
        label = (
            f"Rate shock {shock_bps:+.0f} bps"
            if scenario == "Rate shock"
            else f"Downgrade +{spread_bps:.0f} bps"
        )
        st.write(f"**{label}**")
        st.write(f"Yield: **{fmt_yield(scen_yield)}**")
        st.write(f"Clean price: **{fmt_price(scen_px)}**")
        st.write(f"Interval: {fmt_yield(scen_lo)} to {fmt_yield(scen_hi)} ({fmt_bps(scen_width)})")
        if scen_px_lo is not None and scen_px_hi is not None:
            st.caption(f"Price interval ≈ {fmt_price(scen_px_lo)} to {fmt_price(scen_px_hi)}")

    delta_y = scen_yield - float(base.fair_yield_pct)
    delta_px = None if (scen_px is None or base_px is None) else scen_px - base_px
    st.markdown("---")
    st.write(
        f"Δ yield **{delta_y * 100:+.1f} bps**"
        + (f" · Δ clean price **{delta_px:+.4f}**" if delta_px is not None else "")
        + f" · width x **{widen_mult:.2f}**"
    )
