"""Streamlit entrypoint: fixed-income desk over ``data/sample``.

Run locally::

    streamlit run src/yubi_valuation/app/streamlit_main.py

Or ``make app``. Deployed builds use the same file and never call NSDL.
"""

from __future__ import annotations

import logging

import streamlit as st

from yubi_valuation.app.bootstrap import DeskContext, load_desk_context
from yubi_valuation.app.theme import apply_desk_theme
from yubi_valuation.app.views.health import render_model_health
from yubi_valuation.app.views.portfolio import render_portfolio_batch
from yubi_valuation.app.views.scenario import render_scenario_lab
from yubi_valuation.app.views.valuation import render_valuation_card

st.set_page_config(
    page_title="Yubi Illiquid Desk",
    page_icon="₹",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Fitting sample book (offline)…")
def _cached_context() -> DeskContext:
    logging.getLogger("yubi_valuation.uncertainty.mondrian").setLevel(logging.ERROR)
    return load_desk_context()


def main() -> None:
    """Desk shell with four pages."""
    apply_desk_theme()
    st.sidebar.markdown("### Yubi illiquid desk")
    st.sidebar.caption("Sample market · no live NSDL · offline fit")
    try:
        ctx = _cached_context()
    except Exception as exc:  # noqa: BLE001 — show bootstrap failures in the UI
        st.error(f"Could not start the desk: {exc}")
        st.stop()
        return

    st.sidebar.write(f"Bonds: **{len(ctx.isins)}**")
    st.sidebar.write(f"Default as-of: **{ctx.as_of_default.date().isoformat()}**")
    st.sidebar.write(f"Trading days: **{len(ctx.trading_days)}**")

    page = st.sidebar.radio(
        "Pages",
        [
            "Valuation Card",
            "Portfolio Batch",
            "Model Health",
            "Scenario Lab",
        ],
    )
    if page == "Valuation Card":
        render_valuation_card(ctx)
    elif page == "Portfolio Batch":
        render_portfolio_batch(ctx)
    elif page == "Model Health":
        render_model_health(ctx)
    else:
        render_scenario_lab(ctx)


main()
