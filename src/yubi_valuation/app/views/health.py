"""Model Health page — calibration, liquidity coverage, ACI path, stress."""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from yubi_valuation.app.bootstrap import DeskContext
from yubi_valuation.app.theme import apply_desk_theme
from yubi_valuation.eval.model_fit import predict_yields, prepare_otc_panel
from yubi_valuation.features.panel import build_panel
from yubi_valuation.synthetic.stress import SCENARIO_ORDER, run_scenario
from yubi_valuation.uncertainty.adaptive import DEFAULT_GAMMA, apply_aci_path, init_aci
from yubi_valuation.uncertainty.conformal import DEFAULT_ALPHA
from yubi_valuation.uncertainty.diagnostics import coverage_at_levels, summarise_intervals
from yubi_valuation.uncertainty.mondrian import mondrian_key, predict_mondrian


@st.cache_data(show_spinner="Running synthetic stress suite (offline)…")
def _stress_table(seed: int = 0) -> pd.DataFrame:
    logging.getLogger("yubi_valuation.uncertainty.mondrian").setLevel(logging.ERROR)
    rows = []
    for i, name in enumerate(SCENARIO_ORDER):
        case = run_scenario(name, seed=seed + 100 * i, quick=True, n_test=4, n_calibration=4)
        e = case.eval
        rows.append(
            {
                "scenario": name,
                "n_test": e.n_test,
                "coverage_vs_truth": e.coverage_vs_truth,
                "width_bps": e.mean_width_bps,
                "mae_truth_bps": e.mae_vs_truth_bps,
                "b1_mae_bps": e.b1_mae_vs_truth_bps,
                "b3_mae_bps": e.b3_mae_vs_truth_bps,
            }
        )
    return pd.DataFrame(rows)


def _sample_calibration(ctx: DeskContext) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calibration curve + liquidity slices + ACI path on the sample panel."""
    panel = build_panel(ctx.trades, ctx.master)
    frame, _split = prepare_otc_panel(panel, n_test=1, n_calibration=1)
    test = frame[frame["fold"] == "test"].copy()
    if test.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    model = ctx.engine.fitted
    y_hat, sigma = predict_yields(model, test)
    keys = mondrian_key(test["liquidity_bucket"], test["rating_band"], test["segment"])
    y_true = test["target_yield_pct"].astype(float)
    by_level = coverage_at_levels(model.conformal, y_true, y_hat, sigma, keys)
    interval, _ = predict_mondrian(model.conformal, y_hat, sigma, keys, alpha=DEFAULT_ALPHA)
    by_liq = summarise_intervals(
        y_true,
        interval.lower,
        interval.upper,
        alpha=DEFAULT_ALPHA,
        group=test["liquidity_bucket"],
    )
    lo, hi, state = apply_aci_path(
        model.conformal,
        y_hat.reset_index(drop=True),
        sigma.reset_index(drop=True),
        keys.reset_index(drop=True),
        y_true.reset_index(drop=True),
        days=test["valuation_date"].reset_index(drop=True),
        state=init_aci(alpha=DEFAULT_ALPHA, gamma=DEFAULT_GAMMA),
    )
    del lo, hi
    path = pd.DataFrame(
        {
            "step": np.arange(1, len(state.history) + 1),
            "alpha_used": [h["alpha_used"] for h in state.history],
            "coverage": [1.0 - h["miss_rate"] for h in state.history],
        }
    )
    return by_level, by_liq, path


def render_model_health(ctx: DeskContext) -> None:
    """Show calibration, liquidity coverage, ACI drift, stress table."""
    apply_desk_theme()
    st.markdown('<div class="desk-eyebrow">Model health</div>', unsafe_allow_html=True)
    st.title("Calibration and stress")
    st.markdown(
        '<p class="desk-muted">Sample-book conformal diagnostics plus an offline synthetic '
        "stress suite. Not mixed with full NSDL REAL-DATA tables.</p>",
        unsafe_allow_html=True,
    )

    by_level, by_liq, path = _sample_calibration(ctx)
    if by_level.empty:
        st.warning("Not enough sample TEST rows for a calibration curve.")
    else:
        st.subheader("Calibration curve (sample TEST)")
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        ax.plot([0.45, 1.0], [0.45, 1.0], "--", color="#8a9199", label="ideal")
        ax.plot(by_level["nominal"], by_level["coverage"], "o-", color="#243447", label="empirical")
        ax.set_xlabel("Nominal coverage")
        ax.set_ylabel("Empirical coverage")
        ax.set_xlim(0.45, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="lower right", fontsize=8)
        ax.set_facecolor("white")
        fig.patch.set_facecolor("white")
        st.pyplot(fig, clear_figure=True)
        if len(by_level) < 30:
            n_txt = str(int(by_level["n"].iloc[0])) if "n" in by_level.columns else "—"
            st.caption(
                f"Sample size is small (n={n_txt}). "
                "Treat the curve as illustrative on the sample book."
            )

        st.subheader("Coverage by liquidity bucket")
        if by_liq.empty:
            st.caption("No liquidity slices available.")
        else:
            show = by_liq.copy()
            if "coverage" in show.columns:
                show["coverage"] = show["coverage"].map(
                    lambda x: "insufficient sample" if pd.isna(x) else f"{float(x):.3f}"
                )
            st.dataframe(show, hide_index=True, use_container_width=True)

    st.subheader("Drift monitor — ACI alpha path")
    if path.empty:
        st.caption("No ACI path on the sample TEST fold.")
    else:
        fig2, ax2 = plt.subplots(figsize=(6.5, 3.2))
        ax2.plot(path["step"], path["alpha_used"], color="#243447", label="alpha_t")
        ax2.axhline(DEFAULT_ALPHA, color="#8a9199", linestyle="--", label="target alpha")
        ax2.set_xlabel("Day step")
        ax2.set_ylabel("alpha used")
        ax2.legend(fontsize=8)
        st.pyplot(fig2, clear_figure=True)

    st.subheader("Stress results (synthetic, offline)")
    stress = _stress_table(seed=0)
    st.dataframe(stress, hide_index=True, use_container_width=True)
    st.caption("Quick synthetic worlds — see `make bench` for the large multi-seed suite.")
