r"""Final model-vs-baselines report; only this module reads the TEST fold.

Pipeline:

1. Build the as-of panel and time split.
2. Under :func:`allow_folds` ``train`` + ``calibration``, fit residual GBMs and Mondrian
   conformal.
3. Open TEST once: score GBM vs B1/B2/B3 on the same rows, compute coverage diagnostics
   (Mondrian at several nominal levels; ACI path at the primary alpha), write
   ``reports/model_vs_baselines.md`` and the calibration-curve figure.

Usage::

    python -m yubi_valuation.eval.model_report --processed data/processed \
        --report reports/model_vs_baselines.md
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from yubi_valuation.data.loader import read_bond_master, read_trades
from yubi_valuation.eval.abstention import AbstentionSummary, abstention_summary
from yubi_valuation.eval.leak_guard import allow_folds
from yubi_valuation.eval.metrics import prices_from_yields, score_predictions
from yubi_valuation.eval.model_fit import (
    FitBundle,
    fit_and_calibrate,
    predict_yields,
    prepare_otc_panel,
)
from yubi_valuation.eval.regimes import (
    REGIME_COLD_START,
    REGIME_STALE,
    REGIMES,
    regime_masks,
)
from yubi_valuation.eval.scoring import SCOPE_ALL, SCOPE_RECONCILED, SCOPES
from yubi_valuation.eval.splits import TimeSplit
from yubi_valuation.features.panel import build_panel
from yubi_valuation.models.baselines import (
    B1,
    B2,
    B3,
    BASELINE_IDS,
    MatrixFit,
    fit_matrix,
    predict_baseline,
)
from yubi_valuation.models.gbm import MODEL_ID
from yubi_valuation.uncertainty.adaptive import DEFAULT_GAMMA, apply_aci_path, init_aci
from yubi_valuation.uncertainty.conformal import DEFAULT_ALPHA
from yubi_valuation.uncertainty.diagnostics import (
    NOMINAL_LEVELS,
    coverage_at_levels,
    empirical_coverage,
    mean_width,
    plot_calibration_curve,
    summarise_intervals,
    winkler_score,
)
from yubi_valuation.uncertainty.mondrian import mondrian_key
from yubi_valuation.uncertainty.price_interval import yield_interval_to_price


@dataclass
class ModelReportResult:
    """Artifacts written by the final reporting pass."""

    split: TimeSplit
    metrics: pd.DataFrame
    coverage: pd.DataFrame
    predictions: pd.DataFrame
    abstention: AbstentionSummary
    fallback_groups: list[str]
    honesty_notes: list[str]


def _fmt(value: float, digits: int = 1) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.{digits}f}"


def _md_table(frame: pd.DataFrame, floats: dict[str, int] | None = None) -> str:
    if frame.empty:
        return "_(no rows)_\n"
    floats = floats or {}
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in frame.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if c in floats and isinstance(v, (float, np.floating, int)):
                cells.append(_fmt(float(v), floats[c]))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _fit_baseline_matrix(
    train: pd.DataFrame, regime: str, cold_isins: frozenset[str]
) -> MatrixFit:
    if regime == REGIME_COLD_START:
        usable = train[~train["isin"].astype(str).isin(cold_isins)]
    else:
        usable = train
    return fit_matrix(usable)


def _score_point(
    frame: pd.DataFrame,
    pred: pd.Series,
    master: pd.DataFrame,
    *,
    regime: str,
    model: str,
) -> list[pd.DataFrame]:
    rows: list[pd.DataFrame] = []
    for scope in SCOPES:
        scoped = frame if scope == SCOPE_ALL else frame[frame["reconciled"]]
        scoped_pred = pred.reindex(scoped.index)
        table = score_predictions(
            scoped,
            scoped_pred,
            master,
            slice_cols=("liquidity_bucket", "rating_band", "tenor_bucket"),
        )
        table.insert(0, "segment", "otc")
        table.insert(1, "scope", scope)
        table.insert(2, "regime", regime)
        table.insert(3, "model", model)
        rows.append(table)
    return rows


def _honesty(metrics: pd.DataFrame, *, regime: str, scope: str) -> list[str]:
    """Call out slices where GBM loses to a baseline on MAE (bps)."""
    notes: list[str] = []
    part = metrics[
        (metrics["regime"] == regime)
        & (metrics["scope"] == scope)
        & (metrics["slice"] == "ALL")
    ]
    if part.empty:
        return notes
    gbm_rows = part[part["model"] == MODEL_ID]
    if gbm_rows.empty:
        return notes
    gbm_mae = float(gbm_rows.iloc[0]["mae_bps"])
    for baseline in BASELINE_IDS:
        b = part[part["model"] == baseline]
        if b.empty:
            continue
        b_mae = float(b.iloc[0]["mae_bps"])
        if np.isfinite(gbm_mae) and np.isfinite(b_mae) and gbm_mae > b_mae + 1e-9:
            notes.append(
                f"{regime}/{scope}: `{MODEL_ID}` MAE {_fmt(gbm_mae)} bps loses to "
                f"`{baseline}` MAE {_fmt(b_mae)} bps."
            )
    return notes


def _scope_mask(frame: pd.DataFrame, scope: str) -> pd.Series:
    if scope == SCOPE_ALL:
        return pd.Series(True, index=frame.index)
    return frame["reconciled"].astype(bool)


def evaluate_model_on_test(
    bundle: FitBundle,
    master: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    alpha: float = DEFAULT_ALPHA,
    gamma: float = DEFAULT_GAMMA,
) -> ModelReportResult:
    """Score TEST once: point metrics vs baselines + conformal coverage diagnostics."""
    frame = bundle.panel
    split = bundle.split
    otc = frame[(frame["segment"] == "otc") & frame["target_yield_pct"].notna()].copy()
    train = otc[otc["fold"] == "train"]
    test = otc[otc["fold"] == "test"].copy()
    test = test.sort_values(["valuation_date", "isin"], kind="mergesort")

    masks = regime_masks(test)
    metric_rows: list[pd.DataFrame] = []
    pred_rows: list[pd.DataFrame] = []
    coverage_rows: list[pd.DataFrame] = []
    honesty: list[str] = []
    all_fallbacks: list[str] = []

    for regime in REGIMES:
        mask = masks.stale if regime == REGIME_STALE else masks.cold_start
        subset = test.loc[mask].copy()
        if subset.empty:
            continue
        fitted = bundle.by_regime[regime]
        all_fallbacks.extend(fitted.fallback_groups)
        base_fit = _fit_baseline_matrix(train, regime, masks.cold_start_isins)
        force_b1 = regime == REGIME_COLD_START

        y_hat, sigma = predict_yields(fitted, subset)
        keys = mondrian_key(subset["liquidity_bucket"], subset["rating_band"], subset["segment"])
        lower, upper, _aci = apply_aci_path(
            fitted.conformal,
            y_hat,
            sigma,
            keys,
            subset["target_yield_pct"],
            state=init_aci(alpha=alpha, gamma=gamma),
            alpha=alpha,
            gamma=gamma,
        )

        for table in _score_point(subset, y_hat, master, regime=regime, model=MODEL_ID):
            metric_rows.append(table)
        pred_rows.append(
            pd.DataFrame(
                {
                    "isin": subset["isin"].to_numpy(),
                    "valuation_date": subset["valuation_date"].to_numpy(),
                    "segment": subset["segment"].to_numpy(),
                    "regime": regime,
                    "model": MODEL_ID,
                    "y_true_pct": subset["target_yield_pct"].to_numpy(dtype=float),
                    "y_pred_pct": y_hat.to_numpy(dtype=float),
                    "sigma_pct": sigma.to_numpy(dtype=float),
                    "y_lo_pct": lower,
                    "y_hi_pct": upper,
                    "reconciled": subset["reconciled"].to_numpy(),
                    "liquidity_bucket": subset["liquidity_bucket"].astype(str).to_numpy(),
                    "rating_band": subset["rating_band"].astype(str).to_numpy(),
                }
            )
        )

        for model_id in BASELINE_IDS:
            pred = predict_baseline(model_id, subset, base_fit, force_abstain_b1=force_b1)
            for table in _score_point(subset, pred, master, regime=regime, model=model_id):
                metric_rows.append(table)
            pred_rows.append(
                pd.DataFrame(
                    {
                        "isin": subset["isin"].to_numpy(),
                        "valuation_date": subset["valuation_date"].to_numpy(),
                        "segment": subset["segment"].to_numpy(),
                        "regime": regime,
                        "model": model_id,
                        "y_true_pct": subset["target_yield_pct"].to_numpy(dtype=float),
                        "y_pred_pct": pred.to_numpy(dtype=float),
                        "sigma_pct": np.nan,
                        "y_lo_pct": np.nan,
                        "y_hi_pct": np.nan,
                        "reconciled": subset["reconciled"].to_numpy(),
                        "liquidity_bucket": subset["liquidity_bucket"].astype(str).to_numpy(),
                        "rating_band": subset["rating_band"].astype(str).to_numpy(),
                    }
                )
            )

        # Multi-level Mondrian coverage (fixed alpha per level; no ACI) for the curve.
        levels = coverage_at_levels(
            fitted.conformal,
            subset["target_yield_pct"],
            y_hat,
            sigma,
            keys,
        )
        levels.insert(0, "regime", regime)
        levels.insert(1, "scope", SCOPE_ALL)
        levels.insert(2, "model", MODEL_ID)
        levels.insert(3, "kind", "levels")
        coverage_rows.append(levels)

        for scope in SCOPES:
            sm = _scope_mask(subset, scope).to_numpy()
            if not sm.any():
                continue
            y_s = subset["target_yield_pct"].to_numpy(dtype=float)[sm]
            lo_s = lower[sm]
            hi_s = upper[sm]
            frame_s = subset.loc[sm]

            summ_liq = summarise_intervals(
                y_s,
                lo_s,
                hi_s,
                alpha=alpha,
                group=frame_s["liquidity_bucket"].astype(str),
            )
            summ_liq.insert(0, "regime", regime)
            summ_liq.insert(1, "scope", scope)
            summ_liq.insert(2, "slice", "liquidity_bucket")
            summ_liq.insert(3, "kind", "conditional")
            coverage_rows.append(summ_liq)

            summ_rat = summarise_intervals(
                y_s,
                lo_s,
                hi_s,
                alpha=alpha,
                group=frame_s["rating_band"].astype(str),
            )
            summ_rat.insert(0, "regime", regime)
            summ_rat.insert(1, "scope", scope)
            summ_rat.insert(2, "slice", "rating_band")
            summ_rat.insert(3, "kind", "conditional")
            coverage_rows.append(summ_rat)

            price_iv = yield_interval_to_price(frame_s, lo_s, hi_s, master)
            p_true = prices_from_yields(frame_s, pd.Series(y_s, index=frame_s.index), master)
            y_cov = empirical_coverage(y_s, lo_s, hi_s)
            p_cov = empirical_coverage(p_true, price_iv.lower, price_iv.upper)
            # Restrict to rows where price bounds are finite for a fair equality check.
            finite_p = np.isfinite(p_true) & np.isfinite(price_iv.lower) & np.isfinite(
                price_iv.upper
            )
            if finite_p.any():
                y_cov_fp = empirical_coverage(y_s[finite_p], lo_s[finite_p], hi_s[finite_p])
                p_cov_fp = empirical_coverage(
                    p_true[finite_p], price_iv.lower[finite_p], price_iv.upper[finite_p]
                )
            else:
                y_cov_fp = p_cov_fp = float("nan")
            coverage_rows.append(
                pd.DataFrame(
                    [
                        {
                            "regime": regime,
                            "scope": scope,
                            "model": MODEL_ID,
                            "kind": "price_vs_yield",
                            "yield_coverage": y_cov,
                            "price_coverage": p_cov,
                            "yield_coverage_finite_price": y_cov_fp,
                            "price_coverage_finite_price": p_cov_fp,
                            "mean_width_pct": mean_width(lo_s, hi_s),
                            "winkler": winkler_score(y_s, lo_s, hi_s, alpha=alpha),
                            "n": int(np.isfinite(y_s).sum()),
                        }
                    ]
                )
            )

    metrics = pd.concat(metric_rows, ignore_index=True) if metric_rows else pd.DataFrame()
    predictions = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    coverage = pd.concat(coverage_rows, ignore_index=True) if coverage_rows else pd.DataFrame()

    for regime in REGIMES:
        honesty.extend(_honesty(metrics, regime=regime, scope=SCOPE_ALL))
        honesty.extend(_honesty(metrics, regime=regime, scope=SCOPE_RECONCILED))
    seen: set[str] = set()
    uniq_notes = []
    for n in honesty:
        if n not in seen:
            seen.add(n)
            uniq_notes.append(n)

    return ModelReportResult(
        split=split,
        metrics=metrics,
        coverage=coverage,
        predictions=predictions,
        abstention=abstention_summary(trades, master),
        fallback_groups=sorted(set(all_fallbacks)),
        honesty_notes=uniq_notes,
    )


def render_model_report(
    result: ModelReportResult,
    *,
    cal_n_by_regime: dict[str, int],
    figure_name: str = "calibration_curve.png",
) -> str:
    """Markdown for ``reports/model_vs_baselines.md``."""
    split = result.split
    lines = [
        "# Model vs baselines",
        "",
        "Generated by `python -m yubi_valuation.eval.model_report`. Numbers come from code, "
        "not hand editing. The TEST fold is read **once**, only by this script. Training and "
        "calibration are leak-guarded and never see test dates.",
        "",
        f"**{result.abstention.headline()}**",
        "",
        "## 1. Setup",
        "",
        f"* Point model: `{MODEL_ID}` — LightGBM residual over B3 "
        "(monotone constraints, seed 42, expanding-window OOF).",
        "* Uncertainty: normalised split conformal "
        "`s = |y - y_hat| / sigma_hat(x)`, Mondrian by `liquidity|rating|segment`, "
        f"ACI with gamma={DEFAULT_GAMMA} (exchangeability fails in time series; "
        "ACI tracks drift).",
        f"* Target miscoverage alpha={DEFAULT_ALPHA} (nominal 90 % intervals) unless noted.",
        "",
        "| fold | n_days | first | last |",
        "|---|---|---|---|",
        f"| train | {len(split.train_days)} | "
        f"{split.train_days[0].date() if split.train_days else '-'} | "
        f"{split.train_days[-1].date() if split.train_days else '-'} |",
        f"| calibration | {len(split.calibration_days)} | "
        f"{split.calibration_days[0].date() if split.calibration_days else '-'} | "
        f"{split.calibration_days[-1].date() if split.calibration_days else '-'} |",
        f"| test | {len(split.test_days)} | {split.test_days[0].date()} | "
        f"{split.test_days[-1].date()} |",
        "",
        "### Mondrian fallbacks",
        "",
        "Calibration is only 5 days, so many `liquidity x rating x segment` cells are "
        f"below the minimum group size (STALE cal n~{cal_n_by_regime.get(REGIME_STALE, 0)}). "
        "Groups below the minimum use the **pooled** quantile.",
        "",
    ]
    if result.fallback_groups:
        lines.append(f"Fallbacks ({len(result.fallback_groups)} groups):")
        lines.append("")
        for g in result.fallback_groups:
            lines.append(f"* `{g}`")
        lines.append("")
    else:
        lines.append("No groups fell back to the pooled quantile.")
        lines.append("")

    lines.append("## 2. Point estimate vs B1 / B2 / B3")
    lines.append("")
    lines.append(
        "Same OTC test rows, per regime and per scope. Yield errors in **bps**; "
        "price errors are clean price per 100 face."
    )
    lines.append("")

    for regime, title in ((REGIME_STALE, "STALE"), (REGIME_COLD_START, "COLD-START")):
        lines.append(f"### {title}")
        lines.append("")
        for scope, scope_title in (
            (SCOPE_RECONCILED, "Reconciled only"),
            (SCOPE_ALL, "All supported"),
        ):
            lines.append(f"#### {scope_title} (`{scope}`)")
            lines.append("")
            part = result.metrics[
                (result.metrics["regime"] == regime)
                & (result.metrics["scope"] == scope)
                & (result.metrics["slice"] == "ALL")
            ][["model", "n", "n_missing_pred", "mae_bps", "rmse_bps", "mae_price", "mape_price"]]
            lines.append(
                _md_table(
                    part.reset_index(drop=True),
                    {"mae_bps": 1, "rmse_bps": 1, "mae_price": 3, "mape_price": 4},
                )
            )

    lines.append("## 3. Where the model does not win")
    lines.append("")
    if result.honesty_notes:
        lines.append(
            "No test-set retuning was done to hide these. Likely causes: a short train "
            "window, B1 dominating on recently printed names (STALE still includes bonds "
            "with a usable last yield), and cold-start where the residual GBM cannot see "
            "the bond's own history while B2/B3 still quote a rating x tenor cell."
        )
        lines.append("")
        for note in result.honesty_notes:
            lines.append(f"* {note}")
        lines.append("")
    else:
        lines.append(
            f"`{MODEL_ID}` matched or beat B1/B2/B3 on MAE (bps) in every "
            "regime x scope ALL slice."
        )
        lines.append("")

    lines.append("## 4. Uncertainty calibration")
    lines.append("")
    lines.append(
        "Coverage, mean width (yield %), Winkler and pinball at nominal levels "
        f"{', '.join(str(int(100 * x)) + '%' for x in NOMINAL_LEVELS)}. "
        f"Primary intervals on TEST use ACI at alpha={DEFAULT_ALPHA}; the multi-level table "
        f"uses fixed Mondrian quantiles. Figure: `reports/{figure_name}`."
    )
    lines.append("")

    if not result.coverage.empty and "nominal" in result.coverage.columns:
        for regime, title in ((REGIME_STALE, "STALE"), (REGIME_COLD_START, "COLD-START")):
            lines.append(f"### {title} — coverage by nominal level (`{SCOPE_ALL}`)")
            lines.append("")
            part = result.coverage[
                (result.coverage["regime"] == regime)
                & (result.coverage["scope"] == SCOPE_ALL)
                & (result.coverage["kind"] == "levels")
            ][
                [
                    c
                    for c in (
                        "nominal",
                        "coverage",
                        "mean_width_pct",
                        "winkler",
                        "pinball",
                        "n",
                    )
                    if c in result.coverage.columns
                ]
            ]
            lines.append(
                _md_table(
                    part.drop_duplicates().reset_index(drop=True),
                    {
                        "nominal": 2,
                        "coverage": 3,
                        "mean_width_pct": 3,
                        "winkler": 3,
                        "pinball": 4,
                    },
                )
            )

    lines.append("### Conditional coverage by liquidity (ACI intervals, `all_supported`)")
    lines.append("")
    if not result.coverage.empty and "kind" in result.coverage.columns:
        cond = result.coverage[
            (result.coverage["kind"] == "conditional")
            & (result.coverage["scope"] == SCOPE_ALL)
            & (result.coverage["slice"] == "liquidity_bucket")
        ]
        show_cols = [
            c
            for c in ("regime", "group", "n", "coverage", "mean_width_pct", "winkler")
            if c in cond.columns
        ]
        lines.append(
            _md_table(
                cond[show_cols].reset_index(drop=True) if show_cols else cond,
                {"coverage": 3, "mean_width_pct": 3, "winkler": 3},
            )
        )
    else:
        lines.append("_(no conditional coverage rows)_")
        lines.append("")

    lines.append("### Price vs yield coverage")
    lines.append("")
    lines.append(
        "Because clean price is monotone decreasing in yield, price-interval coverage equals "
        "yield-interval coverage on rows where both prices are finite "
        "(see `tests/uncertainty/test_price_interval.py`)."
    )
    lines.append("")
    if not result.coverage.empty and "kind" in result.coverage.columns:
        pv = result.coverage[result.coverage["kind"] == "price_vs_yield"]
        cols = [
            c
            for c in (
                "regime",
                "scope",
                "n",
                "yield_coverage_finite_price",
                "price_coverage_finite_price",
                "mean_width_pct",
            )
            if c in pv.columns
        ]
        lines.append(
            _md_table(
                pv[cols].reset_index(drop=True),
                {
                    "yield_coverage_finite_price": 3,
                    "price_coverage_finite_price": 3,
                    "mean_width_pct": 3,
                },
            )
        )

    lines.append("## 5. Notes")
    lines.append("")
    lines.append(
        "* Exchangeability of calibration and test scores is violated in this market "
        "(serial dependence, volatility clustering, common factor shocks). Fixed-alpha split "
        "conformal can undercover after a regime move; ACI updates alpha_t online as "
        "alpha_{t+1} = alpha_t + gamma (alpha - err_t)."
    )
    lines.append(
        "* `wider_uncertainty` rows (modal coupon-frequency fallback) inflate sigma_hat by "
        "1.5x before the conformal scale is applied."
    )
    lines.append(
        "* Capital-market rows have no reported OTC yield target and are outside these tables; "
        "their share of abstention is in the headline."
    )
    lines.append("")
    # Silence unused baseline name warnings in docs — keep references explicit.
    _ = (B1, B2, B3)
    return "\n".join(lines)


def _calibration_curve_for_figure(result: ModelReportResult) -> pd.DataFrame:
    """Build a simple nominal-vs-empirical curve from coverage_at_levels rows."""
    if result.coverage.empty or "nominal" not in result.coverage.columns:
        return pd.DataFrame({"nominal": list(NOMINAL_LEVELS), "empirical": [np.nan] * 4})
    part = result.coverage[
        (result.coverage["scope"] == SCOPE_ALL)
        & (result.coverage["regime"] == REGIME_STALE)
        & (result.coverage["kind"] == "levels")
        & result.coverage["nominal"].notna()
    ]
    if part.empty:
        part = result.coverage[result.coverage["nominal"].notna()]
    return (
        part.rename(columns={"coverage": "empirical"})[["nominal", "empirical"]]
        .drop_duplicates("nominal")
        .sort_values("nominal")
    )


def run(
    processed: Path,
    report: Path,
    *,
    n_test: int = 5,
    n_calibration: int = 5,
    figure: Path | None = None,
) -> ModelReportResult:
    """Load data, fit under leak guard, score TEST once, write report + figure."""
    trades = read_trades(processed / "trades.csv")
    master = read_bond_master(processed / "bond_master.csv")
    panel = build_panel(trades, master)
    frame, split = prepare_otc_panel(panel, n_test=n_test, n_calibration=n_calibration)
    test = frame[(frame["fold"] == "test") & (frame["segment"] == "otc")]
    masks = regime_masks(test)

    with allow_folds("train", "calibration"):
        train_cal = frame[frame["fold"].isin(("train", "calibration"))].copy()
        bundle = fit_and_calibrate(train_cal, split, masks.cold_start_isins)

    bundle = FitBundle(
        split=bundle.split,
        panel=frame,
        by_regime=bundle.by_regime,
        cold_start_isins=bundle.cold_start_isins,
    )
    result = evaluate_model_on_test(bundle, master, trades)

    fig_path = figure or (report.parent / "calibration_curve.png")
    curve = _calibration_curve_for_figure(result)
    plot_calibration_curve(curve, fig_path, title="STALE / all_supported calibration curve")

    cal_n = {r: bundle.by_regime[r].cal_n for r in bundle.by_regime}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        render_model_report(result, cal_n_by_regime=cal_n, figure_name=fig_path.name),
        encoding="utf-8",
        newline="\n",
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(prog="yubi_valuation.eval.model_report")
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--report", type=Path, default=Path("reports/model_vs_baselines.md"))
    parser.add_argument("--figure", type=Path, default=Path("reports/calibration_curve.png"))
    parser.add_argument("--n-test", type=int, default=5)
    parser.add_argument("--n-calibration", type=int, default=5)
    args = parser.parse_args(argv)
    for name in ("trades.csv", "bond_master.csv"):
        if not (args.processed / name).is_file():
            print(
                f"error: {args.processed / name} not found; run "
                "`python -m yubi_valuation load --raw data/raw --out data/processed` first"
            )
            return 2
    result = run(
        args.processed,
        args.report,
        n_test=args.n_test,
        n_calibration=args.n_calibration,
        figure=args.figure,
    )
    print(
        f"wrote {args.report} and {args.figure} "
        f"(fallbacks={len(result.fallback_groups)}; "
        f"honesty_notes={len(result.honesty_notes)}; "
        f"pred_rows={len(result.predictions):,})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
