r"""Final model-vs-baselines report; only this module reads the TEST fold.

Pipeline:

1. Build the as-of panel and time split.
2. Under :func:`allow_folds` ``train`` + ``calibration``, run the pre-test design search
   (point hyper-parameters on stale buckets, gamma, ``W``, conformal method) and fit the
   anchored GBM.
3. Open TEST once: score vs B1/B2/B3, staleness slices with a paired bootstrap of the MAE
   difference to B1, conformal diagnostics, write
   ``reports/model_vs_baselines.md``, ``reports/mae_vs_staleness.png``, and the
   calibration-curve figure.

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
from yubi_valuation.eval.bootstrap import N_BOOT, mae_difference_table
from yubi_valuation.eval.leak_guard import allow_folds
from yubi_valuation.eval.metrics import prices_from_yields, score_predictions
from yubi_valuation.eval.model_fit import (
    CalibratedModel,
    FitBundle,
    fit_and_calibrate,
    predict_yields,
    prepare_otc_panel,
    regime_view,
)
from yubi_valuation.eval.regimes import (
    REGIME_COLD_START,
    REGIME_STALE,
    REGIMES,
    regime_masks,
)
from yubi_valuation.eval.rolling_origin import (
    ANCHOR_ID,
    COVERAGE_TOLERANCE,
    N_EVAL_DAYS,
    N_ORIGINS,
    N_SEED_DAYS,
    SelectedDesign,
    common_rows,
    max_stable_gamma,
    run_design_search,
    staleness_mae_table,
)
from yubi_valuation.eval.scoring import SCOPE_ALL, SCOPE_RECONCILED, SCOPES
from yubi_valuation.eval.splits import TimeSplit
from yubi_valuation.eval.staleness_plot import plot_mae_vs_staleness
from yubi_valuation.features.panel import build_panel
from yubi_valuation.models.anchor import (
    COLS,
    STALE_SELECTION_BUCKETS,
    STALENESS_BUCKETS,
    daily_market_factor,
    staleness_bucket,
)
from yubi_valuation.models.baselines import (
    BASELINE_IDS,
    MatrixFit,
    fit_matrix,
    predict_b1,
    predict_b3,
    predict_baseline,
)
from yubi_valuation.models.gbm import MODEL_ID, predict_with_anchors
from yubi_valuation.uncertainty.adaptive import apply_aci_path, init_aci
from yubi_valuation.uncertainty.conformal import DEFAULT_ALPHA
from yubi_valuation.uncertainty.diagnostics import (
    INSUFFICIENT_SAMPLE,
    MIN_COVERAGE_N,
    NOMINAL_LEVELS,
    coverage_at_levels,
    empirical_coverage,
    mean_width,
    plot_calibration_curve,
    share_infinite,
    summarise_intervals,
    winkler_score,
)
from yubi_valuation.uncertainty.mondrian import mondrian_key
from yubi_valuation.uncertainty.price_interval import yield_interval_to_price
from yubi_valuation.uncertainty.rolling import apply_rolling_path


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
    design: SelectedDesign
    test_staleness: pd.DataFrame
    test_bootstrap: pd.DataFrame
    train_bucket_counts: pd.DataFrame
    factor_change_bps: dict[str, float]


def _fmt(value: float, digits: int = 1) -> str:
    if np.isnan(value):
        return "n/a"
    return ("inf" if value > 0 else "-inf") if np.isinf(value) else f"{value:.{digits}f}"


_BOOT_FLOATS = {
    f"mae_bps_{MODEL_ID}": 1,
    "mae_bps_B1": 1,
    "diff_bps": 1,
    "ci95_lo": 1,
    "ci95_hi": 1,
    "cluster_ci95_lo": 1,
    "cluster_ci95_hi": 1,
}


def _bootstrap_block(table: pd.DataFrame, where: str) -> list[str]:
    """Markdown for a paired-bootstrap table of MAE(model) - MAE(B1)."""
    if table.empty:
        return []
    return [
        f"Paired bootstrap, {where}: `diff_bps` = MAE({MODEL_ID}) - MAE(B1) on the same "
        f"bond-day rows (negative = model better). `ci95` resamples bond-day rows "
        f"({N_BOOT:,} draws, seed fixed); `cluster_ci95` resamples whole ISINs and is the "
        "conservative one, because bond-days of one ISIN are correlated. A difference is "
        "significant when its interval excludes 0. `never` has n=0: B1 has no quote there.",
        "",
        _md_table(table.reset_index(drop=True), _BOOT_FLOATS),
    ]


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


def _intervals_for_subset(
    fitted: CalibratedModel,
    subset: pd.DataFrame,
    y_hat: pd.Series,
    sigma: pd.Series,
    keys: pd.Series,
    design: SelectedDesign,
    *,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    if design.conformal_method == "rolling":
        lo, hi, _ = apply_rolling_path(
            list(fitted.score_history),
            subset["valuation_date"],
            y_hat,
            sigma,
            keys,
            subset["target_yield_pct"],
            window_days=design.window_days,
            alpha=alpha,
        )
        return lo, hi
    lo, hi, _ = apply_aci_path(
        fitted.conformal,
        y_hat,
        sigma,
        keys,
        subset["target_yield_pct"],
        days=subset["valuation_date"],
        state=init_aci(alpha=alpha, gamma=design.gamma),
        alpha=alpha,
        gamma=design.gamma,
    )
    return lo, hi


def evaluate_model_on_test(
    bundle: FitBundle,
    master: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    alpha: float = DEFAULT_ALPHA,
) -> ModelReportResult:
    """Score TEST once with the design chosen on pre-test folds."""
    frame = bundle.panel
    split = bundle.split
    design = bundle.design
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

    # Staleness MAE on the full OTC TEST fold (not just STALE/COLD regimes), so
    # 1-day prints appear. Use the STALE-regime GBM (all train ISINs) and normal B1.
    stale_fit = bundle.by_regime[REGIME_STALE]
    stale_base = _fit_baseline_matrix(train, REGIME_STALE, masks.cold_start_isins)
    full_test = test.copy()
    full_test["pred_b1"] = predict_b1(full_test, force_abstain=False)
    full_test["pred_b3"] = predict_b3(full_test, stale_base)
    gbm_hat, _sig, anchored = predict_with_anchors(stale_fit.gbm, full_test)
    full_test["pred_gbm"] = gbm_hat
    full_test["pred_anchor"] = anchored[COLS.yield_pct]
    full_test["staleness_bucket"] = staleness_bucket(
        full_test["days_since_last_trade"], full_test["never_traded"]
    )
    pred_cols = {
        "B1": "pred_b1",
        "B3": "pred_b3",
        ANCHOR_ID: "pred_anchor",
        MODEL_ID: "pred_gbm",
    }
    test_staleness = staleness_mae_table(full_test, pred_cols=pred_cols)
    test_bootstrap = mae_difference_table(
        full_test.loc[common_rows(full_test, pred_cols.values())],
        model_col="pred_gbm",
        base_col="pred_b1",
        model_name=MODEL_ID,
        base_name="B1",
        bucket_col="staleness_bucket",
        buckets=STALENESS_BUCKETS,
    )
    train_buckets = staleness_bucket(train["days_since_last_trade"], train["never_traded"])
    counts = train_buckets.value_counts().reindex(list(STALENESS_BUCKETS), fill_value=0)
    train_bucket_counts = pd.DataFrame(
        {
            "staleness_bucket": list(STALENESS_BUCKETS),
            "train_rows": counts.to_numpy(dtype=int),
            "share_pct": 100.0 * counts.to_numpy(dtype=float) / max(int(counts.sum()), 1),
        }
    )

    # Day-to-day change of the market factor on TRAIN days (how noisy the adjustment is).
    change = daily_market_factor(train).diff().abs().dropna() * 100.0
    factor_change_bps = {
        "n_days": float(len(change)),
        "median": float(change.median()) if len(change) else float("nan"),
        "p90": float(change.quantile(0.9)) if len(change) else float("nan"),
        "max": float(change.max()) if len(change) else float("nan"),
    }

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
        # Mondrian groups come from what the model is allowed to see (cold start: masked).
        view = regime_view(subset, regime)
        keys = mondrian_key(view["liquidity_bucket"], view["rating_band"], view["segment"])
        lower, upper = _intervals_for_subset(
            fitted, subset, y_hat, sigma, keys, design, alpha=alpha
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

            # Unbounded yield intervals (ACI at level zero) have no finite price image.
            price_iv = yield_interval_to_price(
                frame_s,
                np.where(np.isfinite(lo_s), lo_s, np.nan),
                np.where(np.isfinite(hi_s), hi_s, np.nan),
                master,
            )
            p_true = prices_from_yields(frame_s, pd.Series(y_s, index=frame_s.index), master)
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
                            "yield_coverage_finite_price": y_cov_fp,
                            "price_coverage_finite_price": p_cov_fp,
                            "interval_coverage": empirical_coverage(y_s, lo_s, hi_s),
                            "mean_width_pct": mean_width(lo_s, hi_s),
                            "share_infinite": share_infinite(lo_s, hi_s),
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
        design=design,
        test_staleness=test_staleness,
        test_bootstrap=test_bootstrap,
        train_bucket_counts=train_bucket_counts,
        factor_change_bps=factor_change_bps,
    )


def _abstention_three_ways(abstention: AbstentionSummary) -> list[str]:
    row_share = (
        abstention.rows_abstained / abstention.rows_total if abstention.rows_total else 0.0
    )
    return [
        "## Abstention (three ways)",
        "",
        "| unit | abstained | total | share |",
        "|---|---|---|---|",
        f"| bonds | {abstention.bonds_abstained:,} | {abstention.bonds_total:,} | "
        f"{abstention.bond_share:.1%} |",
        f"| bond-day rows | {abstention.rows_abstained:,} | {abstention.rows_total:,} | "
        f"{row_share:.1%} |",
        f"| individual trades (sum of num_trades) | {abstention.trades_abstained:,.0f} | "
        f"{abstention.trades_total:,.0f} | {abstention.trade_share:.1%} |",
        "",
        f"**{abstention.headline()}**",
        "",
    ]


def _conformal_label(design: SelectedDesign) -> str:
    if design.conformal_method == "aci":
        return f"ACI, gamma={design.gamma}"
    return f"rolling window, W={design.window_days} days"


def _what_changed(design: SelectedDesign) -> list[str]:
    config = design.config
    return [
        "## What changed after seeing run 1 and why",
        "",
        "This is run 3. Earlier reports are kept unchanged: "
        "`reports/model_vs_baselines_run1.md` and `reports/model_vs_baselines_run2.md` "
        "(figure `reports/mae_vs_staleness_run2.png`). Every choice below was made on "
        "pre-test folds (train + calibration days) only.",
        "",
        "**Caveat on the TEST fold.** No TEST number was used to pick a setting, but this is "
        "the third report on the same five TEST days, and the *direction* of the work (anchor "
        "on the last print after run 1, focus on stale buckets after run 2) came from reading "
        "the earlier TEST tables. The TEST numbers here are therefore mildly optimistic as an "
        "estimate of out-of-sample error, and no further tuning is done after this run.",
        "",
        "**Run 1 -> run 2.** Run 1 residualised against the B3 matrix and lost to B1 on STALE. "
        "Run 2 anchored on the market-adjusted last yield when the last trade was within N "
        "days (N chosen on pre-test folds), added rolling-window conformal next to ACI, and "
        "reported MAE by staleness bucket. It beat B1 on fresh prints and lost at 4+ days.",
        "",
        "**Run 2 -> run 3.**",
        "",
        "* **No staleness cutoff.** The anchor is the market-adjusted last yield whenever the "
        "bond has a past reported yield; only bonds without one use B3. New features: "
        "`anchor_minus_peer_bps` (anchor minus the B3 peer-bucket quote), `staleness_days` "
        "(age of the print behind the anchor) and `prior_trade_count`.",
        "* **Anchor factor alignment fixed.** Run 2 read the factor at the last trade one "
        "trading day early and from a table built on the fitting rows only, so the "
        "adjustment was wrong for prints that fell just before a fold boundary. The factor at "
        "the last print is now the as-of factor of the first valuation day after it.",
        f"* **Hyper-parameters chosen on stale rows.** The remaining choice (loss, number of "
        f"trees, staleness monotone constraint) is `{config.name}`, picked by MAE on the "
        f"{' and '.join(STALE_SELECTION_BUCKETS)} buckets over {N_ORIGINS} pre-test origin "
        "days, not by overall MAE.",
        "* **ACI bug fixed.** ACI applied one update per bond-day row, all at once at the end "
        "of each day. With hundreds of rows a day the level jumped between its two clip "
        "bounds on alternate days (cover nearly everything, then nearly nothing), and the "
        "clipping made gamma irrelevant. ACI now takes one step per valuation day on the "
        "day's miss rate, is not clipped, and returns an unbounded interval when its level "
        "reaches zero. `tests/uncertainty/test_adaptive.py` proves the long-run miss rate "
        "converges to alpha under a known shift.",
        "* **ACI vs rolling redone on equal terms.** Both now start from the same "
        f"out-of-sample scores ({N_SEED_DAYS} seed days) and are compared on the last "
        f"{N_EVAL_DAYS} pre-test days. Run 2 seeded both with in-sample scores. "
        f"**Kept for TEST: {_conformal_label(design)}.** The rolling history for TEST is "
        "seeded with calibration-fold scores only (run 2 also used in-sample train scores).",
        "* **Cold-start leak closed.** In runs 1 and 2 the cold-start model still saw the "
        "held-out bond's own last yield and trade counts while B1 was forced to abstain, so "
        "those cold-start model numbers were too good and are **not comparable** with this "
        "run. The cold-start model now has every own-history input blanked in training, "
        "calibration and prediction.",
        f"* **Significance.** Paired bootstrap ({N_BOOT:,} resamples of bond-day rows, plus a "
        "bootstrap that resamples whole ISINs) for MAE(model) - MAE(B1), overall and per "
        "staleness bucket.",
        "",
    ]


def _boot_row(table: pd.DataFrame, bucket: str) -> pd.Series | None:
    if table.empty:
        return None
    part = table[table["staleness_bucket"] == bucket]
    return None if part.empty or int(part.iloc[0]["n"]) == 0 else part.iloc[0]


def _mae_of(table: pd.DataFrame, bucket: str, name: str) -> float:
    part = table[table["staleness_bucket"] == bucket]
    col = f"mae_bps_{name}"
    return float(part.iloc[0][col]) if not part.empty and col in part.columns else float("nan")


def _names(buckets: list[str]) -> str:
    return ", ".join(f"`{b}`" for b in buckets) if buckets else "none"


def _stale_verdict(result: ModelReportResult) -> list[str]:
    """Plain statement, from the bootstrap tables, of how the model fares against B1 at 4+ days.

    Both evidence sets are read: the pre-test origin folds (more rows; the design was chosen
    there) and TEST. A bucket counts as a loss only where its interval excludes zero.
    """
    lines = ["## 4. Does the model still lose to B1 at 4+ days?", ""]
    b1_better = "B1 better"
    sources = (("pre-test folds", result.design.bootstrap), ("TEST", result.test_bootstrap))
    higher: dict[str, list[str]] = {}
    significant: dict[str, list[str]] = {}
    model_wins: dict[str, list[str]] = {}
    for label, table in sources:
        higher[label], significant[label], model_wins[label] = [], [], []
        for bucket in STALE_SELECTION_BUCKETS:
            row = _boot_row(table, bucket)
            if row is None:
                lines.append(f"* {label}, `{bucket}`: no common rows.")
                continue
            diff = float(row["diff_bps"])
            if diff > 0:
                higher[label].append(bucket)
            if str(row["verdict"]) == b1_better:
                significant[label].append(bucket)
            if str(row["verdict"]) == f"{MODEL_ID} better":
                model_wins[label].append(bucket)
            lines.append(
                f"* {label}, `{bucket}` (n={int(row['n'])}, {int(row['n_isins'])} ISINs): "
                f"MAE `{MODEL_ID}` {_fmt(float(row[f'mae_bps_{MODEL_ID}']))} vs B1 "
                f"{_fmt(float(row['mae_bps_B1']))} bps, difference {_fmt(diff)} bps, 95% CI "
                f"[{_fmt(float(row['ci95_lo']))}, {_fmt(float(row['ci95_hi']))}]: "
                f"**{row['verdict']}** (resampling ISINs "
                f"[{_fmt(float(row['cluster_ci95_lo']))}, "
                f"{_fmt(float(row['cluster_ci95_hi']))}]: {row['cluster_verdict']})."
            )
    lines.append("")
    pre, test = "pre-test folds", "TEST"
    if not higher[pre] and not higher[test]:
        lines.append(
            "The model does not have a higher MAE than B1 in either stale bucket, on the "
            "pre-test folds or on TEST. Read the intervals above before calling that a win."
        )
        lines.append("")
        return lines

    if significant[pre] or significant[test]:
        head = (
            "**Yes.** B1 is significantly better than the model on stale bonds in at least "
            "one evidence set"
        )
    else:
        head = (
            "**Unclear.** The model has the higher MAE in a stale bucket, but no difference "
            "is significant"
        )
    if not (model_wins[pre] or model_wins[test]):
        head += ", and the model is not significantly better than B1 in any stale bucket"
    lines.append(head + ". It is reported as is; nothing was retuned after seeing it.")
    lines.append("")
    lines.append(
        f"* Pre-test folds: B1 is significantly better in {_names(significant[pre])}; the "
        f"model has the higher MAE in {_names(higher[pre])}."
    )
    lines.append(
        f"* TEST: B1 is significantly better in {_names(significant[test])}; the model has "
        f"the higher MAE in {_names(higher[test])}; the model is significantly better in "
        f"{_names(model_wins[test])}."
    )
    flipped = sorted(set(higher[pre]) ^ set(higher[test]))
    if flipped:
        lines.append(
            f"* The sign of the difference changes between the pre-test folds and TEST in "
            f"{_names(flipped)}. Where the TEST interval includes zero that is what noise "
            "looks like; it is not evidence that the stale-bucket problem is fixed."
        )
    lines.append("")
    lines.append("Why the model does not beat carry-forward on stale bonds:")
    lines.append("")
    losing = list(STALE_SELECTION_BUCKETS)
    stale_share = float(
        result.train_bucket_counts.loc[
            result.train_bucket_counts["staleness_bucket"].isin(STALE_SELECTION_BUCKETS),
            "share_pct",
        ].sum()
    )
    fresh_share = float(
        result.train_bucket_counts.loc[
            result.train_bucket_counts["staleness_bucket"] == STALENESS_BUCKETS[0], "share_pct"
        ].sum()
    )
    lines.append(
        f"* **Few stale examples to learn from.** {_fmt(stale_share)}% of training rows are "
        f"4+ days stale against {_fmt(fresh_share)}% that traded the day before (section "
        "3), so the correction is fitted mostly on fresh prints."
    )
    tables = (("pre-test", result.design.staleness_mae), ("TEST", result.test_staleness))
    for bucket in losing:
        parts = [
            f"{label} B1 {_fmt(_mae_of(table, bucket, 'B1'))} / bare anchor "
            f"{_fmt(_mae_of(table, bucket, ANCHOR_ID))} / model "
            f"{_fmt(_mae_of(table, bucket, MODEL_ID))}"
            for label, table in tables
            if not table.empty
        ]
        lines.append(f"* `{bucket}`, MAE in bps: {'; '.join(parts)}.")
    lines.append(
        "* **Reading those rows.** Where the bare anchor is above B1, the market-factor "
        "adjustment by itself made carry-forward worse; where the model is below the bare "
        "anchor, the learned correction won some of that back."
    )
    fc = result.factor_change_bps
    lines.append(
        "* **The market factor is noisy.** It is the volume-weighted median yield of "
        "whichever high-grade bonds traded that day, so part of its day-to-day change is a "
        f"change in the mix of bonds. On the {int(fc['n_days'])} TRAIN day-to-day changes "
        f"its absolute move has median {_fmt(fc['median'])} bps, 90th percentile "
        f"{_fmt(fc['p90'])} bps and maximum {_fmt(fc['max'])} bps. The anchor adds that move "
        f"to every print older than one trading day; the `{ANCHOR_ID}` column in section 3 "
        "shows the effect before any learned correction."
    )
    lines.append(
        "* **What moves a stale bond is mostly not in the features.** Between two prints "
        "several days apart the yield change is dominated by bond-specific repricing (a "
        "different counterparty, lot size or credit news). One high-grade market factor and "
        "rating/tenor peers are unlikely to explain much of it. This is an interpretation, "
        "not something this report measures."
    )
    lines.append(
        f"* **Short history.** The whole sample is {len(result.split.trading_days)} trading "
        "days, so a bond that is 10+ days stale has few earlier prints and its own "
        "volatility and trade-count features are thin exactly where they are needed."
    )
    lines.append("")
    wins = [
        str(r["staleness_bucket"])
        for _, r in result.test_bootstrap.iterrows()
        if str(r["verdict"]) == f"{MODEL_ID} better" and r["staleness_bucket"] != "ALL"
    ]
    closing = (
        "Buckets where the model is significantly better than B1 on TEST (row bootstrap): "
        f"{_names(wins)}."
    )
    if not any(w in STALE_SELECTION_BUCKETS for w in wins):
        closing += (
            " None of them is a stale bucket, so at 4+ days carry-forward B1 remains the "
            "safer point estimate."
        )
    lines.append(closing)
    lines.append("")
    return lines


def _coverage_check(result: ModelReportResult, *, alpha: float = DEFAULT_ALPHA) -> list[str]:
    """Flag every regime x scope whose TEST interval coverage is off target."""
    if result.coverage.empty or "kind" not in result.coverage.columns:
        return []
    rows = result.coverage[result.coverage["kind"] == "price_vs_yield"]
    if rows.empty or "interval_coverage" not in rows.columns:
        return []
    target = 1.0 - alpha
    lines = [
        f"### Coverage check at {target:.0%} (tolerance {COVERAGE_TOLERANCE:.0%})",
        "",
    ]
    under: list[str] = []
    for _, row in rows.iterrows():
        gap = float(row["interval_coverage"]) - target
        if gap < -COVERAGE_TOLERANCE:
            status = "UNDER-COVERS (intervals too narrow)"
            under.append(str(row["regime"]))
        elif gap > COVERAGE_TOLERANCE:
            status = "over-covers (intervals too wide)"
        else:
            status = "on target"
        lines.append(
            f"* {row['regime']} / `{row['scope']}` (n={int(row['n'])}): "
            f"{_fmt(float(row['interval_coverage']), 3)}, {_fmt(100.0 * gap)} points from "
            f"target: **{status}**."
        )
    lines.append("")
    if REGIME_COLD_START in under:
        lines.append(
            "The cold-start intervals are too narrow and this run does not fix it. Likely "
            "cause: the bonds used to calibrate the cold-start model were also in its "
            "training rows (on earlier days), while the TEST cold-start bonds were never "
            "seen, so calibration residuals understate TEST residuals. Calibrating on a "
            "second set of bonds held out of training would test that explanation."
        )
        lines.append("")
    return lines


def render_model_report(
    result: ModelReportResult,
    *,
    cal_n_by_regime: dict[str, int],
    figure_name: str = "calibration_curve.png",
    staleness_figure: str = "mae_vs_staleness.png",
) -> str:
    """Markdown for ``reports/model_vs_baselines.md``."""
    split = result.split
    design = result.design
    lines: list[str] = [
        "# Model vs baselines",
        "",
        "Generated by `python -m yubi_valuation.eval.model_report`. Numbers come from code. "
        "TEST is read **once**. Design choices use pre-test rolling-origin folds only.",
        "",
    ]
    lines.extend(_abstention_three_ways(result.abstention))
    lines.extend(_what_changed(design))

    lines.extend(
        [
            "## 1. Setup",
            "",
            f"* Point model: `{MODEL_ID}`, a LightGBM residual to the market-adjusted "
            "last-yield anchor (any age), else B3; config "
            f"`{design.config.name}`; seed 42.",
            f"* Uncertainty on TEST: **{_conformal_label(design)}**; Mondrian groups "
            "`liquidity|rating|segment` with pooled fallback.",
            f"* Target miscoverage alpha={DEFAULT_ALPHA}.",
            "* COLD-START: the model is blind to the held-out bond's own history (anchor = "
            "B3), matching B1's forced abstention.",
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
            "### Pre-test design search",
            "",
        ]
    )
    for note in design.notes:
        lines.append(f"* {note}")
    lines.append("")
    if not design.config_search.empty:
        lines.append("#### Point hyper-parameters (pre-test origins, common rows)")
        lines.append("")
        lines.append(
            f"Ranked by `mae_stale_bps`: MAE on the {' + '.join(STALE_SELECTION_BUCKETS)} "
            "buckets. B1, B3 and the bare anchor are references, not candidates."
        )
        lines.append("")
        lines.append(
            _md_table(
                design.config_search.reset_index(drop=True),
                {"mae_stale_bps": 1, "mae_all_bps": 1},
            )
        )
    if not design.conformal_search.empty:
        lines.append("#### ACI vs rolling conformal (pre-test, out-of-sample seed)")
        lines.append("")
        lines.append(
            f"Target coverage {1.0 - DEFAULT_ALPHA:.0%}. Rule: among selectable rows within "
            f"{COVERAGE_TOLERANCE:.0%} of the target, the lowest Winkler score. Not "
            "selectable: `static` (no adaptation, a reference) and ACI steps above "
            f"alpha/(1-alpha) = {max_stable_gamma(DEFAULT_ALPHA):.3f}, where a single all-miss "
            "day would make every interval unbounded the next day. `share_infinite` is the "
            "share of intervals ACI left unbounded."
        )
        lines.append("")
        search = design.conformal_search
        cov = search["coverage"].to_numpy(dtype=float)
        wink = search["winkler"].to_numpy(dtype=float)
        lines.append(
            f"How much this table can tell: coverage spans {_fmt(float(np.nanmin(cov)), 3)} "
            f"to {_fmt(float(np.nanmax(cov)), 3)} and the Winkler score "
            f"{_fmt(float(np.nanmin(wink)), 3)} to {_fmt(float(np.nanmax(wink)), 3)} "
            "across all rows, "
            f"over {N_EVAL_DAYS} days. ACI's guarantee is in the number of daily steps, and "
            f"{N_EVAL_DAYS} steps is too few for it to separate from the static interval. "
            "Treat the selected row as a tie-break, not as evidence that one method is better."
        )
        lines.append("")
        lines.append(
            _md_table(
                design.conformal_search[
                    [
                        c
                        for c in (
                            "method",
                            "gamma",
                            "window_days",
                            "coverage",
                            "abs_cov_gap",
                            "min_day_coverage",
                            "max_day_coverage",
                            "mean_width_pct",
                            "share_infinite",
                            "winkler",
                            "n",
                            "n_days",
                            "selectable",
                            "selected",
                        )
                        if c in design.conformal_search.columns
                    ]
                ].reset_index(drop=True),
                {
                    "gamma": 2,
                    "window_days": 0,
                    "coverage": 3,
                    "abs_cov_gap": 3,
                    "min_day_coverage": 3,
                    "max_day_coverage": 3,
                    "mean_width_pct": 3,
                    "share_infinite": 3,
                    "winkler": 3,
                },
            )
        )

    lines.append("### Mondrian fallbacks")
    lines.append("")
    lines.append(
        f"STALE cal n~{cal_n_by_regime.get(REGIME_STALE, 0)}. Groups below the minimum "
        "size use the pooled quantile."
    )
    lines.append("")
    if result.fallback_groups:
        lines.append(f"Fallbacks ({len(result.fallback_groups)} groups):")
        lines.append("")
        for g in result.fallback_groups:
            lines.append(f"* `{g}`")
        lines.append("")
    else:
        lines.append("No groups fell back to the pooled quantile.")
        lines.append("")

    lines.append("## 2. Point estimate vs B1 / B2 / B3 (TEST)")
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

    lines.append("## 3. MAE vs staleness (common rows)")
    lines.append("")
    lines.append(
        f"B1, B3, the bare anchor and `{MODEL_ID}` scored on the **intersection** of rows "
        "where all of them have a prediction (bucket = days since the bond's last trade). "
        f"`{ANCHOR_ID}` is the model's starting point before the learned correction. "
        f"Figure: `reports/{staleness_figure}`. `winner` is the lowest MAE in the row; "
        "whether a gap to B1 is more than noise is in the bootstrap tables."
    )
    lines.append("")
    if not design.staleness_mae.empty:
        lines.append(f"### Pre-test origins ({N_ORIGINS} days, design time)")
        lines.append("")
        lines.append(
            _md_table(
                design.staleness_mae.reset_index(drop=True),
                {
                    c: 1
                    for c in design.staleness_mae.columns
                    if c.startswith("mae_bps_")
                },
            )
        )
        lines.extend(_bootstrap_block(design.bootstrap, "pre-test origins"))
    if not result.test_staleness.empty:
        lines.append("### TEST")
        lines.append("")
        lines.append(
            _md_table(
                result.test_staleness.reset_index(drop=True),
                {
                    c: 1
                    for c in result.test_staleness.columns
                    if c.startswith("mae_bps_")
                },
            )
        )
        lines.extend(_bootstrap_block(result.test_bootstrap, "TEST"))
    if not result.train_bucket_counts.empty:
        lines.append("### Training rows by staleness bucket")
        lines.append("")
        lines.append(_md_table(result.train_bucket_counts, {"share_pct": 1}))

    lines.extend(_stale_verdict(result))

    lines.append("## 5. Where the model does not win (regime tables)")
    lines.append("")
    lines.append(
        "The regime tables in section 2 score each method on the rows where it has a "
        "prediction (`n`, `n_missing_pred`), so B1 can be on fewer rows than the model. The "
        "like-for-like comparison on common rows, with intervals, is section 3."
    )
    lines.append("")
    if result.honesty_notes:
        lines.append("No test-set retuning was done to hide these.")
        lines.append("")
        for note in result.honesty_notes:
            lines.append(f"* {note}")
        lines.append("")
    else:
        lines.append(
            f"`{MODEL_ID}` matched or beat B1/B2/B3 on MAE (bps) in every regime x scope "
            "ALL slice."
        )
        lines.append("")

    lines.append("## 6. Uncertainty calibration (TEST)")
    lines.append("")
    lines.append(
        f"Coverage at {', '.join(str(int(100 * x)) + '%' for x in NOMINAL_LEVELS)} below is "
        "for the **static** Mondrian quantile fitted on the calibration fold (the calibration "
        f"curve, figure `reports/{figure_name}`). The conditional and price tables after it "
        f"use the method kept for TEST ({_conformal_label(design)}) at "
        f"{1.0 - DEFAULT_ALPHA:.0%}."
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

    lines.append(
        f"### Conditional coverage by liquidity "
        f"(n shown; n < {MIN_COVERAGE_N} => `{INSUFFICIENT_SAMPLE}`)"
    )
    lines.append("")
    if not result.coverage.empty and "kind" in result.coverage.columns:
        cond = result.coverage[
            (result.coverage["kind"] == "conditional")
            & (result.coverage["scope"] == SCOPE_ALL)
            & (result.coverage["slice"] == "liquidity_bucket")
        ].copy()
        # Present coverage only when status is ok.
        if "coverage_status" in cond.columns:
            display = cond.copy()

            def _cov_cell(row: pd.Series) -> str:
                if str(row.get("coverage_status")) != "ok":
                    return INSUFFICIENT_SAMPLE
                return _fmt(float(row.get("coverage", float("nan"))), 3)

            display["coverage_reported"] = [_cov_cell(r) for _, r in display.iterrows()]
            show_cols = [
                c
                for c in (
                    "regime",
                    "group",
                    "n",
                    "coverage_reported",
                    "mean_width_pct",
                    "winkler",
                    "coverage_status",
                )
                if c in display.columns
            ]
            lines.append(
                _md_table(
                    display[show_cols].reset_index(drop=True),
                    {"mean_width_pct": 3, "winkler": 3},
                )
            )
        else:
            show_cols = [
                c
                for c in ("regime", "group", "n", "coverage", "mean_width_pct", "winkler")
                if c in cond.columns
            ]
            lines.append(
                _md_table(
                    cond[show_cols].reset_index(drop=True),
                    {"coverage": 3, "mean_width_pct": 3, "winkler": 3},
                )
            )
    else:
        lines.append("_(no conditional coverage rows)_")
        lines.append("")

    lines.append("### Price vs yield coverage")
    lines.append("")
    lines.append(
        "Clean price is monotone decreasing in yield, so price-interval coverage equals "
        "yield-interval coverage on finite-price rows "
        "(`tests/uncertainty/test_price_interval.py`)."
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
                "interval_coverage",
                "yield_coverage_finite_price",
                "price_coverage_finite_price",
                "mean_width_pct",
                "share_infinite",
                "winkler",
            )
            if c in pv.columns
        ]
        lines.append(
            _md_table(
                pv[cols].reset_index(drop=True),
                {
                    "interval_coverage": 3,
                    "yield_coverage_finite_price": 3,
                    "price_coverage_finite_price": 3,
                    "mean_width_pct": 3,
                    "share_infinite": 3,
                    "winkler": 3,
                },
            )
        )

    lines.extend(_coverage_check(result))

    lines.append("## 7. Notes")
    lines.append("")
    lines.append(
        "* Exchangeability fails in this market; ACI and rolling conformal are both causal "
        "(labels only from days strictly before the valuation day)."
    )
    lines.append(
        "* `wider_uncertainty` rows inflate sigma_hat by 1.5x before the conformal scale."
    )
    lines.append(
        "* Mistakes made by the AI assistant while building this, including the ACI bug and "
        "the cold-start leak, are logged in `docs/ai_audit_notes.md`."
    )
    lines.append("")
    return "\n".join(lines)


def _calibration_curve_for_figure(result: ModelReportResult) -> pd.DataFrame:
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
    staleness_figure: Path | None = None,
) -> ModelReportResult:
    """Load data, design-search + fit under leak guard, score TEST once, write reports."""
    trades = read_trades(processed / "trades.csv")
    master = read_bond_master(processed / "bond_master.csv")
    panel = build_panel(trades, master)
    frame, split = prepare_otc_panel(panel, n_test=n_test, n_calibration=n_calibration)
    test = frame[(frame["fold"] == "test") & (frame["segment"] == "otc")]
    masks = regime_masks(test)

    with allow_folds("train", "calibration"):
        train_cal = frame[frame["fold"].isin(("train", "calibration"))].copy()
        otc_pre = train_cal[
            (train_cal["segment"] == "otc") & train_cal["target_yield_pct"].notna()
        ].copy()
        design = run_design_search(otc_pre, split)
        bundle = fit_and_calibrate(
            train_cal, split, masks.cold_start_isins, design=design
        )

    bundle = FitBundle(
        split=bundle.split,
        panel=frame,
        by_regime=bundle.by_regime,
        cold_start_isins=bundle.cold_start_isins,
        design=bundle.design,
    )
    result = evaluate_model_on_test(bundle, master, trades)

    fig_path = figure or (report.parent / "calibration_curve.png")
    stale_path = staleness_figure or (report.parent / "mae_vs_staleness.png")
    curve = _calibration_curve_for_figure(result)
    plot_calibration_curve(curve, fig_path, title="STALE / all_supported calibration curve")
    # Prefer TEST staleness for the figure; fall back to pre-test design table.
    stale_table = (
        result.test_staleness
        if not result.test_staleness.empty
        else result.design.staleness_mae
    )
    plot_mae_vs_staleness(stale_table, stale_path, title="TEST MAE vs staleness (common rows)")

    cal_n = {r: bundle.by_regime[r].cal_n for r in bundle.by_regime}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        render_model_report(
            result,
            cal_n_by_regime=cal_n,
            figure_name=fig_path.name,
            staleness_figure=stale_path.name,
        ),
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
    parser.add_argument(
        "--staleness-figure", type=Path, default=Path("reports/mae_vs_staleness.png")
    )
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
        staleness_figure=args.staleness_figure,
    )
    print(
        f"wrote {args.report}, {args.figure}, {args.staleness_figure} "
        f"(config={result.design.config.name}, conformal={result.design.conformal_method}, "
        f"fallbacks={len(result.fallback_groups)}; "
        f"honesty_notes={len(result.honesty_notes)}; "
        f"pred_rows={len(result.predictions):,})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
