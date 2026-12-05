r"""Rolling-origin validation on pre-test days only (train + calibration).

Every open design choice is made here and **never** on the TEST fold:

* **Point model.** The anchor rule is fixed (carry whenever a past yield exists, else B3).
  The remaining hyper-parameters (:data:`CONFIG_CANDIDATES`) are ranked by pooled MAE on the
  **stale buckets** ``4_10d`` and ``10plus`` over the origin days, on rows where B1, B3 and
  every candidate have a prediction. Each origin day is predicted by a model fitted on days
  strictly before the first day of its refit block.
* **Uncertainty.** The pre-test days are cut in three consecutive blocks
  ``fit | seed | eval``. The model is fitted on ``fit``; its out-of-sample scores on ``seed``
  are the common starting point of ACI (fixed Mondrian bag, daily update of the level) and
  of rolling conformal (bag = last ``W`` labelled days). Both are then run causally over
  ``eval``. This mirrors production (train | calibration | test) and replaces the earlier
  comparison, which seeded both methods with in-sample scores.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from yubi_valuation.eval.bootstrap import mae_difference_table
from yubi_valuation.eval.leak_guard import assert_no_test_rows
from yubi_valuation.eval.metrics import yield_errors_bps
from yubi_valuation.eval.splits import TimeSplit
from yubi_valuation.models.anchor import (
    COLS,
    STALE_SELECTION_BUCKETS,
    STALENESS_BUCKETS,
    staleness_bucket,
)
from yubi_valuation.models.baselines import fit_matrix, predict_b1, predict_b3
from yubi_valuation.models.gbm import (
    CONFIG_CANDIDATES,
    DEFAULT_CONFIG,
    MODEL_ID,
    GBMConfig,
    fit_residual_gbm,
    predict_with_anchors,
)
from yubi_valuation.uncertainty.adaptive import (
    DEFAULT_GAMMA,
    GAMMA_CANDIDATES,
    apply_aci_path,
    init_aci,
)
from yubi_valuation.uncertainty.conformal import DEFAULT_ALPHA, normalised_scores
from yubi_valuation.uncertainty.diagnostics import (
    empirical_coverage,
    mean_width,
    share_infinite,
    winkler_score,
)
from yubi_valuation.uncertainty.mondrian import fit_mondrian, mondrian_key, predict_mondrian
from yubi_valuation.uncertainty.rolling import (
    DEFAULT_WINDOW,
    W_CANDIDATES,
    ScoreRecord,
    apply_rolling_path,
)

# Point search: last N_ORIGINS pre-test days, one refit per REFIT_EVERY days.
N_ORIGINS = 10
REFIT_EVERY = 2
MIN_FIT_DAYS = 8
# Conformal search: fit | seed | eval blocks.
N_SEED_DAYS = 5
N_EVAL_DAYS = 7
# A method is "on target" when its coverage is within this distance of 1 - alpha; among
# on-target methods the lowest Winkler score wins. With about seven eval days the day-to-day
# spread of coverage is a few points, so finer ranking by coverage gap would be noise.
COVERAGE_TOLERANCE = 0.02
WIDER_UNCERTAINTY_MULT = 1.5
ANCHOR_ID = "anchor"


@dataclass
class SelectedDesign:
    """Design choices made on pre-test folds."""

    config: GBMConfig
    gamma: float
    window_days: int
    conformal_method: str  # "aci" | "rolling"
    config_search: pd.DataFrame
    conformal_search: pd.DataFrame
    staleness_mae: pd.DataFrame
    bootstrap: pd.DataFrame
    notes: list[str] = field(default_factory=list)


def pretest_days(split: TimeSplit) -> tuple[pd.Timestamp, ...]:
    """Ordered train + calibration days (never TEST)."""
    return tuple(sorted([*split.train_days, *split.calibration_days]))


def origin_days(
    days: tuple[pd.Timestamp, ...],
    *,
    n_origins: int = N_ORIGINS,
    min_fit_days: int = MIN_FIT_DAYS,
) -> tuple[pd.Timestamp, ...]:
    """Validation origins: the last ``n_origins`` days with enough history before them."""
    eligible = [d for i, d in enumerate(days) if i >= min_fit_days]
    if not eligible:
        return ()
    return tuple(eligible[-n_origins:])


def _mae_bps(y_true: pd.Series, y_pred: pd.Series) -> float:
    err = yield_errors_bps(y_true, y_pred)
    err = err[np.isfinite(err)]
    return float(np.mean(np.abs(err))) if err.size else float("nan")


# Extra scale for a fully illiquid bond relative to a fully liquid one (all else equal).
LIQUIDITY_WIDTH_K = 0.5


def scale_sigma(frame: pd.DataFrame, sigma: pd.Series) -> pd.Series:
    r"""Inflate sigma for uncertain coupon frequency and for lower liquidity.

    * ``wider_uncertainty`` rows (modal coupon frequency) get a 1.5x factor.
    * ``liquidity_score`` in :math:`[0,1]` multiplies by
      :math:`1 + k(1 - \ell)` with :math:`k=` :data:`LIQUIDITY_WIDTH_K`, so a lower
      liquidity score never shrinks the scale when everything else is equal.
    """
    out = sigma.astype(float).copy()
    if "wider_uncertainty" in frame.columns:
        flag = frame["wider_uncertainty"].fillna(0).astype(float) > 0.5
        out = out.where(~flag, out * WIDER_UNCERTAINTY_MULT)
    if "liquidity_score" in frame.columns:
        liq = frame["liquidity_score"].astype(float).fillna(0.0).clip(0.0, 1.0)
        out = out * (1.0 + LIQUIDITY_WIDTH_K * (1.0 - liq.to_numpy(dtype=float)))
    return out


def staleness_mae_table(
    frame: pd.DataFrame,
    *,
    y_true_col: str = "target_yield_pct",
    pred_cols: dict[str, str],
) -> pd.DataFrame:
    """MAE by staleness bucket on rows where **all** listed predictors are finite."""
    work = frame.copy()
    if "staleness_bucket" not in work.columns:
        work["staleness_bucket"] = staleness_bucket(
            work["days_since_last_trade"], work["never_traded"]
        )
    work = work.loc[common_rows(work, pred_cols.values(), y_true_col=y_true_col)]

    def one(label: str, part: pd.DataFrame) -> dict[str, object]:
        row: dict[str, object] = {"staleness_bucket": label, "n": len(part)}
        maes: dict[str, float] = {}
        for name, col in pred_cols.items():
            maes[name] = _mae_bps(part[y_true_col], part[col]) if len(part) else float("nan")
            row[f"mae_bps_{name}"] = maes[name]
        finite = {k: v for k, v in maes.items() if np.isfinite(v)}
        row["winner"] = min(finite, key=lambda k: finite[k]) if finite else "n/a"
        return row

    rows = [one(b, work[work["staleness_bucket"] == b]) for b in STALENESS_BUCKETS]
    rows.append(one("ALL", work))
    return pd.DataFrame(rows)


def common_rows(
    frame: pd.DataFrame,
    pred_cols: Iterable[str],
    *,
    y_true_col: str = "target_yield_pct",
) -> pd.Series:
    """Mask of rows where the target and every column of ``pred_cols`` are present."""
    mask = frame[y_true_col].notna()
    for col in pred_cols:
        mask &= frame[col].notna()
    return mask


def origin_predictions(
    otc: pd.DataFrame,
    split: TimeSplit,
    *,
    configs: tuple[GBMConfig, ...] = CONFIG_CANDIDATES,
    n_origins: int = N_ORIGINS,
    refit_every: int = REFIT_EVERY,
) -> pd.DataFrame:
    """Pooled origin-day predictions: B1, B3, the bare anchor and one column per config.

    Columns: ``pred_b1``, ``pred_b3``, ``pred_anchor`` and ``pred_<config.name>``. Origins
    are grouped in blocks of ``refit_every`` days; a block is predicted by models fitted on
    the pre-test days strictly before the block's first day.
    """
    assert_no_test_rows(otc, split, context="origin_predictions")
    days = pretest_days(split)
    origins = origin_days(days, n_origins=n_origins)
    chunks: list[pd.DataFrame] = []
    for start in range(0, len(origins), max(refit_every, 1)):
        block_days = origins[start : start + max(refit_every, 1)]
        train = otc[otc["valuation_date"] < block_days[0]]
        block = otc[otc["valuation_date"].isin(block_days)].copy()
        if train.empty or block.empty:
            continue
        block["pred_b1"] = predict_b1(block)
        block["pred_b3"] = predict_b3(block, fit_matrix(train))
        for config in configs:
            model = fit_residual_gbm(train, split, config=config, with_sigma=False)
            y_hat, _sigma, anchored = predict_with_anchors(model, block)
            block[f"pred_{config.name}"] = y_hat
            block["pred_anchor"] = anchored[COLS.yield_pct]
        chunks.append(block)
    if not chunks:
        return pd.DataFrame()
    pooled = pd.concat(chunks, ignore_index=True)
    pooled["staleness_bucket"] = staleness_bucket(
        pooled["days_since_last_trade"], pooled["never_traded"]
    )
    return pooled


def select_config(
    pooled: pd.DataFrame,
    *,
    configs: tuple[GBMConfig, ...] = CONFIG_CANDIDATES,
) -> tuple[GBMConfig, pd.DataFrame]:
    """Rank configs by MAE on the stale buckets (common rows); ties keep the earlier config.

    The table also carries the overall MAE and, for reference only, the same numbers for
    B1, B3 and the bare anchor.
    """
    if pooled.empty:
        return DEFAULT_CONFIG, pd.DataFrame()
    cols = ["pred_b1", "pred_b3", "pred_anchor", *[f"pred_{c.name}" for c in configs]]
    common = pooled.loc[common_rows(pooled, cols)]
    stale = common[common["staleness_bucket"].isin(STALE_SELECTION_BUCKETS)]
    rows: list[dict[str, object]] = []
    references = (("B1", "pred_b1"), ("B3", "pred_b3"), (ANCHOR_ID, "pred_anchor"))
    for name, col in (*references, *[(c.name, f"pred_{c.name}") for c in configs]):
        rows.append(
            {
                "candidate": name,
                "role": "reference" if col in dict(references).values() else "config",
                "n_stale": len(stale),
                "mae_stale_bps": _mae_bps(stale["target_yield_pct"], stale[col]),
                "n_all": len(common),
                "mae_all_bps": _mae_bps(common["target_yield_pct"], common[col]),
            }
        )
    table = pd.DataFrame(rows)
    candidates = table[table["role"] == "config"]
    # No stale row among the origins (tiny samples): fall back to the overall MAE.
    metric = "mae_stale_bps" if len(stale) else "mae_all_bps"
    table["ranked_by"] = metric
    ranked = candidates[np.isfinite(candidates[metric])]
    if ranked.empty:
        return DEFAULT_CONFIG, table
    best_name = str(ranked.sort_values(metric, kind="mergesort").iloc[0]["candidate"])
    table["selected"] = table["candidate"].eq(best_name)
    return next(c for c in configs if c.name == best_name), table


def max_stable_gamma(alpha: float) -> float:
    r"""Largest ACI step for which one all-miss day keeps the level positive.

    After a day with miss rate 1 the level is :math:`\alpha + \gamma(\alpha - 1)`, which is
    positive iff :math:`\gamma < \alpha / (1 - \alpha)`.
    """
    return alpha / (1.0 - alpha)


def _interval_row(
    method: str,
    block: pd.DataFrame,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    alpha: float,
    gamma: float = float("nan"),
    window_days: float = float("nan"),
) -> dict[str, object]:
    y = block["target_yield_pct"]
    cov = empirical_coverage(y, lo, hi)
    by_day = [
        empirical_coverage(y.to_numpy()[idx], lo[idx], hi[idx])
        for idx in block.groupby("valuation_date", sort=True).indices.values()
    ]
    return {
        "method": method,
        "gamma": gamma,
        "window_days": window_days,
        "coverage": cov,
        "abs_cov_gap": abs(cov - (1.0 - alpha)) if np.isfinite(cov) else float("nan"),
        "min_day_coverage": float(np.nanmin(by_day)) if by_day else float("nan"),
        "max_day_coverage": float(np.nanmax(by_day)) if by_day else float("nan"),
        "mean_width_pct": mean_width(lo, hi),
        "share_infinite": share_infinite(lo, hi),
        "winkler": winkler_score(y, lo, hi, alpha=alpha),
        "n": int(y.notna().sum()),
        "n_days": len(by_day),
    }


def select_conformal(
    otc: pd.DataFrame,
    split: TimeSplit,
    *,
    config: GBMConfig = DEFAULT_CONFIG,
    gamma_candidates: tuple[float, ...] = GAMMA_CANDIDATES,
    w_candidates: tuple[int, ...] = W_CANDIDATES,
    n_seed_days: int = N_SEED_DAYS,
    n_eval_days: int = N_EVAL_DAYS,
    alpha: float = DEFAULT_ALPHA,
) -> tuple[str, float, int, pd.DataFrame]:
    """Compare ACI and rolling conformal on the ``fit | seed | eval`` pre-test blocks.

    Selection: among selectable candidates whose coverage is within
    :data:`COVERAGE_TOLERANCE` of ``1 - alpha``, the lowest Winkler score; if none is on
    target, the smallest coverage gap. Not selectable: the static Mondrian interval (no
    adaptation, a reference) and ACI steps above :func:`max_stable_gamma`.
    """
    assert_no_test_rows(otc, split, context="select_conformal")
    days = pretest_days(split)
    empty = ("rolling", DEFAULT_GAMMA, DEFAULT_WINDOW, pd.DataFrame())
    if len(days) < n_seed_days + n_eval_days + MIN_FIT_DAYS:
        return empty
    eval_days = days[-n_eval_days:]
    seed_days = days[-(n_seed_days + n_eval_days) : -n_eval_days]
    order = ["valuation_date", "isin"]
    train = otc[otc["valuation_date"] < seed_days[0]]
    seed = otc[otc["valuation_date"].isin(seed_days)].sort_values(order, kind="mergesort")
    block = otc[otc["valuation_date"].isin(eval_days)].sort_values(order, kind="mergesort")
    if train.empty or seed.empty or block.empty:
        return empty

    model = fit_residual_gbm(train, split, config=config)

    def predict(part: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
        y_hat, sigma, _ = predict_with_anchors(model, part)
        keys = mondrian_key(part["liquidity_bucket"], part["rating_band"], part["segment"])
        return y_hat, scale_sigma(part, sigma), keys

    seed_hat, seed_sig, seed_keys = predict(seed)
    seed_scores = normalised_scores(seed["target_yield_pct"], seed_hat, seed_sig)
    seed_records = [
        ScoreRecord(day=pd.Timestamp(d), score=float(s), key=str(k))
        for d, s, k in zip(seed["valuation_date"], seed_scores, seed_keys, strict=True)
        if np.isfinite(s)
    ]
    mondrian = fit_mondrian(seed_scores, seed_keys, alpha=alpha)
    y_hat, sigma, keys = predict(block)

    static, _ = predict_mondrian(mondrian, y_hat, sigma, keys, alpha=alpha)
    rows = [_interval_row("static", block, static.lower, static.upper, alpha=alpha)]
    for gamma in gamma_candidates:
        lo, hi, _ = apply_aci_path(
            mondrian,
            y_hat,
            sigma,
            keys,
            block["target_yield_pct"],
            days=block["valuation_date"],
            state=init_aci(alpha=alpha, gamma=gamma),
        )
        rows.append(_interval_row("aci", block, lo, hi, alpha=alpha, gamma=gamma))
    for w in w_candidates:
        lo, hi, _ = apply_rolling_path(
            seed_records,
            block["valuation_date"],
            y_hat,
            sigma,
            keys,
            block["target_yield_pct"],
            window_days=w,
            alpha=alpha,
        )
        rows.append(_interval_row("rolling", block, lo, hi, alpha=alpha, window_days=float(w)))

    table = pd.DataFrame(rows)
    # A step above alpha / (1 - alpha) lets one all-miss day push the level to zero, i.e.
    # an unbounded interval for every bond the next day. Such steps are shown, not selected.
    stable = ~(table["gamma"] > max_stable_gamma(alpha))
    table["selectable"] = table["method"].isin(("aci", "rolling")) & stable
    pool = table[table["selectable"] & np.isfinite(table["abs_cov_gap"])]
    on_target = pool[pool["abs_cov_gap"] <= COVERAGE_TOLERANCE]
    if not on_target.empty:
        best = on_target.sort_values(["winkler", "abs_cov_gap"], kind="mergesort").iloc[0]
    elif not pool.empty:
        best = pool.sort_values(["abs_cov_gap", "winkler"], kind="mergesort").iloc[0]
    else:
        return "rolling", DEFAULT_GAMMA, DEFAULT_WINDOW, table
    table["selected"] = table.index == best.name
    method = str(best["method"])
    gamma = float(best["gamma"]) if method == "aci" else DEFAULT_GAMMA
    window = int(best["window_days"]) if method == "rolling" else DEFAULT_WINDOW
    return method, gamma, window, table


def run_design_search(otc: pd.DataFrame, split: TimeSplit) -> SelectedDesign:
    """Full pre-test design search: point hyper-parameters, then the conformal method."""
    assert_no_test_rows(otc, split, context="run_design_search")
    pooled = origin_predictions(otc, split)
    config, config_table = select_config(pooled)
    by_stale = config_table.empty or bool((config_table["ranked_by"] == "mae_stale_bps").all())
    criterion = (
        f"lowest MAE on the stale buckets {' + '.join(STALE_SELECTION_BUCKETS)}"
        if by_stale
        else "lowest overall MAE (no stale rows among the origins)"
    )
    notes = [
        f"Point hyper-parameters: `{config.name}` (objective={config.objective}, "
        f"trees={config.n_estimators}, staleness monotone={config.monotone_staleness}), "
        f"{criterion} over {N_ORIGINS} pre-test origin days (refit every {REFIT_EVERY} days)."
    ]
    staleness = pd.DataFrame()
    boot = pd.DataFrame()
    if not pooled.empty:
        pred_cols = {
            "B1": "pred_b1",
            "B3": "pred_b3",
            ANCHOR_ID: "pred_anchor",
            MODEL_ID: f"pred_{config.name}",
        }
        staleness = staleness_mae_table(pooled, pred_cols=pred_cols)
        boot = mae_difference_table(
            pooled.loc[common_rows(pooled, pred_cols.values())],
            model_col=f"pred_{config.name}",
            base_col="pred_b1",
            model_name=MODEL_ID,
            base_name="B1",
            bucket_col="staleness_bucket",
            buckets=STALENESS_BUCKETS,
        )
    method, gamma, window, c_table = select_conformal(otc, split, config=config)
    chosen = f"gamma={gamma}" if method == "aci" else f"W={window}"
    notes.append(
        f"Conformal method: `{method}` ({chosen}), chosen on the last {N_EVAL_DAYS} pre-test "
        f"days after seeding both methods with out-of-sample scores from the {N_SEED_DAYS} "
        "days before them."
    )
    return SelectedDesign(
        config=config,
        gamma=gamma,
        window_days=window,
        conformal_method=method,
        config_search=config_table,
        conformal_search=c_table,
        staleness_mae=staleness,
        bootstrap=boot,
        notes=notes,
    )


__all__ = [
    "LIQUIDITY_WIDTH_K",
    "WIDER_UNCERTAINTY_MULT",
    "SelectedDesign",
    "common_rows",
    "origin_days",
    "origin_predictions",
    "pretest_days",
    "run_design_search",
    "scale_sigma",
    "select_config",
    "select_conformal",
    "staleness_mae_table",
]
