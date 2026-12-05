r"""Evaluation metrics, always per segment and always on two scopes side by side.

Target: the *reported* yield (OTC), or the computed yield for tiered capital rows. For a
row :math:`i` with prediction :math:`\hat y_i` and target :math:`y_i` (decimal yields) the
error in bps is :math:`e_i = 10^4(\hat y_i - y_i)`. Per (segment, scope):

.. math:: \text{MAE} = \tfrac1n\sum|e_i|,\quad \text{RMSE} = \sqrt{\tfrac1n\sum e_i^2},\quad
          \text{bias} = \tfrac1n\sum e_i,\quad \text{median AE},\ \text{p90 AE}.

With an interval :math:`[l_i, u_i]`: coverage :math:`=\tfrac1n\sum \mathbf 1[l_i \le y_i \le
u_i]` and mean width :math:`10^4\,\overline{u_i-l_i}`; calibration is read per segment by
comparing coverage with the nominal level.

Scopes (both are *always* produced, and :func:`render_markdown` refuses to print one without
the other):

* ``reconciled_only``: rows of bonds whose price reproduces their reported yield under the
  reconciled convention (the clean targets);
* ``all_supported``: every row of a supported instrument, including bonds that fail to
  reconcile. This is the honest figure for an unseen workload. It contains the first scope.

Rows with a missing prediction are counted in ``n_missing_pred`` and left out of the error
statistics, so silently failing to predict cannot improve a metric. Unsupported instruments
(abstentions) are in neither scope; their share is quoted by
:class:`yubi_valuation.eval.abstention.AbstentionSummary` above every table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from yubi_valuation.eval.abstention import AbstentionSummary

SCOPE_RECONCILED = "reconciled_only"
SCOPE_ALL = "all_supported"
SCOPES = (SCOPE_RECONCILED, SCOPE_ALL)
ALL_SEGMENTS = "ALL"
BPS = 1e4


def flag_scopes(rows: pd.DataFrame, bonds: pd.DataFrame) -> pd.DataFrame:
    """Add ``reconciled`` to OTC ``rows`` from :func:`yubi_valuation.eval.reconcile.evaluate`.

    A row is reconciled when its bond's status is ``reconciles`` *and* its own yield could be
    solved. ``supported`` is already a column of ``rows``.
    """
    ok = set(bonds.loc[bonds["status"] == "reconciles", "isin"])
    out = rows.copy()
    out["reconciled"] = out["isin"].isin(ok) & out["gap_bps"].notna()
    return out


def _stats(
    part: pd.DataFrame, target: str, pred: str, lower: str | None, upper: str | None
) -> dict[str, float]:
    has_pred = part[pred].notna() & part[target].notna()
    scored = part[has_pred]
    err = (scored[pred] - scored[target]).to_numpy(dtype=float) * BPS
    stats: dict[str, float] = {
        "n_rows": float(len(part)),
        "n_missing_pred": float(len(part) - len(scored)),
        "mae_bps": float(np.mean(np.abs(err))) if err.size else np.nan,
        "median_ae_bps": float(np.median(np.abs(err))) if err.size else np.nan,
        "p90_ae_bps": float(np.quantile(np.abs(err), 0.9)) if err.size else np.nan,
        "rmse_bps": float(np.sqrt(np.mean(err**2))) if err.size else np.nan,
        "bias_bps": float(np.mean(err)) if err.size else np.nan,
    }
    if lower is not None and upper is not None:
        low = scored[lower].to_numpy(dtype=float)
        high = scored[upper].to_numpy(dtype=float)
        y = scored[target].to_numpy(dtype=float)
        stats["coverage"] = float(np.mean((low <= y) & (y <= high))) if y.size else np.nan
        stats["mean_width_bps"] = float(np.mean(high - low) * BPS) if y.size else np.nan
    return stats


def score_by_segment(
    frame: pd.DataFrame,
    *,
    target: str = "y_true",
    pred: str = "y_pred",
    segment: str = "segment",
    reconciled: str = "reconciled",
    supported: str = "supported",
    lower: str | None = None,
    upper: str | None = None,
) -> pd.DataFrame:
    """Metrics per segment and scope; yields are decimal fractions, errors in bps.

    Args:
        frame: One row per valued instrument-day with the named columns.
        target: Column with the true yield.
        pred: Column with the predicted yield (NaN = no prediction).
        segment: ``capital_market`` or ``otc``.
        reconciled: Boolean column; true for rows fit to be clean targets.
        supported: Boolean column; false rows are abstentions and are not scored.
        lower: Optional lower interval bound column (with ``upper``).
        upper: Optional upper interval bound column.

    Returns:
        A long frame with ``segment``, ``scope`` and the metric columns; one ``ALL`` segment
        is added. Both scopes exist for every segment, even when a scope is empty.
    """
    live = frame[frame[supported].astype(bool)]
    out = []
    groups = [(name, part) for name, part in live.groupby(segment, sort=True)]
    groups.append((ALL_SEGMENTS, live))
    for name, part in groups:
        for scope in SCOPES:
            subset = part if scope == SCOPE_ALL else part[part[reconciled].astype(bool)]
            out.append(
                {"segment": name, "scope": scope, **_stats(subset, target, pred, lower, upper)}
            )
    table = pd.DataFrame(out)
    for column in ("n_rows", "n_missing_pred"):
        table[column] = table[column].astype("int64")
    return table


def _cell(value: float, digits: int) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.{digits}f}"


def render_markdown(table: pd.DataFrame, abstention: AbstentionSummary) -> str:
    """Markdown with the abstention headline first, then both scopes side by side.

    Raises:
        ValueError: if any segment lacks one of the two scopes (reporting only the clean
            subset would flatter the model).
    """
    for name, part in table.groupby("segment"):
        missing = set(SCOPES) - set(part["scope"])
        if missing:
            raise ValueError(
                f"segment {name!r} lacks scope(s) {sorted(missing)}; metrics must be reported "
                f"on both {SCOPE_RECONCILED} and {SCOPE_ALL}"
            )
    metrics = [
        ("mae_bps", "MAE bps", 1),
        ("median_ae_bps", "median AE bps", 1),
        ("p90_ae_bps", "p90 AE bps", 1),
        ("rmse_bps", "RMSE bps", 1),
        ("bias_bps", "bias bps", 1),
    ]
    if "coverage" in table.columns:
        metrics += [("coverage", "coverage", 3), ("mean_width_bps", "mean width bps", 1)]
    header = ["segment", "n (reconciled | all supported)"] + [
        f"{label} (reconciled | all)" for _, label, _ in metrics
    ]
    lines = [
        f"**{abstention.headline()}**",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for name in [s for s in table["segment"].unique()]:
        part = table[table["segment"] == name].set_index("scope")
        rec, allr = part.loc[SCOPE_RECONCILED], part.loc[SCOPE_ALL]
        cells = [str(name), f"{int(rec['n_rows']):,} | {int(allr['n_rows']):,}"]
        for key, _, digits in metrics:
            cells.append(f"{_cell(float(rec[key]), digits)} | {_cell(float(allr[key]), digits)}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
