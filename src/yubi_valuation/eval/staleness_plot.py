r"""MAE-vs-staleness figure for B1, B3 and the anchored GBM (common rows)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from yubi_valuation.models.anchor import STALENESS_BUCKETS
from yubi_valuation.models.gbm import MODEL_ID

MIN_N_DISPLAY = 1  # still plot; report text handles honesty


def plot_mae_vs_staleness(
    table: pd.DataFrame,
    path: Path,
    *,
    title: str = "MAE vs staleness (common rows)",
) -> Path:
    """Bar chart of MAE (bps) by staleness bucket for B1 / B3 / GBM."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = table[table["staleness_bucket"].isin(STALENESS_BUCKETS)].copy()
    if part.empty:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.text(0.5, 0.5, "no rows", ha="center")
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path

    models = [
        c.replace("mae_bps_", "")
        for c in part.columns
        if c.startswith("mae_bps_")
    ]
    # Stable order: B1, B3, model.
    preferred = ["B1", "B3", MODEL_ID]
    models = [m for m in preferred if m in models] + [m for m in models if m not in preferred]

    x = np.arange(len(part))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for i, model in enumerate(models):
        col = f"mae_bps_{model}"
        vals = part[col].to_numpy(dtype=float)
        offset = (i - (len(models) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=model)

    labels = [
        f"{b}\n(n={int(n)})"
        for b, n in zip(part["staleness_bucket"], part["n"], strict=True)
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("MAE (bps)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
