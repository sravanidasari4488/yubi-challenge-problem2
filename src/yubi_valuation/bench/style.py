"""One matplotlib style for every benchmark figure."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Navy / slate / amber — used across all bench PNGs.
COLOUR_PRIMARY = "#1f4e79"
COLOUR_SECONDARY = "#5b7c99"
COLOUR_ACCENT = "#c47b2b"
COLOUR_GRID = "#d0d7de"
COLOUR_IDEAL = "#8a9199"
COLOURS = (COLOUR_PRIMARY, COLOUR_SECONDARY, COLOUR_ACCENT, "#2a6f6f", "#6b4c7a")


def apply_bench_style() -> None:
    """Set rcParams once before any figure is drawn."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#0f172a",
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
            "axes.grid": True,
            "grid.color": COLOUR_GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.9,
            "lines.linewidth": 1.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def savefig(fig: Any, path: Path, *, dpi: int = 140) -> Path:
    """Save and close a figure; create parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
