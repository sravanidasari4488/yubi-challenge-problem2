"""Paired bootstrap of an MAE difference: sign, significance, determinism, clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from yubi_valuation.eval.bootstrap import (
    cluster_bootstrap,
    mae_difference_table,
    paired_bootstrap,
)


def test_clear_improvement_is_significant_and_negative() -> None:
    rng = np.random.default_rng(0)
    diff = rng.normal(loc=-5.0, scale=10.0, size=2000)
    ci = paired_bootstrap(diff)
    assert ci.lower < ci.diff < ci.upper < 0.0
    assert ci.significant


def test_pure_noise_is_not_significant() -> None:
    rng = np.random.default_rng(1)
    diff = rng.normal(loc=0.0, scale=10.0, size=400)
    diff = diff - diff.mean()  # exactly zero mean difference
    ci = paired_bootstrap(diff)
    assert ci.lower < 0.0 < ci.upper
    assert not ci.significant


def test_interval_width_matches_the_standard_error() -> None:
    rng = np.random.default_rng(2)
    diff = rng.normal(scale=20.0, size=5000)
    ci = paired_bootstrap(diff)
    expected = 2 * 1.96 * diff.std(ddof=1) / np.sqrt(diff.size)
    assert abs((ci.upper - ci.lower) - expected) / expected < 0.1


def test_bootstrap_is_deterministic_for_a_seed() -> None:
    diff = np.random.default_rng(3).normal(size=300)
    assert paired_bootstrap(diff, seed=11) == paired_bootstrap(diff, seed=11)
    assert paired_bootstrap(diff, seed=11) != paired_bootstrap(diff, seed=12)


def test_cluster_interval_is_wider_when_rows_of_a_group_move_together() -> None:
    rng = np.random.default_rng(4)
    groups = np.repeat(np.arange(40), 50)
    diff = np.repeat(rng.normal(scale=10.0, size=40), 50) + rng.normal(scale=1.0, size=2000)
    row = paired_bootstrap(diff)
    clustered = cluster_bootstrap(diff, groups.astype(str))
    assert clustered.diff == row.diff
    assert (clustered.upper - clustered.lower) > 3 * (row.upper - row.lower)


def test_table_pairs_rows_and_skips_buckets_without_a_baseline() -> None:
    rng = np.random.default_rng(5)
    n = 600
    y = rng.normal(8.0, 1.0, size=n)
    frame = pd.DataFrame(
        {
            "isin": [f"INE{i % 60:04d}" for i in range(n)],
            "target_yield_pct": y,
            "bucket": np.where(np.arange(n) < 300, "fresh", "stale"),
            # Model is better on fresh rows and worse on stale rows, by construction.
            "model": y + np.where(np.arange(n) < 300, 0.05, 0.40) * rng.choice([-1, 1], size=n),
            "base": y + 0.20 * rng.choice([-1, 1], size=n),
        }
    )
    frame.loc[frame.index[-10:], "base"] = np.nan  # baseline abstains on 10 stale rows
    table = mae_difference_table(
        frame,
        model_col="model",
        base_col="base",
        model_name="M",
        base_name="B",
        bucket_col="bucket",
        buckets=("fresh", "stale", "never"),
    ).set_index("staleness_bucket")
    assert table.loc["fresh", "verdict"] == "M better"
    assert table.loc["stale", "verdict"] == "B better"
    assert abs(table.loc["fresh", "diff_bps"] + 15.0) < 1e-6  # (0.05 - 0.20) pct in bps
    assert table.loc["stale", "n"] == 290
    assert table.loc["never", "n"] == 0 and table.loc["never", "verdict"] == "n/a"
    assert table.loc["ALL", "n"] == 590
