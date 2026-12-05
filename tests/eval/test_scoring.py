"""Per-segment metrics on two scopes, always side by side, with the abstention headline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.eval.synthetic import synthetic_otc
from tests.eval.test_abstention import random_world
from yubi_valuation.eval.abstention import abstention_summary
from yubi_valuation.eval.reconcile import evaluate, make_candidate
from yubi_valuation.eval.scoring import (
    ALL_SEGMENTS,
    SCOPE_ALL,
    SCOPE_RECONCILED,
    SCOPES,
    flag_scopes,
    render_markdown,
    score_by_segment,
)
from yubi_valuation.pricing import Compounding, DayCount, TimeBasis


def random_frame(seed: int, n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.uniform(0.06, 0.13, n)
    noise = rng.normal(0.0, 0.002, n)
    frame = pd.DataFrame(
        {
            "segment": np.where(rng.random(n) < 0.5, "otc", "capital_market"),
            "y_true": y,
            "y_pred": y + noise,
            "supported": rng.random(n) > 0.2,
            "reconciled": rng.random(n) > 0.5,
        }
    )
    frame["reconciled"] &= frame["supported"]  # a reconciled row is by definition supported
    frame["lower"] = frame["y_pred"] - 0.003
    frame["upper"] = frame["y_pred"] + 0.003
    frame.loc[rng.random(n) < 0.05, "y_pred"] = np.nan
    return frame


def expected_metrics(part: pd.DataFrame) -> dict[str, float]:
    """Loop implementation of the metrics for one subset."""
    errors = [
        (p - t) * 1e4
        for p, t in zip(part["y_pred"], part["y_true"], strict=True)
        if not (np.isnan(p) or np.isnan(t))
    ]
    mean = sum(errors) / len(errors)
    return {
        "mae_bps": sum(abs(e) for e in errors) / len(errors),
        "rmse_bps": (sum(e * e for e in errors) / len(errors)) ** 0.5,
        "bias_bps": mean,
        "median_ae_bps": float(np.median([abs(e) for e in errors])),
        "n_missing_pred": float(len(part) - len(errors)),
    }


@pytest.mark.parametrize("seed", [1, 2])
def test_metrics_match_a_loop_implementation_for_every_segment_and_scope(seed: int) -> None:
    frame = random_frame(seed)
    table = score_by_segment(frame, lower="lower", upper="upper")
    live = frame[frame["supported"]]
    for segment in [*sorted(live["segment"].unique()), ALL_SEGMENTS]:
        seg = live if segment == ALL_SEGMENTS else live[live["segment"] == segment]
        for scope in SCOPES:
            subset = seg if scope == SCOPE_ALL else seg[seg["reconciled"]]
            row = table[(table["segment"] == segment) & (table["scope"] == scope)].iloc[0]
            for key, value in expected_metrics(subset).items():
                assert row[key] == pytest.approx(value, rel=1e-9, abs=1e-9), (segment, scope, key)
            assert row["n_rows"] == len(subset)
            scored = subset[subset["y_pred"].notna()]
            inside = (scored["lower"] <= scored["y_true"]) & (scored["y_true"] <= scored["upper"])
            assert row["coverage"] == pytest.approx(float(inside.mean()))
            assert row["mean_width_bps"] == pytest.approx(
                float((scored["upper"] - scored["lower"]).mean() * 1e4)
            )


def test_every_segment_has_both_scopes_and_the_reconciled_scope_is_nested() -> None:
    table = score_by_segment(random_frame(3))
    for _, part in table.groupby("segment"):
        assert set(part["scope"]) == set(SCOPES)
        by_scope = part.set_index("scope")
        assert by_scope.loc[SCOPE_RECONCILED, "n_rows"] <= by_scope.loc[SCOPE_ALL, "n_rows"]
    assert ALL_SEGMENTS in set(table["segment"])


def test_unsupported_rows_are_in_neither_scope_and_missing_predictions_are_counted() -> None:
    frame = random_frame(4)
    poisoned = frame.copy()
    poisoned.loc[~poisoned["supported"], "y_pred"] = 5.0  # absurd predictions on abstentions
    pd.testing.assert_frame_equal(score_by_segment(frame), score_by_segment(poisoned))
    table = score_by_segment(frame)
    row = table[(table["segment"] == ALL_SEGMENTS) & (table["scope"] == SCOPE_ALL)].iloc[0]
    live = frame[frame["supported"]]
    assert row["n_missing_pred"] == int(live["y_pred"].isna().sum()) > 0
    assert row["n_rows"] == len(live)


def test_an_empty_scope_still_gets_a_row() -> None:
    frame = random_frame(5)
    frame.loc[frame["segment"] == "capital_market", "reconciled"] = False
    table = score_by_segment(frame)
    row = table[(table["segment"] == "capital_market") & (table["scope"] == SCOPE_RECONCILED)]
    assert len(row) == 1 and row.iloc[0]["n_rows"] == 0 and np.isnan(row.iloc[0]["mae_bps"])


def test_reconciled_only_flatters_the_model_on_a_world_with_unreconcilable_bonds() -> None:
    otc = synthetic_otc(seed=3)
    cand = make_candidate(DayCount.ACT_365F, Compounding.ANNUAL, TimeBasis.DAY_COUNT, True, 0)
    rows, bonds, _, _ = evaluate(otc, cand)
    flagged = flag_scopes(rows, bonds)
    frame = pd.DataFrame(
        {
            "segment": "otc",
            "y_true": flagged["reported_yield"],  # the evaluation target is the reported yield
            "y_pred": flagged["model_yield"],
            "supported": flagged["supported"],
            "reconciled": flagged["reconciled"],
        }
    )
    table = score_by_segment(frame).set_index(["segment", "scope"])
    clean = table.loc[("otc", SCOPE_RECONCILED), "mae_bps"]
    honest = table.loc[("otc", SCOPE_ALL), "mae_bps"]
    assert clean < 1e-3  # reconciled rows are fit by construction
    assert honest > 20.0  # the 300-bps-off bonds are supported but do not reconcile
    assert table.loc[("otc", SCOPE_RECONCILED), "n_rows"] < table.loc[("otc", SCOPE_ALL), "n_rows"]


def test_render_prints_the_abstention_headline_first_and_both_scopes_together() -> None:
    trades, master = random_world(6)
    summary = abstention_summary(trades, master)
    table = score_by_segment(random_frame(6), lower="lower", upper="upper")
    text = render_markdown(table, summary)
    assert text.startswith(f"**{summary.headline()}**")
    header = next(line for line in text.splitlines() if line.startswith("| segment"))
    assert "reconciled | all" in header and "n (reconciled | all supported)" in header
    assert "coverage" in header
    assert text.count("\n| otc |") == 1 and text.count("\n| capital_market |") == 1
    # Both numbers of the same metric appear in one cell, in the form "a | b".
    otc = table[table["segment"] == "otc"].set_index("scope")
    expected = f"{otc.loc[SCOPE_RECONCILED, 'mae_bps']:.1f} | {otc.loc[SCOPE_ALL, 'mae_bps']:.1f}"
    assert expected in text


def test_render_refuses_to_report_only_the_reconciled_scope() -> None:
    summary = abstention_summary(*random_world(7))
    table = score_by_segment(random_frame(7))
    only_clean = table[table["scope"] == SCOPE_RECONCILED]
    with pytest.raises(ValueError, match="must be reported on both"):
        render_markdown(only_clean, summary)
