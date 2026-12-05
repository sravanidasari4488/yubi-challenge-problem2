"""Coupon frequency inferred as of the valuation date: no look-ahead, modal fallback, flags."""

from __future__ import annotations

import datetime as dt
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.eval.synthetic import (
    CAPITAL_DAY,
    MONDAY,
    isin_of,
    synthetic_capital_world,
    synthetic_otc,
)
from yubi_valuation.eval.capital_yields import capital_yields
from yubi_valuation.eval.frequency import (
    REASON_NEVER_SEEN,
    REASON_NO_FIT,
    REASON_OWN,
    SOURCE_MODAL,
    SOURCE_OWN,
    build_evidence,
    frequency_for_rows,
    infer_frequency_asof,
)
from yubi_valuation.eval.reconcile import DEFAULT_FREQUENCY, Candidate, evaluate, make_candidate
from yubi_valuation.pricing import Compounding, DayCount, TimeBasis

UNSEEN = "INE9999Z07999"  # never appears in any synthetic OTC table


def truth_cand() -> Candidate:
    """The convention that generated the synthetic data (no search involved)."""
    return make_candidate(DayCount.ACT_365F, Compounding.ANNUAL, TimeBasis.DAY_COUNT, True, 0)


@pytest.fixture(scope="module")
def otc() -> pd.DataFrame:
    return synthetic_otc(seed=3)


def day(offset: int) -> pd.Timestamp:
    return pd.Timestamp(MONDAY + dt.timedelta(days=offset))


def true_frequency(i: int, frequencies: tuple[int, ...] = (1, 2, 4)) -> int:
    return frequencies[i % len(frequencies)]


def good_bonds(n: int = 90) -> list[int]:
    """Synthetic bonds that are supported and report a consistent yield."""
    return [i for i in range(n) if i % 10 not in (0, 5)]


# --- the required invariant: rows after t-1 never change the inferred frequency ------------


@settings(deadline=None, max_examples=25)
@given(cutoff_days=st.integers(0, 12), drop_seed=st.integers(0, 2**31 - 1))
def test_deleting_rows_from_the_valuation_date_on_never_changes_the_frequency(
    otc: pd.DataFrame, cutoff_days: int, drop_seed: int
) -> None:
    cand = truth_cand()
    asof = day(cutoff_days)
    isins = [*otc["isin"].unique(), UNSEEN]
    full = infer_frequency_asof(build_evidence(otc, cand), asof, isins)

    # Variant 1: delete *every* row dated t or later.
    truncated = otc[otc["trade_date"] < asof]
    only_past = infer_frequency_asof(build_evidence(truncated, cand), asof, isins)
    pd.testing.assert_frame_equal(full, only_past)

    # Variant 2: keep a random subset of the future rows (including none, including all).
    rng = np.random.default_rng(drop_seed)
    future = (otc["trade_date"] >= asof).to_numpy()
    keep = ~future | (rng.random(len(otc)) < rng.random())
    thinned = infer_frequency_asof(build_evidence(otc[keep], cand), asof, isins)
    pd.testing.assert_frame_equal(full, thinned)


def test_corrupting_future_prices_does_not_change_the_frequency(otc: pd.DataFrame) -> None:
    cand = truth_cand()
    asof = day(4)
    isins = list(otc["isin"].unique())
    baseline = infer_frequency_asof(build_evidence(otc, cand), asof, isins)
    wrecked = otc.copy()
    future = wrecked["trade_date"] >= asof
    wrecked.loc[future, "price"] = wrecked.loc[future, "price"] * 0.5
    wrecked.loc[future, "reported_yield"] = 0.5
    after = infer_frequency_asof(build_evidence(wrecked, cand), asof, isins)
    pd.testing.assert_frame_equal(baseline, after)


def test_a_print_on_the_valuation_date_itself_is_not_evidence(otc: pd.DataFrame) -> None:
    cand = truth_cand()
    evidence = build_evidence(otc, cand)
    isins = [isin_of(i) for i in good_bonds()]
    on_second_day = infer_frequency_asof(evidence, day(1), isins)
    assert (on_second_day["n_history_rows"] == 1).all()  # only the offset-0 print
    before_anything = infer_frequency_asof(evidence, day(0), isins)
    assert (before_anything["n_history_rows"] == 0).all()
    assert (before_anything["reason"] == REASON_NEVER_SEEN).all()


def test_pipeline_level_capital_frequencies_ignore_otc_rows_from_the_trade_date_on() -> None:
    trades, master, otc, _ = synthetic_capital_world()
    cand = truth_cand()

    def run(frame: pd.DataFrame) -> pd.DataFrame:
        rows, bonds, _, _ = evaluate(frame, cand)
        return capital_yields(trades, master, rows, bonds, cand, build_evidence(frame, cand))

    full = run(otc)
    past_only = run(otc[otc["trade_date"] < pd.Timestamp(CAPITAL_DAY)])
    columns = ["exchange", "frequency", "frequency_source", "frequency_reason", "wider_uncertainty"]
    pd.testing.assert_frame_equal(
        full[columns].sort_values("exchange").reset_index(drop=True),
        past_only[columns].sort_values("exchange").reset_index(drop=True),
    )


def test_frequency_for_rows_equals_one_inference_per_date_and_is_prefix_stable(
    otc: pd.DataFrame,
) -> None:
    cand = truth_cand()
    evidence = build_evidence(otc, cand)
    rows = otc[["isin", "trade_date"]].reset_index(drop=True)
    per_row = frequency_for_rows(evidence, rows["isin"], rows["trade_date"])
    assert list(per_row.index) == list(rows.index)
    for offset in (1, 3, 8):
        d = day(offset)
        on_day = rows["trade_date"] == d
        # Recompute from an OTC table that has nothing from d onwards.
        past = build_evidence(otc[otc["trade_date"] < d], cand)
        again = frequency_for_rows(past, rows.loc[on_day, "isin"], rows.loc[on_day, "trade_date"])
        pd.testing.assert_frame_equal(per_row[on_day], again)


# --- what the inference returns -----------------------------------------------------------


def test_bonds_with_history_recover_their_true_frequency_and_are_not_flagged(
    otc: pd.DataFrame,
) -> None:
    out = infer_frequency_asof(build_evidence(otc, truth_cand()), day(4), good_bonds_isins())
    for i in good_bonds():
        record = out.loc[isin_of(i)]
        assert record["frequency"] == true_frequency(i)
        assert record["source"] == SOURCE_OWN
        assert record["reason"] == REASON_OWN
        assert not record["wider_uncertainty"]
        assert record["n_history_rows"] == 4
        assert record["best_gap_bps"] < 1e-4


def good_bonds_isins() -> list[str]:
    return [isin_of(i) for i in good_bonds()]


def test_never_seen_bond_gets_the_modal_frequency_and_a_wider_uncertainty_flag() -> None:
    frequencies = (2, 2, 2, 4)  # the evidenced bonds are mostly semi-annual
    otc = synthetic_otc(seed=8, frequencies=frequencies)
    out = infer_frequency_asof(build_evidence(otc, truth_cand()), day(4), [UNSEEN, isin_of(1)])
    counts = Counter(true_frequency(i, frequencies) for i in good_bonds())
    expected_modal = min(f for f, c in counts.items() if c == max(counts.values()))
    assert expected_modal == 2
    unseen = out.loc[UNSEEN]
    assert unseen["frequency"] == expected_modal
    assert unseen["source"] == SOURCE_MODAL
    assert unseen["reason"] == REASON_NEVER_SEEN
    assert unseen["wider_uncertainty"]
    assert unseen["n_history_rows"] == 0
    assert np.isnan(unseen["best_gap_bps"])
    assert not out.loc[isin_of(1), "wider_uncertainty"]


def test_modal_tie_goes_to_the_smaller_frequency() -> None:
    frequencies = (4, 1)  # alternating: a near tie broken in favour of 1 if counts are equal
    otc = synthetic_otc(seed=9, frequencies=frequencies)
    out = infer_frequency_asof(build_evidence(otc, truth_cand()), day(4), [UNSEEN])
    counts = Counter(true_frequency(i, frequencies) for i in good_bonds())
    top = max(counts.values())
    assert out.loc[UNSEEN, "frequency"] == min(f for f, c in counts.items() if c == top)


def test_a_bond_whose_history_fits_no_frequency_is_treated_like_an_unseen_bond(
    otc: pd.DataFrame,
) -> None:
    out = infer_frequency_asof(build_evidence(otc, truth_cand()), day(4), [isin_of(0)])
    record = out.loc[isin_of(0)]  # reports a yield 300 bps off its price at every frequency
    assert record["reason"] == REASON_NO_FIT
    assert record["source"] == SOURCE_MODAL
    assert record["wider_uncertainty"]
    assert record["n_history_rows"] == 4
    assert record["best_gap_bps"] > 5.0


def test_without_any_earlier_data_the_default_frequency_is_used_and_flagged(
    otc: pd.DataFrame,
) -> None:
    out = infer_frequency_asof(build_evidence(otc, truth_cand()), day(0), list(otc["isin"]))
    assert (out["frequency"] == DEFAULT_FREQUENCY).all()
    assert out["wider_uncertainty"].all()


def test_unsupported_bonds_never_provide_evidence(otc: pd.DataFrame) -> None:
    evidence = build_evidence(otc, truth_cand())
    assert isin_of(5) not in set(evidence.table["isin"])  # i % 10 == 5 is unsupported
