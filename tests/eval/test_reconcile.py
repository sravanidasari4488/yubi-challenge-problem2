"""Convention search, bond classification and yield-target bookkeeping.

The synthetic tests build reported yields with an independent pure-Python pricer
(``tests/pricing/reference.py``), so the search must *recover* the convention rather than
return a hard-coded one. The sample tests check arithmetic invariants on real data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.eval.synthetic import isin_of, synthetic_capital_world, synthetic_otc
from yubi_valuation.data.loader import LoadResult
from yubi_valuation.eval.capital_yields import (
    TIER_A,
    TIER_B,
    TIER_C,
    TIER_D,
    TIERS,
    capital_yields,
)
from yubi_valuation.eval.frequency import build_evidence
from yubi_valuation.eval.reconcile import (
    RECONCILE_TOL_BPS,
    Reconciliation,
    Selection,
    evaluate,
    prepare_otc,
    select_convention,
)
from yubi_valuation.pricing import Compounding, DayCount, TimeBasis


@pytest.fixture(scope="module")
def synthetic() -> tuple[pd.DataFrame, Selection]:
    otc = synthetic_otc(seed=3)
    return otc, select_convention(otc)


def test_search_recovers_the_convention_that_generated_the_data(
    synthetic: tuple[pd.DataFrame, Selection],
) -> None:
    _, selection = synthetic
    chosen = selection.chosen
    assert chosen.convention.compounding is Compounding.ANNUAL
    assert chosen.convention.time_basis is TimeBasis.DAY_COUNT
    assert chosen.day_count is DayCount.ACT_365F
    assert chosen.clean is True
    assert chosen.settle_lag == 0


def test_search_recovers_a_dirty_price_convention_too() -> None:
    # If the quoted price were the dirty price, the search must say so: it is not hard-wired.
    otc = synthetic_otc(seed=4, quote="dirty")
    chosen = select_convention(otc).chosen
    assert chosen.clean is False
    assert chosen.convention.compounding is Compounding.ANNUAL


def test_good_bonds_reconcile_to_numerical_precision_with_the_true_frequency(
    synthetic: tuple[pd.DataFrame, Selection],
) -> None:
    otc, selection = synthetic
    rows, bonds, _, _ = evaluate(otc, selection.chosen)
    by_isin = bonds.set_index("isin")
    for i in range(90):
        record = by_isin.loc[isin_of(i)]
        if i % 10 in (0, 5):
            continue
        assert record["status"] == "reconciles"
        assert record["reason"] == ""
        assert record["inferred_frequency"] == (1, 2, 4)[i % 3]
        assert record["median_abs_gap_bps"] < 1e-5
    good = rows[rows["supported"] & ~rows["isin"].str[3:7].astype(int).mod(10).eq(0)]
    assert good["abs_gap_bps"].max() < 1e-4


def test_unreconcilable_and_unsupported_bonds_are_excluded_with_reasons(
    synthetic: tuple[pd.DataFrame, Selection],
) -> None:
    otc, selection = synthetic
    _, bonds, targets, _ = evaluate(otc, selection.chosen)
    by_isin = bonds.set_index("isin")
    for i in range(0, 90, 10):
        bad = by_isin.loc[isin_of(i)]
        assert bad["status"] == "excluded"
        assert bad["reason"] in {"structural_offset", "dispersed_gap"}
        assert bad["median_abs_gap_bps"] > RECONCILE_TOL_BPS
    for i in range(5, 90, 10):
        unsupported = by_isin.loc[isin_of(i)]
        assert unsupported["status"] == "excluded"
        assert unsupported["reason"] == "unsupported_instrument:amortising"
    excluded = set(bonds.loc[bonds["status"] == "excluded", "isin"])
    assert not excluded & set(targets["isin"])


def test_row_counts_reconcile_exactly(synthetic: tuple[pd.DataFrame, Selection]) -> None:
    otc, selection = synthetic
    rows, bonds, targets, _ = evaluate(otc, selection.chosen)
    assert len(bonds) == otc["isin"].nunique()
    assert bonds["n_rows"].sum() == len(otc) == len(rows)
    reconciling = set(bonds.loc[bonds["status"] == "reconciles", "isin"])
    kept = rows[rows["isin"].isin(reconciling) & rows["gap_bps"].notna()]
    assert len(targets) == len(kept)
    excluded_rows = len(rows) - len(kept)
    assert excluded_rows == int(bonds.loc[bonds["status"] == "excluded", "n_rows"].sum()) + int(
        rows[rows["isin"].isin(reconciling) & rows["gap_bps"].isna()].shape[0]
    )
    # The target gap column is the model yield minus the reported yield, in bps.
    expected = (targets["model_yield_pct"] - targets["reported_yield_pct"]) * 100.0
    np.testing.assert_allclose(targets["gap_bps"], expected, atol=1e-6)


def test_assuming_the_wrong_coupon_frequency_has_a_measurable_cost(
    synthetic: tuple[pd.DataFrame, Selection],
) -> None:
    otc, selection = synthetic
    _, bonds, _, frequency_error = evaluate(otc, selection.chosen)
    true_freq = bonds.set_index("isin")["inferred_frequency"]
    assert set(frequency_error.index) <= set(true_freq.index)
    annual = [i for i in frequency_error.index if true_freq[i] == 1]
    quarterly = [i for i in frequency_error.index if true_freq[i] == 4]
    assert annual and quarterly
    assert frequency_error[annual].max() < 1e-5  # the default is already right
    assert frequency_error[quarterly].min() > RECONCILE_TOL_BPS  # defaulting to annual breaks them


def test_evaluation_is_deterministic(synthetic: tuple[pd.DataFrame, Selection]) -> None:
    otc, selection = synthetic
    first = evaluate(otc, selection.chosen)
    second = evaluate(otc, selection.chosen)
    pd.testing.assert_frame_equal(first[1], second[1])
    pd.testing.assert_frame_equal(first[2], second[2])


# --- capital-market tiers -------------------------------------------------------------------


def test_every_capital_row_gets_exactly_one_tier_and_the_expected_one() -> None:
    trades, master, otc, bad = synthetic_capital_world()
    selection = select_convention(otc)
    rows, bonds, _, _ = evaluate(otc, selection.chosen)
    # Reconcile the capital price against the OTC world: the bad bond must be excluded.
    assert bonds.set_index("isin").loc[bad, "status"] == "excluded"
    evidence = build_evidence(otc, selection.chosen)
    capital = capital_yields(trades, master, rows, bonds, selection.chosen, evidence)
    assert len(capital) == len(trades)
    assert set(capital["trust_tier"]) <= set(TIERS)
    assert capital["trust_tier"].notna().all()
    capital = capital.set_index("exchange")
    expected_tiers = [TIER_A, TIER_C, TIER_B, TIER_D, TIER_D, TIER_D, TIER_D]
    assert [capital.loc[f"X{k}", "trust_tier"] for k in range(7)] == expected_tiers
    reasons = [capital.loc[f"X{k}", "tier_reason"] for k in range(7)]
    assert reasons[3].startswith("unsupported:amortising")
    assert reasons[4:] == ["face_value_not_validated", "face_value_ambiguous", "price_outlier"]
    # Unusable rows carry no yield; every other row has a finite one.
    unusable = capital["trust_tier"] == TIER_D
    assert capital.loc[unusable, "model_yield_pct"].isna().all()
    assert np.isfinite(capital.loc[~unusable, "model_yield_pct"]).all()
    # Only a reconciling bond borrows the frequency inferred on OTC.
    sources = [capital.loc[f"X{k}", "frequency_source"] for k in range(3)]
    assert sources == ["own_history", "modal_prior", "modal_prior"]
    wider = [bool(capital.loc[f"X{k}", "wider_uncertainty"]) for k in range(3)]
    assert wider == [False, True, True]  # modal-frequency rows carry the wider-uncertainty flag


def test_capital_yield_decomposition_is_exact_where_an_otc_print_exists() -> None:
    trades, master, otc, _ = synthetic_capital_world()
    selection = select_convention(otc)
    rows, bonds, _, _ = evaluate(otc, selection.chosen)
    evidence = build_evidence(otc, selection.chosen)
    capital = capital_yields(trades, master, rows, bonds, selection.chosen, evidence)
    both = capital[capital["gap_vs_otc_bps"].notna() & capital["price_effect_bps"].notna()]
    assert len(both) >= 1
    # gap = price effect + convention effect (by construction, so it must hold exactly).
    np.testing.assert_allclose(
        both["gap_vs_otc_bps"],
        both["price_effect_bps"] + both["convention_effect_bps"],
        atol=1e-9,
    )
    # A reconciling bond has (near) zero convention effect, so the gap is all price effect.
    tier_a = both[both["trust_tier"] == TIER_A]
    assert len(tier_a) >= 1
    assert tier_a["convention_effect_bps"].abs().max() < 1e-4


# --- real data on the committed sample ------------------------------------------------------


@pytest.fixture(scope="module")
def sample_reconciliation(sample_result: LoadResult) -> tuple[Reconciliation, pd.DataFrame]:
    otc = prepare_otc(sample_result.trades, sample_result.bond_master)
    selection = select_convention(otc)
    rows, bonds, targets, freq_error = evaluate(otc, selection.chosen)
    capital = capital_yields(
        sample_result.trades,
        sample_result.bond_master,
        rows,
        bonds,
        selection.chosen,
        build_evidence(otc, selection.chosen),
    )
    return Reconciliation(selection.chosen, rows, bonds, targets, capital, freq_error), otc


def test_sample_convention_is_annual_clean_price(
    sample_reconciliation: tuple[Reconciliation, pd.DataFrame],
) -> None:
    rec, _ = sample_reconciliation
    assert rec.candidate.clean is True
    assert rec.candidate.convention.compounding is Compounding.ANNUAL


def test_sample_targets_are_a_subset_of_reconciling_bonds_and_counts_add_up(
    sample_reconciliation: tuple[Reconciliation, pd.DataFrame],
) -> None:
    rec, otc = sample_reconciliation
    assert len(rec.bonds) == otc["isin"].nunique()
    statuses = rec.bonds["status"]
    assert set(statuses) <= {"reconciles", "excluded"}
    reconciling = set(rec.bonds.loc[statuses == "reconciles", "isin"])
    assert set(rec.targets["isin"]) <= reconciling
    # Every excluded bond has a reason; every reconciling bond has none.
    assert (rec.bonds.loc[statuses == "excluded", "reason"] != "").all()
    assert (rec.bonds.loc[statuses == "reconciles", "reason"] == "").all()
    # Target rows are exactly the solvable rows of reconciling bonds.
    expected = rec.rows[rec.rows["isin"].isin(reconciling) & rec.rows["gap_bps"].notna()]
    assert len(rec.targets) == len(expected)
    # A bond reconciles only if its median gap is inside the tolerance.
    median_gap = rec.bonds.set_index("isin").loc[sorted(reconciling), "median_abs_gap_bps"]
    assert (median_gap <= RECONCILE_TOL_BPS).all()
    # A good share of the sample reconciles, and the kept targets are tight (loose bounds).
    assert len(reconciling) / len(rec.bonds) > 0.4
    assert rec.targets["gap_bps"].abs().median() < RECONCILE_TOL_BPS


def test_sample_capital_tiers_obey_their_invariants(
    sample_reconciliation: tuple[Reconciliation, pd.DataFrame], sample_result: LoadResult
) -> None:
    rec, _ = sample_reconciliation
    capital = rec.capital
    n_capital = int((sample_result.trades["segment"] == "capital_market").sum())
    assert len(capital) == n_capital
    assert capital["trust_tier"].isin(TIERS).all()
    unusable = capital["trust_tier"] == TIER_D
    assert capital.loc[unusable, "model_yield_pct"].isna().all()
    assert capital.loc[~unusable, "model_yield_pct"].notna().all()
    reconciling = set(rec.bonds.loc[rec.bonds["status"] == "reconciles", "isin"])
    tier_a = capital[capital["trust_tier"] == TIER_A]
    assert set(tier_a["isin"]) <= reconciling
    tier_c = capital[capital["trust_tier"] == TIER_C]
    assert not set(tier_c["isin"]) & reconciling
    tier_b = capital[capital["trust_tier"] == TIER_B]
    assert not set(tier_b["isin"]) & set(rec.bonds["isin"])
