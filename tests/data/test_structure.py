"""Abstention rules: each structural feature maps to its reason, clean bonds map to none."""

from __future__ import annotations

from datetime import date, timedelta

from hypothesis import given
from hypothesis import strategies as st

from tests.data.html_fixtures import make_isin
from yubi_valuation.data import structure

TODAY = date(2026, 12, 4)
PLAIN_ISIN = make_isin("E0A07001")


def _inputs(**overrides: object) -> structure.StructureInputs:
    base: dict[str, object] = {
        "isin": PLAIN_ISIN,
        "text_flags": frozenset(),
        "coupon_flag": "ok",
        "maturity_dates": frozenset({TODAY + timedelta(days=900)}),
        "last_observed": TODAY,
        "face_values": frozenset({100_000.0}),
        "rating_notch": 12,
    }
    base.update(overrides)
    return structure.StructureInputs(**base)  # type: ignore[arg-type]


def test_a_clean_fixed_coupon_bond_is_supported() -> None:
    kind, reasons = structure.classify(_inputs())
    assert reasons == () and kind == structure.TYPE_FIXED


@given(st.sampled_from(["perpetual", "at1"]))
def test_perpetual_keywords_abstain(flag: str) -> None:
    _, reasons = structure.classify(_inputs(text_flags=frozenset({flag})))
    assert structure.PERPETUAL in reasons


@given(st.integers(min_value=structure.SENTINEL_MATURITY_YEAR, max_value=9999))
def test_sentinel_maturity_years_are_implausible_not_valid_dates(year: int) -> None:
    _, reasons = structure.classify(_inputs(maturity_dates=frozenset({date(year, 12, 31)})))
    assert structure.IMPLAUSIBLE_MATURITY in reasons


@given(st.integers(min_value=0, max_value=3000))
def test_a_bond_observed_on_or_after_its_maturity_is_past_maturity(days_after: int) -> None:
    maturity = TODAY - timedelta(days=days_after)
    _, reasons = structure.classify(_inputs(maturity_dates=frozenset({maturity})))
    assert structure.PAST_MATURITY in reasons


@given(st.integers(min_value=1, max_value=3000))
def test_a_bond_maturing_after_the_last_trade_is_not_past_maturity(days_ahead: int) -> None:
    maturity = TODAY + timedelta(days=days_ahead)
    _, reasons = structure.classify(_inputs(maturity_dates=frozenset({maturity})))
    assert structure.PAST_MATURITY not in reasons


def test_two_maturities_for_one_isin_conflict_and_none_is_missing() -> None:
    two = frozenset({TODAY + timedelta(days=400), TODAY + timedelta(days=800)})
    assert structure.MATURITY_CONFLICT in structure.classify(_inputs(maturity_dates=two))[1]
    assert structure.MISSING_MATURITY in structure.classify(_inputs(maturity_dates=frozenset()))[1]


@given(st.sampled_from(["zero_unconfirmed", "conflicting_nonzero", "missing"]))
def test_unresolved_coupons_abstain(flag: str) -> None:
    expected = {
        "zero_unconfirmed": structure.ZERO_COUPON_AMBIGUOUS,
        "conflicting_nonzero": structure.COUPON_CONFLICT,
        "missing": structure.MISSING_COUPON,
    }[flag]
    assert expected in structure.classify(_inputs(coupon_flag=flag))[1]


def test_explicit_or_overridden_coupons_do_not_abstain() -> None:
    for flag in ("ok", "zero_overridden", "zero_coupon_explicit"):
        assert structure.classify(_inputs(coupon_flag=flag))[1] == ()


@given(st.integers(min_value=1, max_value=999))
def test_a_denomination_below_1000_is_flagged_as_suspected_amortising(face: int) -> None:
    _, reasons = structure.classify(_inputs(face_values=frozenset({float(face)})))
    assert structure.AMORTISING_SUSPECTED in reasons


@given(st.integers(min_value=1, max_value=10_000).map(lambda k: k * 1000.0))
def test_round_thousand_denominations_are_not_flagged(face: float) -> None:
    assert structure.classify(_inputs(face_values=frozenset({face})))[1] == ()


@given(st.integers(min_value=1, max_value=999))
def test_a_part_redeemed_remainder_is_flagged(remainder: int) -> None:
    face = 100_000.0 + remainder * 0.5 + 0.25  # not a multiple of 1000
    assert (
        structure.AMORTISING_SUSPECTED
        in structure.classify(_inputs(face_values=frozenset({face})))[1]
    )


def test_a_denomination_that_changes_over_time_is_flagged() -> None:
    _, reasons = structure.classify(_inputs(face_values=frozenset({100_000.0, 93_750.0})))
    assert structure.AMORTISING_SUSPECTED in reasons


def test_face_value_unknown_only_matters_for_bonds_that_traded() -> None:
    traded = structure.classify(_inputs(face_values=frozenset()))[1]
    never_traded = structure.classify(_inputs(face_values=frozenset(), last_observed=None))[1]
    assert structure.FACE_VALUE_UNKNOWN in traded
    assert structure.FACE_VALUE_UNKNOWN not in never_traded


@given(st.integers(min_value=1, max_value=18))
def test_defaulted_means_the_d_notch_and_nothing_above(notch: int) -> None:
    _, reasons = structure.classify(_inputs(rating_notch=notch))
    assert (structure.DEFAULTED in reasons) == (notch <= 1)


def test_unrated_is_not_defaulted() -> None:
    assert structure.DEFAULTED not in structure.classify(_inputs(rating_notch=None))[1]


def test_keywords_map_to_their_reasons_and_types() -> None:
    cases = {
        "SR II STRPP A 9.5 NCD 10JN28": (structure.AMORTISING, structure.TYPE_STRIP),
        "XYZ PP-MLD NIFTY LINKED": (structure.MARKET_LINKED, structure.TYPE_MLD),
        "ABC FRN MIBOR RESET": (structure.FLOATING, structure.TYPE_FIXED),
        "ABC STEP UP 9 NCD": (structure.STEP_COUPON, structure.TYPE_FIXED),
        "ABC CALLABLE 9 NCD": (structure.CALLABLE, structure.TYPE_FIXED),
        "ABC PUTABLE 9 NCD": (structure.PUTABLE, structure.TYPE_FIXED),
    }
    for text, (reason, kind) in cases.items():
        flags = structure.scan_text(text)
        got_kind, reasons = structure.classify(_inputs(text_flags=flags))
        assert reason in reasons, text
        assert got_kind == kind, text


def test_the_isin_security_type_code_marks_ptc_and_security_receipts() -> None:
    ptc = make_isin("E0A001501")  # characters 8-9 of the ISIN are "15"
    sr = make_isin("E0A001801")
    assert ptc[7:9] == "15" and sr[7:9] == "18"
    assert structure.PASS_THROUGH in structure.classify(_inputs(isin=ptc))[1]
    assert structure.SECURITY_RECEIPT in structure.classify(_inputs(isin=sr))[1]
    assert structure.isin_flags(PLAIN_ISIN) == frozenset()


def test_reasons_come_back_sorted_and_unique_and_all_are_in_the_vocabulary() -> None:
    _, reasons = structure.classify(
        _inputs(
            text_flags=frozenset({"perpetual", "call", "put", "floating"}),
            coupon_flag="missing",
            face_values=frozenset({5.0}),
        )
    )
    assert list(reasons) == sorted(set(reasons))
    assert set(reasons) <= set(structure.REASONS)


def test_scan_text_handles_empty_input() -> None:
    assert structure.scan_text(None) == frozenset()
    assert structure.scan_text("") == frozenset()
