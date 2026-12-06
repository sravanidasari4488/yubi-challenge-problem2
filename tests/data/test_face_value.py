"""Face-value inference: round trips on generated prices, evidence order, tag parsing."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.data.html_fixtures import make_isin
from yubi_valuation.data import face_value as fv

FACES = list(fv.STANDARD_FACES)
DAY = pd.Timestamp("2026-12-02")


@given(
    st.sampled_from(FACES),
    st.floats(min_value=60.0, max_value=160.0, allow_nan=False, allow_infinity=False),
)
def test_price_band_recovers_the_denomination_from_a_generated_price(
    face: float, per_100: float
) -> None:
    per_bond = per_100 * face / 100.0
    assert fv.nearest_standard_face(per_bond) == face
    assert math.isclose(fv.price_per_100(per_bond, face), per_100, rel_tol=1e-12)


@given(st.integers(min_value=1, max_value=999), st.sampled_from(FACES))
def test_tag_parser_reads_plain_rupee_and_lakh_crore_forms(number: int, face: float) -> None:
    assert fv.parse_face_tag(f"ABC LTD 9 NCD 10JN28 FVRS{number}") == float(number)
    assert fv.parse_face_tag(f"ABC FVRS{number}LAC") == number * 100_000.0
    assert fv.parse_face_tag(f"ABC FVRS {number} CR") == number * 10_000_000.0
    assert fv.parse_face_tag(f"ABC FVRS{int(face)}") == face


def test_tag_parser_returns_none_without_a_tag() -> None:
    for text in (None, "", "ABC LTD 9 NCD 10JN28", "FVRS0"):
        assert fv.parse_face_tag(text) is None


def test_nearest_face_rejects_nonsense_prices() -> None:
    for bad in (0.0, -5.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="positive and finite"):
            fv.nearest_standard_face(bad)


def _frames(
    isins: list[str],
    per_100: list[float],
    faces: list[float],
    tag: list[float | None],
    otc_per_100: list[float | None],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    capital = pd.DataFrame(
        {
            "isin": isins,
            "trade_date": DAY,
            "wap": [p * f / 100 for p, f in zip(per_100, faces, strict=True)],
        }
    )
    otc_rows = [
        {"isin": i, "trade_date": DAY, "wap": o, "face_tag": t if t is not None else np.nan}
        for i, o, t in zip(isins, otc_per_100, tag, strict=True)
        if o is not None or t is not None
    ]
    otc = pd.DataFrame(otc_rows, columns=["isin", "trade_date", "wap", "face_tag"])
    otc["wap"] = otc["wap"].astype(float)
    return capital, otc


@settings(deadline=None)
@given(
    st.lists(
        st.tuples(
            st.sampled_from(FACES),
            st.floats(min_value=70.0, max_value=130.0, allow_nan=False),
        ),
        min_size=1,
        max_size=8,
    )
)
def test_every_evidence_route_recovers_the_true_face_and_price(
    specs: list[tuple[float, float]],
) -> None:
    isins = [make_isin(f"F{i:04d}") for i in range(len(specs))]
    faces = [f for f, _ in specs]
    per_100 = [p for _, p in specs]
    routes = {
        "otc_description_tag": _frames(isins, per_100, faces, faces, [None] * len(specs)),
        "otc_price_ratio": _frames(isins, per_100, faces, [None] * len(specs), per_100),
        "price_band": _frames(isins, per_100, faces, [None] * len(specs), [None] * len(specs)),
    }
    for source, (capital, otc) in routes.items():
        result, stats = fv.infer_capital_faces(capital, otc)
        assert result["face_value_source"].eq(source).all(), source
        np.testing.assert_allclose(result["face_value_per_bond"], faces)
        np.testing.assert_allclose(result["price_per_100"], per_100, rtol=1e-9)
        assert result["face_value_validated"].all()
        assert stats.rows == len(specs) and not result["face_value_ambiguous"].any()


def test_a_tag_that_implies_an_absurd_price_is_rejected_and_the_next_evidence_used() -> None:
    isins = [make_isin("BADTAG")]
    capital = pd.DataFrame({"isin": isins, "trade_date": DAY, "wap": [10_000.0]})
    otc = pd.DataFrame(
        {"isin": isins, "trade_date": DAY, "wap": [100.0], "face_tag": [10_000_000.0]}
    )  # tag says 1e7 => 0.1 per 100: not plausible
    result, stats = fv.infer_capital_faces(capital, otc)
    assert stats.tag_rejected_implausible == 1
    assert result["face_value_source"].iloc[0] == fv.SOURCE_RATIO
    assert result["face_value_per_bond"].iloc[0] == 10_000.0


def test_tag_and_price_ratio_that_agree_are_labelled_as_cross_checked() -> None:
    isins = [make_isin("BOTH")]
    capital, otc = _frames(isins, [100.0], [100_000.0], [100_000.0], [100.0])
    result, stats = fv.infer_capital_faces(capital, otc)
    assert result["face_value_evidence"].iloc[0] == "tag+price_ratio"
    assert stats.cross_checked_pairs == 1 and stats.cross_check_agree == 1


EMPTY_OTC = pd.DataFrame(columns=["isin", "trade_date", "wap", "face_tag"])


def test_price_band_outside_the_unambiguous_range_is_flagged_not_dropped() -> None:
    # Nearest standard face for 2,800 is 1,000 (280 per 100); for 350 it is also 1,000
    # (35 per 100). Both are inside the plausible band but outside the unambiguous one.
    isins = [make_isin("AMB1"), make_isin("AMB2")]
    capital = pd.DataFrame({"isin": isins, "trade_date": DAY, "wap": [2_800.0, 350.0]})
    result, stats = fv.infer_capital_faces(capital, EMPTY_OTC)
    assert len(result) == 2  # never dropped
    assert result["face_value_ambiguous"].all()
    assert not result["face_value_validated"].any()  # ambiguous is never "validated"
    assert (result["face_value_source"] == fv.SOURCE_BAND).all()
    assert stats.ambiguous_rows == 2 and stats.not_validated_rows == 2


@given(st.sampled_from(FACES), st.floats(min_value=40.0, max_value=250.0, allow_nan=False))
def test_inside_the_unambiguous_band_the_price_band_guess_is_right_and_validated(
    face: float, per_100: float
) -> None:
    capital = pd.DataFrame(
        {"isin": [make_isin("IN")], "trade_date": DAY, "wap": [per_100 * face / 100]}
    )
    result, _ = fv.infer_capital_faces(capital, EMPTY_OTC)
    assert result["face_value_per_bond"].iloc[0] == face
    assert bool(result["face_value_validated"].iloc[0])
    assert not bool(result["face_value_ambiguous"].iloc[0])


@given(
    st.sampled_from(FACES),
    st.one_of(
        st.floats(min_value=31.7, max_value=39.9, allow_nan=False),
        st.floats(min_value=250.1, max_value=315.0, allow_nan=False),
    ),
)
def test_a_price_near_the_edge_of_the_band_is_flagged_ambiguous_never_validated(
    face: float, per_100: float
) -> None:
    capital = pd.DataFrame(
        {"isin": [make_isin("EDGE")], "trade_date": DAY, "wap": [per_100 * face / 100]}
    )
    result, _ = fv.infer_capital_faces(capital, EMPTY_OTC)
    assert bool(result["face_value_ambiguous"].iloc[0])
    assert not bool(result["face_value_validated"].iloc[0])


@given(st.sampled_from(FACES[1:]), st.floats(min_value=25.5, max_value=31.4, allow_nan=False))
def test_a_wrong_band_guess_on_a_deep_discount_is_caught_by_the_flag(
    true_face: float, true_per_100: float
) -> None:
    # A bond whose true price is ~30 per 100 is mistaken for the next-smaller denomination
    # at ~300 per 100. The guess is WRONG, and the row says so: ambiguous, not validated.
    capital = pd.DataFrame(
        {
            "isin": [make_isin("DEEP")],
            "trade_date": DAY,
            "wap": [true_per_100 * true_face / 100],
        }
    )
    result, _ = fv.infer_capital_faces(capital, EMPTY_OTC)
    assert result["face_value_per_bond"].iloc[0] != true_face  # wrong inference
    assert bool(result["face_value_ambiguous"].iloc[0])
    assert not bool(result["face_value_validated"].iloc[0])
    assert result["face_value_source"].iloc[0] == fv.SOURCE_BAND  # lowest-trust evidence


def test_known_limit_price_band_alone_cannot_catch_a_deep_discount_below_25_per_100() -> None:
    # Documented limit, asserted so it cannot be forgotten: a true 20-per-100 bond looks like
    # a 200-per-100 bond of the next-smaller face. Nothing in the price alone can tell. The
    # row is still labelled price_band (weakest source), so consumers can discount it, and
    # it is an input to the data-quality report rather than hidden.
    capital = pd.DataFrame({"isin": [make_isin("DISTR")], "trade_date": DAY, "wap": [20_000.0]})
    result, _ = fv.infer_capital_faces(capital, EMPTY_OTC)
    assert result["face_value_per_bond"].iloc[0] == 10_000.0  # true face is 100,000
    assert result["face_value_source"].iloc[0] == fv.SOURCE_BAND
    assert result["face_value_evidence"].iloc[0] == "price_band"


def test_a_stale_tag_contradicted_by_the_same_day_price_is_not_called_cross_checked() -> None:
    # The OTC description tag says 10,000, which would make the capital price 1,000 per 100:
    # implausible. The same-day OTC print (100 per 100) implies face 100,000 instead.
    isin = make_isin("STALE")
    capital = pd.DataFrame({"isin": [isin], "trade_date": DAY, "wap": [100_000.0]})
    otc = pd.DataFrame({"isin": [isin], "trade_date": DAY, "wap": [100.0], "face_tag": [10_000.0]})
    result, stats = fv.infer_capital_faces(capital, otc)
    assert stats.tag_rejected_implausible == 1
    assert result["face_value_evidence"].iloc[0] != "tag+price_ratio"
    assert result["face_value_per_bond"].iloc[0] == 100_000.0  # the ratio, not the bad tag


def test_a_plausible_tag_that_disagrees_with_the_ratio_is_counted_as_a_disagreement() -> None:
    # Tag 93,750 is plausible (106.7 per 100) but the same-day OTC print of 60 per 100 implies a
    # face of 166,667, more than the 1.43 snap tolerance away from the tag: a disagreement.
    isin = make_isin("PART")
    capital = pd.DataFrame({"isin": [isin], "trade_date": DAY, "wap": [100_000.0]})
    otc = pd.DataFrame({"isin": [isin], "trade_date": DAY, "wap": [60.0], "face_tag": [93_750.0]})
    result, stats = fv.infer_capital_faces(capital, otc)
    assert stats.cross_checked_pairs == 1
    assert stats.cross_check_agree == 0
    assert result["face_value_evidence"].iloc[0] == "tag"  # trusted only as a single source


def test_one_isin_keeps_one_denomination_under_the_price_band() -> None:
    isin = make_isin("ONEFACE")
    prices = [96_000.0, 99_000.0, 101_000.0, 104_000.0]
    capital = pd.DataFrame({"isin": [isin] * 4, "trade_date": DAY, "wap": prices})
    otc = pd.DataFrame(columns=["isin", "trade_date", "wap", "face_tag"])
    result, _ = fv.infer_capital_faces(capital, otc)
    assert result["face_value_per_bond"].nunique() == 1


def test_inference_is_deterministic_and_keeps_the_input_index() -> None:
    isins = [make_isin(f"D{i:03d}") for i in range(5)]
    faces = [1_000.0, 10_000.0, 100_000.0, 1_000_000.0, 100_000.0]
    capital, otc = _frames(isins, [101.0] * 5, faces, [None] * 5, [None] * 5)
    capital.index = pd.Index([40, 7, 3, 99, 12])
    a, _ = fv.infer_capital_faces(capital, otc)
    b, _ = fv.infer_capital_faces(capital, otc)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.index) == [40, 7, 3, 99, 12]
