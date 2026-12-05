"""Rating normalisation: one ordinal scale, minimum across agencies, tags never change grade."""

from __future__ import annotations

import itertools

from hypothesis import given
from hypothesis import strategies as st

from yubi_valuation.data import ratings

GRADES = list(ratings.SCALE)
# Agencies/formatters that appear in the reports; grades below BB are rare but legal.
AGENCIES = ["CRISIL", "ICRA", "CARE", "BWR", "ACUITE", "INFOMERICS"]
OUTLOOKS = ["Stable", "Positive", "Negative", "STABLE"]


def test_scale_is_strictly_ordered_best_first_and_consistent() -> None:
    assert ratings.SCALE[0] == "D" and ratings.SCALE[-1] == "AAA"
    assert ratings.MIN_NOTCH == 1 and ratings.MAX_NOTCH == len(ratings.SCALE) == 18
    assert [ratings.NOTCH_OF[g] for g in ratings.SCALE] == list(range(1, 19))
    assert all(ratings.LABEL_OF[ratings.NOTCH_OF[g]] == g for g in ratings.SCALE)


@given(st.sampled_from(GRADES), st.sampled_from(AGENCIES))
def test_every_grade_round_trips_through_the_parser(grade: str, agency: str) -> None:
    parsed = ratings.parse_rating(f"{agency} {grade}")
    assert parsed.notch == ratings.NOTCH_OF[grade]
    assert parsed.label == grade
    assert len(parsed.agencies) == 1


@given(
    st.lists(
        st.tuples(st.sampled_from(AGENCIES), st.sampled_from(GRADES[3:])),
        min_size=1,
        max_size=3,
        unique_by=lambda t: t[0],
    )
)
def test_consolidated_rating_is_the_minimum_over_agencies(
    pairs: list[tuple[str, str]],
) -> None:
    text = " / ".join(f"{agency} {grade}" for agency, grade in pairs)
    parsed = ratings.parse_rating(text)
    expected = min(ratings.NOTCH_OF[grade] for _, grade in pairs)
    assert parsed.notch == expected
    assert parsed.n_agencies == len(pairs)


@given(
    st.lists(
        st.tuples(st.sampled_from(AGENCIES), st.sampled_from(GRADES[3:])),
        min_size=2,
        max_size=3,
        unique_by=lambda t: t[0],
    )
)
def test_agency_order_does_not_change_the_consolidated_notch(
    pairs: list[tuple[str, str]],
) -> None:
    notches = {
        ratings.parse_rating(" / ".join(f"{a} {g}" for a, g in perm)).notch
        for perm in itertools.permutations(pairs)
    }
    assert len(notches) == 1


@given(st.sampled_from(GRADES[3:]), st.sampled_from(AGENCIES), st.sampled_from(OUTLOOKS))
def test_outlook_tags_never_change_the_grade_but_are_captured(
    grade: str, agency: str, outlook: str
) -> None:
    plain = ratings.parse_rating(f"{agency} {grade}")
    for text in (f"{agency} {grade} {outlook}", f"{agency} {grade}/{outlook}"):
        tagged = ratings.parse_rating(text)
        assert tagged.notch == plain.notch
        assert tagged.outlook == outlook.lower()
        assert not tagged.structured


@given(st.sampled_from(GRADES[3:]), st.sampled_from(["(CE)", "(SO)"]))
def test_structured_suffixes_keep_the_grade_but_set_the_flag(grade: str, suffix: str) -> None:
    parsed = ratings.parse_rating(f"CRISIL {grade} {suffix}")
    assert parsed.notch == ratings.NOTCH_OF[grade]
    assert parsed.structured


@given(st.sampled_from(GRADES[3:]))
def test_india_ratings_national_scale_tag_is_not_a_structured_flag(grade: str) -> None:
    parsed = ratings.parse_rating(f"IND {grade} (IND)")
    assert parsed.notch == ratings.NOTCH_OF[grade]
    assert not parsed.structured
    assert parsed.agencies == ("IND-RA",)


@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=1, max_size=30))
def test_lowercase_free_text_is_never_read_as_a_grade(text: str) -> None:
    assert ratings.parse_rating(text).notch is None


def test_junk_and_short_term_ratings_do_not_raise_and_are_not_mapped() -> None:
    for text in (None, "", "-", "not a rating", "A1+", "P-2"):
        parsed = ratings.parse_rating(text)
        assert parsed.notch is None
    assert ratings.parse_rating("A1+").problem == "short_term_rating_not_mapped"


@given(st.floats(min_value=1.0, max_value=18.99, allow_nan=False))
def test_label_for_floors_never_rounds_up(notch: float) -> None:
    label = ratings.label_for(notch)
    assert label is not None
    assert ratings.NOTCH_OF[label] <= notch < ratings.NOTCH_OF[label] + 1
