"""bond_master: coupon resolution, rating recovery and abstention, on synthetic frames."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.data.html_fixtures import make_isin
from yubi_valuation.data import master, ratings, schema
from yubi_valuation.data.exclusions import ExclusionLog

D1 = date(2026, 12, 1)
D2 = date(2026, 12, 2)
MATURITY = date(2030, 1, 15)
SEC_COLUMNS = [
    "isin", "trade_date", "issuer_name", "description", "listing_raw", "coupon_pct",
    "maturity_date", "rating_text",
]  # fmt: skip
PRI_COLUMNS = [
    "isin", "issuer_name", "report_date", "coupon_pct", "maturity_date", "rating_agency",
    "rating", "issue_date", "issue_size_cr", "issue_price", "offer_type", "mode_of_issue",
]  # fmt: skip
GRADES = list(ratings.SCALE)


def sec_row(isin: str, **kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "isin": isin, "trade_date": D1, "issuer_name": "Alpha Finance Limited",
        "description": "-", "listing_raw": "L", "coupon_pct": 9.0, "maturity_date": MATURITY,
        "rating_text": "-",
    }  # fmt: skip
    base.update(kw)
    return base


def pri_row(isin: str, **kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "isin": isin, "issuer_name": "Alpha Finance Limited", "report_date": D1,
        "coupon_pct": 9.0, "maturity_date": MATURITY, "rating_agency": "", "rating": "",
        "issue_date": D1, "issue_size_cr": 25.0, "issue_price": 100000.0,
        "offer_type": "Private Placement (non-EBP)", "mode_of_issue": "NON-EBP",
    }  # fmt: skip
    base.update(kw)
    return base


def build(
    sec: list[dict[str, object]], pri: list[dict[str, object]] | None = None
) -> tuple[pd.DataFrame, ExclusionLog]:
    sec_df = pd.DataFrame(sec, columns=SEC_COLUMNS)
    pri_df = pd.DataFrame(pri or [], columns=PRI_COLUMNS)
    faces = sorted({r["isin"] for r in sec})
    trades = pd.DataFrame(
        {
            "isin": faces,
            "face_value_per_bond": 100_000.0,
            "face_value_source": "otc_description_tag",
        }
    )
    log = ExclusionLog()
    return master.build_bond_master(sec_df, pri_df, trades, log), log


def one(frame: pd.DataFrame, isin: str) -> pd.Series:
    rows = frame[frame["isin"] == isin]
    assert len(rows) == 1
    return rows.iloc[0]


def test_output_is_one_row_per_isin_sorted_with_the_contract_columns() -> None:
    isins = [make_isin(f"Z{i}") for i in (3, 1, 2, 1)]
    frame, _ = build([sec_row(i) for i in isins])
    assert list(frame.columns) == list(schema.BOND_MASTER_COLUMNS)
    assert frame["isin"].is_unique and list(frame["isin"]) == sorted(set(isins))


def test_one_non_zero_coupon_wins_over_zeros_and_is_marked_overridden() -> None:
    isin = make_isin("CPN1")
    frame, _ = build(
        [
            sec_row(isin, coupon_pct=0.0, trade_date=D1),
            sec_row(isin, coupon_pct=8.5, trade_date=D2),
        ]
    )
    row = one(frame, isin)
    assert row["coupon_pct"] == 8.5 and row["coupon_flag"] == master.COUPON_ZERO_OVERRIDDEN
    assert not row["coupon_is_ambiguous"]


def test_only_zeros_is_unconfirmed_and_ambiguous_unless_the_text_says_zero_coupon() -> None:
    plain, zcb = make_isin("ZPLAIN"), make_isin("ZEXPL")
    frame, _ = build(
        [
            sec_row(plain, coupon_pct=0.0),
            sec_row(zcb, coupon_pct=0.0, description="ALPHA FINANCE ZERO COUPON NCD 15JA30"),
        ]
    )
    assert one(frame, plain)["coupon_flag"] == master.COUPON_ZERO_UNCONFIRMED
    assert one(frame, plain)["coupon_is_ambiguous"]
    assert one(frame, zcb)["coupon_flag"] == master.COUPON_ZERO_EXPLICIT
    assert not one(frame, zcb)["coupon_is_ambiguous"]
    assert "zero_coupon_ambiguous" in str(one(frame, plain)["unsupported_reason"])
    assert one(frame, zcb)["instrument_type"] == "zero_coupon"


def test_conflicting_non_zero_coupons_pick_the_most_frequent_and_abstain() -> None:
    isin = make_isin("CNFL")
    frame, _ = build([sec_row(isin, coupon_pct=c) for c in (7.0, 7.0, 7.5)])
    row = one(frame, isin)
    assert row["coupon_pct"] == 7.0 and row["coupon_flag"] == master.COUPON_CONFLICT
    assert "coupon_conflict" in str(row["unsupported_reason"])


def test_a_blank_coupon_is_missing_not_zero() -> None:
    isin = make_isin("BLNK")
    frame, _ = build([sec_row(isin, coupon_pct=float("nan"))])
    row = one(frame, isin)
    assert row["coupon_flag"] == master.COUPON_MISSING and math.isnan(row["coupon_pct"])
    assert "missing_coupon" in str(row["unsupported_reason"])


def test_a_clean_bond_is_supported_and_a_never_traded_bond_needs_no_face_value() -> None:
    traded, primary_only = make_isin("TRD"), make_isin("PRIM")
    frame, _ = build([sec_row(traded)], [pri_row(primary_only)])
    assert one(frame, traded)["is_supported"]
    row = one(frame, primary_only)
    assert row["seen_in"] == "primary"
    assert "face_value_unknown" not in str(row["unsupported_reason"])
    assert row["is_supported"] and row["issue_size_cr"] == 25.0


def test_rating_sources_are_labelled_by_where_they_were_found() -> None:
    sec_rated, pri_rated, unrated = make_isin("SR"), make_isin("PR"), make_isin("NONE")
    frame, _ = build(
        [
            sec_row(sec_rated, rating_text="CRISIL AA+", issuer_name="Sec Issuer Limited"),
            sec_row(pri_rated, issuer_name="Pri Issuer Limited"),
            sec_row(unrated, issuer_name="Lonely Corporation Limited"),
        ],
        [
            pri_row(
                pri_rated,
                issuer_name="Pri Issuer Limited",
                rating_agency="ICRA Limited",
                rating="A+",
            )
        ],
    )
    assert one(frame, sec_rated)["rating_source"] == master.SOURCE_SECONDARY
    assert one(frame, pri_rated)["rating_source"] == master.SOURCE_PRIMARY
    assert one(frame, pri_rated)["rating"] == "A+"
    assert one(frame, unrated)["rating_source"] == master.SOURCE_NONE
    assert pd.isna(one(frame, unrated)["rating"])
    assert not frame["is_rating_imputed"].any()


def test_several_primary_agencies_are_consolidated_to_the_lowest_notch() -> None:
    isin = make_isin("MULTI")
    frame, _ = build(
        [sec_row(isin)],
        [
            pri_row(isin, rating_agency="CRISIL Ratings Limited", rating="AAA"),
            pri_row(isin, rating_agency="ICRA Limited", rating="AA"),
        ],
    )
    assert one(frame, isin)["rating"] == "AA" and one(frame, isin)["rating_n_agencies"] == 2


def test_the_latest_rating_wins_and_its_date_is_its_first_sighting() -> None:
    isin = make_isin("MOVE")
    d3 = D2 + timedelta(days=1)
    frame, _ = build(
        [
            sec_row(isin, trade_date=D1, rating_text="CRISIL AA"),
            sec_row(isin, trade_date=D2, rating_text="CRISIL A"),
            sec_row(isin, trade_date=d3, rating_text="CRISIL A"),
        ]
    )
    row = one(frame, isin)
    assert row["rating"] == "A"
    assert row["rating_source_date"] == D2  # first day this rating was seen: no look-ahead


def _peer_frame(peer_labels: list[str]) -> tuple[pd.DataFrame, str]:
    rows = [
        sec_row(make_isin(f"PEER{i}"), rating_text=f"CRISIL {label}")
        for i, label in enumerate(peer_labels)
    ]
    target = make_isin("TARGET")
    rows.append(sec_row(target, rating_text="-"))
    frame, _ = build(rows)
    return frame, target


@settings(max_examples=60, deadline=None)
@given(
    base=st.integers(min_value=3, max_value=15),
    offsets=st.lists(st.integers(min_value=0, max_value=2), min_size=1, max_size=5),
)
def test_peer_imputation_never_rounds_up_and_stays_inside_the_peer_range(
    base: int, offsets: list[int]
) -> None:
    notches = [base + o for o in offsets]
    frame, target = _peer_frame([ratings.LABEL_OF[n] for n in notches])
    row = one(frame, target)
    expected = int(np.floor(np.median(notches)))
    assert row["rating_notch"] == expected
    assert min(notches) <= row["rating_notch"] <= max(notches)
    assert row["rating_source"] == master.SOURCE_PEER and row["is_rating_imputed"]
    assert row["rating"] == ratings.LABEL_OF[expected]


@given(st.integers(min_value=3, max_value=12), st.integers(min_value=3, max_value=6))
def test_peers_that_disagree_by_more_than_two_notches_give_no_rating(low: int, gap: int) -> None:
    frame, target = _peer_frame([ratings.LABEL_OF[low], ratings.LABEL_OF[low + gap]])
    row = one(frame, target)
    assert row["rating_source"] == master.SOURCE_NONE and not row["is_rating_imputed"]
    assert pd.isna(row["rating"])


def test_structured_and_defaulted_peers_do_not_lend_their_rating() -> None:
    structured, _ = (
        _peer_frame(["AAA (CE)"]),
        None,
    )
    frame, target = structured
    assert one(frame, target)["rating_source"] == master.SOURCE_NONE
    frame, target = _peer_frame(["D"])
    assert one(frame, target)["rating_source"] == master.SOURCE_NONE


def test_a_bond_with_its_own_rating_is_never_overridden_by_peers() -> None:
    own = make_isin("OWN")
    rows = [
        sec_row(make_isin("P1"), rating_text="CRISIL AAA"),
        sec_row(own, rating_text="CRISIL BBB"),
    ]
    frame, _ = build(rows)
    row = one(frame, own)
    assert row["rating"] == "BBB" and not row["is_rating_imputed"]


def test_peers_are_the_same_issuer_cluster_and_not_a_different_issuer() -> None:
    target = make_isin("TGT")
    other = make_isin("OTHER")
    frame, _ = build(
        [
            sec_row(target, issuer_name="Alpha Finance Limited"),
            sec_row(
                other, issuer_name="Totally Different Housing Limited", rating_text="CRISIL AAA"
            ),
        ]
    )
    assert one(frame, target)["rating_source"] == master.SOURCE_NONE


def test_peer_rating_date_is_the_latest_date_among_the_peers_used() -> None:
    rows = [
        sec_row(make_isin("P1"), rating_text="CRISIL AA", trade_date=D1),
        sec_row(make_isin("P2"), rating_text="CRISIL AA", trade_date=D2),
        sec_row(make_isin("TGT"), rating_text="-", trade_date=D1),
    ]
    frame, _ = build(rows)
    assert one(frame, make_isin("TGT"))["rating_source_date"] == D2


def test_is_rating_imputed_is_true_exactly_for_peer_sourced_ratings() -> None:
    rows = [sec_row(make_isin(f"P{i}"), rating_text="CRISIL AA") for i in range(3)]
    rows.append(sec_row(make_isin("NOR"), rating_text="-"))
    frame, _ = build(rows)
    assert (frame["is_rating_imputed"] == (frame["rating_source"] == master.SOURCE_PEER)).all()
    assert frame["is_rating_imputed"].any()


def test_structure_flags_come_through_to_the_master() -> None:
    perp, ptc = make_isin("PERP"), make_isin("E0A001501")
    frame, _ = build(
        [
            sec_row(perp, description="ALPHA PERP NCD 15JA30"),
            sec_row(ptc, issuer_name="Pass Trust Limited"),
            sec_row(
                make_isin("SENT"), maturity_date=date(9999, 12, 31), issuer_name="Sent Limited"
            ),
        ]
    )
    assert "perpetual" in str(one(frame, perp)["unsupported_reason"])
    assert "pass_through_certificate" in str(one(frame, ptc)["unsupported_reason"])
    assert "implausible_maturity" in str(one(frame, make_isin("SENT"))["unsupported_reason"])
    assert (frame["is_supported"] == frame["unsupported_reason"].isna()).all()


def test_the_log_counts_what_the_master_flagged() -> None:
    zero = make_isin("Z")
    frame, log = build(
        [sec_row(zero, coupon_pct=0.0), sec_row(make_isin("OK"), issuer_name="Ok Limited")]
    )
    assert log.count("flagged", "coupon_zero_unconfirmed", "bond_master") == 1
    assert log.count("flagged", "isin_rows_built", "bond_master") == len(frame)


def test_the_build_is_deterministic_regardless_of_row_order() -> None:
    rows = [
        sec_row(make_isin(f"R{i}"), coupon_pct=float(i), rating_text="CRISIL AA") for i in range(6)
    ]
    a, _ = build(rows)
    b, _ = build(list(reversed(rows)))
    pd.testing.assert_frame_equal(a, b)
