"""Build ``bond_master``: one row per ISIN, merged from secondary trades and primary issuance.

Resolution rules, each driven by something verified in the 21 Oct - 4 Dec 2026 data:

**Coupon.** ``0`` is not a coupon: the OTC table prints ``0.0000`` for bonds whose
capital-market rows show a real coupon, and the primary table prints ``0`` for bonus and
rights issues. Per ISIN, over all rows and both tables:

* exactly one distinct non-zero value: that coupon (``ok``; ``zero_overridden`` if a
  ``0`` also appeared);
* several non-zero values: the most frequent, flagged ``conflicting_nonzero`` (floating,
  step-up or reset suspected) and ambiguous;
* only zeros: ``0`` flagged ``zero_coupon_explicit`` if the description says
  ``ZERO COUPON``/``ZC``, else ``zero_unconfirmed`` (ambiguous: zero-coupon, bonus issue
  or just unknown);
* no value at all (blank in primary): ``missing``.

**Rating** (per ISIN, nothing is invented silently). ``rating_source`` is one of

* ``secondary_row``: a capital-market row (or OTC ``DEFAULT``) for the same ISIN;
* ``primary_issuance``: the primary-issuance table for the same ISIN, any day;
* ``issuer_peer``: other ISINs of the same issuer cluster, when none is rated itself;
  the rating is ``floor(median(peer notches))`` (never rounded up) and only used if
  peers lie within ``MAX_PEER_SPREAD`` notches; structured (CE/SO/MLD) and defaulted
  peers do not propagate;
* ``none``.

``is_rating_imputed`` is true only for ``issuer_peer``. ``rating_source_date`` is the first
date the evidence was observed (for peers, the latest date among the peers used), so a
model must treat a rating as unknown before that date to avoid look-ahead.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from typing import Final

import pandas as pd

from yubi_valuation.data import ratings, schema, structure
from yubi_valuation.data.exclusions import ExclusionLog
from yubi_valuation.data.face_value import SOURCE_UNAVAILABLE
from yubi_valuation.data.issuers import cluster_issuers

COUPON_OK: Final[str] = "ok"
COUPON_ZERO_OVERRIDDEN: Final[str] = "zero_overridden"
COUPON_ZERO_EXPLICIT: Final[str] = "zero_coupon_explicit"
COUPON_ZERO_UNCONFIRMED: Final[str] = "zero_unconfirmed"
COUPON_CONFLICT: Final[str] = "conflicting_nonzero"
COUPON_MISSING: Final[str] = "missing"

SOURCE_SECONDARY: Final[str] = "secondary_row"
SOURCE_PRIMARY: Final[str] = "primary_issuance"
SOURCE_PEER: Final[str] = "issuer_peer"
SOURCE_NONE: Final[str] = "none"

MAX_PEER_SPREAD: Final[int] = 2
LISTING_LABELS: Final[dict[str, str]] = {"L": "listed", "UL": "unlisted"}


@dataclass
class _IsinFacts:
    """Everything observed about one ISIN, accumulated row by row."""

    names: Counter[str] = field(default_factory=Counter)
    name_last_seen: dict[str, date] = field(default_factory=dict)
    listing: Counter[str] = field(default_factory=Counter)
    coupons: Counter[float] = field(default_factory=Counter)
    zero_seen: bool = False
    maturities: Counter[date] = field(default_factory=Counter)
    descriptions: set[str] = field(default_factory=set)
    rating_texts: list[tuple[date, str, str]] = field(default_factory=list)
    in_secondary: bool = False
    in_primary: bool = False
    last_trade: date | None = None
    tranches: list[tuple[date | None, float, float, str, str]] = field(default_factory=list)


def _note_name(facts: _IsinFacts, name: object, when: date) -> None:
    if isinstance(name, str) and name.strip():
        text = name.strip()
        facts.names[text] += 1
        if text not in facts.name_last_seen or when > facts.name_last_seen[text]:
            facts.name_last_seen[text] = when


def _note_coupon(facts: _IsinFacts, coupon: float) -> None:
    if coupon != coupon:  # NaN
        return
    if coupon == 0.0:
        facts.zero_seen = True
    elif coupon > 0.0:
        facts.coupons[round(coupon, 4)] += 1


def _accumulate(sec: pd.DataFrame, pri: pd.DataFrame) -> dict[str, _IsinFacts]:
    facts: dict[str, _IsinFacts] = defaultdict(_IsinFacts)
    for row in sec.itertuples(index=False):
        f = facts[row.isin]
        f.in_secondary = True
        _note_name(f, row.issuer_name, row.trade_date)
        listing = str(row.listing_raw).strip().upper()
        if listing in LISTING_LABELS:
            f.listing[listing] += 1
        _note_coupon(f, row.coupon_pct)
        if isinstance(row.maturity_date, date):
            f.maturities[row.maturity_date] += 1
        if isinstance(row.description, str) and row.description.strip() not in ("", "-"):
            f.descriptions.add(row.description.strip())
        if isinstance(row.rating_text, str) and row.rating_text.strip() not in ("", "-"):
            f.rating_texts.append((row.trade_date, row.rating_text.strip(), SOURCE_SECONDARY))
        if f.last_trade is None or row.trade_date > f.last_trade:
            f.last_trade = row.trade_date

    # Several agencies for one issue arrive as several primary rows on the same day;
    # join them so the consolidated rating sees every agency.
    by_day: dict[tuple[str, date], list[str]] = defaultdict(list)
    for row in pri.itertuples(index=False):
        f = facts[row.isin]
        f.in_primary = True
        _note_name(f, row.issuer_name, row.report_date)
        _note_coupon(f, row.coupon_pct)
        if isinstance(row.maturity_date, date):
            f.maturities[row.maturity_date] += 1
        agency = str(row.rating_agency).strip()
        grade = str(row.rating).strip()
        if grade and grade != "-":
            by_day[(row.isin, row.report_date)].append(f"{agency} {grade}".strip())
        f.tranches.append(
            (row.issue_date, row.issue_size_cr, row.issue_price, row.offer_type, row.mode_of_issue)
        )
    for (isin, day), parts in by_day.items():
        facts[isin].rating_texts.append((day, " / ".join(parts), SOURCE_PRIMARY))
    return facts


def _resolve_coupon(f: _IsinFacts, explicit_zero: bool) -> tuple[float, str]:
    if len(f.coupons) == 1:
        (value,) = f.coupons
        return value, COUPON_ZERO_OVERRIDDEN if f.zero_seen else COUPON_OK
    if len(f.coupons) > 1:
        ranked = sorted(f.coupons.items(), key=lambda kv: (-kv[1], -kv[0]))
        return ranked[0][0], COUPON_CONFLICT
    if f.zero_seen:
        return 0.0, COUPON_ZERO_EXPLICIT if explicit_zero else COUPON_ZERO_UNCONFIRMED
    return float("nan"), COUPON_MISSING


@dataclass(frozen=True)
class _DirectRating:
    parsed: ratings.ParsedRating
    source: str
    first_seen: date


def _direct_rating(f: _IsinFacts, log_problems: Counter[str]) -> _DirectRating | None:
    """Latest rating text for the ISIN (secondary wins ties), dated by its first sighting."""
    best: tuple[date, int, str, str] | None = None
    first_seen: dict[tuple[str, str], date] = {}
    for when, text, source in f.rating_texts:
        key = (source, text)
        first_seen[key] = min(when, first_seen.get(key, when))
        rank = 1 if source == SOURCE_SECONDARY else 0
        candidate = (when, rank, source, text)
        parsed = ratings.parse_rating(text)
        if parsed.notch is None:
            log_problems[parsed.problem or "unrecognised_rating_text"] += 1
            continue
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    if best is None:
        return None
    _, _, source, text = best
    return _DirectRating(ratings.parse_rating(text), source, first_seen[(source, text)])


def _impute_from_peers(
    direct: dict[str, _DirectRating | None], cluster: dict[str, str]
) -> tuple[dict[str, tuple[int, date, int]], int]:
    """Peer ratings per unrated ISIN.

    Returns ``{isin: (notch, evidence_date, n_peers)}``, plus how many
    ISINs were left unrated because their peers disagreed by more than ``MAX_PEER_SPREAD``.
    """
    pool: dict[str, list[tuple[int, date]]] = defaultdict(list)
    for isin, rating in direct.items():
        if (
            rating is not None
            and not rating.parsed.structured
            and rating.parsed.notch is not None
            and rating.parsed.notch > ratings.MIN_NOTCH
        ):
            pool[cluster[isin]].append((rating.parsed.notch, rating.first_seen))
    imputed: dict[str, tuple[int, date, int]] = {}
    conflicted = 0
    for isin, rating in direct.items():
        if rating is not None or cluster[isin] not in pool:
            continue
        peers = pool[cluster[isin]]
        notches = [n for n, _ in peers]
        if max(notches) - min(notches) > MAX_PEER_SPREAD:
            conflicted += 1
            continue
        median = int(statistics.median(notches))  # floor: never above the evidence
        imputed[isin] = (median, max(d for _, d in peers), len(peers))
    return imputed, conflicted


def build_bond_master(
    sec: pd.DataFrame, pri: pd.DataFrame, trades: pd.DataFrame, log: ExclusionLog
) -> pd.DataFrame:
    """Merge secondary rows, primary rows and trade faces into one row per ISIN.

    Args:
        sec: Cleaned secondary rows with columns ``isin``, ``trade_date`` (date),
            ``issuer_name``, ``description``, ``listing_raw``, ``coupon_pct``,
            ``maturity_date`` (date or None) and ``rating_text``.
        pri: Cleaned primary rows with ``isin``, ``issuer_name``, ``offer_type``,
            ``issue_size_cr``, ``issue_price``, ``issue_date``, ``maturity_date``,
            ``coupon_pct``, ``mode_of_issue``, ``rating_agency``, ``rating``, ``report_date``.
        trades: The trades table (for ``isin``, ``face_value_per_bond``, ``face_value_source``).
        log: Receives counts of every flag and imputation made here.

    Returns:
        DataFrame with ``schema.BOND_MASTER_COLUMNS``, sorted by ISIN.
    """
    facts = _accumulate(sec, pri)
    isins = sorted(facts)
    cluster = cluster_issuers(
        pd.concat([sec[["isin", "issuer_name"]], pri[["isin", "issuer_name"]]], ignore_index=True)
    )

    faces_by_isin: dict[str, Counter[float]] = defaultdict(Counter)
    face_source_by_isin: dict[str, Counter[str]] = defaultdict(Counter)
    usable = trades.dropna(subset=["face_value_per_bond"])
    for isin, face, source in zip(
        usable["isin"], usable["face_value_per_bond"], usable["face_value_source"], strict=True
    ):
        faces_by_isin[isin][round(float(face), 2)] += 1
        face_source_by_isin[isin][str(source)] += 1

    problems: Counter[str] = Counter()
    direct = {isin: _direct_rating(facts[isin], problems) for isin in isins}
    peer, peer_conflicts = _impute_from_peers(direct, cluster)

    rows: list[dict[str, object]] = []
    for isin in isins:
        f = facts[isin]
        text_flags: set[str] = set()
        for description in f.descriptions:
            text_flags |= structure.scan_text(description)
        for _, rating_text, _ in f.rating_texts:
            text_flags |= structure.scan_text(rating_text) & {"market_linked"}
        rating_choice = direct[isin]

        coupon, coupon_flag = _resolve_coupon(f, "zero_coupon" in text_flags)
        names = sorted(
            f.names.items(), key=lambda kv: (-kv[1], -f.name_last_seen[kv[0]].toordinal(), kv[0])
        )
        maturity = (
            sorted(f.maturities.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            if f.maturities
            else None
        )

        parsed = rating_choice.parsed if rating_choice else None
        rating_label: str | None = parsed.label if parsed else None
        notch: int | None = parsed.notch if parsed else None
        agency = "|".join(parsed.agencies) if parsed and parsed.agencies else None
        outlook = parsed.outlook if parsed else None
        n_agencies = parsed.n_agencies if parsed else 0
        structured = bool(parsed.structured) if parsed else False
        source = rating_choice.source if rating_choice else SOURCE_NONE
        source_date: date | None = rating_choice.first_seen if rating_choice else None
        imputed = False
        if rating_choice is None and isin in peer:
            notch, source_date, n_peers = peer[isin]
            rating_label = ratings.LABEL_OF[notch]
            source, imputed, n_agencies = SOURCE_PEER, True, n_peers
            agency = None

        faces = faces_by_isin.get(isin, Counter())
        face = (
            sorted(faces.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] if faces else float("nan")
        )
        face_source = (
            sorted(face_source_by_isin[isin].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            if faces
            else SOURCE_UNAVAILABLE
        )

        instrument_type, reasons = structure.classify(
            structure.StructureInputs(
                isin=isin,
                text_flags=frozenset(text_flags),
                coupon_flag=coupon_flag,
                maturity_dates=frozenset(f.maturities),
                last_observed=f.last_trade,
                face_values=frozenset(faces),
                rating_notch=notch if source != SOURCE_PEER else None,
            )
        )

        tranches = sorted(f.tranches, key=lambda t: (t[0] is None, t[0] or date.max, t[1]))
        distinct = {(t[0], round(t[1], 6)) for t in tranches if t[1] == t[1]}
        issue_dates = [t[0] for t in tranches if t[0] is not None]
        listing = (
            LISTING_LABELS[sorted(f.listing.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]]
            if f.listing
            else None
        )
        rows.append(
            {
                "isin": isin,
                "issuer": names[0][0] if names else None,
                "issuer_key": cluster[isin],
                "seen_in": "both"
                if f.in_secondary and f.in_primary
                else ("secondary" if f.in_secondary else "primary"),
                "listing_status": listing,
                "coupon_pct": coupon,
                "coupon_flag": coupon_flag,
                "coupon_is_ambiguous": coupon_flag
                in (COUPON_ZERO_UNCONFIRMED, COUPON_CONFLICT, COUPON_MISSING),
                "maturity_date": maturity,
                "issue_date": min(issue_dates) if issue_dates else None,
                "issue_size_cr": float(sum(s for _, s in distinct)) if distinct else float("nan"),
                "n_issue_tranches": len(distinct),
                "issue_price": tranches[0][2] if tranches else float("nan"),
                "mode_of_issue": (tranches[0][4] or None) if tranches else None,
                "offer_type": (tranches[0][3] or None) if tranches else None,
                "instrument_type": instrument_type,
                "rating": rating_label,
                "rating_notch": notch,
                "rating_agency": agency,
                "rating_outlook": outlook,
                "rating_n_agencies": n_agencies,
                "rating_is_structured": structured,
                "rating_source": source,
                "rating_source_date": source_date,
                "is_rating_imputed": imputed,
                "face_value_per_bond": face,
                "face_value_source": face_source,
                "unsupported_reason": ";".join(reasons) if reasons else None,
                "is_supported": not reasons,
            }
        )

    master = pd.DataFrame(rows, columns=list(schema.BOND_MASTER_COLUMNS))
    master["rating_notch"] = master["rating_notch"].astype("Int64")
    _log_master(master, problems, peer_conflicts, log)
    return master


def _log_master(
    master: pd.DataFrame, problems: Counter[str], peer_conflicts: int, log: ExclusionLog
) -> None:
    n = len(master)
    log.add("flagged", "bond_master", "isin_rows_built", n, note="one row per distinct ISIN")
    for flag in (COUPON_ZERO_UNCONFIRMED, COUPON_CONFLICT, COUPON_MISSING, COUPON_ZERO_OVERRIDDEN):
        sel = master["coupon_flag"] == flag
        log.add("flagged", "bond_master", f"coupon_{flag}", int(sel.sum()), master.loc[sel, "isin"])
    imputed = master["is_rating_imputed"]
    log.add(
        "imputed",
        "bond_master",
        "rating_from_issuer_peer",
        int(imputed.sum()),
        master.loc[imputed, "isin"],
        note=f"peers within {MAX_PEER_SPREAD} notches; structured and defaulted peers excluded",
    )
    log.add(
        "flagged",
        "bond_master",
        "rating_not_imputed_peer_conflict",
        peer_conflicts,
        note=f"peers disagree by more than {MAX_PEER_SPREAD} notches",
    )
    for reason, count in sorted(problems.items()):
        log.add("flagged", "bond_master", f"rating_text_{reason}", count)
    if not problems:
        log.add("flagged", "bond_master", "rating_text_unrecognised_rating_text", 0)
    unsupported = master[~master["is_supported"].astype(bool)]
    log.add(
        "flagged", "bond_master", "unsupported_instruments", len(unsupported), unsupported["isin"]
    )
    counts: Counter[str] = Counter()
    for text in unsupported["unsupported_reason"].dropna():
        counts.update(str(text).split(";"))
    for reason in structure.REASONS:
        log.add("flagged", "bond_master", f"unsupported:{reason}", counts.get(reason, 0))
