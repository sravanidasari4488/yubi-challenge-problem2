"""Normalise Indian credit-rating strings onto one ordinal scale.

Scale (best to worst); ``rating_notch`` rises with credit quality so ``AAA > AA+`` holds
numerically::

    AAA=18  AA+=17  AA=16  AA-=15  A+=14  A=13  A-=12  BBB+=11  BBB=10  BBB-=9
    BB+=8   BB=7    BB-=6  B+=5    B=4    B-=3   C=2    D=1

Handled input styles (all seen in the NSDL reports):

* several agencies in one cell, ``CRISIL AAA STABLE / CARE AAA / ICRA AAA``, separated
  by ``/`` or ``&``;
* outlook tags ``Stable``, ``Positive``, ``Negative``, ``Developing``, ``Watch``,
  attached with a space, ``/`` or directly (``AA-Positive`` is ``AA-`` with a Positive
  outlook, not ``AA``);
* suffixes ``(CE)`` credit enhancement, ``(SO)`` structured obligation, ``(IND)``
  national scale, ``(Issuer Not Cooperating)``, and the ``PP-MLD`` prefix of
  principal-protected market-linked debentures;
* ``DEFAULT`` and ``D``, mapped to the bottom notch.

With several agencies the consolidated notch is the **minimum** (most conservative)::

    notch = min_i notch_i

so it does not depend on the order of the agencies or on any outlook text.
Short-term ratings (``A1+``, ``P-1``) are recognised but deliberately not mapped: they
sit on a different scale and would be wrong if forced onto this one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

SCALE: Final[tuple[str, ...]] = (
    "D",
    "C",
    "B-",
    "B",
    "B+",
    "BB-",
    "BB",
    "BB+",
    "BBB-",
    "BBB",
    "BBB+",
    "A-",
    "A",
    "A+",
    "AA-",
    "AA",
    "AA+",
    "AAA",
)
NOTCH_OF: Final[dict[str, int]] = {label: i + 1 for i, label in enumerate(SCALE)}
LABEL_OF: Final[dict[int, str]] = {n: label for label, n in NOTCH_OF.items()}
MIN_NOTCH: Final[int] = 1
MAX_NOTCH: Final[int] = len(SCALE)

_AGENCY_ALIASES: Final[dict[str, str]] = {
    "CRISIL": "CRISIL",
    "CARE": "CARE",
    "ICRA": "ICRA",
    "IND-RA": "IND-RA",
    "INDIA RATINGS": "IND-RA",
    "IND": "IND-RA",
    "FITCH": "FITCH",
    "BWR": "BWR",
    "BRICKWORK": "BWR",
    "ACUITE": "ACUITE",
    "SMERA": "ACUITE",
    "INFOMERICS": "INFOMERICS",
    "IRR": "IRR",
}
_OUTLOOKS: Final[tuple[str, ...]] = ("STABLE", "POSITIVE", "NEGATIVE", "DEVELOPING", "WATCH")

# Alternatives are tried left to right at each position, so the longer / more specific
# ones come first. "(IND)" is consumed whole by `suffix` before `agency` can see "IND".
_TOKEN = re.compile(
    r"""
    (?P<suffix>\((?:CE|SO|IND|ISSUER\s+NOT\s+COOPERATING|PROVISIONAL|PROV)\))
  | (?P<default>\bDEFAULT(?:ED)?\b)
  | (?P<mld>\bMLD\b)
  | (?P<outlook>\b(?:STABLE|POSITIVE|NEGATIVE|DEVELOPING|WATCH)\b)
    | \b(?P<agency>CRISIL|CARE|ICRA|IND-RA|INDIA\ RATINGS?(?:\ AND\ RESEARCH)?|FITCH|BWR
        |BRICKWORK|ACUITE|SMERA|INFOMERICS|IRR|IND)\b
  | (?<![A-Z0-9])(?P<short>A[1-4]\+?|P-?[1-4])(?![A-Z0-9])
  | (?<![A-Z0-9])(?P<symbol>AAA|AA|A|BBB|BB|B|C|D)(?:(?P<sign>[+-])|(?![A-Z0-9]))
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class AgencyRating:
    """One agency's view inside a rating cell."""

    agency: str | None
    notch: int
    outlook: str | None
    structured: bool


@dataclass(frozen=True)
class ParsedRating:
    """Consolidated reading of a rating cell.

    Attributes:
        notch: Minimum notch over agencies (see module docstring), or ``None``.
        label: Scale label of ``notch``, e.g. ``"AA+"``.
        agencies: Distinct agency names in order of appearance.
        n_agencies: Number of per-agency ratings found.
        dispersion: ``max - min`` notch across agencies (0 when they agree).
        outlook: Outlook of the agencies that set the minimum (first stated), if any.
        structured: ``True`` for ``(CE)``, ``(SO)`` or market-linked ratings, which rate
            the enhancement or structure rather than the issuer.
        problem: Why the cell could not be mapped, else ``None``.
    """

    notch: int | None
    label: str | None
    agencies: tuple[str, ...] = ()
    n_agencies: int = 0
    dispersion: int = 0
    outlook: str | None = None
    structured: bool = False
    problem: str | None = None


class _Builder:
    """Accumulates the per-agency ratings while scanning tokens left to right."""

    def __init__(self, structured_everywhere: bool) -> None:
        self.parts: list[AgencyRating] = []
        self.structured_everywhere = structured_everywhere
        self._agency: str | None = None
        self._notch: int | None = None
        self._outlook: str | None = None
        self._structured = structured_everywhere
        self._open = False

    def start(self, agency: str | None) -> None:
        self.flush()
        self._agency = agency
        self._notch = None
        self._outlook = None
        self._structured = self.structured_everywhere
        self._open = True

    def set_notch(self, notch: int | None) -> None:
        if not self._open or self._notch is not None:
            self.start(None)
        self._notch = notch

    def set_outlook(self, outlook: str) -> None:
        if self._open:
            self._outlook = outlook

    def mark_structured(self) -> None:
        if self._open:
            self._structured = True
        else:
            self.structured_everywhere = True

    def flush(self) -> None:
        if self._open and self._notch is not None:
            self.parts.append(
                AgencyRating(self._agency, self._notch, self._outlook, self._structured)
            )
        self._open = False


def _canonical_agency(matched: str) -> str:
    if matched.startswith("INDIA RATING"):
        return "IND-RA"
    return _AGENCY_ALIASES[matched]


def _notch(symbol: str, sign: str | None) -> int | None:
    if symbol in ("AAA", "C", "D"):
        return NOTCH_OF[symbol]  # AAA+/AAA-, C+/C-, D+/D- do not exist: sign ignored
    return NOTCH_OF.get(f"{symbol}{sign or ''}")


def parse_rating(text: str | None) -> ParsedRating:
    """Parse one rating cell into a :class:`ParsedRating`.

    Args:
        text: Raw cell such as ``"CRISIL AA-Positive /ACUITE AA- Stable"``.

    Returns:
        A ``ParsedRating``; ``notch`` is ``None`` (with ``problem`` set) for blank cells,
        short-term ratings and anything unrecognised. Never raises.
    """
    if text is None or not text.strip() or text.strip() in {"-", "--"}:
        return ParsedRating(None, None, problem="missing")
    upper = text.upper().replace("&", "/")
    original = text.replace("&", "/")
    comparable = len(upper) == len(original)  # true for ASCII; guards the case check below

    builder = _Builder(structured_everywhere=bool(re.search(r"\bMLD\b", upper)))
    short_term = False
    for match in _TOKEN.finditer(upper):
        if match.group("agency"):
            builder.start(_canonical_agency(match.group("agency")))
        elif match.group("symbol"):
            # Grades are written in capitals; the word "a" in free text is not an A rating.
            written = original[match.start("symbol") : match.end("symbol")]
            if comparable and written != written.upper():
                continue
            builder.set_notch(_notch(match.group("symbol"), match.group("sign")))
        elif match.group("default"):
            builder.set_notch(NOTCH_OF["D"])
        elif match.group("outlook"):
            builder.set_outlook(match.group("outlook").lower())
        elif match.group("suffix") in ("(CE)", "(SO)"):
            builder.mark_structured()
        elif match.group("short"):
            short_term = True
    builder.flush()

    parts = builder.parts
    if not parts:
        reason = "short_term_rating_not_mapped" if short_term else "unrecognised_rating_text"
        return ParsedRating(None, None, problem=reason)

    lowest = min(parts, key=lambda p: p.notch)
    # Among agencies tied at the minimum, report the first outlook that is stated.
    tied_outlooks = [p.outlook for p in parts if p.notch == lowest.notch and p.outlook]
    agencies: list[str] = []
    for part in parts:
        if part.agency and part.agency not in agencies:
            agencies.append(part.agency)
    notches = [p.notch for p in parts]
    return ParsedRating(
        notch=lowest.notch,
        label=LABEL_OF[lowest.notch],
        agencies=tuple(agencies),
        n_agencies=len(parts),
        dispersion=max(notches) - min(notches),
        outlook=tied_outlooks[0] if tied_outlooks else None,
        structured=any(p.structured for p in parts) or builder.structured_everywhere,
    )


def label_for(notch: float) -> str | None:
    """Scale label for a (possibly fractional) notch, rounded *down* (conservative).

    A peer average is never rounded up into a better rating than any evidence supports.
    """
    if notch != notch:  # NaN
        return None
    return LABEL_OF.get(max(MIN_NOTCH, min(MAX_NOTCH, int(notch))))
