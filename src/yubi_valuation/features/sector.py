r"""Sector from issuer-name keywords (there is no sector field in the NSDL extract).

The extract has no industry classification. A bond's sector is the first matching bucket
below, applied to the upper-cased issuer name (and, failing that, ``issuer_key``). The
order is specific-before-general so e.g. ``HOUSING FINANCE`` is ``housing`` not
``nbfc``. Anything unmatched is ``other``. Documented in ``docs/features.md``.
"""

from __future__ import annotations

import re

import pandas as pd

# (sector, keyword pattern). First match wins; keep specific sectors above broad ones.
_SECTOR_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("housing", re.compile(r"\bHOUSING\b|\bHOME\s+FINANCE\b|\bHFC\b")),
    (
        "bank",
        re.compile(
            r"\bBANK\b|\bBANKING\b|\bSBI\b|\bHDFC\s+BANK\b|\bICICI\s+BANK\b|\bAXIS\s+BANK\b"
        ),
    ),
    ("power", re.compile(r"\bPOWER\b|\bELECTRIC\b|\bENERGY\b|\bRENEWABLE\b|\bSOLAR\b|\bWIND\b")),
    (
        "infrastructure",
        re.compile(r"\bINFRA\b|\bINFRASTRUCTURE\b|\bHIGHWAY\b|\bROAD\b|\bPORT\b|\bAIRPORT\b"),
    ),
    (
        "real_estate",
        re.compile(r"\bREAL\s+ESTATE\b|\bPROPERTY\b|\bPROPERTIES\b|\bBUILDER\b|\bDEVELOPER"),
    ),
    (
        "nbfc",
        re.compile(
            r"\bFINANCE\b|\bFINANCIAL\b|\bFINVEST\b|\bCREDIT\b|\bCAPITAL\b|\bNBFC\b|"
            r"\bLEASING\b|\bINVESTMENT\b|\bVENTURE"
        ),
    ),
    (
        "manufacturing",
        re.compile(r"\bSTEEL\b|\bCEMENT\b|\bCHEMICAL\b|\bPHARMA\b|\bAUTO\b|\bTEXTILE\b"),
    ),
    ("telecom", re.compile(r"\bTELECOM\b|\bTELEPHONE\b|\bMOBILE\b|\bBROADBAND\b")),
    ("oil_gas", re.compile(r"\bOIL\b|\bGAS\b|\bPETRO\b|\bREFINERY\b")),
)

SECTOR_OTHER = "other"
SECTORS: tuple[str, ...] = (*tuple(name for name, _ in _SECTOR_RULES), SECTOR_OTHER)


def sector_of(name: str | None) -> str:
    """Map one issuer name to a sector bucket; unknown or empty → ``other``."""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return SECTOR_OTHER
    text = str(name).upper()
    if not text.strip():
        return SECTOR_OTHER
    for sector, pattern in _SECTOR_RULES:
        if pattern.search(text):
            return sector
    return SECTOR_OTHER


def sector_series(issuers: pd.Series) -> pd.Series:
    """Vectorised :func:`sector_of` over an issuer-name series."""
    return issuers.map(sector_of).astype("string")
