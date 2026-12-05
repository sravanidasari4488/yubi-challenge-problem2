"""Issuer identity: normalised names and clusters of ISINs that belong to one issuer.

Neither field is a clean key on its own (checked on the 21 Oct - 4 Dec 2026 window):

* the first 7 characters of an ISIN (``INE020B``) are an NSDL issuer code, but 40 codes
  carry several spellings and 13 groups use more than one code;
* names differ by case, ``LTD``/``LIMITED``, ``&``/``AND`` and ``(FORMERLY ...)``
  suffixes, and a few are junk (``L``, ``BOB SR 3 OPT 2``).

So issuer identity is the connected component of a graph whose nodes are ISIN
prefixes and normalised names, with an edge wherever an ISIN row ties a prefix to a
name. Names that are too short to be trustworthy (under 5 characters, or a single
word) are not allowed to bridge two codes, which stops junk names from merging
unrelated issuers. The cluster id is the most frequent normalised name inside the
component (ties broken alphabetically), so it is deterministic.
"""

from __future__ import annotations

import re
from collections import Counter

import pandas as pd

_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bLTD\b"), "LIMITED"),
    (re.compile(r"\bPVT\b"), "PRIVATE"),
    (re.compile(r"\bCO\b"), "COMPANY"),
    (re.compile(r"\bCORP\b"), "CORPORATION"),
)
MIN_LINKING_NAME_CHARS = 5
ISIN_ISSUER_CODE_LENGTH = 7


def normalise_issuer_name(name: str) -> str:
    """Canonical form of an issuer name.

    Upper case, no parentheticals or punctuation, ``&`` as ``AND``, common abbreviations
    expanded, single spaces.
    """
    text = re.sub(r"\(.*?\)", " ", name.upper()).replace("&", " AND ")
    text = re.sub(r"[^A-Z0-9 ]", " ", text)
    for pattern, replacement in _REPLACEMENTS:
        text = pattern.sub(replacement, text)
    return re.sub(r"\s+", " ", text).strip()


def _can_link(key: str) -> bool:
    return len(key) >= MIN_LINKING_NAME_CHARS and len(key.split()) >= 2


class _UnionFind:
    def __init__(self) -> None:
        self._parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self._parent.setdefault(item, item)
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:  # path compression
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            # Always attach the lexicographically larger root: result is order independent.
            low, high = sorted((root_a, root_b))
            self._parent[high] = low


def cluster_issuers(rows: pd.DataFrame) -> dict[str, str]:
    """Map every ISIN to an issuer cluster id.

    Args:
        rows: Columns ``isin`` and ``issuer_name``; repeated and conflicting rows allowed.

    Returns:
        ``{isin: issuer_id}`` where ``issuer_id`` is a normalised name. ISINs with no
        usable name get their ISIN prefix as id.
    """
    unique = rows[["isin", "issuer_name"]].drop_duplicates().sort_values(["isin", "issuer_name"])
    forest = _UnionFind()
    isin_prefix: dict[str, str] = {}
    for isin, name in zip(unique["isin"], unique["issuer_name"], strict=True):
        prefix_node = f"code:{isin[:ISIN_ISSUER_CODE_LENGTH]}"
        isin_prefix[isin] = prefix_node
        forest.find(prefix_node)
        key = normalise_issuer_name(name) if isinstance(name, str) else ""
        if key and _can_link(key):
            forest.union(prefix_node, f"name:{key}")

    component_names: dict[str, Counter[str]] = {}
    for isin, name in zip(unique["isin"], unique["issuer_name"], strict=True):
        key = normalise_issuer_name(name) if isinstance(name, str) else ""
        if key and _can_link(key):
            root = forest.find(isin_prefix[isin])
            component_names.setdefault(root, Counter())[key] += 1

    result: dict[str, str] = {}
    for isin in unique["isin"].unique():
        root = forest.find(isin_prefix[isin])
        names = component_names.get(root)
        if names:
            best = sorted(names.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            result[isin] = best
        else:
            result[isin] = isin_prefix[isin].removeprefix("code:")
    return result
