"""Typed errors for the public valuation API.

Validation failures that cannot produce a valuation (bad ISIN, bad confidence, as-of
before any training day, empty trade book) raise these. Abstention is *not* an error: it
returns a :class:`~yubi_valuation.engine.types.ValuationResult` with ``status=ABSTAIN`` and
a reason code.
"""

from __future__ import annotations


class EngineError(ValueError):
    """Base class for valuation API errors."""


class MalformedIsinError(EngineError):
    """ISIN fails the ISO 6166 pattern or check digit."""


class UnknownIsinError(EngineError):
    """ISIN is well-formed but absent from the bond master."""


class ConfidenceError(EngineError):
    """``confidence`` is outside the open interval (0, 1)."""


class AsOfBeforeTrainingError(EngineError):
    """Valuation date is before the first trading day the model was fitted on."""


class EmptyHistoryError(EngineError):
    """The trade book has no prints strictly before ``as_of``."""
