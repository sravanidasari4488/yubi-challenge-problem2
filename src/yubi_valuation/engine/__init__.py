"""Public inference API: instruments in, valuations with confidence metrics out.

Typical use::

    from yubi_valuation.engine import ValuationEngine, ValuationStatus

    engine = ValuationEngine.from_processed("data/processed")
    result = engine.value("INE123A07019", "2026-11-30", confidence=0.90)
    assert result.status in {ValuationStatus.OK, ValuationStatus.LOW_CONFIDENCE,
                             ValuationStatus.ABSTAIN}

Or the module-level wrappers::

    from yubi_valuation.engine import value, value_batch

    result = value("INE123A07019", "2026-11-30", engine=engine)
"""

from yubi_valuation.engine.errors import (
    AsOfBeforeTrainingError,
    ConfidenceError,
    EmptyHistoryError,
    EngineError,
    MalformedIsinError,
    UnknownIsinError,
)
from yubi_valuation.engine.policy import DEFAULT_POLICY, AbstentionPolicy
from yubi_valuation.engine.service import ValuationEngine, value, value_batch
from yubi_valuation.engine.types import (
    ComparableBond,
    Explanation,
    FeatureContribution,
    ReasonCode,
    ValuationResult,
    ValuationStatus,
)

__all__ = [
    "DEFAULT_POLICY",
    "AbstentionPolicy",
    "AsOfBeforeTrainingError",
    "ComparableBond",
    "ConfidenceError",
    "EmptyHistoryError",
    "EngineError",
    "Explanation",
    "FeatureContribution",
    "MalformedIsinError",
    "ReasonCode",
    "UnknownIsinError",
    "ValuationEngine",
    "ValuationResult",
    "ValuationStatus",
    "value",
    "value_batch",
]
