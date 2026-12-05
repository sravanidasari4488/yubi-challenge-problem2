"""Named invariants tracked by the pytest summary table.

Each ``@pytest.mark.invariant`` test should set ``invariant_id`` (1..9) via the marker
argument or via a ``test_invariant_0N_...`` name prefix so ``make test`` can print a
coverage table of the nine evaluator invariants.
"""

from __future__ import annotations

from typing import Final

INVARIANTS: Final[dict[int, str]] = {
    1: "price(yield(price)) round-trip within 1e-9",
    2: "price strictly decreasing in yield",
    3: "lo <= point <= hi; price interval = monotone image of yield interval",
    4: "held-out coverage >= (1-alpha) - tolerance (overall + Mondrian)",
    5: "no look-ahead: deleting rows after t-1 never changes valuation at t",
    6: "determinism: same input + seed => byte-identical output",
    7: "widening: lower liquidity never narrower interval (all else equal)",
    8: "quantile non-crossing: 80% interval inside 95% interval",
    9: "abstention is total: unsupported/insufficient => ABSTAIN + reason, never raise",
}
