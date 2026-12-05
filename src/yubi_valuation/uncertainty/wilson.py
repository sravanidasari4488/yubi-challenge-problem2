"""Wilson score interval for a binomial proportion."""

from __future__ import annotations

import math


def wilson_interval(
    successes: float | int,
    n: int,
    *,
    z: float = 1.96,
) -> tuple[float, float]:
    """Wilson (1927) 95% CI by default for ``successes / n``.

    Returns ``(nan, nan)`` when ``n < 1``. Bounds are clipped to ``[0, 1]``.
    """
    if n < 1:
        return float("nan"), float("nan")
    k = float(successes)
    if k < 0.0 or k > float(n):
        # Allow fractional expected counts from coverage * n.
        k = max(0.0, min(float(n), k))
    phat = k / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    centre = phat + z2 / (2.0 * float(n))
    half = z * math.sqrt((phat * (1.0 - phat) + z2 / (4.0 * float(n))) / float(n))
    lo = (centre - half) / denom
    hi = (centre + half) / denom
    return max(0.0, lo), min(1.0, hi)
