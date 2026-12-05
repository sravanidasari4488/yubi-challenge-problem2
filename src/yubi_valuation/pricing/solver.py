r"""Vectorised root finder: Newton's method safeguarded by bisection.

Solves :math:`g(x) = 0` for a strictly *decreasing* :math:`g` (a bond price minus the target
price, as a function of yield) on a bracket :math:`[l, h]` with :math:`g(l) > 0 > g(h)`.

Each iteration, for every still-active element:

1. evaluate :math:`g(x)` and :math:`g'(x)`;
2. shrink the bracket: :math:`l \leftarrow x` if :math:`g(x) > 0`, else :math:`h \leftarrow x`;
3. take the Newton step :math:`x' = x - g(x)/g'(x)`; if it is not finite or leaves the open
   bracket :math:`(l, h)`, take the bisection step :math:`x' = (l + h)/2` instead.

An element has converged when :math:`|x' - x| \le \text{tol}` or :math:`h - l \le \text{tol}`.
Newton's quadratic convergence makes the first test an error bound far below ``tol`` in
practice, and the bracket guarantees termination in at most
:math:`\log_2((h - l)/\text{tol})` bisections when Newton misbehaves.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
ValueAndSlope = Callable[[FloatArray], tuple[FloatArray, FloatArray]]

DEFAULT_TOLERANCE = 1e-12
"""Absolute tolerance on the root (a yield, as a decimal: 1e-12 is 1e-10 bp)."""


@dataclass(frozen=True)
class SolveResult:
    """Outcome of :func:`solve_decreasing`.

    Attributes:
        root: Root estimate per element.
        converged: True where the tolerance was met.
        iterations: Number of iterations used by the slowest element.
    """

    root: FloatArray
    converged: npt.NDArray[np.bool_]
    iterations: int


def solve_decreasing(
    function: ValueAndSlope,
    lower: FloatArray,
    upper: FloatArray,
    start: FloatArray,
    *,
    tol: float = DEFAULT_TOLERANCE,
    max_iter: int = 200,
) -> SolveResult:
    """Find roots of a decreasing function with bracketed Newton iterations.

    Formula: see the module docstring.

    Args:
        function: ``x -> (g(x), g'(x))`` evaluated elementwise on arrays.
        lower: Bracket lower ends with ``g(lower) > 0``.
        upper: Bracket upper ends with ``g(upper) < 0``.
        start: Initial guesses, clipped into the bracket.
        tol: Absolute tolerance on the root.
        max_iter: Iteration cap.

    Returns:
        A :class:`SolveResult`. Elements that hit ``max_iter`` have ``converged`` false.
    """
    lo = np.array(lower, dtype=np.float64)
    hi = np.array(upper, dtype=np.float64)
    x = np.clip(np.array(start, dtype=np.float64), lo, hi)
    done = np.zeros(x.shape, dtype=bool)
    used = 0
    for used in range(1, max_iter + 1):  # noqa: B007
        with np.errstate(all="ignore"):
            g, slope = function(x)
            positive = g > 0
            lo = np.where(~done & positive, x, lo)
            hi = np.where(~done & ~positive, x, hi)
            newton = x - g / slope
            usable = np.isfinite(newton) & (newton >= lo) & (newton <= hi)
            candidate = np.where(usable, newton, 0.5 * (lo + hi))
        step = np.abs(candidate - x)
        finished = (step <= tol) | ((hi - lo) <= tol) | (g == 0)
        x = np.where(done, x, candidate)
        done = done | finished
        if done.all():
            break
    return SolveResult(root=x, converged=done, iterations=used)
