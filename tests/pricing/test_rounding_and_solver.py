"""Decimal-safe rounding and the safeguarded Newton solver."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st

from yubi_valuation.pricing import InvalidInputError, round_half_up, round_price, round_yield
from yubi_valuation.pricing.solver import solve_decreasing


def test_round_half_up_is_decimal_safe_where_python_round_is_not() -> None:
    assert round(2.675, 2) == 2.67  # binary float: 2.675 is stored as 2.67499999...
    assert round_half_up(2.675, 2) == 2.68  # the decimal value is exactly halfway
    assert round_half_up(0.285, 2) == 0.29
    assert round_half_up(-2.675, 2) == -2.68  # ties go away from zero
    assert round_half_up(100.12345, 4) == 100.1235
    assert round_price(98.76545) == 98.7655


def test_round_yield_scales_in_decimal_arithmetic() -> None:
    assert round_yield(0.07234567) == 0.072346
    assert round_yield(0.1234555) == 0.123456  # 12.34555 % is exactly halfway: rounds up
    assert round_yield(0.123455) == 0.123455  # already at 4 decimals in percent
    assert round_yield(0.09) == 0.09


def test_round_half_up_handles_arrays_and_non_finite_values() -> None:
    values = np.array([1.005, 2.675, np.nan, np.inf, -0.125])
    out = round_half_up(values, 2)
    assert out[0] == 1.01 and out[1] == 2.68 and out[4] == -0.13
    assert np.isnan(out[2]) and np.isinf(out[3])
    assert out.shape == values.shape


@given(st.floats(min_value=-1e6, max_value=1e6, allow_nan=False), st.integers(0, 8))
def test_rounding_error_is_at_most_half_a_unit_and_idempotent(x: float, places: int) -> None:
    r = round_half_up(x, places)
    assert abs(r - x) <= 0.5 * 10.0**-places + 1e-9 * max(1.0, abs(x))
    assert round_half_up(r, places) == r


@pytest.mark.parametrize("places", [-1, 13, 2.5, True])
def test_round_half_up_rejects_bad_places(places: object) -> None:
    with pytest.raises(InvalidInputError, match="places must be an integer between 0 and 12"):
        round_half_up(1.0, places)  # type: ignore[call-overload]


FloatArray = npt.NDArray[np.float64]


def _cube_root(x: FloatArray) -> FloatArray:
    return np.asarray(np.cbrt(x))


def test_newton_diverges_here_so_the_bisection_fallback_must_find_the_root() -> None:
    # g(x) = -cbrt(x - 1) is decreasing with root 1, but Newton's step from any x is
    # x_new - 1 = -2 (x - 1): it oscillates outward forever. Only the bracket saves it.
    def function(x: FloatArray) -> tuple[FloatArray, FloatArray]:
        shifted = x - 1.0
        value = -_cube_root(shifted)
        slope = -1.0 / (3.0 * np.abs(shifted) ** (2.0 / 3.0))
        return value, slope

    # Prove the premise: unguarded Newton does not converge on this function.
    x = np.array([1.3])
    for _ in range(40):
        g, slope = function(x)
        x = x - g / slope
    assert abs(float(x[0]) - 1.0) > 1.0

    result = solve_decreasing(
        function, np.array([-5.0]), np.array([9.0]), np.array([1.3]), tol=1e-12
    )
    assert bool(result.converged[0])
    assert result.root[0] == pytest.approx(1.0, abs=1e-11)


def test_solver_is_vectorised_and_reports_non_convergence() -> None:
    targets = np.array([0.5, 2.0, 10.0])

    def function(x: FloatArray) -> tuple[FloatArray, FloatArray]:
        return np.exp(-x) - targets, -np.exp(-x)

    lo, hi = np.full(3, -5.0), np.full(3, 50.0)
    result = solve_decreasing(function, lo, hi, np.zeros(3), tol=1e-13)
    assert result.converged.all()
    np.testing.assert_allclose(result.root, -np.log(targets), atol=1e-12)

    capped = solve_decreasing(function, lo, hi, np.zeros(3), tol=1e-13, max_iter=1)
    assert not capped.converged.all()
