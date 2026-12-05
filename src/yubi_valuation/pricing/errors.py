"""Typed errors raised by the pricing library.

Every error derives from :class:`PricingError`, which is a ``ValueError``, so callers can
catch the whole family or only the case they can handle. Messages state what was wrong and
which value caused it.
"""

from __future__ import annotations


class PricingError(ValueError):
    """Base class for every error raised by :mod:`yubi_valuation.pricing`."""


class InvalidInputError(PricingError):
    """An input is malformed: NaN or infinite, negative, out of range or inconsistent.

    Examples: a maturity on or before the settlement date, a negative coupon, an unknown
    coupon frequency, a non-positive price.
    """


class SolverError(PricingError):
    """The yield solver could not find a root.

    Raised when the target price lies outside what any admissible yield can produce, or when
    the iteration did not reach the requested tolerance.
    """


class CalendarError(PricingError):
    """A holiday calendar file is missing, unreadable or contains an invalid date."""
