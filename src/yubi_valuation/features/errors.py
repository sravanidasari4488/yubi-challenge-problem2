"""Typed errors for the feature layer."""

from __future__ import annotations


class FeatureError(ValueError):
    """Base class for feature-construction failures."""


class AsOfError(FeatureError):
    """A feature was asked for a date or row that would look ahead, or for empty input."""
