"""Exceptions raised by the data layer, with messages that say what to do next."""

from __future__ import annotations


class DataLoadError(Exception):
    """A raw file could not be interpreted; the message names the file and the cause."""
