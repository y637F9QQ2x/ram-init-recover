"""Exception types raised by the core."""

from __future__ import annotations

from typing import Optional

__all__ = ["AnalysisCancelled", "LimitError", "ParseError"]


class ParseError(Exception):
    """Malformed, truncated or implausible input.

    This is the only exception the core raises for bad *data*: malformed input
    never surfaces as ``IndexError``, ``struct.error``, ``KeyError``,
    ``RecursionError`` or ``MemoryError``.  ``offset`` is the address the
    problem was detected at, when known.
    """

    def __init__(self, message: str, offset: Optional[int] = None) -> None:
        self.message = message
        self.offset = offset
        super().__init__(message if offset is None else f"{message} (at {offset:#x})")


class LimitError(ParseError):
    """A hard cap on a count, a size or a work budget was reached."""


class AnalysisCancelled(Exception):
    """Raised by long-running analysis when the caller asked it to stop."""
