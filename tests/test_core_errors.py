"""The core's exception types."""

from __future__ import annotations

import pytest

from ram_init_recover.core.errors import AnalysisCancelled, LimitError, ParseError


def test_parse_error_formats_the_offset():
    error = ParseError("bad token", 0x8000120)
    assert str(error) == "bad token (at 0x8000120)"
    assert error.message == "bad token" and error.offset == 0x8000120


def test_parse_error_without_offset():
    error = ParseError("truncated")
    assert str(error) == "truncated" and error.offset is None


def test_limit_error_is_a_parse_error():
    error = LimitError("too many", 4)
    assert isinstance(error, ParseError) and str(error) == "too many (at 0x4)"
    with pytest.raises(ParseError):
        raise error


def test_cancellation_is_not_a_parse_error():
    assert not issubclass(AnalysisCancelled, ParseError)
    assert issubclass(AnalysisCancelled, Exception)
