"""The anchor scan and the vector table hint."""

from __future__ import annotations

import struct

import pytest

from ram_init_recover.core import scan
from ram_init_recover.core.errors import AnalysisCancelled, LimitError
from ram_init_recover.core.image import WINDOW, MemoryImage, Region
from ram_init_recover.core.model import Budget

BASE = 0x08000000


def _words(*values: int) -> bytes:
    return struct.pack(f"<{len(values)}I", *values)


def _anchors(image, budget=None, **kwargs):
    return list(scan.anchor_pairs(image, budget or Budget(), **kwargs))


def test_absolute_and_self_relative_pairs():
    data = bytearray(0x200)
    data[0x10:0x18] = _words(BASE + 0x100, BASE + 0x140)       # absolute
    data[0x40:0x48] = _words(0x80, 0xC0)                       # relative to BASE + 0x40: 0x...C0 to 0x...100
    image = MemoryImage([Region(BASE, bytes(data))])
    found = {(base, limit, form, at) for base, limit, form, at in _anchors(image)}
    assert (BASE + 0x100, BASE + 0x140, scan.ABSOLUTE, BASE + 0x10) in found
    assert (BASE + 0xC0, BASE + 0x100, scan.SELF_RELATIVE, BASE + 0x40) in found
    assert all(form in (scan.ABSOLUTE, scan.SELF_RELATIVE) for _b, _l, form, _a in found)


def test_rejected_pairs():
    image = MemoryImage([Region(BASE, _words(BASE + 0x10, BASE + 0x10,      # empty span
                                             BASE + 0x12, BASE + 0x20,      # unaligned base
                                             BASE + 0x20, BASE + 0x10,      # limit below base
                                             BASE, BASE + 0x20000,          # too long
                                             0x20000000, 0x20000040) + bytes(0x40))])  # not in the file
    found = [(b, l) for b, l, form, _a in _anchors(image) if form == scan.ABSOLUTE]
    assert found == []


def test_wraparound_is_rejected():
    image = MemoryImage([Region(0, _words(0xFFFFFFF0, 0x10) + bytes(0x40))])
    assert all(limit > base for base, limit, _f, _a in _anchors(image))


def test_each_anchor_once_and_window_boundaries():
    size = WINDOW + 0x100
    data = bytearray(size)
    data[WINDOW - 4:WINDOW + 4] = _words(BASE + 0x100, BASE + 0x200)  # straddles the first window boundary
    data[0x20:0x28] = _words(BASE + 0x100, BASE + 0x200)              # the same bounds again
    image = MemoryImage([Region(BASE, bytes(data))])
    progress = []
    found = [(b, l, at) for b, l, form, at in _anchors(image, progress=progress.append) if form == scan.ABSOLUTE]
    assert found == [(BASE + 0x100, BASE + 0x200, BASE + 0x20)]
    assert len(progress) == 2 and progress[-1].endswith("(100%)")
    data[0x20:0x28] = bytes(8)
    image = MemoryImage([Region(BASE, bytes(data))])
    found = [(b, l, at) for b, l, form, at in _anchors(image) if form == scan.ABSOLUTE]
    assert found == [(BASE + 0x100, BASE + 0x200, BASE + WINDOW - 4)]


def test_budgets_and_cancellation():
    data = b"".join(_words(BASE + 0x100 + 16 * i, BASE + 0x110 + 16 * i) for i in range(8)) + bytes(0x200)
    image = MemoryImage([Region(BASE, data)])
    budget = Budget(candidates=3)
    with pytest.raises(LimitError):
        _anchors(image, budget)
    assert budget.spent == "candidates"
    with pytest.raises(LimitError):
        _anchors(image, Budget(scanned=16))
    with pytest.raises(AnalysisCancelled):
        _anchors(image, should_cancel=lambda: True)


@pytest.mark.parametrize("words, expected", [
    ((0x20008000, BASE + 0x41), (0x20008000, BASE + 0x41)),
    ((0x20008000, BASE + 0x40), None),          # even reset vector: not Thumb
    ((0x20008002, BASE + 0x41), None),          # unaligned stack pointer
    ((0, BASE + 0x41), None),
    ((BASE + 0x80, BASE + 0x41), None),         # the stack pointer is in the file
    ((0x20008000, 0x30000001), None),           # the reset vector is outside the file
])
def test_vector_table_hint(words, expected):
    image = MemoryImage([Region(BASE, _words(*words) + bytes(0x100), executable=True)])
    assert scan.vector_table_hint(image) == expected


def test_vector_table_hint_needs_code_and_bytes():
    assert scan.vector_table_hint(MemoryImage([])) is None
    assert scan.vector_table_hint(MemoryImage([Region(BASE, b"\x00\x80\x00\x20")])) is None
    data = _words(0x20008000, BASE + 0x41) + bytes(0x100)
    assert scan.vector_table_hint(MemoryImage([Region(BASE, data, executable=False)])) is None
    assert scan.vector_table_hint(MemoryImage([Region(BASE, data[:6], executable=True)])) is None
