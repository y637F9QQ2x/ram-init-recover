"""ByteReader: every accessor at its exact bound and one byte past it."""

from __future__ import annotations

import array

import pytest

from ram_init_recover.core.errors import ParseError
from ram_init_recover.core.reader import ByteReader


def test_little_endian_reads_and_positions():
    reader = ByteReader(bytes(range(1, 16)), base=0x1000)
    assert reader.u8() == 1 and reader.pos == 1 and reader.address == 0x1001
    assert reader.u16() == 0x0302
    assert reader.u32() == 0x07060504
    assert reader.take(2) == b"\x08\x09"
    reader.skip(1)
    assert reader.remaining == 5 and len(reader) == 15 and reader.base == 0x1000
    assert reader.s32() == int.from_bytes(bytes([11, 12, 13, 14]), "little", signed=True)
    assert reader.remaining == 1


def test_signed_reads():
    assert ByteReader(b"\xff\xff\xff\xff").s32() == -1
    assert ByteReader(b"\x00\x00\x00\x80").s32() == -(1 << 31)
    assert ByteReader(b"\xff\xff\xff\xff").u32() == 0xFFFFFFFF


@pytest.mark.parametrize("size, method", [(1, "u8"), (2, "u16"), (4, "u32"), (4, "s32")])
def test_each_accessor_at_the_bound_and_one_past(size, method):
    exact = ByteReader(bytes(size))
    getattr(exact, method)()
    assert exact.remaining == 0
    short = ByteReader(bytes(size - 1), base=0x40)
    with pytest.raises(ParseError) as info:
        getattr(short, method)()
    assert info.value.offset == 0x40
    assert short.pos == 0  # a failed read does not move


def test_take_and_skip_bounds():
    reader = ByteReader(b"abc")
    assert reader.take(0) == b""
    with pytest.raises(ParseError):
        reader.take(4)
    with pytest.raises(ParseError):
        reader.take(-1)
    with pytest.raises(ParseError):
        reader.skip(-2)
    reader.skip(3)
    with pytest.raises(ParseError):
        reader.skip(1)


def test_seek():
    reader = ByteReader(b"abcd", base=8)
    reader.seek(4)
    assert reader.remaining == 0
    reader.seek(0)
    assert reader.u8() == ord("a")
    with pytest.raises(ParseError):
        reader.seek(5)
    with pytest.raises(ParseError):
        reader.seek(-1)
    with pytest.raises(TypeError):
        reader.seek("1")


def test_programmer_errors():
    with pytest.raises(TypeError):
        ByteReader(b"ab", base="0")
    with pytest.raises(ValueError):
        ByteReader(b"ab", pos=3)
    with pytest.raises(TypeError):
        ByteReader(b"ab").take(1.0)


def test_views_are_read_only_and_cast_to_bytes():
    data = bytearray(b"\x01\x02")
    reader = ByteReader(data)
    data[0] = 9  # the reader sees the buffer it was given, read-only
    assert reader.u8() == 9
    words = array.array("I", [0x11223344])
    assert ByteReader(memoryview(words)).u32() == 0x11223344
