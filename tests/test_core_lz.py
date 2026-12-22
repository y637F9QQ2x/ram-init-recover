"""The armlink RW data decoders: known answers, round trips through the independent encoders, every error path."""

from __future__ import annotations

import random
import struct

import pytest

import lzenc
from ram_init_recover.core import armlink, lz, recover
from ram_init_recover.core.errors import AnalysisCancelled, LimitError, ParseError
from ram_init_recover.core.image import MemoryImage, Region
from ram_init_recover.core.model import (ARMLINK, BACKED, BUDGET, COPY, FAILED, LZ_COMPLEX, LZ_RLE, NULL, OK,
                                         SKIPPED, TOO_LARGE, ZERO, AnalysisOptions, Budget, InitEntry, InitTable)
from ram_init_recover.core.reader import ByteReader

CAP = 1 << 24


def rle(stream: bytes, size: int, cap: int = CAP):
    return lz.decode_rle(ByteReader(stream, 0x100), size, cap)


def lzc(stream: bytes, size: int, cap: int = CAP):
    return lz.decode_complex(ByteReader(stream, 0x100), size, cap)


# --------------------------------------------------------------------------- format A known answers


def test_a_literal_and_zero_run():
    assert rle(bytes([0x12, 0x41]), 2) == (b"A\x00", 2)


def test_a_overlapping_back_reference():
    # L = 2 (one literal), bit 3 set, M = 3: copy 5 bytes from 1 back
    assert rle(bytes([0x3A, 0x41, 0x01]), 6) == (b"A" * 6, 3)


def test_a_extended_literal_count_and_no_run():
    stream = bytes([0x00, 10, 0x00]) + b"123456789"
    assert rle(stream, 9) == (b"123456789", len(stream))


def test_a_extended_zero_run():
    assert rle(bytes([0x01, 200]), 200) == (bytes(200), 2)


def test_a_minimum_back_reference_uses_the_extension_byte():
    # 'AB', then L = 1, bit 3, M = 0 (extension byte 0): copy 2 bytes from 2 back
    stream = bytes([0x03, 0x00]) + b"AB" + bytes([0x09, 0x00, 0x02])
    assert rle(stream, 4) == (b"ABAB", len(stream))


def test_a_long_match_with_extension():
    stream = bytes([0x0A, 0xFF, 0x01]) + b"X"  # L = 2, bit 3, M from the next byte (0xff): 257 bytes copied
    stream = bytes([0x0A, 0xFF]) + b"X" + bytes([0x01])
    assert rle(stream, 258) == (b"X" * 258, len(stream))


# --------------------------------------------------------------------------- format B known answers


def test_b_literal_only_token_needs_an_extension_byte():
    assert lzc(bytes([0x02, 0x00, 0x41]), 1) == (b"A", 3)


def test_b_short_distance_class():
    assert lzc(bytes([0x12, 0x41, 0x01]), 4) == (b"AAAA", 3)


def _literals_b(data: bytes) -> bytes:
    out = bytearray()
    for i in range(0, len(data), 200):
        chunk = data[i:i + 200]
        out += bytes([0x00, len(chunk) + 1, 0x00]) + chunk
    return bytes(out)


@pytest.mark.parametrize("cls, distance", [(0x04, 300), (0x08, 600), (0x0C, 700), (0x0C, 1)])
def test_b_distance_classes(cls, distance):
    prefix = bytes((i * 7 + 3) & 0xFF for i in range(800))
    match = bytes([0x31 | cls])  # L = 1, M = 3: copy 5 bytes
    if cls == 0x0C:
        match += bytes([distance & 0xFF, distance >> 8])
    else:
        match += bytes([distance - 64 * cls])
    stream = _literals_b(prefix) + match
    data, used = lzc(stream, 805)
    expected = bytearray(prefix)
    for _ in range(5):
        expected.append(expected[-distance])
    assert data == bytes(expected) and used == len(stream)


def test_b_trailing_token_is_optional():
    stream = bytes([0x12, 0x41, 0x01])
    assert lzc(stream + b"\xee", 4) == (b"AAAA", 3)
    assert lzc(stream, 4) == (b"AAAA", 3)


def test_zero_size_decodes_nothing():
    assert rle(b"", 0) == (b"", 0) and lzc(b"\xff", 0) == (b"", 0)


# --------------------------------------------------------------------------- round trips


@pytest.mark.parametrize("encode, decode", [(lzenc.encode_a, lz.decode_rle), (lzenc.encode_b, lz.decode_complex)],
                         ids=["format-A", "format-B"])
def test_round_trip_500_seeded_buffers(encode, decode):
    for seed in range(500):
        rng = random.Random(seed)
        data = lzenc.sample_data(rng, rng.randint(1, 1400))
        packed = encode(data, rng if seed % 2 else None)
        out, used = decode(ByteReader(packed), len(data), CAP)
        assert out == data, seed
        assert used == len(packed), seed


def test_round_trip_with_trailing_tokens_and_large_runs():
    rng = random.Random(99)
    data = bytes(70_000) + lzenc.sample_data(rng, 5000) + b"\x55" * 3000
    for packed, decode in ((lzenc.encode_a(data), lz.decode_rle), (lzenc.encode_b(data, trailing=True),
                                                                    lz.decode_complex)):
        out, used = decode(ByteReader(packed), len(data), CAP)
        assert out == data and used <= len(packed)


# --------------------------------------------------------------------------- errors


@pytest.mark.parametrize("decode", [rle, lzc])
@pytest.mark.parametrize("stream, size, message", [
    (bytes([0x00, 0x00, 0x00]), 1, "literal count of zero"),
    (b"", 1, "past the end"),
    (bytes([0x00]), 1, "past the end"),
])
def test_common_errors(decode, stream, size, message):
    with pytest.raises(ParseError, match=message):
        decode(stream, size)


@pytest.mark.parametrize("stream, size, message", [
    (bytes([0x01, 0x00]), 1, "no output"),
    (bytes([0x3A, 0x41, 0x00]), 6, "distance 0"),
    (bytes([0x3A, 0x41, 0x02]), 6, "distance 2"),
    (bytes([0x12, 0x41]), 1, "more than"),
    (bytes([0x12, 0x41]), 5, "past the end"),
    (bytes([0x05, 0x00, 0x41]), 4, "past the end"),
    (bytes([0x0A, 0x01]) + b"X", 3, "past the end"),
])
def test_format_a_errors(stream, size, message):
    with pytest.raises(ParseError, match=message):
        rle(stream, size)


@pytest.mark.parametrize("stream, size, message", [
    (bytes([0x01, 0x00]), 1, "no output"),
    (bytes([0x12, 0x41, 0x00]), 4, "distance 0"),
    (bytes([0x12, 0x41, 0x05]), 4, "distance 5"),
    (bytes([0x1E, 0x41]) + bytes([0x00]), 4, "past the end"),
    (bytes([0x12, 0x41, 0x01]), 3, "more than"),
    (bytes([0x02, 0x00, 0x41]), 2, "past the end"),
    (bytes([0x13]), 2, "past the end"),
])
def test_format_b_errors(stream, size, message):
    with pytest.raises(ParseError, match=message):
        lzc(stream, size)


def test_cap_and_argument_checks():
    with pytest.raises(LimitError):
        rle(bytes([0x01, 0x10]), 16, cap=8)
    with pytest.raises(LimitError):
        lzc(bytes([0x01, 0x10]), 16, cap=8)
    with pytest.raises(ValueError):
        rle(b"", -1)
    with pytest.raises(ValueError):
        lz.decode("copy", ByteReader(b""), 0, 1)
    assert lz.decode(LZ_RLE, ByteReader(bytes([0x01, 4])), 4, 8)[0] == bytes(4)
    assert lz.decode(LZ_COMPLEX, ByteReader(bytes([0x02, 0x00, 0x41])), 1, 8)[0] == b"A"
    assert lz.max_packed_size(100) >= 250


@pytest.mark.parametrize("decode, stream", [(lz.decode_rle, bytes([0x01, 0xFF]) * 600),
                                            (lz.decode_complex, bytes([0x02, 0x00, 0x00]) + bytes([0x01, 0xFF, 0x01]) * 600)])
def test_cancellation_is_polled_every_64_kib(decode, stream):
    polls = []

    def should_cancel() -> bool:
        polls.append(1)
        return len(polls) > 1

    with pytest.raises(AnalysisCancelled):
        decode(ByteReader(stream), 140_000, CAP, should_cancel)
    assert len(polls) == 2


# --------------------------------------------------------------------------- payload loading


def _table(*entries: InitEntry) -> InitTable:
    return InitTable(ARMLINK, 0x100, 0x100 + 16 * len(entries), "test", entries)


def _entry(index: int, kind: str, src, size: int, status: str = OK) -> InitEntry:
    return InitEntry(ARMLINK, 0x100, index, 0x100 + 16 * index, kind, 0x201, src, 0x20000000 + 0x1000 * index, size,
                     status=status)


def test_load_payloads():
    packed_a = lzenc.encode_a(b"hello" * 20)
    packed_b = lzenc.encode_b(b"world" * 20)
    flash = b"copy-me!" + packed_a + packed_b + b"\x00\x00\x00\x00"
    image = MemoryImage([Region(0x1000, flash)])
    a_at = 0x1008
    b_at = a_at + len(packed_a)
    table = _table(_entry(0, COPY, 0x1000, 8), _entry(1, LZ_RLE, a_at, 100), _entry(2, LZ_COMPLEX, b_at, 100),
                   _entry(3, COPY, 0x9000, 8), _entry(4, LZ_RLE, 0x1000, 50), _entry(5, ZERO, None, 64),
                   _entry(6, COPY, 0x1000, 8, SKIPPED), _entry(7, COPY, 0x1000, 1 << 20), _entry(8, COPY, None, 4))
    loaded = lz.load_payloads(table, image, Budget(), max_region=1 << 16)
    entries = loaded.entries
    assert entries[0].data == b"copy-me!" and entries[0].packed_size == 8
    assert entries[1].data == b"hello" * 20 and entries[1].packed_size == len(packed_a)
    assert entries[2].data == b"world" * 20 and entries[2].packed_size == len(packed_b)
    assert entries[3].status == FAILED and "not in the file" in entries[3].note
    assert entries[4].status == FAILED and "decoding failed" in entries[4].note
    assert entries[5].data is None and entries[5].status == OK
    assert entries[6].data is None and entries[6].status == SKIPPED
    assert entries[7].status == TOO_LARGE
    assert entries[8].status == FAILED and "no source" in entries[8].note


def test_load_payloads_stops_at_the_output_budget():
    image = MemoryImage([Region(0x1000, bytes(range(256)) * 4 + lzenc.encode_a(bytes(500)))])
    table = _table(_entry(0, COPY, 0x1000, 0x100), _entry(1, COPY, 0x1000, 0x100), _entry(2, LZ_RLE, 0x1400, 500))
    budget = Budget(output=0x180)
    entries = lz.load_payloads(table, image, budget, max_region=1 << 20).entries
    assert entries[0].status == OK and entries[1].status == BUDGET and entries[2].status == BUDGET
    budget = Budget(output=100)
    entries = lz.load_payloads(_table(_entry(0, LZ_RLE, 0x1400, 500)), image, budget, max_region=1 << 20).entries
    assert entries[0].status == BUDGET and budget.spent == "output"


def test_load_payloads_polls_cancellation():
    image = MemoryImage([Region(0x1000, b"x" * 16)])
    with pytest.raises(AnalysisCancelled):
        lz.load_payloads(_table(_entry(0, COPY, 0x1000, 8)), image, Budget(), max_region=64, should_cancel=lambda: True)



# --------------------------------------------------------------------------- the packed-size bound


@pytest.mark.parametrize("token", [bytes([0x00, 2, 0]), bytes([0x00, 2, 0])], ids=["format-A", "format-B"])
def test_four_input_bytes_per_output_byte_fit_the_bound(token):
    count = 1000
    stream = b"".join(token + bytes([i & 0xFF]) for i in range(count))
    assert len(stream) == 4 * count <= lz.max_packed_size(count) and lz.max_packed_size(1) == 68
    image = MemoryImage([Region(0x1000, stream)])
    for kind in (LZ_RLE, LZ_COMPLEX):
        loaded = lz.load_payloads(_table(_entry(0, kind, 0x1000, count)), image, Budget(), max_region=1 << 20)
        assert loaded.entries[0].status == OK and loaded.entries[0].packed_size == len(stream)
        assert loaded.entries[0].data == bytes(i & 0xFF for i in range(count))


# --------------------------------------------------------------------------- destinations the file already fills


def _backed(index: int, kind: str, src, size: int) -> InitEntry:
    return _entry(index, kind, src, size, BACKED)


def test_backed_destinations_are_applied_only_when_their_bytes_differ():
    ram = 0x20000000
    packed = lzenc.encode_a(b"abcd" * 8)
    image = MemoryImage([Region(0x1000, b"copy-me!" + packed), Region(ram, b"copy-me!" + bytes(0x1000 - 8),
                                                                     writable=True),
                         Region(ram + 0x1000, bytes(0x1000) + b"\x01" + bytes(0x2000 - 1), writable=True),
                         Region(ram + 0x4000, bytes(0x2000), writable=True)])
    table = _table(_backed(0, COPY, 0x1000, 8),                     # the same bytes: stays backed
                   _backed(1, LZ_RLE, 0x1008, 32),                  # the stream decodes to other bytes: applied
                   _backed(2, ZERO, None, 0x100),                   # not zero there: applied
                   _backed(3, ZERO, None, 0x100),                   # zero there: stays backed
                   _backed(4, COPY, 0x9000, 8),                     # cannot be read: stays backed
                   _backed(5, NULL, None, 8))
    entries = lz.load_payloads(table, image, Budget(), max_region=1 << 20).entries
    assert [e.status for e in entries] == [BACKED, OK, OK, BACKED, BACKED, BACKED]
    assert entries[1].data == b"abcd" * 8 and "replace" in entries[1].note and entries[2].data is None
    assert entries[0].data is None and entries[4].data is None
    partly = MemoryImage([Region(0x1000, b"copy-me!")])
    (only,) = lz.load_payloads(_table(_backed(0, ZERO, None, 64)), partly, Budget(), max_region=1 << 20).entries
    assert only.status == OK  # the destination is not all in the file: written


def test_comparing_large_destinations_polls_for_cancellation(monkeypatch):
    monkeypatch.setattr(lz, "COMPARE_WINDOW", 16)
    image = MemoryImage([Region(0x20000000, bytes(0x1000), writable=True)])
    table = _table(InitEntry(ARMLINK, 0x100, 0, 0x100, ZERO, 0x201, None, 0x20000000, 0x1000, status=BACKED))
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 3

    with pytest.raises(AnalysisCancelled):
        lz.load_payloads(table, image, Budget(), max_region=1 << 20, should_cancel=cancel)


# --------------------------------------------------------------------------- work spent on entries that fail


def _counting(monkeypatch, name: str) -> list:
    """Count the calls of the decoder ``name`` (the real decoder still runs)."""
    calls = []
    real = getattr(lz, name)

    def wrapper(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(lz, name, wrapper)
    return calls


def test_streams_that_fail_to_decode_spend_the_output_budget(monkeypatch):
    size = 0x10000
    stream = bytes([0x01, 0xFF]) * (size // 255 + 1)  # 255 zeros per token: the last token overshoots the size
    image = MemoryImage([Region(0x1000, stream)])
    calls = _counting(monkeypatch, "decode_rle")
    budget = Budget(output=4 * size)
    entries = lz.load_payloads(_table(*(_entry(i, LZ_RLE, 0x1000, size) for i in range(8))), image, budget,
                               max_region=1 << 20).entries
    assert [e.status for e in entries] == [FAILED] * 4 + [BUDGET] * 4
    assert "more than" in entries[0].note and "output" in entries[4].note
    assert len(calls) == 4 and budget.spent == "output"  # every attempt is charged, failed or not
    missing = lz.load_payloads(_table(_entry(0, LZ_RLE, 0x9000, size)), image, Budget(output=0),
                               max_region=1 << 20).entries[0]
    assert missing.status == FAILED and "not in the file" in missing.note  # nothing to decode: nothing spent
    assert len(calls) == 4


def test_a_table_of_failing_streams_ends_at_the_default_output_budget(monkeypatch):
    base, size, count = 0x08000000, 64 << 20, 8
    flash = bytearray(0x10010)
    flash[0x100:0x102] = bytes([0x70, 0x47])  # BX LR, named __decompress1 below
    rows = b"".join(struct.pack("<4I", base + 0x10000, 0x20000000 + 0x100 * i, size, base + 0x101)
                    for i in range(count))
    flash[0x1000:0x1000 + len(rows)] = rows
    flash[0x10000:0x10003] = bytes([0x00, 0x00, 0x00])  # literal count of zero: fails at its first token
    image = MemoryImage([Region(base, bytes(flash), executable=True)])
    calls = _counting(monkeypatch, "decode_rle")
    recovery = recover.analyze(image, symbols={"Region$$Table$$Base": [base + 0x1000],
                                               "Region$$Table$$Limit": [base + 0x1000 + len(rows)]},
                               name_at=lambda addr: "__decompress1" if addr & ~1 == base + 0x100 else None,
                               entries=[], default_thumb=True, options=AnalysisOptions(max_region=size))
    allowed = Budget().output // size
    assert [e.status for e in recovery.entries] == [FAILED] * allowed + [BUDGET] * (count - allowed)
    assert "output" in recovery.budget_note and len(calls) <= allowed


def test_backed_destinations_compared_spend_the_output_budget():
    ram, size = 0x20000000, 0x1000
    image = MemoryImage([Region(ram, bytes(size), writable=True)])
    budget = Budget(output=4 * size)
    table = _table(*(InitEntry(ARMLINK, 0x100, i, 0x100 + 16 * i, ZERO, 0x201, None, ram, size, status=BACKED)
                     for i in range(16)))
    entries = lz.load_payloads(table, image, budget, max_region=1 << 20).entries
    assert [e.status for e in entries] == [BACKED] * 4 + [BUDGET] * 12
    assert "output" in entries[4].note and budget.spent == "output"
    packed = lzenc.encode_a(b"abcd" * 8)
    loaded = MemoryImage([Region(0x1000, packed), Region(ram, b"abcd" * 8, writable=True)])
    (entry,) = lz.load_payloads(_table(_backed(0, LZ_RLE, 0x1000, 32)), loaded, Budget(output=40),
                                max_region=1 << 20).entries
    assert entry.status == BUDGET  # decoding took 32 of the 40 bytes; comparing the 32 bytes is refused
    (entry,) = lz.load_payloads(_table(_backed(0, LZ_RLE, 0x1000, 32)), loaded, Budget(output=16),
                                max_region=1 << 20).entries
    assert entry.status == BUDGET and entry.data is None  # the decode itself is refused


def test_a_flood_of_backed_entries_ends_at_the_default_output_budget():
    base, ram, size = 0x08000000, 0x20000000, 64 << 20
    flash = bytearray(0x1000 + 16 * armlink.MAX_ENTRIES)
    flash[0x100:0x102] = bytes([0x70, 0x47])  # BX LR, named __scatterload_zeroinit below
    rows = struct.pack("<4I", 0, ram, size, base + 0x101) * armlink.MAX_ENTRIES
    flash[0x1000:] = rows
    image = MemoryImage([Region(base, bytes(flash), executable=True), Region(ram, bytes(size), writable=True)])
    recovery = recover.analyze(image, symbols={"Region$$Table$$Base": [base + 0x1000],
                                               "Region$$Table$$Limit": [base + 0x1000 + len(rows)]},
                               name_at=lambda addr: "__scatterload_zeroinit" if addr & ~1 == base + 0x100 else None,
                               entries=[], default_thumb=True, options=AnalysisOptions(max_region=size))
    statuses = [e.status for e in recovery.entries]
    allowed = Budget().output // size
    assert len(statuses) == armlink.MAX_ENTRIES and statuses.count(BACKED) <= allowed
    assert statuses == [BACKED] * statuses.count(BACKED) + [BUDGET] * (len(statuses) - statuses.count(BACKED))
    assert "output" in recovery.budget_note and not recovery.applicable


def test_backed_entries_whose_payload_cannot_be_checked_say_why():
    ram = 0x20000000
    image = MemoryImage([Region(0x1000, b"\xff" * 64), Region(ram, bytes(0x3000), writable=True)])
    table = _table(_backed(0, COPY, 0x9000, 8),        # the source is not in the file
                   _backed(1, LZ_RLE, 0x1000, 32),     # the stream does not decode
                   _backed(2, ZERO, None, 0x100))      # zero there: stays backed, no failure to report
    entries = lz.load_payloads(table, image, Budget(), max_region=1 << 20).entries
    assert [e.status for e in entries] == [BACKED, BACKED, BACKED]
    for entry in entries[:2]:
        assert entry.data is None and not entry.applicable
        prefix = "the destination is in the file; its payload could not be checked: "
        assert entry.note.startswith(prefix) and len(entry.note) > len(prefix)
    assert "could not be checked" not in (entries[2].note or "")
