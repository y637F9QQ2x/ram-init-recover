"""ELF program headers: the load images of segments that load elsewhere than they execute."""

from __future__ import annotations

import struct

import pytest

from ram_init_recover.core import elf
from ram_init_recover.core.errors import ParseError

FLASH = 0x08000000
RAM = 0x20000000


def build_elf(segments, *, machine: int = 40, entry_size: int = elf.PHDR_SIZE, extra: bytes = b"") -> bytes:
    """A 32-bit little-endian ELF file: ``segments`` are ``(type, vaddr, paddr, data, memsz, flags)``."""
    phoff = elf.EHDR_SIZE
    offset = phoff + entry_size * len(segments)
    headers = b""
    blobs = b""
    for kind, vaddr, paddr, data, memsz, flags in segments:
        headers += struct.pack("<8I", kind, offset + len(blobs), vaddr, paddr, len(data), memsz, flags, 4)
        headers += bytes(entry_size - elf.PHDR_SIZE)
        blobs += data
    ident = b"\x7fELF" + bytes([1, 1, 1]) + bytes(9)
    header = ident + struct.pack("<HHIIIIIHHHHHH", 2, machine, 1, FLASH, phoff, 0, 0x05000000, elf.EHDR_SIZE,
                                 entry_size, len(segments), 40, 0, 0)
    assert len(header) == elf.EHDR_SIZE
    return header + headers + blobs + extra


def axf(rw: bytes = b"\x11" * 32) -> bytes:
    """Code at its load address, RW data executing in RAM but loaded after the code, and ZI data without bytes."""
    code = bytes(range(64))
    return build_elf([(elf.PT_LOAD, FLASH, FLASH, code, len(code), 5),
                      (elf.PT_LOAD, RAM, FLASH + len(code), rw, 64, 6),
                      (elf.PT_LOAD, RAM + 64, RAM + 64, b"", 0x100, 6),
                      (4, 0, 0, b"note", 4, 4)])


def test_header_and_load_segments():
    data = axf()
    header = elf.read_header(data[:elf.EHDR_SIZE])
    assert (header.offset, header.entry_size, header.count, header.machine) == (52, 32, 4, 40)
    assert header.table_size == 128
    segments = elf.load_segments(header, data[header.offset:header.offset + header.table_size], len(data))
    assert [(s.vaddr, s.paddr, s.filesz, s.memsz) for s in segments] == [
        (FLASH, FLASH, 64, 64), (RAM, FLASH + 64, 32, 64), (RAM + 64, RAM + 64, 0, 0x100)]
    assert segments[0].readable and segments[0].executable and not segments[0].writable
    assert segments[1].writable and not segments[1].executable
    sources = elf.load_sources(segments)
    assert [(s.paddr, s.vaddr) for s in sources] == [(FLASH + 64, RAM)]


def test_file_regions_map_the_view_and_the_load_images():
    regions, unbacked = elf.file_regions(axf(b"\x22" * 32))
    mapped = {(r.start, r.name): r for r in regions}
    assert mapped[(FLASH, "segment")].data == bytes(range(64)) and mapped[(FLASH, "segment")].executable
    assert mapped[(RAM, "segment")].data == b"\x22" * 32 and mapped[(RAM, "segment")].writable
    image = mapped[(FLASH + 64, "load image")]
    assert image.data == b"\x22" * 32 and not image.writable and not image.executable
    assert unbacked == [(RAM + 32, RAM + 64), (RAM + 64, RAM + 64 + 0x100)]


def test_wider_program_headers_are_stepped_over():
    data = build_elf([(elf.PT_LOAD, RAM, FLASH, b"abcd", 4, 6)], entry_size=40)
    header = elf.read_header(data)
    (segment,) = elf.load_segments(header, data[header.offset:header.offset + header.table_size], len(data))
    assert (segment.vaddr, segment.paddr) == (RAM, FLASH)


@pytest.mark.parametrize("data, message", [
    (b"MZ" + bytes(60), "not an ELF"),
    (b"\x7fELF" + bytes([2, 1]) + bytes(46), "32-bit little-endian"),
    (b"\x7fELF" + bytes([1, 2]) + bytes(46), "32-bit little-endian"),
    (b"\x7fELF\x01\x01", "runs past"),
])
def test_bad_headers(data, message):
    with pytest.raises(ParseError, match=message):
        elf.read_header(data)


def test_header_limits():
    short = bytearray(axf())
    struct.pack_into("<H", short, 42, 16)
    with pytest.raises(ParseError, match="too short"):
        elf.read_header(bytes(short))
    many = bytearray(axf())
    struct.pack_into("<H", many, 44, elf.MAX_SEGMENTS + 1)
    with pytest.raises(ParseError, match="more than"):
        elf.read_header(bytes(many))
    empty = bytearray(axf())
    struct.pack_into("<HH", empty, 42, 0, 0)
    assert elf.read_header(bytes(empty)).count == 0


def test_inconsistent_segments():
    data = axf()
    header = elf.read_header(data)
    table = data[header.offset:header.offset + header.table_size]
    with pytest.raises(ParseError, match="runs past the end"):
        elf.load_segments(header, table[:-1], len(data))
    with pytest.raises(ParseError, match="past the end of the file"):
        elf.load_segments(header, table, 100)
    wrap = build_elf([(elf.PT_LOAD, 0xFFFFFFF0, 0, b"x", 0x20, 6)])
    header = elf.read_header(wrap)
    with pytest.raises(ParseError, match="address space"):
        elf.load_segments(header, wrap[header.offset:header.offset + header.table_size], len(wrap))
    truncated = axf()[:60]
    with pytest.raises(ParseError, match="program header table"):
        elf.file_regions(truncated)
