"""The program headers of 32-bit little-endian ELF files (Arm AXF and GNU ELF images).

Binary Ninja maps an ELF file at the execution addresses of its loadable
segments (``p_vaddr``).  The startup code copies the initialized data from
their load addresses (``p_paddr``), which a view of an AXF or a GNU ELF image
does not map: in an AXF built with RW data compression the bytes at the
execution address are the compressed stream, and the load address the
scatter-load table names is nowhere in the view.  :func:`load_sources` lists
the segments whose load image lies elsewhere, so the adapter can add their file
bytes at the load address as extra, read-only source data.

Only the fields named in the System V ABI ELF header and program header
layouts are read, all through a bounds-checked reader; any inconsistency
raises :class:`~.errors.ParseError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from .errors import ParseError
from .image import ADDRESS_LIMIT, Region
from .reader import ByteReader

__all__ = ["EHDR_SIZE", "ElfHeader", "LoadSegment", "MAX_SEGMENTS", "PHDR_SIZE", "PT_LOAD", "file_regions",
           "load_segments", "load_sources", "read_header"]

EHDR_SIZE = 52
PHDR_SIZE = 32
PT_LOAD = 1
PF_X, PF_W, PF_R = 1, 2, 4
#: Program headers read at most (real images have a handful).
MAX_SEGMENTS = 1024
MAGIC = b"\x7fELF"

Range = Tuple[int, int]


@dataclass(frozen=True, slots=True)
class ElfHeader:
    """Where the program header table is: ``count`` entries of ``entry_size`` bytes at file offset ``offset``."""

    offset: int
    entry_size: int
    count: int
    machine: int

    @property
    def table_size(self) -> int:
        return self.entry_size * self.count


@dataclass(frozen=True, slots=True)
class LoadSegment:
    """A ``PT_LOAD`` program header."""

    offset: int
    vaddr: int
    paddr: int
    filesz: int
    memsz: int
    flags: int

    @property
    def readable(self) -> bool:
        return bool(self.flags & PF_R)

    @property
    def writable(self) -> bool:
        return bool(self.flags & PF_W)

    @property
    def executable(self) -> bool:
        return bool(self.flags & PF_X)


def read_header(data: bytes) -> ElfHeader:
    """The program header table location of the ELF file whose first bytes are ``data``."""
    reader = ByteReader(data)
    if reader.take(4) != MAGIC:
        raise ParseError("not an ELF file", 0)
    elf_class, encoding = reader.u8(), reader.u8()
    if elf_class != 1 or encoding != 1:
        raise ParseError("not a 32-bit little-endian ELF file", 4)
    if len(reader) < EHDR_SIZE:
        raise ParseError("the ELF header runs past the end of the file", len(reader))
    reader.seek(18)
    machine = reader.u16()
    reader.seek(28)
    offset = reader.u32()
    reader.seek(42)
    entry_size, count = reader.u16(), reader.u16()
    if count and entry_size < PHDR_SIZE:
        raise ParseError(f"program headers of {entry_size} bytes are too short", 42)
    if count > MAX_SEGMENTS:
        raise ParseError(f"{count} program headers is more than {MAX_SEGMENTS}", 44)
    return ElfHeader(offset, entry_size, count, machine)


def load_segments(header: ElfHeader, table: bytes, file_size: int) -> List[LoadSegment]:
    """The ``PT_LOAD`` entries of the program header ``table`` (the bytes at ``header.offset``).

    A segment whose file bytes would lie past ``file_size`` or whose
    addresses leave the 32-bit address space raises :class:`ParseError`.
    """
    if len(table) < header.table_size:
        raise ParseError("the program header table runs past the end of the file", header.offset)
    reader = ByteReader(table)
    out: List[LoadSegment] = []
    for index in range(header.count):
        reader.seek(index * header.entry_size)
        kind, offset, vaddr, paddr, filesz, memsz, flags = (reader.u32() for _ in range(7))
        if kind != PT_LOAD:
            continue
        where = header.offset + index * header.entry_size
        if offset + filesz > file_size:
            raise ParseError(f"segment {index} holds bytes past the end of the file", where)
        if vaddr + memsz > ADDRESS_LIMIT or paddr + filesz > ADDRESS_LIMIT:
            raise ParseError(f"segment {index} runs past the 32-bit address space", where)
        out.append(LoadSegment(offset, vaddr, paddr, filesz, memsz, flags))
    return out


def load_sources(segments: List[LoadSegment]) -> List[LoadSegment]:
    """The segments with file bytes whose load address differs from their execution address."""
    return [s for s in segments if s.filesz and s.paddr != s.vaddr]


def file_regions(data: bytes) -> Tuple[List[Region], List[Range]]:
    """The memory of a whole ELF file as an ELF view maps it, plus the load images at their load addresses.

    Returns ``(regions, unbacked ranges)``: every ``PT_LOAD`` segment's file
    bytes at ``p_vaddr`` with its permissions, the zero-filled rest of its
    memory size as an unbacked range, and the file bytes of the segments of
    :func:`load_sources` again at ``p_paddr`` (read-only data).
    """
    header = read_header(bytes(data[:EHDR_SIZE]))
    start, end = header.offset, header.offset + header.table_size
    if end > len(data):
        raise ParseError("the program header table runs past the end of the file", header.offset)
    segments = load_segments(header, bytes(data[start:end]), len(data))
    regions: List[Region] = []
    unbacked: List[Range] = []
    for segment in segments:
        payload = bytes(data[segment.offset:segment.offset + min(segment.filesz, segment.memsz)])
        if payload:
            regions.append(Region(segment.vaddr, payload, segment.readable, segment.writable, segment.executable,
                                  "segment"))
        if segment.memsz > len(payload):
            unbacked.append((segment.vaddr + len(payload), segment.vaddr + segment.memsz))
    for segment in load_sources(segments):
        regions.append(Region(segment.paddr, bytes(data[segment.offset:segment.offset + segment.filesz]), True, False,
                              False, "load image"))
    return regions, unbacked
