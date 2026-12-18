"""A bounds-checked, read-only model of the file-backed memory of a 32-bit view.

The analysis never sees a file format: the adapter (or a test) describes the
view as address ranges with their bytes and permissions.  ``unbacked`` lists
ranges that exist in the view without file data (``.bss``-like segments, board
RAM), and ``protected`` lists the ranges of this plugin's own earlier regions,
which are cut out of the backed memory so they are never read as flash.  Every
read is checked: a read outside the backed ranges raises
:class:`~.errors.ParseError`, never ``IndexError`` or ``struct.error``.
"""

from __future__ import annotations

import bisect
import struct
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

from .errors import ParseError
from .reader import ByteReader

__all__ = ["ADDRESS_LIMIT", "MemoryImage", "Region", "WINDOW"]

ADDRESS_LIMIT = 1 << 32
#: Bytes per scan window (windows overlap by one word so no adjacent word pair is missed).
WINDOW = 1 << 20

Range = Tuple[int, int]


@dataclass(frozen=True, slots=True)
class Region:
    """``data`` mapped at ``start`` with its permissions (``name`` is informational)."""

    start: int
    data: bytes
    readable: bool = True
    writable: bool = False
    executable: bool = False
    name: str = ""

    @property
    def end(self) -> int:
        return self.start + len(self.data)


def _merge(ranges: Iterable[Range]) -> Tuple[Range, ...]:
    """Sorted, merged, non-empty ``[start, end)`` ranges clipped to the 32-bit address space."""
    clean = sorted((max(0, int(s)), min(ADDRESS_LIMIT, int(e))) for s, e in ranges)
    out: List[List[int]] = []
    for start, end in clean:
        if end <= start:
            continue
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return tuple((s, e) for s, e in out)


def _subtract(region: Region, holes: Sequence[Range]) -> List[Region]:
    """The parts of ``region`` outside ``holes`` (sorted, merged ranges)."""
    parts: List[Region] = []
    cursor = region.start
    for start, end in holes:
        if end <= cursor or start >= region.end:
            continue
        if start > cursor:
            parts.append(Region(cursor, region.data[cursor - region.start:start - region.start], region.readable,
                                region.writable, region.executable, region.name))
        cursor = max(cursor, end)
    if cursor < region.end:
        parts.append(Region(cursor, region.data[cursor - region.start:], region.readable, region.writable,
                            region.executable, region.name))
    return parts


class MemoryImage:
    """Non-overlapping backed regions sorted by address.

    Overlaps are resolved in address order: a region inside an earlier one is
    dropped and the overlapping start of a region that extends past an
    earlier one is cut off.  Regions are clipped to the 32-bit address space,
    and the ``protected`` ranges are cut out of them.
    """

    def __init__(self, regions: Iterable[Region], *, unbacked: Iterable[Range] = (),
                 protected: Iterable[Range] = ()) -> None:
        self.protected: Tuple[Range, ...] = _merge(protected)
        clipped: List[Region] = []
        for region in regions:
            if not isinstance(region, Region):
                raise TypeError("MemoryImage takes Region objects")
            if region.start < 0 or region.start >= ADDRESS_LIMIT or not region.data:
                continue
            data = bytes(region.data[:ADDRESS_LIMIT - region.start])
            clipped.extend(_subtract(Region(region.start, data, region.readable, region.writable,
                                            region.executable, region.name), self.protected))
        kept: List[Region] = []
        for region in sorted(clipped, key=lambda r: (r.start, -len(r.data))):
            if kept and region.start < kept[-1].end:
                if region.end > kept[-1].end:
                    cut = kept[-1].end - region.start
                    kept.append(Region(kept[-1].end, region.data[cut:], region.readable, region.writable,
                                       region.executable, region.name))
            else:
                kept.append(region)
        self._regions: Tuple[Region, ...] = tuple(kept)
        self._starts: Tuple[int, ...] = tuple(r.start for r in kept)
        # One backward pass: the end of the run of adjacent regions each region belongs to, and the index of the
        # first region at or after each one that is not writable, so the span queries need no walk over regions.
        count = len(kept)
        run_end = [0] * count
        next_readonly = [count] * (count + 1)
        for index in range(count - 1, -1, -1):
            region = kept[index]
            adjacent = index + 1 < count and kept[index + 1].start == region.end
            run_end[index] = run_end[index + 1] if adjacent else region.end
            next_readonly[index] = next_readonly[index + 1] if region.writable else index
        self._run_end: Tuple[int, ...] = tuple(run_end)
        self._next_readonly: Tuple[int, ...] = tuple(next_readonly)
        self.unbacked: Tuple[Range, ...] = _merge(unbacked)
        self._unbacked_starts: Tuple[int, ...] = tuple(start for start, _end in self.unbacked)

    # ------------------------------------------------------------------ geometry

    @property
    def regions(self) -> Tuple[Region, ...]:
        return self._regions

    @property
    def size(self) -> int:
        """Backed bytes in all."""
        return sum(len(r.data) for r in self._regions)

    def _index(self, addr: int) -> int:
        """The index of the region holding ``addr`` (``-1`` when none)."""
        if not isinstance(addr, int) or isinstance(addr, bool):
            raise TypeError("an address is an integer")
        index = bisect.bisect_right(self._starts, addr) - 1
        if index >= 0 and addr < self._regions[index].end:
            return index
        return -1

    def region_at(self, addr: int) -> Optional[Region]:
        index = self._index(addr)
        return self._regions[index] if index >= 0 else None

    def regions_in(self, start: int, end: int) -> Tuple[Region, ...]:
        """The regions that overlap ``[start, end)``, in address order (found by bisection)."""
        self._check_span(start, end)
        if end <= start:
            return ()
        first = max(0, bisect.bisect_right(self._starts, start) - 1)
        if first < len(self._regions) and self._regions[first].end <= start:
            first += 1
        last = bisect.bisect_left(self._starts, end)
        return self._regions[first:last]

    def contiguous_end(self, addr: int) -> int:
        """The end of the run of adjacent backed regions that holds ``addr`` (``addr`` itself when unbacked)."""
        index = self._index(addr)
        return addr if index < 0 else self._run_end[index]

    def _writable_from(self, index: int, end: int) -> bool:
        """Every region from ``index`` on that starts below ``end`` is writable."""
        readonly = self._next_readonly[index]
        return readonly >= len(self._regions) or self._regions[readonly].start >= end

    @staticmethod
    def _check_span(addr: int, size: int) -> None:
        if not isinstance(size, int) or isinstance(size, bool):
            raise TypeError("a size is an integer")
        if not isinstance(addr, int) or isinstance(addr, bool):
            raise TypeError("an address is an integer")

    def is_backed(self, addr: int, size: int = 1) -> bool:
        """``[addr, addr + size)`` is file-backed (possibly across adjacent regions); ``size`` must be positive."""
        self._check_span(addr, size)
        if size <= 0 or addr < 0 or addr + size > ADDRESS_LIMIT:
            return False
        return self.contiguous_end(addr) >= addr + size

    def overlaps_backed(self, addr: int, size: int) -> bool:
        """Any byte of ``[addr, addr + size)`` is file-backed."""
        self._check_span(addr, size)
        if size <= 0:
            return False
        end = addr + size
        index = bisect.bisect_right(self._starts, addr) - 1
        if index >= 0 and self._regions[index].end > addr:
            return True
        index += 1
        return index < len(self._regions) and self._regions[index].start < end

    def backed_parts_writable(self, addr: int, size: int) -> bool:
        """Every backed byte of ``[addr, addr + size)`` lies in a writable region (there may be none)."""
        self._check_span(addr, size)
        index = max(0, bisect.bisect_right(self._starts, addr) - 1)
        if index < len(self._regions) and self._regions[index].end <= addr:
            index += 1  # the region before ``addr`` ends before it
        return self._writable_from(index, addr + size)

    def backed_writable(self, addr: int, size: int) -> bool:
        """``[addr, addr + size)`` is backed by writable regions only (a loader already placed data there)."""
        if not self.is_backed(addr, size):
            return False
        return self._writable_from(self._index(addr), addr + size)

    def is_executable(self, addr: int) -> bool:
        region = self.region_at(addr)
        return region is not None and region.executable

    def is_code(self, addr: int, size: int = 2) -> bool:
        """``addr`` is in a backed executable region with at least ``size`` bytes."""
        return self.is_executable(addr) and self.is_backed(addr, size)

    def is_protected(self, addr: int, size: int) -> bool:
        self._check_span(addr, size)
        end = addr + size
        return any(start < end and addr < stop for start, stop in self.protected)

    def in_unbacked(self, addr: int) -> bool:
        """``addr`` lies in a range the view maps without file data."""
        return self.unbacked_covers(addr, 1)

    def unbacked_covers(self, addr: int, size: int) -> bool:
        """``[addr, addr + size)`` lies inside one range the view maps without file data (zero-filled memory)."""
        self._check_span(addr, size)
        if size <= 0:
            return False
        index = bisect.bisect_right(self._unbacked_starts, addr) - 1
        return index >= 0 and addr + size <= self.unbacked[index][1]

    # ------------------------------------------------------------------ reads

    def read(self, addr: int, size: int) -> bytes:
        """``size`` backed bytes at ``addr`` (possibly across adjacent regions)."""
        self._check_span(addr, size)
        if size < 0:
            raise ParseError(f"negative read length {size}", addr)
        if size == 0:
            return b""
        if not self.is_backed(addr, size):
            raise ParseError(f"{size:#x} bytes are not backed by the file", addr)
        index = self._index(addr)
        region = self._regions[index]
        if addr + size <= region.end:
            offset = addr - region.start
            return region.data[offset:offset + size]
        parts = []
        cursor = addr
        end = addr + size
        while cursor < end:
            region = self._regions[index]
            offset = cursor - region.start
            take = min(end, region.end) - cursor
            parts.append(region.data[offset:offset + take])
            cursor += take
            index += 1
        return b"".join(parts)

    def view(self, addr: int, limit: int) -> ByteReader:
        """A reader over at most ``limit`` backed bytes from ``addr`` (no copy when they lie in one region)."""
        self._check_span(addr, limit)
        if limit < 0:
            raise ParseError(f"negative view length {limit}", addr)
        index = self._index(addr)
        if index < 0:
            raise ParseError("address is not backed by the file", addr)
        region = self._regions[index]
        if addr + limit <= region.end:
            offset = addr - region.start
            return ByteReader(memoryview(region.data)[offset:offset + limit], addr)
        length = min(limit, self.contiguous_end(addr) - addr)
        if addr + length <= region.end:
            offset = addr - region.start
            return ByteReader(memoryview(region.data)[offset:offset + length], addr)
        return ByteReader(self.read(addr, length), addr)

    def _int(self, addr: int, size: int, signed: bool = False) -> int:
        return int.from_bytes(self.read(addr, size), "little", signed=signed)

    def u8(self, addr: int) -> int:
        return self._int(addr, 1)

    def u16(self, addr: int) -> int:
        return self._int(addr, 2)

    def u32(self, addr: int) -> int:
        return self._int(addr, 4)

    def s32(self, addr: int) -> int:
        return self._int(addr, 4, signed=True)

    # ------------------------------------------------------------------ windows

    def runs(self) -> Iterator[Range]:
        """``(start, end)`` of every run of adjacent backed regions."""
        index = 0
        while index < len(self._regions):
            start = self._regions[index].start
            end = self.contiguous_end(start)
            yield start, end
            while index < len(self._regions) and self._regions[index].start < end:
                index += 1

    def word_windows(self, window: int = WINDOW) -> Iterator[Tuple[int, Tuple[int, ...]]]:
        """``(address, words)``: the 4-aligned little-endian words of every backed run, ``window`` bytes at a time.

        Consecutive windows overlap by one word, so every pair of adjacent words
        in a run appears in exactly one window as ``(words[i], words[i + 1])``.
        """
        if window < 8 or window % 4:
            raise ValueError("a window is a multiple of 4 bytes, at least 8")
        for start, end in self.runs():
            first = (start + 3) & ~3
            last = end & ~3
            cursor = first
            while cursor + 4 <= last:
                stop = min(last, cursor + window + 4)
                count = (stop - cursor) // 4
                raw = self.read(cursor, count * 4)
                yield cursor, struct.unpack(f"<{count}I", raw)
                if stop >= last:
                    break
                cursor += window
