"""Arm Compiler (armlink) scatter-load tables: ``Region$$Table$$Base`` to ``Region$$Table$$Limit``.

Each entry is four absolute 32-bit words: load address, execution address,
size and the handler routine the startup code calls with them (copy,
zero-init, null or one of the RW data decompressors).  A table is accepted
only after strict checks; from a scanned anchor (no symbol, no selection) every
entry must also be structurally sound (its handler is code, its destination
is word aligned and does not overlap flash, a copy's source is word aligned
and in the file) and at least one handler must be recognized strongly: by its
library name, or from its instructions as a zero-init or decompression loop
(a copy or null routine recognized from its instructions alone is too common
in other code to count).  The analysis then also requires the startup code
that walks the table (see :mod:`.recover`).
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .errors import AnalysisCancelled, LimitError, ParseError
from .image import ADDRESS_LIMIT, MemoryImage
from .lz import load_payloads
from .model import (ARMLINK, BACKED, COPY, FINGERPRINT, INVALID, IN_PLACE, LZ_COMPLEX, LZ_RLE, MASK32, NULL, OK,
                    OVERLAPS_FILE, PATTERN, PAYLOAD_KINDS, SKIPPED, SYMBOL, TOO_LARGE, UNCLASSIFIED, UNKNOWN,
                    UNSUPPORTED, ZERO, Budget, InitEntry, InitTable)

__all__ = ["ENTRY_SIZE", "MAX_ENTRIES", "MAX_SIZE", "POLL_ENTRIES", "ScanMemo", "destination_status",
           "finish_table", "parse_table", "precheck", "strong", "table_bounds", "unbacked_handlers"]

ENTRY_SIZE = 16
MAX_ENTRIES = 1024
#: Sizes at or above this are not real RAM and make an entry invalid.
MAX_SIZE = 1 << 31
#: Padding allowed between the load data of two consecutive entries.
MAX_GAP = 4
#: Entries examined between two cancellation polls.
POLL_ENTRIES = 256
#: Kinds whose recognition from instructions alone is strong evidence of a scatter-load handler.
STRONG_FINGERPRINTS = (ZERO, LZ_RLE, LZ_COMPLEX)

Classify = Callable[[int], Tuple[str, str]]
Cancel = Optional[Callable[[], bool]]
Status = Optional[Tuple[str, str]]
#: ``(kind, evidence, status, note, sound)`` of one entry.
Assessment = Tuple[str, str, str, str, bool]


def table_bounds(image: MemoryImage, base: int, limit: int) -> int:
    """The entry count of a table at ``[base, limit)``; raises :class:`ParseError` unless it can hold one."""
    for value in (base, limit):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("table bounds are integers")
    if not 0 <= base < limit <= ADDRESS_LIMIT:
        raise ParseError(f"no table between {base:#x} and {limit:#x}", base)
    if base % 4:
        raise ParseError("a scatter-load table is 4-byte aligned", base)
    span = limit - base
    if span % ENTRY_SIZE:
        raise ParseError(f"a table of {span:#x} bytes is not a whole number of 16-byte entries", base)
    count = span // ENTRY_SIZE
    if count > MAX_ENTRIES:
        raise LimitError(f"{count} entries is more than the {MAX_ENTRIES} a table may hold", base)
    if not image.is_backed(base, span):
        raise ParseError("the table is not in the file", base)
    return count


def destination_status(image: MemoryImage, kind: str, src: Optional[int], dst: int, size: int,
                       max_region: int) -> Status:
    """``None`` when ``size`` bytes may be written at ``dst``, else ``(status, note)``.

    A zero fill of a range the view already maps as zero-filled memory is
    allowed with a note saying so.
    """
    if size == 0:
        return SKIPPED, "size 0"
    if size >= MAX_SIZE or dst + size > ADDRESS_LIMIT:
        return INVALID, f"{size:#x} bytes at {dst:#x} run past the 32-bit address space"
    if size > max_region:
        return TOO_LARGE, f"larger than the {max_region >> 20} MiB limit"
    if kind == COPY and src == dst:
        return IN_PLACE, "executes where it is loaded"
    if image.overlaps_backed(dst, size):
        if image.backed_parts_writable(dst, size):
            return BACKED, "the destination is already in the file"
        return OVERLAPS_FILE, "the destination overlaps file-backed memory"
    if kind == ZERO and image.unbacked_covers(dst, size):
        return OK, "the view already maps this range as zero-filled memory"
    return None


def strong(kind: str, evidence: str) -> bool:
    """A handler recognized well enough to vouch for a scanned table."""
    if kind == UNKNOWN:
        return False
    return evidence == SYMBOL or (evidence == FINGERPRINT and kind in STRONG_FINGERPRINTS)


def _assess(image: MemoryImage, words: Sequence[int], classify: Classify, max_region: int,
            tolerate_overlap: bool) -> Assessment:
    """What the entry ``words`` does and whether it is structurally sound (independent of where the table starts)."""
    load, dest, size, handler = words
    routine = handler & (MASK32 & ~1)
    if not image.is_code(routine):
        return UNKNOWN, "", INVALID, f"handler {handler:#x} is not code in the file", False
    kind, evidence = classify(handler)
    if kind == NULL:
        return kind, evidence, SKIPPED, "null handler", True
    status = destination_status(image, kind, load, dest, size, max_region)
    if status is None or status[0] == OK:
        if kind == UNSUPPORTED:
            status = (UNSUPPORTED, "this handler's format is not decoded")
        elif kind == UNKNOWN:
            status = (UNCLASSIFIED, "the handler routine was not recognized")
        elif status is None:
            status = (OK, "")
    sound = status[0] != INVALID and (tolerate_overlap or status[0] != OVERLAPS_FILE)
    if sound and size and (dest % 4 or (kind == COPY and load % 4)):
        sound = False
    if sound and status[0] == OK and kind == COPY and not image.is_backed(load, size):
        sound = False
    return kind, evidence, status[0], status[1], sound


def _entry(base: int, index: int, words: Sequence[int], assessment: Assessment) -> InitEntry:
    load, dest, size, handler = words
    kind, evidence, status, note, _sound = assessment
    return InitEntry(ARMLINK, base, index, base + index * ENTRY_SIZE, kind, handler, load, dest, size,
                     evidence=evidence, status=status, note=note)


def _poll(should_cancel: Cancel) -> None:
    if should_cancel is not None and should_cancel():
        raise AnalysisCancelled("cancelled")


def finish_table(table: InitTable, image: MemoryImage, budget: Budget, *, max_region: int,
                 should_cancel: Cancel = None) -> InitTable:
    """Load the payloads of ``table`` and note load data that does not follow the previous entry's."""
    table = load_payloads(table, image, budget, max_region=max_region, should_cancel=should_cancel)
    warnings = list(table.warnings)
    previous: Optional[InitEntry] = None
    for entry in table.entries:
        if entry.kind not in PAYLOAD_KINDS or entry.status != OK or entry.packed_size is None or entry.src is None:
            continue
        if previous is not None and previous.src is not None and previous.packed_size is not None:
            gap = entry.src - (previous.src + previous.packed_size)
            if not 0 <= gap <= MAX_GAP:
                warnings.append(f"the load data of entry {entry.index} at {entry.src:#x} does not follow entry "
                                f"{previous.index} (gap of {gap} bytes)")
        previous = entry
    return dataclasses.replace(table, warnings=tuple(warnings))


def parse_table(image: MemoryImage, base: int, limit: int, classify: Classify, budget: Budget, *, anchor: str,
                strict: bool, max_region: int, anchor_kind: str = PATTERN, decode: bool = True,
                should_cancel: Cancel = None, tolerate_overlap: bool = False) -> InitTable:
    """Decode the scatter-load table at ``[base, limit)``.

    ``strict`` (a scanned anchor): every entry must be structurally sound (its
    handler is code, its destination is word aligned and does not overlap
    flash, a copy's source is word aligned and in the file) and at least one
    handler must be recognized strongly (see :func:`strong`), else
    :class:`ParseError`.  ``tolerate_overlap`` keeps a strict table whose
    entries overlap read-only file data (they are marked, not applied): the
    caller has other evidence for the table.  Otherwise (symbol or selection
    anchors) a structurally valid table is kept with its bad or unrecognized
    entries marked.  ``decode=False`` leaves the payloads for
    :func:`finish_table`.  Every entry is charged to the ``entries`` budget.
    """
    count = table_bounds(image, base, limit)
    reader = image.view(base, count * ENTRY_SIZE)
    entries: List[InitEntry] = []
    recognized = False
    for index in range(count):
        if index and not index % POLL_ENTRIES:
            _poll(should_cancel)
        budget.take("entries", 1, base + index * ENTRY_SIZE)
        words = (reader.u32(), reader.u32(), reader.u32(), reader.u32())
        assessment = _assess(image, words, classify, max_region, tolerate_overlap)
        entry = _entry(base, index, words, assessment)
        if strict and not assessment[4]:
            raise ParseError(f"entry {index} is not a plausible scatter-load entry", entry.entry_addr)
        recognized = recognized or (strong(entry.kind, entry.evidence) if strict else
                                    entry.kind != UNKNOWN and entry.evidence in (SYMBOL, FINGERPRINT))
        entries.append(entry)
    if strict and not recognized:
        raise ParseError("no handler of the table was recognized", base)
    table = InitTable(ARMLINK, base, limit, anchor, tuple(entries), anchor_kind=anchor_kind)
    if decode:
        table = finish_table(table, image, budget, max_region=max_region, should_cancel=should_cancel)
    return table


class ScanMemo:
    """What the strict checks found per entry address during one anchor scan.

    An entry's soundness and recognition do not depend on where its table
    starts, so each 16-byte entry is assessed once per scan, and ``skip``
    remembers runs of sound entries: ``skip[a] = (end, first)`` says every
    entry in ``[a, end)`` is sound and ``first`` is the address of the first
    strongly recognized one among them (``None`` when none is).  A flood of
    overlapping candidate tables therefore costs work in proportion to the
    image, not to candidates times table length.
    """

    __slots__ = ("verdicts", "skip", "assessed")

    def __init__(self) -> None:
        self.verdicts: Dict[int, Tuple[bool, bool]] = {}
        self.skip: Dict[int, Tuple[int, Optional[int]]] = {}
        self.assessed = 0


def _verdict(image: MemoryImage, addr: int, classify: Classify, budget: Budget, memo: ScanMemo, max_region: int,
             should_cancel: Cancel) -> Tuple[bool, bool]:
    found = memo.verdicts.get(addr)
    if found is None:
        memo.assessed += 1
        if not memo.assessed % POLL_ENTRIES:
            _poll(should_cancel)
        budget.take("entries", 1, addr)
        reader = image.view(addr, ENTRY_SIZE)
        words = (reader.u32(), reader.u32(), reader.u32(), reader.u32())
        kind, evidence, _status, _note, sound = _assess(image, words, classify, max_region, True)
        found = memo.verdicts[addr] = (sound, sound and strong(kind, evidence))
    return found


def precheck(image: MemoryImage, base: int, limit: int, classify: Classify, budget: Budget, memo: ScanMemo, *,
             max_region: int, should_cancel: Cancel = None) -> None:
    """Raise :class:`ParseError` unless every entry of ``[base, limit)`` is sound (overlaps with read-only file
    data tolerated) and one is strongly recognized; cheap for tables that share entries with earlier ones."""
    table_bounds(image, base, limit)
    path: List[Tuple[int, Optional[int]]] = []
    addr = base
    bad: Optional[int] = None
    while addr < limit:
        hop = memo.skip.get(addr)
        if hop is not None:
            path.append((addr, hop[1]))
            addr = hop[0]
            continue
        sound, is_strong = _verdict(image, addr, classify, budget, memo, max_region, should_cancel)
        if not sound:
            bad = addr
            break
        path.append((addr, addr if is_strong else None))
        addr += ENTRY_SIZE
    end = addr
    nearest: Optional[int] = None
    first: Optional[int] = None
    for node, found in reversed(path):
        if found is not None:
            nearest = found
        memo.skip[node] = (end, nearest)
        first = nearest
    if bad is not None:
        raise ParseError(f"the entry at {bad:#x} is not a plausible scatter-load entry", bad)
    if first is None or first >= limit:
        raise ParseError("no handler of the table was recognized", base)


def unbacked_handlers(image: MemoryImage, base: int, limit: int) -> Optional[List[int]]:
    """The handlers of the table at ``[base, limit)`` when it has at least two entries and none of them is in the
    file (a sign that the view's base address is wrong), else ``None``."""
    try:
        count = table_bounds(image, base, limit)
    except ParseError:
        return None
    if count < 2:
        return None
    reader = image.view(base, count * ENTRY_SIZE)
    handlers = []
    for _index in range(count):
        reader.skip(12)
        handler = reader.u32()
        if image.region_at(handler & (MASK32 & ~1)) is not None:
            return None
        handlers.append(handler)
    return handlers
