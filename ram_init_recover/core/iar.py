"""IAR ILINK initialization tables, as ``__iar_data_init3`` walks them.

The table at ``Region$$Table$$Base`` to ``Region$$Table$$Limit`` is a list of
records: a signed 32-bit offset, relative to the record, of the init routine,
followed by that routine's parameters; the routine consumes its parameters and
the next record starts right after them.  Two routines are decoded:

* ``__iar_zero_init3``: ``(size, destination)`` pairs, ended by a size of 0;
* ``__iar_copy_init3``: ``(size, source offset, destination)`` triples, ended by a
  size of 0, where the source is relative to the address of its own field.

A destination with bit 0 set is relative to the static base (R9, read-write
position independence) and is reported, never applied.  A routine without one
of these names is classified by the shape of its records: a shape fits only
when every item is valid and the record is followed exactly by the table limit
or another valid record, and the routine must get the same shape in every
record.  Records always advance, so the walk ends; a routine named for another
format (``__iar_lz77_init3``, ``__iar_packbits_init3``) or a record of unknown
shape stops the walk and marks the table partial.
"""

from __future__ import annotations

from typing import Callable, Dict, FrozenSet, List, Optional, Tuple, Union

from .armlink import MAX_SIZE, destination_status
from .errors import AnalysisCancelled, LimitError, ParseError
from .image import ADDRESS_LIMIT, MemoryImage
from .lz import load_payloads
from .model import (COPY, IAR, INVALID, MASK32, OK, OVERLAPS_FILE, PATTERN, SB_RELATIVE, SHAPE, SYMBOL,
                    UNSUPPORTED, ZERO, Budget, InitEntry, InitTable)

__all__ = ["MAX_SCAN_RECORDS", "MAX_TABLE", "MIN_RECORD", "POLL_STEPS", "ScanMemo", "parse_table"]

#: The largest table span read (a real table is a few records).
MAX_TABLE = 64 << 10
#: The smallest record: a routine offset and a terminating zero.
MIN_RECORD = 8
#: Records a table found by the anchor scan may hold (real tables hold a handful).
MAX_SCAN_RECORDS = 32
#: Items and records examined between two cancellation polls.
POLL_STEPS = 256

Classify = Callable[[int], Tuple[str, str]]
Features = Optional[Callable[[int], FrozenSet[str]]]
Cancel = Optional[Callable[[], bool]]
Check = Optional[Callable[[], None]]
#: ``(item address, size, source or None, destination)``.
Item = Tuple[int, int, Optional[int], int]
#: The cached outcome of one item walk: ``(items, end)``, or the failure's ``(message, address)``.
Walk = Union[Tuple[List[Item], int], Tuple[str, int]]
#: What a record start says regardless of the table limit: ``(handler, routine, kind, evidence)`` or why the walk
#: stops there.
Facts = Union[str, Tuple[int, int, str, str]]


class ScanMemo:
    """What one anchor scan learned about record bodies and record starts, for the candidate tables that share them.

    A record's routine, its classification and the walks of its items do not
    depend on the table limit except through where the table must end, so the
    scan reads each record start and walks each record body once (up to
    :data:`MAX_TABLE` bytes): ``walks`` by ``(start, shape)``, ``facts`` and
    ``starts`` (whether a record's routine is code) by address.
    """

    __slots__ = ("walks", "facts", "starts")

    def __init__(self) -> None:
        self.walks: Dict[Tuple[int, str], Walk] = {}
        self.facts: Dict[int, Facts] = {}
        self.starts: Dict[int, bool] = {}


class _Work:
    """Charges a walk to the budget and polls for cancellation every :data:`POLL_STEPS` steps."""

    __slots__ = ("budget", "should_cancel", "steps")

    def __init__(self, budget: Optional[Budget], should_cancel: Cancel) -> None:
        self.budget = budget
        self.should_cancel = should_cancel
        self.steps = 0

    def step(self, addr: int) -> None:
        self.steps += 1
        if not self.steps % POLL_STEPS and self.should_cancel is not None and self.should_cancel():
            raise AnalysisCancelled("cancelled")
        if self.budget is not None:
            self.budget.take("entries", 1, addr)


def _items(image: MemoryImage, kind: str, start: int, limit: int, validate: bool,
           work: Optional[_Work] = None) -> Tuple[List[Item], int]:
    """The items of one record from ``start`` and the address after its terminator."""
    items: List[Item] = []
    width = 8 if kind == ZERO else 12
    pos = start
    while True:
        if work is not None:
            work.step(pos)
        if pos + 4 > limit:
            raise ParseError("the record has no terminator before the table limit", pos)
        size = image.u32(pos)
        if size == 0:
            if not items:
                raise ParseError("a record without items", pos)
            return items, pos + 4
        if pos + width > limit:
            raise ParseError("the record runs past the table limit", pos)
        if kind == ZERO:
            src: Optional[int] = None
            dest = image.u32(pos + 4)
        else:
            src = (pos + 4 + image.s32(pos + 4)) & MASK32
            dest = image.u32(pos + 8)
        if validate:
            _check_item(image, kind, pos, size, src, dest)
        items.append((pos, size, src, dest))
        pos += width


def _walk(image: MemoryImage, kind: str, start: int, limit: int, validate: bool, work: _Work,
          memo: Optional[ScanMemo]) -> Tuple[List[Item], int]:
    """:func:`_items`, answered from ``memo`` for the validated walks of a scan."""
    if memo is None or not validate:
        return _items(image, kind, start, limit, validate, work)
    key = (start, kind)
    found = memo.walks.get(key)
    if found is None:
        try:
            found = _items(image, kind, start, min(ADDRESS_LIMIT, start + MAX_TABLE), True, work)
        except LimitError:
            raise
        except ParseError as exc:
            found = (exc.message, start if exc.offset is None else exc.offset)
        memo.walks[key] = found
    first, second = found
    if isinstance(first, str):
        raise ParseError(first, second)
    if second > limit:
        raise ParseError("the record has no terminator before the table limit", start)
    return first, second


def _check_item(image: MemoryImage, kind: str, pos: int, size: int, src: Optional[int], dest: int) -> None:
    if size % 4 or size >= MAX_SIZE:
        raise ParseError(f"size {size:#x} is not a plausible init size", pos)
    if not dest & 1:
        if dest % 4 or dest + size > ADDRESS_LIMIT:
            raise ParseError(f"destination {dest:#x} is not plausible", pos)
        if image.overlaps_backed(dest, size) and not image.backed_writable(dest, size) and src != dest:
            raise ParseError(f"destination {dest:#x} overlaps file-backed memory", pos)
    if kind == COPY and (src is None or not image.is_backed(src, size)):
        raise ParseError("the copy source is not in the file", pos)


def _record_start(image: MemoryImage, pos: int, limit: int, work: Optional[_Work] = None,
                  memo: Optional[ScanMemo] = None) -> bool:
    """A record can start at ``pos``: it fits and its routine offset points at code."""
    if pos + MIN_RECORD > limit:
        return False
    found = memo.starts.get(pos) if memo is not None else None
    if found is None:
        if work is not None:
            work.step(pos)
        found = image.is_code((pos + image.s32(pos)) & (MASK32 & ~1))
        if memo is not None:
            memo.starts[pos] = found
    return found


def _entry(image: MemoryImage, base: int, index: int, item: Item, kind: str, evidence: str, handler: int,
           max_region: int) -> InitEntry:
    addr, size, src, dest = item
    if dest & 1:
        status: Tuple[str, str] = (SB_RELATIVE, "the destination is relative to the static base (R9)")
    elif size % 4:
        status = (INVALID, "the size is not a multiple of 4")
    else:
        status = destination_status(image, kind, src, dest, size, max_region) or (OK, "")
    return InitEntry(IAR, base, index, addr, kind, handler, src, dest, size, size if kind == COPY else None,
                     evidence, status[0], status[1])


def _facts(image: MemoryImage, pos: int, classify: Classify) -> Facts:
    """The routine of the record at ``pos`` and its classification, or why no record can start there."""
    handler = (pos + image.s32(pos)) & MASK32
    routine = handler & (MASK32 & ~1)
    if not image.is_code(routine):
        return f"the record at {pos:#x} points at {routine:#x}, which is not code in the file"
    kind, evidence = classify(handler)
    if evidence == SYMBOL and kind == UNSUPPORTED:
        return (f"the routine at {routine:#x} of the record at {pos:#x} uses a format that is not decoded (IAR "
                "lz77 or packbits initialization)")
    return handler, routine, kind, evidence


def _record(image: MemoryImage, pos: int, limit: int, classify: Classify, strict: bool, features_of: Features,
            inferred: Dict[int, str], work: _Work,
            memo: Optional[ScanMemo]) -> Union[str, Tuple[str, str, int, List[Item], int]]:
    """``(kind, evidence, handler, items, end)`` of the record at ``pos``, or why the walk stops there."""
    if limit - pos < MIN_RECORD:
        return f"{limit - pos} bytes left before the limit at {pos:#x} cannot hold a record"
    work.step(pos)
    facts = memo.facts.get(pos) if memo is not None else None
    if facts is None:
        facts = _facts(image, pos, classify)
        if memo is not None:
            memo.facts[pos] = facts
    if isinstance(facts, str):
        return facts
    handler, routine, kind, evidence = facts
    if evidence == SYMBOL and kind in (ZERO, COPY):
        try:
            items, end = _walk(image, kind, pos + 4, limit, strict, work, memo)
        except LimitError:
            raise
        except ParseError as exc:
            return f"the record at {pos:#x} does not decode: {exc}"
        return kind, evidence, handler, items, end
    inferred_shape = _infer(image, pos, limit, routine, inferred, work, memo)
    if isinstance(inferred_shape, str):
        return inferred_shape
    if strict and features_of is not None and "word_load_r0" not in features_of(handler):
        return f"the routine at {routine:#x} does not read its parameters like an init routine"
    shape, items, end = inferred_shape
    inferred[routine] = shape
    return shape, SHAPE, handler, items, end


def _infer(image: MemoryImage, pos: int, limit: int, routine: int, inferred: Dict[int, str], work: _Work,
           memo: Optional[ScanMemo]) -> Union[str, Tuple[str, List[Item], int]]:
    """``(kind, items, end)`` of the one record shape that fits at ``pos``, or why none does."""
    fits = []
    for shape in (ZERO, COPY):
        try:
            items, end = _walk(image, shape, pos + 4, limit, True, work, memo)
        except LimitError:
            raise
        except ParseError:
            continue
        if end == limit or _record_start(image, end, limit, work, memo):
            fits.append((shape, items, end))
    if not fits:
        return f"the record at {pos:#x} has no known shape"
    if len(fits) > 1:
        return f"the record at {pos:#x} fits both the zero and the copy shape"
    shape, items, end = fits[0]
    if inferred.get(routine, shape) != shape:
        return f"the routine at {routine:#x} has records of different shapes"
    return shape, items, end


def _overlapping_destination(entries: List[InitEntry]) -> Optional[InitEntry]:
    """An entry whose destination overlaps another entry's (a sweep in destination order), else ``None``."""
    live = sorted((e.dst, e.end, e.index) for e in entries if e.size and not e.dst & 1)
    reach = -1
    for dst, end, index in live:
        if dst < reach:
            return entries[index]
        reach = max(reach, end)
    return None


def parse_table(image: MemoryImage, base: int, limit: int, classify: Classify, budget: Budget, *, anchor: str,
                strict: bool, max_region: int, anchor_kind: str = PATTERN, features_of: Features = None,
                decode: bool = True, should_cancel: Cancel = None, memo: Optional[ScanMemo] = None,
                check: Check = None) -> InitTable:
    """Decode the IAR init table at ``[base, limit)``.

    ``classify`` gives ``(kind, evidence)`` of a routine; only names count
    here (evidence ``symbol``): IAR routines read their parameters through
    ``r0``, so the armlink feature rules do not apply and unnamed routines are
    classified by record shape.  ``strict`` (a scanned anchor): the whole table
    must decode in at most :data:`MAX_SCAN_RECORDS` records, every item must be
    valid, no two destinations may overlap, and each shape-classified routine
    must load words through ``r0``
    (``features_of``), else :class:`ParseError`.  Otherwise a walk that cannot
    continue keeps the records before it and marks the table partial.
    ``memo`` (strict scans) shares the item walks between candidate tables,
    and ``check`` (scans) runs once the walk is done, before any entry is
    built, and raises :class:`ParseError` to refuse the table.  Every record
    and item read is charged to the ``entries`` budget.
    """
    for value in (base, limit):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("table bounds are integers")
    if not 0 <= base < limit <= ADDRESS_LIMIT or base % 4:
        raise ParseError(f"no table between {base:#x} and {limit:#x}", base)
    if limit - base > MAX_TABLE:
        raise ParseError(f"a table of {limit - base:#x} bytes is larger than {MAX_TABLE:#x}", base)
    if limit - base < MIN_RECORD or not image.is_backed(base, limit - base):
        raise ParseError("the table is not in the file", base)
    work = _Work(budget, should_cancel)
    warnings: List[str] = []
    found: List[Tuple[int, str, str, int, List[Item]]] = []
    inferred: Dict[int, str] = {}
    partial = False
    pos = base
    while pos < limit:
        if strict and len(found) >= MAX_SCAN_RECORDS:
            raise ParseError(f"the table holds more than {MAX_SCAN_RECORDS} records", pos)
        record = _record(image, pos, limit, classify, strict, features_of, inferred, work, memo)
        if isinstance(record, str):
            if strict:
                raise ParseError(record, pos)
            partial = True
            warnings.append(f"IAR table at {base:#x} is partial: {record}")
            break
        kind, evidence, handler, items, end = record
        found.append((pos, kind, evidence, handler, items))
        pos = end
    if check is not None:
        check()
    entries: List[InitEntry] = []
    for _pos, kind, evidence, handler, items in found:
        for item in items:
            entries.append(_entry(image, base, len(entries), item, kind, evidence, handler, max_region))
    if strict and any(entry.status in (INVALID, OVERLAPS_FILE) for entry in entries):
        raise ParseError("the table has invalid entries", base)
    if strict:
        clash = _overlapping_destination(entries)
        if clash is not None:
            raise ParseError(f"item {clash.index} writes RAM another item of the table writes", clash.entry_addr)
    table = InitTable(IAR, base, limit, anchor, tuple(entries), partial, tuple(warnings), anchor_kind,
                      tuple(record[0] for record in found))
    if decode:
        table = load_payloads(table, image, budget, max_region=max_region, should_cancel=should_cancel)
    return table
