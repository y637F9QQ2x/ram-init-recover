"""Multi-section GNU startup tables: CMSIS copy and zero tables and the NXP MCUXpresso global section table.

Both list the RAM the startup code fills as records in flash:

- CMSIS (``__cmsis_start`` of ``cmsis_gcc.h`` and the CMSIS device startup
  files): ``__copy_table_start__`` to ``__copy_table_end__`` holds
  ``{source, destination, count}`` records and ``__zero_table_start__`` to
  ``__zero_table_end__`` holds ``{destination, count}`` records.  CMSIS 5.6 and
  later count 32-bit words; the older assembly startup files store a byte size.
- NXP (MCUXpresso managed linker scripts, walked by ``ResetISR``):
  ``__data_section_table`` to ``__data_section_table_end`` holds
  ``{load, execution, length}`` records and ``__bss_section_table`` to
  ``__bss_section_table_end`` holds ``{execution, length}`` records, lengths in
  bytes.

The linker symbols name the tables directly.  Without them the startup
routine's literal loads are read: two consecutive loads bounding 12-byte
records (the copy table) followed, within the next loads, by the bounds of
8-byte records (the zero table, which may start where the copy table ends).
A table read from code must be entirely in the file, hold at least one copy and
one zero record, copy from the file to word-aligned RAM outside the file (not
the Cortex-M peripheral or system ranges) and write no byte twice.

Whether the counts are words or bytes is decided by the records: a reading is
kept only when every record fits it (a byte size is a multiple of 4, sources
are in the file for the whole size, no two destinations overlap); when both
readings fit, linker symbols that name one of the ranges decide; otherwise the
table is reported as ambiguous and nothing is applied from it.
"""

from __future__ import annotations

from typing import Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .gcc import _copy_entry, _zero_entry
from .image import ADDRESS_LIMIT, MemoryImage
from .insn import literal_loads
from .model import GNU, MAX_REGION_LIMIT, PATTERN, SYMBOL, Budget, InitEntry, InitTable

__all__ = ["BYTES", "CMSIS_TABLE_SYMBOLS", "COPY_RECORD", "MAX_RECORDS", "NXP_TABLE_SYMBOLS", "SYMBOL_NAMES", "WORDS",
           "ZERO_RECORD", "from_symbols", "match_startup"]

CMSIS_TABLE_SYMBOLS = ("__copy_table_start__", "__copy_table_end__", "__zero_table_start__", "__zero_table_end__")
NXP_TABLE_SYMBOLS = ("__data_section_table", "__data_section_table_end", "__bss_section_table",
                     "__bss_section_table_end")
SYMBOL_NAMES = CMSIS_TABLE_SYMBOLS + NXP_TABLE_SYMBOLS
COPY_RECORD = 12
ZERO_RECORD = 8
#: Records one copy or zero table holds at most (real tables hold a handful).
MAX_RECORDS = 256
#: Count units: 32-bit words (CMSIS 5.6 and later) or bytes (older CMSIS startup files, NXP).
WORDS = 4
BYTES = 1
#: How many literal loads after the copy table bounds the zero table bounds may follow.
ZERO_LOOKAHEAD = 4
#: Destinations a table read from code may not name: the Cortex-M peripheral, external device and system ranges.
_NOT_RAM = ((0x40000000, 0x60000000), (0xA0000000, 0x100000000))

Copy = Tuple[int, int, int, int]  # record address, source, destination, count
Zero = Tuple[int, int, int]  # record address, destination, count
Range = Tuple[int, int]


def _unit_name(unit: int) -> str:
    return "word counts" if unit == WORDS else "byte sizes"


def _whole(image: MemoryImage, start: int, end: int, width: int) -> bool:
    """``[start, end)`` holds whole ``width``-byte records in the file (any number of them)."""
    if start < 0 or end > ADDRESS_LIMIT or start % 4 or end < start or (end - start) % width:
        return False
    return end == start or image.is_backed(start, end - start)


def _bounds(image: MemoryImage, start: int, end: int, width: int) -> bool:
    """``[start, end)`` can hold whole ``width``-byte records, at most :data:`MAX_RECORDS`, in the file."""
    return _whole(image, start, end, width) and (end - start) // width <= MAX_RECORDS


def _read(image: MemoryImage, copy: Range, zero: Range,
          budget: Budget) -> Tuple[List[Copy], List[Zero]]:
    budget.take("entries", (copy[1] - copy[0]) // COPY_RECORD + (zero[1] - zero[0]) // ZERO_RECORD, copy[0])
    copies = [(at, image.u32(at), image.u32(at + 4), image.u32(at + 8))
              for at in range(copy[0], copy[1], COPY_RECORD)]
    zeros = [(at, image.u32(at), image.u32(at + 4)) for at in range(zero[0], zero[1], ZERO_RECORD)]
    return copies, zeros


def _ram(image: MemoryImage, dst: int, size: int) -> bool:
    """``size`` bytes at ``dst`` are RAM outside the file, outside the peripheral and system ranges."""
    if image.region_at(dst) is not None or (size and image.overlaps_backed(dst, size)):
        return False
    return not any(lo < dst + max(size, 1) and dst < hi for lo, hi in _NOT_RAM)


def _record_ok(image: MemoryImage, src: Optional[int], dst: int, count: int, unit: int, strict: bool) -> bool:
    """One copy record (``src`` set) or zero record (``src`` ``None``) fits the reading ``unit`` on its own."""
    size = count * unit
    if (unit == BYTES and count % 4) or (src is not None and src % 4) or dst % 4 or size > MAX_REGION_LIMIT or \
            dst + size > ADDRESS_LIMIT:
        return False
    if size and src is not None and not image.is_backed(src, size):
        return False
    return not (size and strict and not _ram(image, dst, size))


def _fits(image: MemoryImage, copies: Sequence[Copy], zeros: Sequence[Zero], unit: int, strict: bool) -> bool:
    """Every record fits the reading ``unit``; ``strict`` (no symbols): every destination is RAM outside the file."""
    ranges: List[Range] = []
    for _at, src, dst, count in copies:
        if not _record_ok(image, src, dst, count, unit, strict):
            return False
        ranges.append((dst, dst + count * unit))
    for _at, dst, count in zeros:
        if not _record_ok(image, None, dst, count, unit, strict):
            return False
        ranges.append((dst, dst + count * unit))
    live = sorted(r for r in ranges if r[1] > r[0])
    return bool(live) and all(first[1] <= second[0] for first, second in zip(live, live[1:]))


def _agrees(copies: Sequence[Copy], zeros: Sequence[Zero], unit: int, known: Set[Range]) -> bool:
    """A record read with ``unit`` covers exactly a range the linker symbols name."""
    return any((dst, dst + count * unit) in known for _a, _s, dst, count in copies) or \
        any((dst, dst + count * unit) in known for _a, dst, count in zeros)


def _unit(image: MemoryImage, copies: Sequence[Copy], zeros: Sequence[Zero], strict: bool,
          known: Set[Range]) -> Tuple[Optional[int], str]:
    """The count unit the records fit, or ``None`` with ``"ambiguous"`` or ``"none"``."""
    fitting = [unit for unit in (WORDS, BYTES) if _fits(image, copies, zeros, unit, strict)]
    if len(fitting) == 2:
        fitting = [unit for unit in fitting if _agrees(copies, zeros, unit, known)] or fitting
    if len(fitting) == 1:
        return fitting[0], ""
    return None, "ambiguous" if fitting else "none"


def _table(image: MemoryImage, copies: Sequence[Copy], zeros: Sequence[Zero], unit: int, copy: Range, zero: Range,
           anchor: str, evidence: str, max_region: int) -> InitTable:
    base = min(copy[0], zero[0])
    entries: List[InitEntry] = []
    for at, src, dst, count in copies:
        entries.append(_copy_entry(image, base, len(entries), at, src, dst, dst + count * unit, evidence, max_region))
    for at, dst, count in zeros:
        entries.append(_zero_entry(image, base, len(entries), at, dst, dst + count * unit, evidence, max_region))
    return InitTable(GNU, base, max(copy[1], zero[1]), anchor, tuple(entries),
                     anchor_kind=SYMBOL if evidence == SYMBOL else PATTERN)


def _symbol(symbols: Mapping[str, Sequence[int]], name: str, warnings: List[str]) -> Optional[int]:
    found = sorted({a for a in symbols.get(name, ()) if isinstance(a, int) and not isinstance(a, bool)})
    if len(found) > 1:
        warnings.append(f"{name} names {len(found)} addresses, so it is not used")
    return found[0] if len(found) == 1 else None


def from_symbols(symbols: Mapping[str, Sequence[int]], image: MemoryImage, budget: Budget, *, max_region: int,
                 known: Iterable[Range] = ()) -> Tuple[List[InitTable], List[str]]:
    """The CMSIS and NXP tables the linker symbols bound (``known``: RAM ranges other linker symbols name).

    A table needs both bounds of at least one of its two parts; the part
    without bounds counts as empty.  The tables carry no bytes yet:
    :func:`~.lz.load_payloads` reads them.
    """
    tables: List[InitTable] = []
    warnings: List[str] = []
    known_ranges = set(known)
    for label, names, fixed in (("CMSIS", CMSIS_TABLE_SYMBOLS, None), ("NXP", NXP_TABLE_SYMBOLS, BYTES)):
        values = [_symbol(symbols, name, warnings) for name in names]
        if all(value is None for value in values):
            continue
        copy_start, copy_end, zero_start, zero_end = values
        copy = (copy_start, copy_end) if copy_start is not None and copy_end is not None else None
        zero = (zero_start, zero_end) if zero_start is not None and zero_end is not None else None
        if copy is None and zero is None:
            warnings.append(f"the {label} section table symbols name no complete table bounds; they are not used")
            continue
        copy = copy or (zero[0], zero[0])  # type: ignore[index]
        zero = zero or (copy[1], copy[1])
        if not _bounds(image, copy[0], copy[1], COPY_RECORD) or not _bounds(image, zero[0], zero[1], ZERO_RECORD):
            warnings.append(f"the {label} section tables at {copy[0]:#x} and {zero[0]:#x} are not whole records in "
                            f"the file (at most {MAX_RECORDS} per table); they are not used")
            continue
        copies, zeros = _read(image, copy, zero, budget)
        if not copies and not zeros:
            warnings.append(f"the {label} section tables at {copy[0]:#x} are empty")
            continue
        if fixed is not None:
            unit: Optional[int] = fixed
        else:
            unit, problem = _unit(image, copies, zeros, False, known_ranges)
            if unit is None:
                warnings.append(f"the {label} copy and zero tables at {copy[0]:#x} and {zero[0]:#x} "
                                + ("decode both with word counts and with byte sizes" if problem == "ambiguous" else
                                   "decode neither with word counts nor with byte sizes")
                                + "; nothing is applied from them")
                continue
        present = [name for name, value in zip(names, values) if value is not None]
        anchor = f"symbols {', '.join(present)} ({label} section tables, {_unit_name(unit)})"
        tables.append(_table(image, copies, zeros, unit, copy, zero, anchor, SYMBOL, max_region))
    return tables, warnings


def _zero_bounds(values: Sequence[int], at: int) -> List[Range]:
    """Zero table bounds that may follow the copy table bounds loaded at ``at`` and ``at + 1``."""
    out: List[Range] = []
    last = min(len(values), at + 2 + ZERO_LOOKAHEAD)
    for j in range(at + 2, last):
        out.append((values[at + 1], values[j]))  # the zero table starts where the copy table ends (NXP)
        if j + 1 < last:
            out.append((values[j], values[j + 1]))
    return list(dict.fromkeys(out))


def _first_fits(image: MemoryImage, copy: Range, zero: Range, budget: Budget) -> bool:
    """The first copy record and the first zero record fit one reading (strict): a table that fits needs both."""
    budget.take("entries", 2, copy[0])
    src, dst, count = image.u32(copy[0]), image.u32(copy[0] + 4), image.u32(copy[0] + 8)
    zero_dst, zero_count = image.u32(zero[0]), image.u32(zero[0] + 4)
    return any(_record_ok(image, src, dst, count, unit, True) and
               _record_ok(image, None, zero_dst, zero_count, unit, True) for unit in (WORDS, BYTES))


def match_startup(image: MemoryImage, entry: int, thumb: bool, budget: Budget, *, max_region: int,
                  known: Iterable[Range] = ()) -> Tuple[Optional[InitTable], List[str]]:
    """The section tables whose bounds the startup routine at ``entry`` loads, or ``None`` with the reasons.

    The first copy and zero record of a candidate are read (and charged)
    before the rest, so a candidate they already rule out costs two entries.
    A candidate whose first records fit but whose tables hold more than
    :data:`MAX_RECORDS` records is not read; the first one is reported.
    """
    loads = literal_loads(image, entry, thumb, budget=budget)
    values = [load[3] for load in loads]
    known_ranges = set(known)
    notes: List[str] = []
    for at in range(len(values) - 1):
        copy = (values[at], values[at + 1])
        if copy[0] == copy[1] or not _whole(image, copy[0], copy[1], COPY_RECORD):
            continue
        found: List[Tuple[Range, List[Copy], List[Zero], Optional[int], str]] = []
        for zero in _zero_bounds(values, at):
            if zero[0] == zero[1] or not _whole(image, zero[0], zero[1], ZERO_RECORD) or \
                    (zero[0] < copy[1] and copy[0] < zero[1]) or not _first_fits(image, copy, zero, budget):
                continue
            if not _bounds(image, copy[0], copy[1], COPY_RECORD) or not _bounds(image, zero[0], zero[1], ZERO_RECORD):
                if not notes:
                    notes.append(f"the startup code at {entry:#x} loads the bounds of section tables at {copy[0]:#x} "
                                 f"and {zero[0]:#x} with more than {MAX_RECORDS} records in a table (the most read); "
                                 "they are not read")
                continue
            copies, zeros = _read(image, copy, zero, budget)
            unit, problem = _unit(image, copies, zeros, True, known_ranges)
            if unit is not None or problem == "ambiguous":
                found.append((zero, copies, zeros, unit, problem))
        if not found:
            continue
        if len(found) > 1:
            return None, notes + [f"the startup code at {entry:#x} loads the bounds of more than one zero table "
                                  f"after the copy table at {copy[0]:#x}; nothing is applied from them"]
        zero, copies, zeros, unit, _problem = found[0]
        if unit is None:
            return None, notes + [f"the section tables at {copy[0]:#x} and {zero[0]:#x} that the startup code at "
                                  f"{entry:#x} loads decode both with word counts and with byte sizes; nothing is "
                                  "applied from them"]
        anchor = (f"section tables at {copy[0]:#x} and {zero[0]:#x} loaded by the startup code at {entry:#x} "
                  f"({_unit_name(unit)})")
        return _table(image, copies, zeros, unit, copy, zero, anchor, PATTERN, max_region), notes
    return None, notes
