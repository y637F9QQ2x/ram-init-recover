"""GNU/newlib single-section startup: copy ``.data`` from flash, zero ``.bss``.

The linker-script symbols name the ranges directly: ``_sidata``, ``_sdata``,
``_edata``, ``_sbss``, ``_ebss`` in ST-style scripts; ``__etext``,
``__data_start__``, ``__data_end__``, ``__bss_start__``, ``__bss_end__`` in the
CMSIS and Nordic ones; ``__sidata``, ``__sdata``, ``__edata``, ``__sbss``,
``__ebss`` in the Rust ``cortex-m-rt`` script; ``_etext``, ``_srelocate``,
``_erelocate``, ``_szero``, ``_ezero`` in Microchip (Atmel) ASF scripts.
Without symbols the reset handler's literal loads carry the same values: a
copy is three consecutive literal loads holding exactly one address in the
file (the source) and two RAM addresses ``start < end``, and the two loads
after it, when both are RAM addresses ``start <= end``, are the zero-fill
range; without such a pair, the two loads just before the copy are tried
(``cortex-m-rt`` clears ``.bss`` first).  An empty ``.data`` (``start == end``)
counts only when a non-empty zero range follows it.  Candidates that share
loads are resolved by that zero pair; anything still ambiguous is reported,
not applied.
"""

from __future__ import annotations

import dataclasses
from typing import Collection, List, Mapping, Optional, Sequence, Set, Tuple

from .armlink import destination_status
from .image import MemoryImage
from .insn import literal_loads
from .model import (COPY, FAILED, GNU, INVALID, MAX_REGION_LIMIT, OK, PATTERN, SYMBOL, ZERO, Budget, InitEntry,
                    InitTable)

__all__ = ["ASF_SYMBOLS", "CMSIS_SYMBOLS", "CORTEX_M_RT_SYMBOLS", "FAMILIES", "FLIP_SLACK", "MAX_STACK_SPAN",
           "ST_SYMBOLS", "from_symbols", "match_startup"]

ST_SYMBOLS = ("_sidata", "_sdata", "_edata", "_sbss", "_ebss")
CMSIS_SYMBOLS = ("__etext", "__data_start__", "__data_end__", "__bss_start__", "__bss_end__")
CORTEX_M_RT_SYMBOLS = ("__sidata", "__sdata", "__edata", "__sbss", "__ebss")
ASF_SYMBOLS = ("_etext", "_srelocate", "_erelocate", "_szero", "_ezero")
FAMILIES = (("ST", ST_SYMBOLS), ("CMSIS", CMSIS_SYMBOLS), ("cortex-m-rt", CORTEX_M_RT_SYMBOLS),
            ("ASF", ASF_SYMBOLS))
#: How far below the initial stack pointer the data of a Cortex-M image may start.
MAX_STACK_SPAN = 64 << 20
#: How far above the initial stack pointer ``.data`` may start in a flipped layout (alignment of the stack top).
FLIP_SLACK = 8

Triple = Tuple[int, int, int]
Pair = Tuple[int, int]


def _copy_entry(image: MemoryImage, table: int, index: int, entry_addr: int, src: int, start: int, end: int,
                evidence: str, max_region: int) -> InitEntry:
    if end < start:
        return InitEntry(GNU, table, index, entry_addr, COPY, None, src, start, 0, None, evidence, INVALID,
                         f"the data ends at {end:#x}, before it starts")
    size = end - start
    status = destination_status(image, COPY, src, start, size, max_region)
    if status is None:
        status = (OK, "") if image.is_backed(src, size) else (FAILED, f"the source {src:#x} is not in the file")
    return InitEntry(GNU, table, index, entry_addr, COPY, None, src, start, size, size, evidence, status[0],
                     status[1])


def _zero_entry(image: MemoryImage, table: int, index: int, entry_addr: int, start: int, end: int, evidence: str,
                max_region: int) -> InitEntry:
    if end < start:
        return InitEntry(GNU, table, index, entry_addr, ZERO, None, None, start, 0, None, evidence, INVALID,
                         f"the zero-fill range ends at {end:#x}, before it starts")
    status = destination_status(image, ZERO, None, start, end - start, max_region) or (OK, "")
    return InitEntry(GNU, table, index, entry_addr, ZERO, None, None, start, end - start, None, evidence,
                     status[0], status[1])


def from_symbols(symbols: Mapping[str, Sequence[int]], image: MemoryImage, *,
                 max_region: int) -> Tuple[List[InitTable], List[str]]:
    """The copy and zero ranges the linker-script symbols name, one table per symbol family found.

    Linker scripts often define the names of several families for the same
    ranges (STM32CubeIDE: ``_sbss`` and ``__bss_start__``; ASF4: ``_szero``
    and ``_sbss``): a range an earlier family of :data:`FAMILIES` already
    names is not listed again, and a family that names nothing new gets no
    table.  The tables carry no bytes yet: :func:`~.lz.load_payloads` reads
    them.
    """
    tables: List[InitTable] = []
    warnings: List[str] = []
    emitted: Set[Tuple[str, int, int, int]] = set()
    for label, names in FAMILIES:
        values: List[Optional[int]] = []
        for name in names:
            found = sorted({a for a in symbols.get(name, ()) if isinstance(a, int) and not isinstance(a, bool)})
            if len(found) > 1:
                warnings.append(f"{name} names {len(found)} addresses, so it is not used; the {label} range it "
                                "bounds is skipped")
            values.append(found[0] if len(found) == 1 else None)
        src, start, end, bss_start, bss_end = values
        anchor = start if start is not None else bss_start
        if anchor is None:
            continue
        built: List[Tuple[Sequence[str], InitEntry]] = []
        if src is not None and start is not None and end is not None:
            built.append((names[:3], _copy_entry(image, anchor, 0, src, src, start, end, SYMBOL, max_region)))
        if bss_start is not None and bss_end is not None:
            built.append((names[3:], _zero_entry(image, anchor, 0, bss_start, bss_start, bss_end, SYMBOL,
                                                 max_region)))
        entries: List[InitEntry] = []
        skipped: Set[str] = set()
        for group, entry in built:
            key = (entry.kind, -1 if entry.src is None else entry.src, entry.dst, entry.size)
            if key in emitted:  # an earlier family already names this range
                skipped.update(group)
                continue
            emitted.add(key)
            entries.append(dataclasses.replace(entry, index=len(entries)))
        if entries:
            present = [name for name, value in zip(names, values) if value is not None and name not in skipped]
            tables.append(InitTable(GNU, anchor, anchor, "symbols " + ", ".join(present), tuple(entries),
                                    anchor_kind=SYMBOL))
    return tables, warnings


def _stack_ok(start: int, end: int, sp: Optional[int]) -> bool:
    return sp is None or (end <= sp and sp - start <= MAX_STACK_SPAN)


def _flipped(start: int, sp: Optional[int]) -> bool:
    """``.data`` starts at the initial stack pointer (within its alignment): the stack lies below the static data,
    as the Knurling ``flip-link`` linker wrapper places it."""
    return sp is not None and 0 <= start - sp <= FLIP_SLACK


def _above_ok(start: int, end: int, sp: Optional[int]) -> bool:
    """A range of a flipped layout: at or above the initial stack pointer, within :data:`MAX_STACK_SPAN` of it."""
    return sp is None or (sp <= start and end - sp <= MAX_STACK_SPAN)


def _ram_range(image: MemoryImage, start: int, end: int) -> bool:
    """``[start, end)`` is a plausible RAM range outside the file."""
    if start % 4 or end < start or end - start > MAX_REGION_LIMIT:
        return False
    if image.region_at(start) is not None:
        return False
    return end == start or not image.overlaps_backed(start, end - start)


def _triple(image: MemoryImage, values: Sequence[int], sp: Optional[int], empty: bool = False) -> Optional[Triple]:
    """``(source, start, end)`` of a copy, or of an empty ``.data`` (``start == end``) when ``empty``."""
    backed = [value for value in values if image.region_at(value) is not None]
    if len(backed) != 1:
        return None
    src = backed[0]
    rest = [value for value in values if value != src]
    if len(rest) != 2:
        return None
    start, end = rest
    if src % 4 or not _ram_range(image, start, end) or not (_stack_ok(start, end, sp) or _flipped(start, sp)):
        return None
    if start == end:
        return (src, start, end) if empty else None
    if start > end or not image.is_backed(src, end - start):
        return None
    return src, start, end


def _pair(image: MemoryImage, values: Sequence[int], sp: Optional[int], flipped: bool = False) -> Optional[Pair]:
    """A zero range; ``flipped``: of a layout whose ``.data`` starts at the stack pointer, so it lies above it."""
    if len(values) < 2:
        return None
    start, end = values[0], values[1]
    if not _ram_range(image, start, end) or not (_above_ok(start, end, sp) if flipped else _stack_ok(start, end, sp)):
        return None
    return start, end


def _is_flipped(triple: Triple, sp: Optional[int]) -> bool:
    """The copy ``triple`` fits the stack pointer only as a flipped layout."""
    return not _stack_ok(triple[1], triple[2], sp)


def _overlap(a: Pair, b: Pair) -> bool:
    return a[0] < b[1] and b[0] < a[1]


#: ``(index of the first copy load, (source, start, end), zero range or None, index of the zero range's first load)``.
Pick = Tuple[int, Triple, Optional[Pair], int]
#: What an entry writes: its kind, source (-1 for none), destination and size.
RangeKey = Tuple[str, int, int, int]


def _named(picks: Sequence[Pick], known: Collection[RangeKey]) -> bool:
    """Every copy and zero range of ``picks`` is one of the ``known`` ranges."""
    for _at, (src, start, end), zero, _zero_at in picks:
        if (COPY, src, start, end - start) not in known or \
                (zero is not None and (ZERO, -1, zero[0], zero[1] - zero[0]) not in known):
            return False
    return True


def _empty_copy(image: MemoryImage, values: Sequence[int], at: int, sp: Optional[int]) -> Optional[Pick]:
    """An empty ``.data`` copy at ``at`` followed by a non-empty zero range."""
    triple = _triple(image, values[at:at + 3], sp, empty=True)
    if triple is None or triple[1] != triple[2]:
        return None
    zero = _pair(image, values[at + 3:at + 5], sp)
    if zero is None and _flipped(triple[1], sp):  # an empty .data at the stack pointer of a flipped layout
        zero = _pair(image, values[at + 3:at + 5], sp, True)
    if zero is None or zero[0] >= zero[1] or zero[0] < triple[1]:
        return None
    return at, triple, zero, at + 3


def _pick(image: MemoryImage, loads: Sequence[Tuple[int, int, int, int]], entry: int,
          sp_hint: Optional[int]) -> Tuple[List[Pick], List[str]]:
    """The copy loops the literal loads hold, in order, or nothing with the reason they are ambiguous."""
    values = [load[3] for load in loads]
    chosen: List[Pick] = []
    sp = sp_hint
    index = 0
    while index < len(values) - 2:
        cluster: List[Pick] = []
        for at in range(index, len(values) - 2):
            if cluster and at - cluster[-1][0] > 2:
                break
            triple = _triple(image, values[at:at + 3], sp)
            if triple is not None:
                cluster.append((at, triple, _pair(image, values[at + 3:at + 5], sp, _is_flipped(triple, sp)),
                                at + 3))
            elif not cluster:
                empty = _empty_copy(image, values, at, sp)
                if empty is not None:
                    cluster.append(empty)
        if not cluster:
            break
        with_zero = [c for c in cluster if c[2] is not None]
        if len(cluster) == 1:
            pick = cluster[0]
        elif len(with_zero) == 1:
            pick = with_zero[0]
        else:
            near = loads[cluster[0][0]][0]
            return [], [f"the startup code at {entry:#x} loads RAM addresses that fit more than one copy loop "
                        f"(near {near:#x}); nothing is applied from it"]
        at = pick[0]
        if pick[2] is None and at - 2 >= index:
            before = _pair(image, values[at - 2:at], sp, _is_flipped(pick[1], sp))
            if before is not None and before[0] < before[1]:
                pick = (at, pick[1], before, at - 2)
        chosen.append(pick)
        index = at + (5 if pick[2] is not None and pick[3] > at else 3)
        sp = None
    return chosen, []


def match_startup(image: MemoryImage, entry: int, thumb: bool, sp_hint: Optional[int], budget: Budget, *,
                  max_region: int, known: Collection[RangeKey] = frozenset()) -> Tuple[Optional[InitTable], List[str]]:
    """The copy and zero ranges the startup routine at ``entry`` loads, or ``None`` with the reasons.

    ``sp_hint`` (the initial stack pointer of a Cortex-M vector table) also
    requires the first copy and its zero range to end at or below it and
    start at most :data:`MAX_STACK_SPAN` below it, or (a flipped layout, the
    stack below the static data) the copy to start at the stack pointer
    (within :data:`FLIP_SLACK` bytes) and its zero range to lie above it;
    copies found after them (``.data`` of CCM, ITCM or another RAM bank) may
    lie anywhere outside the file.  Loads that hold a copy loop only when the
    stack pointer is ignored are reported, not used, unless ``known`` (the
    ``(kind, source or -1, destination, size)`` of ranges the linker symbols
    name) holds every range of that loop.  The tables carry no bytes yet:
    :func:`~.lz.load_payloads` reads them.
    """
    loads = literal_loads(image, entry, thumb, budget=budget)
    chosen, notes = _pick(image, loads, entry, sp_hint)
    if notes:
        return None, notes
    if not chosen:
        if sp_hint is not None:
            ignored, _notes = _pick(image, loads, entry, None)
            if ignored and not _named(ignored, known):
                start, end = ignored[0][1][1], ignored[0][1][2]
                return None, [f"the startup code at {entry:#x} copies to RAM at {start:#x} to {end:#x}, which does "
                              f"not fit the initial stack pointer {sp_hint:#x} (below it, or starting at it); nothing "
                              "is applied from it"]
        return None, []
    ranges: List[Pair] = []
    for _at, (_src, start, end), zero, _zero_at in chosen:
        ranges.append((start, end))
        if zero is not None:
            ranges.append(zero)
    for i, first in enumerate(ranges):
        for second in ranges[i + 1:]:
            if _overlap(first, second):
                return None, [f"the startup code at {entry:#x} copies and clears overlapping RAM "
                              f"({first[0]:#x} and {second[0]:#x}); nothing is applied from it"]
    entries: List[InitEntry] = []
    for at, (src, start, end), _zero, _zero_at in chosen:
        entries.append(_copy_entry(image, entry, len(entries), loads[at][0], src, start, end, PATTERN,
                                   max_region))
    for _at, _triple_values, zero, zero_at in chosen:
        if zero is not None:
            entries.append(_zero_entry(image, entry, len(entries), loads[zero_at][0], zero[0], zero[1], PATTERN,
                                       max_region))
    return InitTable(GNU, entry, entry, f"startup code at {entry:#x}", tuple(entries), anchor_kind=PATTERN), []
