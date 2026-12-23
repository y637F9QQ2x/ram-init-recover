"""Find and decode the startup RAM initialization of a view, and plan the regions that hold it.

:func:`analyze` runs the whole search: the tables named by
``Region$$Table$$Base``/``Region$$Table$$Limit``; then (without them) every
candidate anchor pair the scan finds, read as an armlink and as an IAR table
and kept only when startup code loads the pair and calls through the table;
then the GNU linker symbols and the startup routines' literal loads, which are
kept unless they disagree with a table found otherwise.
:func:`decode_selection` and :func:`scan_startup_at` are the manual fallbacks.
Nothing here edits anything: :func:`plan` turns the result into region plans
the adapter applies, and :func:`annotations` into the names and types it sets.
Cancellation raises :class:`~.errors.AnalysisCancelled` before any of that.

Every step is bounded by the work budget (:class:`~.model.Budget`): when the
scan's budget runs out the tables it found are kept and the GNU step still
runs, with a budget of its own, and the report says which budget ran out.
"""

from __future__ import annotations

import bisect
import dataclasses
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from . import armlink, gcc, handlers, iar, sectab
from .errors import AnalysisCancelled, LimitError, ParseError
from .image import ADDRESS_LIMIT, MemoryImage
from .insn import ReferenceIndex, dispatches, features, routine_refs
from .lz import load_payloads
from .model import (ARMLINK, BUDGET, FINGERPRINT, GNU, IAR, INVALID, MASK32, MAX_ZERO_FILL, PATTERN, PAYLOAD_KINDS,
                    REGION_PREFIX, SELECTION, SHAPE, SYMBOL, UNKNOWN, ZERO, AnalysisOptions, Budget, InitEntry,
                    InitTable, Recovery, RegionPlan)
from .report import comment_text, entry_comment_text, table_comment, tag_text
from .scan import SELF_RELATIVE, anchor_pairs, vector_table_hint

__all__ = ["ENTRY_SYMBOLS", "MAX_ADDRESSES_PER_NAME", "MAX_ROUTINES", "SYMBOL_NAMES", "TABLE_BASE", "TABLE_LIMIT",
           "Annotation", "analyze", "annotations", "decode_selection", "plan", "region_name", "scan_startup_at"]

TABLE_BASE = "Region$$Table$$Base"
TABLE_LIMIT = "Region$$Table$$Limit"
ENTRY_SYMBOLS = ("Reset_Handler", "_start")
#: Every symbol name the analysis looks up.
SYMBOL_NAMES = (TABLE_BASE, TABLE_LIMIT, "__scatterload", "__scatterload_rt2", "__main",
                "__iar_data_init3", "__iar_program_start") + tuple(n for n, _k in handlers.HANDLER_NAMES) + (
    "__decompress0", "__iar_zero_init3", "__iar_copy_init3", "__iar_lz77_init3", "__iar_packbits_init3") + \
    tuple(name for _label, names in gcc.FAMILIES for name in names) + sectab.SYMBOL_NAMES + ENTRY_SYMBOLS
MAX_LISTED_OVERLAPS = 50
#: Anchor pairs with unfollowed references that the report names at most.
MAX_LISTED_CAPPED = 20
#: Tables the anchor scan accepts at most (real images hold one).
MAX_TABLES = 256
#: Entries one analysis keeps at most (real images hold a few dozen).
MAX_TOTAL_ENTRIES = 16384
#: Startup routines read for GNU copy loops at most.
MAX_ROUTINES = 64
#: Addresses of one entry symbol name tried at most.
MAX_ADDRESSES_PER_NAME = 16
#: Candidate tables checked for a wrong base address at most.
MAX_HINT_TRIES = 64
#: PC-relative references to one anchor followed into their routine at most.
MAX_REFERENCES = 16

Progress = Optional[Callable[[str], None]]
Cancel = Optional[Callable[[], bool]]
NameAt = Optional[Callable[[int], Optional[str]]]
Symbols = Mapping[str, Sequence[int]]
Range = Tuple[int, int]


@dataclass(frozen=True, slots=True)
class Annotation:
    """A name (and for tables a type) to give an address: ``what`` is ``function`` or ``data``."""

    addr: int
    what: str
    name: str
    type_name: str = ""
    count: int = 0
    comment: str = ""


class _Context:
    """The state one analysis call works with: the image, its budgets and the classification caches."""

    def __init__(self, image: MemoryImage, name_at: NameAt, default_thumb: bool, options: AnalysisOptions,
                 progress: Progress, should_cancel: Cancel) -> None:
        if not isinstance(image, MemoryImage):
            raise TypeError("the analysis needs a MemoryImage")
        self.image = image
        self.name_at = name_at
        self.options = options
        self.max_region = max(1, int(options.max_region))
        self.progress = progress
        self.should_cancel = should_cancel
        self.budget = Budget()
        #: Budgets of later steps (their notes join the report).
        self.budgets: List[Budget] = [self.budget]
        self.vector = vector_table_hint(image)
        #: M-profile cores execute only Thumb code.
        self.thumb = bool(default_thumb or self.vector is not None)
        self.cache: Dict[Tuple[int, bool], Tuple[str, str]] = {}
        self.feature_cache: Dict[Tuple[int, bool], FrozenSet[str]] = {}
        self.armlink_memo = armlink.ScanMemo()
        self.iar_memo = iar.ScanMemo()
        self.references: Optional[ReferenceIndex] = None
        self.walked: Dict[Tuple[int, bool], bool] = {}
        #: Scanned anchor pairs refused while references to them were left unfollowed: anchor address -> how many.
        self.capped: Dict[int, int] = {}
        self.anchors = 0

    def cancel_point(self) -> None:
        if self.should_cancel is not None and self.should_cancel():
            raise AnalysisCancelled("cancelled")

    def say(self, text: str) -> None:
        if self.progress is not None:
            self.progress(text)

    def classify(self, handler: int) -> Tuple[str, str]:
        """``(kind, evidence)``; without a Thumb platform, an even handler the A32 rules do not recognize is also
        read as Thumb (armlink stores Thumb handlers of Cortex-M images even and sets the bit when it calls)."""
        found = handlers.classify(handler, self.name_at, self.image, self.thumb, self.cache, self.budget)
        if found == (UNKNOWN, FINGERPRINT) and not self.thumb and not handler & 1:
            other = handlers.classify(handler | 1, self.name_at, self.image, True, self.cache, self.budget)
            if other[0] != UNKNOWN:
                return other
        return found

    def features_of(self, handler: int) -> FrozenSet[str]:
        key = (handler & (MASK32 & ~1), bool(self.thumb or handler & 1))
        found = self.feature_cache.get(key)
        if found is None:
            found = self.feature_cache[key] = features(self.image, key[0], key[1], budget=self.budget)
        return found

    def parse(self, dialect: str, base: int, limit: int, *, strict: bool, anchor: str, anchor_kind: str,
              decode: bool, scan: bool = False, at: Optional[int] = None) -> InitTable:
        """The table of one dialect at ``[base, limit)``.

        ``scan`` (strict anchors): the cheap, memoized checks run first, then,
        for a scanned anchor pair at ``at``, the startup code that walks the
        table must be found (:meth:`walked_by_code`), and only then is the
        table built.  Entries that overlap read-only file data are marked
        instead of refusing the table.
        """
        if dialect == ARMLINK:
            if scan:
                armlink.precheck(self.image, base, limit, self.classify, self.budget, self.armlink_memo,
                                 max_region=self.max_region, should_cancel=self.should_cancel)
                self.require_walk(at, True)
            return armlink.parse_table(self.image, base, limit, self.classify, self.budget, anchor=anchor,
                                       strict=strict, max_region=self.max_region, anchor_kind=anchor_kind,
                                       decode=decode, should_cancel=self.should_cancel, tolerate_overlap=scan)
        return iar.parse_table(self.image, base, limit, self.classify, self.budget, anchor=anchor, strict=strict,
                               max_region=self.max_region, anchor_kind=anchor_kind, features_of=self.features_of,
                               decode=decode, should_cancel=self.should_cancel,
                               memo=self.iar_memo if scan else None,
                               check=(lambda: self.require_walk(at, False)) if scan else None)

    def require_walk(self, at: Optional[int], through_entry: bool) -> None:
        if at is not None and not self.walked_by_code(at, through_entry):
            raise ParseError("no startup code loads the anchor pair and calls through the table", at)

    def walked_by_code(self, at: int, through_entry: bool) -> bool:
        """Code loads the anchor pair at ``at`` PC-relative and then calls through a register (for armlink: the
        handler word of an entry), as ``__scatterload`` and ``__iar_data_init3`` do."""
        key = (at, through_entry)
        found = self.walked.get(key)
        if found is None:
            if self.references is None:
                self.references = ReferenceIndex(self.image, thumb=True, arm=not self.thumb, budget=self.budget)
            refs = self.references.refs(at) + [r for r in self.references.refs(at + 4) if r[2] == "load"]
            found = any(dispatches(self.image, addr, thumb, through_entry=through_entry, budget=self.budget)
                        for addr, thumb, _kind in refs[:MAX_REFERENCES])
            self.walked[key] = found
            # the same filter as ``refs``: every reference to ``at``, only the loads of ``at + 4``
            unfollowed = max(0, len(refs) - MAX_REFERENCES) + self.references.dropped_at(at) + \
                self.references.dropped_at(at + 4, "load")
            if not found and unfollowed:
                self.capped[at] = max(self.capped.get(at, 0), unfollowed)
        return found

    def finish(self, table: InitTable) -> InitTable:
        if table.dialect == ARMLINK:
            return armlink.finish_table(table, self.image, self.budget, max_region=self.max_region,
                                        should_cancel=self.should_cancel)
        return load_payloads(table, self.image, self.budget, max_region=self.max_region,
                             should_cancel=self.should_cancel)

    def budget_spent(self, exc: LimitError) -> bool:
        """``exc`` came from the work budget (stop the step), not from one candidate's cap."""
        return self.budget.spent is not None


def _unique(values: Iterable[int]) -> List[int]:
    """The integers of ``values`` in order, without repeats (linear time)."""
    return list(dict.fromkeys(v for v in values if isinstance(v, int) and not isinstance(v, bool)))


def _recognized(table: InitTable) -> int:
    return sum(1 for e in table.entries if e.kind != UNKNOWN and e.evidence in (SYMBOL, FINGERPRINT, SHAPE)
               and e.status != INVALID)


def _keep(found: List[InitTable], errors: List[str], dialect: str, table: InitTable) -> None:
    """Keep a leniently parsed table unless its walk stopped before the first entry."""
    if table.entries:
        found.append(table)
    else:
        errors.append(f"{dialect}: {'; '.join(table.warnings) or 'no entries'}")


def _choose(ctx: _Context, found: List[InitTable], where: str, warnings: List[str]) -> Optional[InitTable]:
    """The one table of ``found`` (one per dialect) that decodes best, or ``None`` when they tie."""
    if len(found) < 2:
        return found[0] if found else None
    ranked = sorted(found, key=lambda t: (not t.partial, _recognized(t), len(t.entries)), reverse=True)
    first, second = ranked[0], ranked[1]
    if (not first.partial, _recognized(first), len(first.entries)) == \
            (not second.partial, _recognized(second), len(second.entries)):
        warnings.append(f"{where} decodes both as an armlink and as an IAR table; nothing is applied from it")
        return None
    return first


class _Ranges:
    """The destinations of a set of entries, for overlap queries in logarithmic time."""

    def __init__(self, entries: Iterable[InitEntry]) -> None:
        merged: List[List[int]] = []
        for start, end in sorted((e.dst, e.end) for e in entries if e.size > 0):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        self.ranges: List[Range] = [(s, e) for s, e in merged]
        self.starts = [s for s, _e in self.ranges]

    def hits(self, start: int, end: int) -> bool:
        index = bisect.bisect_right(self.starts, start) - 1
        if index >= 0 and self.ranges[index][1] > start:
            return True
        return index + 1 < len(self.ranges) and self.ranges[index + 1][0] < end

    def overlaps(self, table: InitTable) -> bool:
        return any(self.hits(e.dst, e.end) for e in table.entries if e.size > 0)


def _range_key(entry: InitEntry) -> Tuple[str, int, int, int]:
    """What an entry writes: its kind, source (-1 for none), destination and size."""
    return (entry.kind, -1 if entry.src is None else entry.src, entry.dst, entry.size)


def _entry_key(table: InitTable) -> Tuple[Tuple[str, int, int, int], ...]:
    return tuple(sorted(_range_key(e) for e in table.entries))


def _disagree(tables: Sequence[InitTable], named: Set[Tuple[str, int, int, int]]) -> bool:
    """Two of ``tables`` write overlapping RAM, counting only the entries whose range is not in ``named``."""
    unnamed = [[e for e in t.entries if e.size > 0 and _range_key(e) not in named] for t in tables]
    for i, first in enumerate(unnamed):
        ranges = _Ranges(first)
        if any(ranges.hits(e.dst, e.end) for second in unnamed[i + 1:] for e in second):
            return True
    return False


# --------------------------------------------------------------------------- the steps


def _symbol_tables(ctx: _Context, symbols: Symbols, warnings: List[str]) -> List[InitTable]:
    bases = _unique(symbols.get(TABLE_BASE, ()))
    limits = _unique(symbols.get(TABLE_LIMIT, ()))
    if not bases and not limits:
        return []
    if len(bases) != 1 or len(limits) != 1:
        warnings.append(f"{TABLE_BASE} has {len(bases)} and {TABLE_LIMIT} {len(limits)} addresses; they are not "
                        "used")
        return []
    base, limit = bases[0], limits[0]
    if base == limit:
        warnings.append(f"the init table named by {TABLE_BASE} at {base:#x} is empty")
        return []
    names = [name for name, addrs in symbols.items() if addrs]
    iar_named = any(name.startswith("__iar_") for name in names)
    arm_named = any(name.startswith(("__scatterload", "__decompress")) for name in names)
    dialects = [IAR] if iar_named and not arm_named else [ARMLINK] if arm_named and not iar_named else [ARMLINK, IAR]
    found: List[InitTable] = []
    errors: List[str] = []
    for dialect in dialects:
        try:
            _keep(found, errors, dialect, ctx.parse(dialect, base, limit, strict=False,
                                                    anchor=f"symbols {TABLE_BASE}/{TABLE_LIMIT}", anchor_kind=SYMBOL,
                                                    decode=False))
        except LimitError as exc:
            if ctx.budget_spent(exc):
                raise
            errors.append(f"{dialect}: {exc}")
        except ParseError as exc:
            errors.append(f"{dialect}: {exc}")
    chosen = _choose(ctx, found, f"the table named by {TABLE_BASE} at {base:#x}", warnings)
    if chosen is None:
        if not found:
            warnings.append(f"the table named by {TABLE_BASE} at {base:#x} could not be decoded ({'; '.join(errors)})")
        return []
    if chosen.entries and all(e.status == INVALID and "not code" in e.note for e in chosen.entries):
        warnings.append(f"no handler of the table at {base:#x} is code in the view: the view's base address may be "
                        "wrong")
    return [ctx.finish(chosen)]


def _try_anchor(ctx: _Context, base: int, limit: int, anchor: str, warnings: List[str],
                at: Optional[int] = None) -> Optional[InitTable]:
    """The table a candidate anchor names, under strict checks.

    ``at`` (a scanned anchor pair) also requires startup code that loads the
    pair and calls through the table; anchors read from a routine the user
    chose (``at`` is ``None``) come with their code already.
    """
    found: List[InitTable] = []
    for dialect in (ARMLINK, IAR):
        try:
            found.append(ctx.parse(dialect, base, limit, strict=True, anchor=anchor, anchor_kind=PATTERN,
                                   decode=False, scan=True, at=at))
        except LimitError as exc:
            if ctx.budget_spent(exc):
                raise
        except ParseError:
            continue
    if len(found) == 2:
        warnings.append(f"the {anchor} names a table at {base:#x} that decodes both as an armlink and as an IAR "
                        "table; nothing is applied from it")
        return None
    return ctx.finish(found[0]) if found else None


def _first_handler_unbacked(ctx: _Context, base: int, limit: int) -> bool:
    try:
        armlink.table_bounds(ctx.image, base, limit)
        return ctx.image.region_at(ctx.image.u32(base + 12) & (MASK32 & ~1)) is None
    except ParseError:
        return False


def _base_hint(ctx: _Context, base: int, limit: int) -> Optional[str]:
    """A hint when a pool-relative table names handlers that all lie outside the view at one common offset."""
    image = ctx.image
    handler_list = armlink.unbacked_handlers(image, base, limit)
    if not handler_list or not image.regions:
        return None
    lowest = image.regions[0].start
    delta = (handler_list[0] & 0xFF000000) - (lowest & 0xFF000000)
    if delta == 0 or not all(image.is_code((h - delta) & (MASK32 & ~1)) for h in handler_list):
        return None
    return (f"the init table at {base:#x} names handlers such as {handler_list[0]:#x}, outside the view, which "
            f"would all be code if the image started at {(lowest + delta) & MASK32:#x}: reopen it with that base "
            "address and run again")


def _scan_tables(ctx: _Context, warnings: List[str]) -> List[InitTable]:
    """The tables of every candidate anchor pair; a spent budget ends the scan and keeps what it found."""
    tables: List[InitTable] = []
    hint: Optional[str] = None
    hint_tries = 0
    try:
        for base, limit, form, at in anchor_pairs(ctx.image, ctx.budget, ctx.progress, ctx.should_cancel):
            ctx.cancel_point()
            ctx.anchors += 1
            table = _try_anchor(ctx, base, limit, f"{form} anchor pair at {at:#x}", warnings, at)
            if table is not None:
                tables.append(table)
                if len(tables) >= MAX_TABLES:
                    warnings.append(f"the scan stopped after {MAX_TABLES} tables")
                    break
            elif hint is None and form == SELF_RELATIVE and hint_tries < MAX_HINT_TRIES and \
                    _first_handler_unbacked(ctx, base, limit):
                hint_tries += 1
                hint = _base_hint(ctx, base, limit)
    except LimitError as exc:
        if not ctx.budget_spent(exc):
            raise
    if hint is not None and not tables:
        warnings.append(hint)
    return tables


def _routines(ctx: _Context, symbols: Symbols, entries: Sequence[int],
              warnings: Optional[List[str]] = None) -> List[int]:
    """The startup routines to read: the entry points, ``Reset_Handler``/``_start`` and the reset vector."""
    notes = warnings if warnings is not None else []
    if len(entries) > MAX_ADDRESSES_PER_NAME:
        notes.append(f"{len(entries)} entry points were given; the first {MAX_ADDRESSES_PER_NAME} are read")
    found = list(entries[:MAX_ADDRESSES_PER_NAME])
    for name in ENTRY_SYMBOLS:
        addresses = list(symbols.get(name, ()))
        if len(addresses) > MAX_ADDRESSES_PER_NAME:
            notes.append(f"{name} names {len(addresses)} addresses; the first {MAX_ADDRESSES_PER_NAME} are read")
            addresses = addresses[:MAX_ADDRESSES_PER_NAME]
        found.extend(addresses)
    if ctx.vector is not None:
        found.append(ctx.vector[1])
    routines = [addr for addr in _unique(found) if 0 <= addr < ADDRESS_LIMIT and ctx.image.is_code(addr & ~1)]
    if len(routines) > MAX_ROUTINES:
        notes.append(f"{len(routines)} startup routines were named; the first {MAX_ROUTINES} are read")
        routines = routines[:MAX_ROUTINES]
    return routines


def _gnu_tables(ctx: _Context, symbols: Symbols, entries: Sequence[int], others: Sequence[InitTable],
                warnings: List[str]) -> List[InitTable]:
    """The GNU copy and zero ranges of the linker symbols and of the startup routines' literal loads.

    The step has a budget of its own, so a scan that spent its budget still
    leaves it work to do.  Startup code whose every range the symbols name
    (in one table or across the tables of aliased families) adds nothing and
    is dropped quietly.  Startup code that disagrees with the symbols, or
    that writes RAM a table found otherwise also writes, is reported and not
    used.  CMSIS and NXP section tables (:mod:`.sectab`) are read from their
    symbols or, without them, from the startup routines; their ranges that the
    single-section symbols already name are dropped, and the same checks apply
    to the rest.
    """
    budget = ctx.budget.fresh()
    ctx.budgets.append(budget)
    symbol_tables, notes = gcc.from_symbols(symbols, ctx.image, max_region=ctx.max_region)
    warnings.extend(notes)
    symbol_tables = [load_payloads(t, ctx.image, budget, max_region=ctx.max_region, should_cancel=ctx.should_cancel)
                     for t in symbol_tables]
    known = {(e.dst, e.end) for t in symbol_tables for e in t.entries}
    # Entry by entry: aliased symbol families can split one routine's ranges across two symbol tables.
    symbol_keys = {_range_key(e) for t in symbol_tables for e in t.entries}
    sp = ctx.vector[0] if ctx.vector is not None else None
    matched: List[InitTable] = []
    sections: List[InitTable] = []
    from_code = False
    keys: Set[Tuple[Tuple[str, int, int, int], ...]] = set()
    try:
        sections, notes = sectab.from_symbols(symbols, ctx.image, budget, max_region=ctx.max_region, known=known)
        warnings.extend(notes)
        routines = _routines(ctx, symbols, entries, warnings)
        for routine in routines:
            ctx.cancel_point()
            thumb = bool(ctx.thumb or routine & 1)
            table, notes = gcc.match_startup(ctx.image, routine & ~1 if thumb else routine, thumb, sp, budget,
                                             max_region=ctx.max_region, known=symbol_keys)
            warnings.extend(notes)
            if table is not None and _entry_key(table) not in keys:
                keys.add(_entry_key(table))
                matched.append(table)
        if not sections and not any(name in symbols and symbols[name] for name in sectab.SYMBOL_NAMES):
            from_code = True
            # A budget of its own: candidates this scan rejects must not leave the copy loops above unread.
            scan = budget.fresh()
            ctx.budgets.append(scan)
            try:
                for routine in routines:
                    ctx.cancel_point()
                    thumb = bool(ctx.thumb or routine & 1)
                    table, notes = sectab.match_startup(ctx.image, routine & ~1 if thumb else routine, thumb, scan,
                                                        max_region=ctx.max_region, known=known)
                    warnings.extend(notes)
                    if table is not None and _entry_key(table) not in keys:
                        keys.add(_entry_key(table))
                        sections.append(table)
            except LimitError:
                if scan.spent is None:
                    raise
    except LimitError as exc:
        if budget.spent is None:
            raise
    # Tables read from startup code (copy loops, and section tables found from code) must not disagree; ranges the
    # symbols name are left out here (the symbols win over them below).
    startup = matched + (sections if from_code else [])
    if _disagree(startup, symbol_keys):
        warnings.append("startup routines disagree about the RAM they initialize; nothing is applied from them")
        matched = []
        sections = [] if from_code else sections
    symbol_ranges = _Ranges(e for t in symbol_tables for e in t.entries)
    other_ranges = _Ranges(e for t in others for e in t.entries)
    kept: List[InitTable] = []
    for table, section in [(t, False) for t in matched] + [(t, True) for t in sections]:
        if all(_range_key(e) in symbol_keys for e in table.entries):
            continue  # the symbols name every range the startup code writes
        if section:  # a section table also lists the ranges the single-section symbols name
            table = dataclasses.replace(table, entries=tuple(e for e in table.entries
                                                             if _range_key(e) not in symbol_keys))
        if symbol_ranges.overlaps(table):
            warnings.append(f"the {table.anchor} and the linker symbols disagree; the symbols are used")
            continue
        if other_ranges.overlaps(table):
            warnings.append(f"the {table.anchor} writes RAM an init table found otherwise also writes; the table is "
                            "used")
            continue
        kept.append(load_payloads(table, ctx.image, budget, max_region=ctx.max_region,
                                  should_cancel=ctx.should_cancel))
    return symbol_tables + kept


def _overlap_warnings(entries: Sequence[InitEntry]) -> List[str]:
    """Pairs of applicable entries that write overlapping RAM (a sweep over the entries sorted by destination)."""
    out: List[str] = []
    live = sorted((e.dst, order, e) for order, e in enumerate(entries) if e.applicable)
    reach: Optional[Tuple[int, int, InitEntry]] = None
    unlisted = 0
    for dst, order, entry in live:
        if reach is not None and dst < reach[0] and len(out) >= MAX_LISTED_OVERLAPS:
            unlisted += 1
        elif reach is not None and dst < reach[0]:
            first, second = (reach[2], entry) if reach[1] < order else (entry, reach[2])
            out.append(f"{first.dialect} entry {first.table:#x}/{first.index} and {second.dialect} entry "
                       f"{second.table:#x}/{second.index} write overlapping RAM at {dst:#x}; the later one wins, as "
                       "at run time")
        if reach is None or entry.end > reach[0]:
            reach = (entry.end, order, entry)
    if unlisted:
        out.append(f"at least {unlisted} more overlapping entry pairs are not listed")
    return out


def _cap_zero_fill(entries: List[InitEntry], warnings: List[str]) -> List[InitEntry]:
    """Zero-init entries past :data:`~.model.MAX_ZERO_FILL` bytes in all are not applied."""
    total = 0
    out: List[InitEntry] = []
    refused = 0
    for entry in entries:
        if entry.applicable and entry.kind == ZERO:
            if total + entry.size > MAX_ZERO_FILL:
                refused += 1
                entry = dataclasses.replace(entry, status=BUDGET,
                                            note=f"zero fills past {MAX_ZERO_FILL >> 30} GiB in all are not applied")
            else:
                total += entry.size
        out.append(entry)
    if refused:
        warnings.append(f"{refused} zero-init entries are not applied: together the zero fills pass "
                        f"{MAX_ZERO_FILL >> 30} GiB")
    return out


def _capped_warnings(ctx: _Context) -> List[str]:
    """The scanned anchor pairs refused while some references to them were not followed (a table may be missed)."""
    out = [f"the anchor pair at {at:#x} has at least {count} more PC-relative references than the "
           f"{MAX_REFERENCES} followed, and none of those calls through the table; a table it bounds may be missed "
           "(run Scan Startup Code Here on the routine that loads it)"
           for at, count in sorted(ctx.capped.items())[:MAX_LISTED_CAPPED]]
    if len(ctx.capped) > MAX_LISTED_CAPPED:
        out.append(f"at least {len(ctx.capped) - MAX_LISTED_CAPPED} more anchor pairs with unfollowed references are "
                   "not listed")
    return out


def _recovery(ctx: _Context, tables: List[InitTable], warnings: List[str]) -> Recovery:
    warnings = list(warnings) + _capped_warnings(ctx)
    unique: List[InitTable] = []
    seen: Set[Tuple[str, int, int, Tuple[Tuple[str, int, int, int], ...]]] = set()
    for table in tables:
        key = (table.dialect, table.base, table.limit, _entry_key(table))
        if key not in seen:
            seen.add(key)
            unique.append(table)
    ordered = [t for t in unique if t.dialect != GNU] + [t for t in unique if t.dialect == GNU]
    entries: List[InitEntry] = []
    kept_tables: List[InitTable] = []
    for table in ordered:
        if len(entries) + len(table.entries) > MAX_TOTAL_ENTRIES:
            dropped = ordered[len(kept_tables):]
            warnings = warnings + [f"only the first {len(kept_tables)} tables are kept: together they hold the "
                                   f"most entries ({MAX_TOTAL_ENTRIES}) one analysis keeps; {len(dropped)} more "
                                   f"tables with at least {sum(len(t.entries) for t in dropped)} entries are not "
                                   "kept"]
            break
        kept_tables.append(table)
        if table.dialect == GNU:
            entries.extend(e for e in table.entries if e.kind != ZERO)
            entries.extend(e for e in table.entries if e.kind == ZERO)
        else:
            entries.extend(table.entries)
    warnings = list(warnings)
    entries = _cap_zero_fill(entries, warnings)
    warnings = warnings + _overlap_warnings(entries)
    stats = (("Init tables", str(len(kept_tables))), ("Entries", str(len(entries))),
             ("Applicable entries", str(sum(1 for e in entries if e.applicable))),
             ("Anchor candidates tried", str(ctx.anchors)),
             ("Bytes decoded", str(sum(len(e.data) for e in entries if e.data is not None))))
    notes = " ".join(dict.fromkeys(note for note in (b.note() for b in ctx.budgets) if note))
    return Recovery(tuple(kept_tables), tuple(entries), tuple(dict.fromkeys(warnings)), stats, notes)


def analyze(image: MemoryImage, *, symbols: Symbols, name_at: NameAt, entries: Sequence[int], default_thumb: bool,
            options: AnalysisOptions, progress: Progress = None, should_cancel: Cancel = None) -> Recovery:
    """Find and decode every init table and startup loop of ``image``.

    ``symbols`` maps the names of :data:`SYMBOL_NAMES` to their addresses,
    ``name_at`` names the routine at an address, ``entries`` are routine
    addresses to try as startup code (the view's entry point), and
    ``default_thumb`` says the platform executes Thumb (M-profile).
    """
    ctx = _Context(image, name_at, default_thumb, options, progress, should_cancel)
    warnings: List[str] = []
    tables: List[InitTable] = []
    try:
        ctx.say("Reading the init tables named by symbols")
        tables += _symbol_tables(ctx, symbols, warnings)
    except LimitError as exc:
        if not ctx.budget_spent(exc):
            raise
    ctx.cancel_point()
    if not tables and options.scan and ctx.budget.spent is None:
        tables += _scan_tables(ctx, warnings)
    ctx.cancel_point()
    ctx.say("Reading the startup code")
    tables += _gnu_tables(ctx, symbols, entries, tables, warnings)
    return _recovery(ctx, tables, warnings)


def decode_selection(image: MemoryImage, start: int, length: int, *, name_at: NameAt, default_thumb: bool,
                     options: AnalysisOptions, progress: Progress = None, should_cancel: Cancel = None) -> Recovery:
    """Read the selected bytes ``[start, start + length)`` as an armlink or an IAR table (lenient checks)."""
    ctx = _Context(image, name_at, default_thumb, options, progress, should_cancel)
    warnings: List[str] = []
    if length <= 0 or start < 0 or start + length > ADDRESS_LIMIT:
        return _recovery(ctx, [], ["the selection is empty or outside the address space"])
    found: List[InitTable] = []
    errors: List[str] = []
    anchor = f"selection {start:#x} to {start + length:#x}"
    try:
        for dialect in (ARMLINK, IAR):
            try:
                _keep(found, errors, dialect, ctx.parse(dialect, start, start + length, strict=False, anchor=anchor,
                                                        anchor_kind=SELECTION, decode=False))
            except LimitError as exc:
                if ctx.budget_spent(exc):
                    raise
                errors.append(f"{dialect}: {exc}")
            except ParseError as exc:
                errors.append(f"{dialect}: {exc}")
        chosen = _choose(ctx, found, f"the {anchor}", warnings)
        tables = [ctx.finish(chosen)] if chosen is not None else []
    except LimitError as exc:
        if not ctx.budget_spent(exc):
            raise
        tables = []
    if not found:
        warnings.append(f"the {anchor} is not an init table ({'; '.join(errors)})")
    return _recovery(ctx, tables, warnings)


def _routine_anchors(image: MemoryImage, loads: Sequence[Tuple[int, int, int, int]],
                     adrs: Sequence[Tuple[int, int, int]]) -> List[Tuple[int, int, str]]:
    """Candidate ``(base, limit, description)`` from a routine's literal pool and ADR targets."""
    out: List[Tuple[int, int, str]] = []
    for first, second in zip(loads, loads[1:]):
        out.append((first[3], second[3], f"literal loads at {first[0]:#x}"))
    slots = _unique([load[2] for load in loads] + [adr[2] for adr in adrs])
    for slot in slots:
        if image.is_backed(slot, 8):
            w0, w1 = image.u32(slot), image.u32(slot + 4)
            out.append((w0, w1, f"pool at {slot:#x}"))
            out.append(((slot + w0) & MASK32, (slot + w1) & MASK32, f"self-relative pool at {slot:#x}"))
    unique: List[Tuple[int, int, str]] = []
    seen: Set[Tuple[int, int]] = set()
    for base, limit, text in out:
        if base < limit <= base + (64 << 10) and (base, limit) not in seen:
            seen.add((base, limit))
            unique.append((base, limit, text))
    return unique


def scan_startup_at(image: MemoryImage, addr: int, *, name_at: NameAt, default_thumb: bool,
                    options: AnalysisOptions, progress: Progress = None, should_cancel: Cancel = None) -> Recovery:
    """Treat the routine at ``addr`` as the startup code: its table anchors and its GNU copy and zero loops."""
    ctx = _Context(image, name_at, default_thumb, options, progress, should_cancel)
    warnings: List[str] = []
    tables: List[InitTable] = []
    thumb = bool(ctx.thumb or addr & 1)
    routine = addr & (MASK32 & ~1) if thumb else addr & MASK32
    try:
        loads, adrs = routine_refs(image, routine, thumb, budget=ctx.budget)
        for base, limit, text in _routine_anchors(image, loads, adrs):
            ctx.cancel_point()
            ctx.anchors += 1
            table = _try_anchor(ctx, base, limit, f"{text} (startup code at {routine:#x})", warnings)
            if table is not None:
                tables.append(table)
        sp = ctx.vector[0] if ctx.vector is not None else None
        gnu, notes = gcc.match_startup(image, routine, thumb, sp, ctx.budget, max_region=ctx.max_region)
        warnings.extend(notes)
        if gnu is not None:
            tables.append(load_payloads(gnu, image, ctx.budget, max_region=ctx.max_region,
                                        should_cancel=should_cancel))
        sections, notes = sectab.match_startup(image, routine, thumb, ctx.budget, max_region=ctx.max_region)
        warnings.extend(notes)
        if sections is not None:
            tables.append(load_payloads(sections, image, ctx.budget, max_region=ctx.max_region,
                                        should_cancel=should_cancel))
    except LimitError as exc:
        if not ctx.budget_spent(exc):
            raise
    if not tables:
        warnings.append(f"no init table or copy loop was found in the routine at {routine:#x}")
    return _recovery(ctx, tables, warnings)


# --------------------------------------------------------------------------- results -> edits


def region_name(entry: InitEntry) -> str:
    return f"{REGION_PREFIX}{entry.dialect}/{entry.table:#x}/{entry.index}@{entry.dst:#x}"


def plan(recovery: Recovery, *, executable_copies: bool = False) -> List[RegionPlan]:
    """One region per applicable entry, in the order the startup code runs them."""
    plans: List[RegionPlan] = []
    for entry in recovery.applicable:
        name = region_name(entry)
        payload = entry.kind in PAYLOAD_KINDS
        plans.append(RegionPlan(name, entry.dst, entry.size, entry.data if payload else None,
                                bool(executable_copies and payload), name, tag_text(entry), comment_text(entry),
                                entry.entry_addr, entry_comment_text(entry)))
    return plans


def annotations(recovery: Recovery) -> List[Annotation]:
    """Names and types for the decoded tables and the routines recognized without a name."""
    out: List[Annotation] = []
    for table in recovery.tables:
        if table.dialect == ARMLINK:
            out.append(Annotation(table.base, "data", TABLE_BASE, "ScatterloadEntry",
                                  (table.limit - table.base) // armlink.ENTRY_SIZE, table_comment(table)))
        elif table.dialect == IAR:
            out.append(Annotation(table.base, "data", TABLE_BASE, "IarInitRecord", 0, table_comment(table)))
            out.extend(Annotation(record, "data", "", "IarInitRecord") for record in table.records[1:]
                       if record != table.base)
    names: Dict[int, Optional[str]] = {}
    for entry in recovery.entries:
        if entry.handler is None or entry.evidence not in (FINGERPRINT, SHAPE):
            continue
        name = handlers.suggested_name(entry.dialect, entry.kind)
        addr = entry.handler & (MASK32 & ~1)
        if name is None:
            continue
        if names.get(addr, name) != name:
            names[addr] = None  # recognized differently in two places: leave it alone
        else:
            names[addr] = name
    out.extend(Annotation(addr, "function", name) for addr, name in sorted(names.items()) if name)
    return out
