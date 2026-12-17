"""The data the analysis produces: init tables, their entries, region plans and the work budget."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

from .errors import LimitError

__all__ = [
    "ANCHOR_KINDS", "APPLICABLE", "ARMLINK", "AnalysisOptions", "BACKED", "BUDGET", "Budget", "COPY", "DIALECTS",
    "EVIDENCE", "FAILED", "FINGERPRINT", "GNU", "IAR", "INVALID", "IN_PLACE", "InitEntry", "InitTable", "KINDS",
    "LZ_COMPLEX", "LZ_KINDS", "LZ_RLE", "MASK32", "MAX_REGION_LIMIT", "MAX_ZERO_FILL", "NULL", "OK", "OVERLAPS_FILE",
    "PATTERN",
    "PAYLOAD_KINDS", "REGION_PREFIX", "Recovery", "RegionPlan", "SB_RELATIVE", "SELECTION", "SHAPE", "SKIPPED",
    "STATUSES", "SYMBOL", "TOO_LARGE", "UNCLASSIFIED", "UNKNOWN", "UNSUPPORTED", "ZERO",
]

MASK32 = 0xFFFFFFFF
#: The name prefix of every memory region and section this plugin creates.
REGION_PREFIX = "ram_init_recover/"
#: The largest region the analysis ever produces (the ``maxRegionMiB`` setting is clamped to it).
MAX_REGION_LIMIT = 256 << 20
#: Zero-filled bytes one analysis applies at most, over all zero-init entries.
MAX_ZERO_FILL = 1 << 30

# --------------------------------------------------------------------------- what a handler does

COPY = "copy"
ZERO = "zero"
#: armlink RW data compression format A (``__decompress1``): run-length coding with LZ77 on small repeats.
LZ_RLE = "lz_rle"
#: armlink RW data compression format B (``__decompress2``): LZ77 with 16-bit distances.
LZ_COMPLEX = "lz_complex"
NULL = "null"
UNSUPPORTED = "unsupported"
UNKNOWN = "unknown"
KINDS = (COPY, ZERO, LZ_RLE, LZ_COMPLEX, NULL, UNSUPPORTED, UNKNOWN)
LZ_KINDS = (LZ_RLE, LZ_COMPLEX)
#: Kinds whose entries carry bytes read from the image.
PAYLOAD_KINDS = (COPY, LZ_RLE, LZ_COMPLEX)

# --------------------------------------------------------------------------- toolchains

ARMLINK = "armlink"
IAR = "iar"
GNU = "gnu"
DIALECTS = (ARMLINK, IAR, GNU)

# --------------------------------------------------------------------------- how something was recognized

SYMBOL = "symbol"
FINGERPRINT = "fingerprint"
SHAPE = "shape"
PATTERN = "pattern"
SELECTION = "selection"
EVIDENCE = (SYMBOL, FINGERPRINT, SHAPE, PATTERN, SELECTION)
#: How a table was found.
ANCHOR_KINDS = (SYMBOL, PATTERN, SELECTION)

# --------------------------------------------------------------------------- entry status

OK = "ok"
IN_PLACE = "in-place"
BACKED = "backed"
OVERLAPS_FILE = "overlaps-file"
TOO_LARGE = "too-large"
SKIPPED = "skipped"
UNCLASSIFIED = "unclassified"
SB_RELATIVE = "sb-relative"
INVALID = "invalid"
FAILED = "failed"
BUDGET = "budget"
STATUSES = (OK, IN_PLACE, BACKED, OVERLAPS_FILE, TOO_LARGE, SKIPPED, UNSUPPORTED, UNCLASSIFIED, SB_RELATIVE,
            INVALID, FAILED, BUDGET)
#: The only status whose entries are written to the view.
APPLICABLE = (OK,)


@dataclass(frozen=True, slots=True)
class InitEntry:
    """One step of the startup code: fill ``size`` bytes at ``dst`` (from ``src`` for copies and decompression).

    ``data`` holds the bytes to write for an applicable copy or decompressed
    entry (``None`` for zero-init and for entries that are not applied).
    """

    dialect: str
    table: int
    index: int
    entry_addr: int
    kind: str
    handler: Optional[int]
    src: Optional[int]
    dst: int
    size: int
    packed_size: Optional[int] = None
    evidence: str = ""
    status: str = OK
    note: str = ""
    data: Optional[bytes] = field(default=None, repr=False)

    @property
    def applicable(self) -> bool:
        return self.status in APPLICABLE

    @property
    def end(self) -> int:
        return self.dst + self.size

    @property
    def key(self) -> Tuple[str, int, int, int]:
        """What identifies the entry across runs: dialect, table, index and destination."""
        return self.dialect, self.table, self.index, self.dst


@dataclass(frozen=True, slots=True)
class InitTable:
    """A decoded init table: ``[base, limit)`` holds it, ``anchor`` says how it was found."""

    dialect: str
    base: int
    limit: int
    anchor: str
    entries: Tuple[InitEntry, ...]
    partial: bool = False
    warnings: Tuple[str, ...] = ()
    anchor_kind: str = PATTERN
    #: Where each record starts (IAR tables, whose records differ in length).
    records: Tuple[int, ...] = ()

    @property
    def applicable(self) -> int:
        return sum(1 for entry in self.entries if entry.applicable)


@dataclass(frozen=True, slots=True)
class Recovery:
    """Everything one analysis found; ``entries`` lists every entry in the order the startup code runs them."""

    tables: Tuple[InitTable, ...] = ()
    entries: Tuple[InitEntry, ...] = ()
    warnings: Tuple[str, ...] = ()
    stats: Tuple[Tuple[str, str], ...] = ()
    budget_note: str = ""

    @property
    def applicable(self) -> Tuple[InitEntry, ...]:
        return tuple(entry for entry in self.entries if entry.applicable)


@dataclass(frozen=True, slots=True)
class RegionPlan:
    """One memory region to create: bytes for copied and decompressed entries, a zero fill otherwise."""

    name: str
    start: int
    length: int
    data: Optional[bytes]
    executable: bool
    section: str
    tag: str
    comment: str
    entry_addr: int
    entry_comment: str

    @property
    def end(self) -> int:
        return self.start + self.length


@dataclass(frozen=True, slots=True)
class AnalysisOptions:
    """``max_region``: the largest entry (bytes) that is decoded or applied; ``scan``: search for unnamed tables."""

    max_region: int = 64 << 20
    scan: bool = True
    executable_copies: bool = False


class Budget:
    """The work one analysis may do; once a counter is spent every later request fails with :class:`LimitError`.

    ``candidates`` counts table anchors tried, ``scanned`` the bytes the anchor
    scan reads, ``output`` the bytes copied or decompressed, ``instructions``
    the instructions decoded and ``entries`` the table entries and records
    examined.  A budget belongs to one call, so nothing is shared between
    analyses.
    """

    KINDS = ("candidates", "scanned", "output", "instructions", "entries")

    def __init__(self, candidates: int = 1 << 20, scanned: int = 256 << 20, output: int = 256 << 20,
                 instructions: int = 1 << 20, entries: int = 4 << 20) -> None:
        self.candidates = candidates
        self.scanned = scanned
        self.output = output
        self.instructions = instructions
        self.entries = entries
        self.spent: Optional[str] = None

    def fresh(self, instructions: int = 1 << 20) -> "Budget":
        """A new budget for a later step: ``instructions`` new instructions and the output this one has left.

        The output counter carries over even when this budget is spent, so
        the bytes held over all steps never pass the first budget's output.
        """
        return Budget(candidates=0, scanned=0, output=max(0, self.output), instructions=instructions, entries=1 << 16)

    def left(self, kind: str) -> int:
        if kind not in self.KINDS:
            raise ValueError(f"unknown budget counter {kind!r}")
        return 0 if self.spent is not None else max(0, getattr(self, kind))

    def take(self, kind: str, amount: int, offset: Optional[int] = None) -> None:
        """Account for ``amount`` units of ``kind``; raises :class:`LimitError` once the budget is spent.

        A request that would overdraw a counter is refused and spends the
        whole budget: every later request fails too, whatever its kind.
        """
        if kind not in self.KINDS:
            raise ValueError(f"unknown budget counter {kind!r}")
        if not isinstance(amount, int) or amount < 0:
            raise ValueError("a budget request is a non-negative integer")
        left = getattr(self, kind) - amount
        if self.spent is None and left < 0:
            self.spent = kind
        if self.spent is not None:
            raise LimitError(f"the analysis work budget for {self.spent} is spent", offset)
        setattr(self, kind, left)

    def note(self) -> str:
        if self.spent is None:
            return ""
        return (f"The {self.spent} work budget ran out; the analysis kept what it found before that and stopped "
                "looking further.")
