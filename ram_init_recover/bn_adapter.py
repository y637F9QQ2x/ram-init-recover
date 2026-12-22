"""Binary Ninja glue: turn a view into core inputs and write the recovered RAM back as memory regions.

Only this module and ``plugin.py`` import Binary Ninja.  The edits of one
command are made inside one undo group (reverted when the command fails or is
cancelled), and the view's ``ram_init_recover.state`` metadata records what was
created so that Remove Recovered RAM takes it away again; Remove also finds the
plugin's regions, sections, tags and comment lines by their names, tag type
and prefix, so it works when the state is missing.

For an ELF or AXF view the load images of segments whose load address differs
from their execution address are read from the file (the parent view) and
offered to the analysis at their load addresses, where the startup code copies
from.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import binaryninja as bn

from .core.elf import EHDR_SIZE, load_segments, load_sources, read_header
from .core.errors import AnalysisCancelled, ParseError
from .core.image import MemoryImage, Region
from .core.model import REGION_PREFIX, Recovery, RegionPlan
from .core.recover import SYMBOL_NAMES, Annotation, annotations
from .core.report import COMMENT_PREFIX, entry_comment_text, merge_comment, strip_comment
from .core.state import MAX_ITEMS, State, dump_state, load_state, merge_overflow, merge_states

__all__ = [
    "ApplyOptions", "ApplySummary", "LOGGER_NAME", "RemoveSummary", "STATE_KEY", "TAG_TYPE", "ViewInputs", "apply",
    "default_thumb", "image_from_view", "is_default_name", "load_view_state", "log", "own_regions", "remove",
    "show_message", "show_report", "ui_enabled", "view_inputs", "view_problem", "view_symbols",
]

LOGGER_NAME = "RAM Init Recovery"
STATE_KEY = "ram_init_recover.state"
TAG_TYPE = "RAM init"
TAG_ICON = "\U0001F4BE"
#: Bytes read from the view per call (each window is a cancellation point).
READ_WINDOW = 1 << 20
#: Backed bytes read from one view at most.
MAX_IMAGE_BYTES = 1 << 30
MAX_LOGGED_ERRORS = 20
#: Comments written at table entries, at most.
MAX_ENTRY_COMMENTS = 10_000
#: View edits made between two cancellation polls.
POLL_EDITS = 64
#: The largest ELF program header table read.
MAX_PHDR_BYTES = 1 << 20
TYPE_SOURCES = (
    ("ScatterloadEntry", "struct ScatterloadEntry { uint32_t load; uint32_t exec; uint32_t size; uint32_t handler; };"),
    ("IarInitRecord", "struct IarInitRecord { int32_t routine; };"),
)
#: The layout each of :data:`TYPE_SOURCES` defines: ``(width, ((member name, offset, width), ...))``.  A type of
#: that name the view already has is compared with it, not parsed again: the view's type parser refuses to
#: redefine a name the view defines.
TYPE_LAYOUTS = (
    ("ScatterloadEntry", (16, (("load", 0, 4), ("exec", 4, 4), ("size", 8, 4), ("handler", 12, 4)))),
    ("IarInitRecord", (4, (("routine", 0, 4),))),
)

Progress = Optional[Callable[[str], None]]
Cancelled = Optional[Callable[[], bool]]


# --------------------------------------------------------------------------- logging / UI


def log(level: str, message: str) -> None:
    writer = {"debug": bn.log_debug, "info": bn.log_info, "warn": bn.log_warn, "error": bn.log_error}[level]
    writer(message, LOGGER_NAME)


def ui_enabled() -> bool:
    check = getattr(bn, "core_ui_enabled", None)
    try:
        return bool(check()) if callable(check) else False
    except Exception:  # a UI probe must never break a command
        return False


def show_message(title: str, text: str, *, error: bool = False, warning: bool = False) -> None:
    if error:
        icon = bn.MessageBoxIcon.ErrorIcon
    elif warning:
        icon = bn.MessageBoxIcon.WarningIcon
    else:
        icon = bn.MessageBoxIcon.InformationIcon
    bn.show_message_box(title, text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def show_report(bv, title: str, markdown: str, plaintext: str) -> None:
    shower = getattr(bv, "show_markdown_report", None) if bv is not None else None
    if callable(shower):
        shower(title, markdown, plaintext)
    else:
        bn.show_markdown_report(title, markdown, plaintext)


def _check_cancel(cancelled: Cancelled) -> None:
    if cancelled is not None and cancelled():
        raise AnalysisCancelled("cancelled")


# --------------------------------------------------------------------------- view -> core inputs


def _file_name(bv) -> str:
    raw = str(getattr(getattr(bv, "file", None), "filename", "") or "view")
    return raw.replace("\\", "/").rsplit("/", 1)[-1] or "view"


def view_problem(bv) -> Optional[str]:
    """Why the plugin cannot read ``bv`` (``None`` when it can): it needs a mapped 32-bit little-endian Arm view."""
    if bv is None:
        return "No view is open."
    name = _file_name(bv)
    memory_map = getattr(bv, "memory_map", None)
    if memory_map is not None and getattr(memory_map, "is_activated", True) is False:
        return (f"{name} is open as a Raw view: open it as Mapped (Open with Options) with its base address and a "
                "thumb2 (Cortex-M) or armv7 (Cortex-A/R) platform, then run again.")
    size = getattr(bv, "address_size", None)
    if size != 4:
        return (f"{name} is a {8 * size if isinstance(size, int) else 'non-32'}-bit view; RAM Init Recovery reads "
                "32-bit Arm firmware only.")
    if getattr(bv, "endianness", None) == bn.Endianness.BigEndian:
        return f"{name} is big-endian; RAM Init Recovery reads little-endian Arm firmware only."
    arch = getattr(bv, "arch", None)
    if arch is None:
        return (f"{name} has no architecture: open the image with a base address and a thumb2 (Cortex-M) or armv7 "
                "(Cortex-A/R) platform, then run again.")
    arch_name = str(getattr(arch, "name", "") or "").lower()
    if "arm" not in arch_name and "thumb" not in arch_name:
        return f"{name} is a {arch_name or 'non-Arm'} view; RAM Init Recovery reads Arm (armv7, thumb2) firmware only."
    return None


def own_regions(bv) -> List[Tuple[str, int, int]]:
    """``(name, start, end)`` of the memory regions this plugin created in ``bv``."""
    memory_map = getattr(bv, "memory_map", None)
    if memory_map is None:
        return []
    try:
        regions = list(memory_map.regions)
    except Exception as exc:  # an API difference: nothing of ours can be listed
        log("debug", f"could not list the memory regions: {exc}")
        return []
    out = []
    for region in regions:
        name = str(getattr(region, "name", "") or "")
        if name.startswith(REGION_PREFIX):
            out.append((name, int(region.start), int(region.start) + int(region.length)))
    return out


def _note(notes: Optional[List[str]], text: str) -> None:
    """Log ``text`` at warn level and keep it for the report."""
    log("warn", text)
    if notes is not None:
        notes.append(text)


def _read_windows(bv, start: int, length: int, cancelled: Cancelled, notes: Optional[List[str]] = None) -> bytes:
    """``length`` bytes of the view ``bv`` at ``start``, read in :data:`READ_WINDOW` pieces (stops at a short
    read, which is noted)."""
    chunks: List[bytes] = []
    addr = start
    while addr < start + length:
        _check_cancel(cancelled)
        count = min(READ_WINDOW, start + length - addr)
        data = bytes(bv.read(addr, count) or b"")
        chunks.append(data)
        if len(data) < count:
            read = addr - start + len(data)
            _note(notes, f"only {read:#x} of the {length:#x} bytes at {start:#x} could be read; at least "
                         f"{length - read:#x} bytes there are not analyzed")
            break
        addr += count
    return b"".join(chunks)


def elf_load_images(bv, *, cancelled: Cancelled = None, max_bytes: int = MAX_IMAGE_BYTES,
                    notes: Optional[List[str]] = None) -> List[Region]:
    """The load images of an ELF or AXF view's segments that load elsewhere than they execute, at their load
    addresses (read-only data); empty for any other view or when the file cannot be read.  Load images or
    program headers that are skipped or read short are noted in ``notes``."""
    try:
        parent = getattr(bv, "parent_view", None)
    except Exception as exc:  # an API difference: the view's own bytes still work
        log("debug", f"the file of the view could not be opened: {exc}")
        return []
    if parent is None:
        return []
    try:
        header = read_header(bytes(parent.read(0, EHDR_SIZE) or b""))
        if not header.count:
            return []
        if header.table_size > MAX_PHDR_BYTES:
            _note(notes, f"the file's program header table ({header.table_size} bytes) is larger than "
                         f"{MAX_PHDR_BYTES >> 20} MiB; no load image is read")
            return []
        table = bytes(parent.read(header.offset, header.table_size) or b"")
        segments = load_sources(load_segments(header, table, int(parent.end)))
    except ParseError as exc:
        log("debug", f"the file's program headers were not read: {exc}")
        return []
    except AnalysisCancelled:
        raise
    except Exception as exc:  # an API difference or an unreadable parent: the view's own bytes still work
        log("debug", f"the file's program headers could not be read: {exc}")
        return []
    regions: List[Region] = []
    total = 0
    for segment in segments:
        if total + segment.filesz > max_bytes:
            _note(notes, f"the load image at {segment.paddr:#x} ({segment.filesz} bytes) is not read: the view "
                         f"holds more than {max_bytes >> 20} MiB")
            continue
        data = _read_windows(parent, segment.offset, segment.filesz, cancelled, notes)
        total += len(data)
        if data:
            regions.append(Region(segment.paddr, data, True, False, False, "load image"))
    return regions


def image_from_view(bv, *, protected: Sequence[Tuple[int, int]] = (), progress: Progress = None,
                    cancelled: Cancelled = None, max_bytes: int = MAX_IMAGE_BYTES,
                    notes: Optional[List[str]] = None) -> MemoryImage:
    """Read the file-backed part of every segment (in windows) into a :class:`MemoryImage`.

    A segment that is skipped or read short is logged at warn level and noted
    in ``notes``, so the report can say which bytes were not analyzed.

    ``protected`` ranges (this plugin's own regions) are cut out, so an
    earlier run's RAM is never read as flash, and a segment that is exactly
    one of them is not listed as memory the view maps without file data.
    The load images of an ELF or AXF file are added at their load addresses
    (see :func:`elf_load_images`).
    """
    regions: List[Region] = []
    unbacked: List[Tuple[int, int]] = []
    own = {(int(start), int(end)) for start, end in protected}
    total = 0
    for segment in list(getattr(bv, "segments", None) or []):
        start, end = int(segment.start), int(segment.end)
        if (start, end) in own:
            continue
        backed = getattr(segment, "data_length", end - start)
        backed = max(0, min(end - start, backed if isinstance(backed, int) else end - start))
        if backed < end - start:
            unbacked.append((start + backed, end))
        if backed == 0 or not getattr(segment, "readable", True):
            continue
        if total + backed > max_bytes:
            _note(notes, f"the view holds more than {max_bytes >> 20} MiB; the segment at {start:#x} ({backed} "
                         "bytes) is not read")
            continue
        data = _read_windows(bv, start, backed, cancelled, notes)
        total += len(data)
        if progress is not None:
            progress(f"Reading the view ({total >> 10} KiB)")
        regions.append(Region(start, data, bool(getattr(segment, "readable", True)),
                              bool(getattr(segment, "writable", False)), bool(getattr(segment, "executable", False))))
    regions.extend(elf_load_images(bv, cancelled=cancelled, max_bytes=max(0, max_bytes - total), notes=notes))
    return MemoryImage(regions, unbacked=unbacked, protected=protected)


def view_symbols(bv) -> Dict[str, List[int]]:
    """The addresses of the symbols the analysis looks up (see :data:`~.core.recover.SYMBOL_NAMES`)."""
    found: Dict[str, List[int]] = {}
    for name in SYMBOL_NAMES:
        try:
            symbols = list(bv.get_symbols_by_name(name) or [])
        except Exception as exc:  # an API difference: the analysis runs without that symbol
            log("debug", f"could not look up {name}: {exc}")
            continue
        addresses = sorted({int(s.address) for s in symbols if isinstance(getattr(s, "address", None), int)})
        if addresses:
            found[name] = addresses
    return found


def _name_at(bv) -> Callable[[int], Optional[str]]:
    cache: Dict[int, Optional[str]] = {}

    def name_at(addr: int) -> Optional[str]:
        if addr not in cache:
            try:
                symbol = bv.get_symbol_at(addr)
                cache[addr] = None if symbol is None else str(getattr(symbol, "raw_name", "") or symbol.name)
            except Exception:  # no symbol information: the routine is classified by its code
                cache[addr] = None
        return cache[addr]

    return name_at


def default_thumb(bv) -> bool:
    """The view's platform executes Thumb code by default (``thumb2``: Cortex-M)."""
    names = [str(getattr(getattr(bv, attr, None), "name", "") or "").lower() for attr in ("arch", "platform")]
    return any("thumb" in name or "cortex-m" in name for name in names)


@dataclass
class ViewInputs:
    image: MemoryImage
    symbols: Dict[str, List[int]]
    name_at: Callable[[int], Optional[str]]
    entries: List[int]
    default_thumb: bool
    #: What could not be read from the view (skipped segments, short reads); added to the report.
    notes: List[str] = field(default_factory=list)


def view_inputs(bv, *, progress: Progress = None, cancelled: Cancelled = None) -> ViewInputs:
    protected = [(start, end) for _name, start, end in own_regions(bv)]
    notes: List[str] = []
    image = image_from_view(bv, protected=protected, progress=progress, cancelled=cancelled, notes=notes)
    entry = getattr(bv, "entry_point", None)
    entries = [entry] if isinstance(entry, int) and not isinstance(entry, bool) else []
    return ViewInputs(image, view_symbols(bv), _name_at(bv), entries, default_thumb(bv), notes)


def load_view_state(bv) -> State:
    """The state stored in ``bv`` (empty when missing or unreadable)."""
    try:
        return load_state(bv.query_metadata(STATE_KEY))
    except Exception:  # not stored yet (KeyError), or an API difference
        return State()


# --------------------------------------------------------------------------- core results -> BN


@dataclass(frozen=True)
class ApplyOptions:
    add_sections: bool = True
    annotate: bool = True
    #: Keep the regions of earlier runs (manual commands); otherwise they are replaced.
    merge: bool = False


@dataclass
class ApplySummary:
    regions: int = 0
    regions_removed: int = 0
    sections: int = 0
    sections_kept: int = 0
    tags: int = 0
    comments: int = 0
    symbols: int = 0
    names_kept: int = 0
    types: int = 0
    data_vars: int = 0
    data_vars_kept: int = 0
    #: Entries past :data:`MAX_ENTRY_COMMENTS` that got no comment.
    comments_skipped: int = 0
    errors: int = 0
    cancelled: bool = False
    reverted: bool = False
    notes: List[str] = field(default_factory=list)
    #: Notes already logged at warn level and counted in a row of their own (the others become "Note" rows).
    logged_notes: List[str] = field(default_factory=list)
    #: Items the view's state could not record (each list keeps :data:`~.core.state.MAX_ITEMS`).
    state_items_dropped: int = 0

    def unlogged_notes(self) -> List[str]:
        """The notes that still need to be logged and reported, each once."""
        logged = set(self.logged_notes)
        return [note for note in dict.fromkeys(self.notes) if note not in logged]

    def rows(self) -> List[Tuple[str, str]]:
        rows = [("Memory regions created", self.regions), ("Earlier regions replaced", self.regions_removed),
                ("Sections", self.sections), ("Existing sections kept", self.sections_kept), ("Tags", self.tags),
                ("Comments", self.comments),
                ("Names set", self.symbols), ("Existing names kept", self.names_kept), ("Types defined", self.types),
                ("Data variables typed", self.data_vars), ("Typed data kept", self.data_vars_kept),
                (f"Errors (see the log; the first {MAX_LOGGED_ERRORS} are listed)", self.errors)]
        if self.comments_skipped:
            rows.append((f"Entries not commented (past the first {MAX_ENTRY_COMMENTS})",
                         f"at least {self.comments_skipped}"))
        if self.state_items_dropped:
            rows.append((f"Items the view's state does not record (past {MAX_ITEMS} per list)",
                         f"at least {self.state_items_dropped}"))
        rows.extend(("Note", note) for note in self.unlogged_notes())
        return [(label, str(value)) for label, value in rows]


@dataclass
class RemoveSummary:
    regions: int = 0
    sections: int = 0
    tags: int = 0
    comments: int = 0
    errors: int = 0
    cancelled: bool = False

    @property
    def total(self) -> int:
        return self.regions + self.sections + self.tags + self.comments


class _UndoState:
    reverted = False


@contextmanager
def _undo_group(bv) -> Iterator[_UndoState]:
    """One undo step; an exception inside reverts every change made in it."""
    state = _UndoState()
    begin = getattr(bv, "begin_undo_actions", None)
    token = begin() if callable(begin) else None
    try:
        yield state
    except BaseException:
        revert = getattr(bv, "revert_undo_actions", None)
        if callable(revert):
            revert(token)
            state.reverted = True
        raise
    commit = getattr(bv, "commit_undo_actions", None)
    if callable(commit):
        commit(token)


def _error(summary, text: str) -> None:
    summary.errors += 1
    if summary.errors <= MAX_LOGGED_ERRORS:
        log("warn", text)
    elif summary.errors == MAX_LOGGED_ERRORS + 1:
        log("warn", f"more errors follow; only the first {MAX_LOGGED_ERRORS} are logged")


def is_default_name(name: str) -> bool:
    """A name analysis generated (``sub_8000120``, ``data_20000000``, ``j_sub_...``)."""
    for prefix in ("sub_", "j_sub_", "data_", "fcn_", "func_", "nullsub_", "unknown_"):
        if name.startswith(prefix) and name[len(prefix):] and \
                all(c in "0123456789abcdefABCDEF_" for c in name[len(prefix):]):
            return True
    return False


def _remove_region(bv, name: str, summary) -> bool:
    memory_map = bv.memory_map
    if memory_map.get_region(name) is None:
        return False
    if memory_map.remove_memory_region(name):
        return True
    _error(summary, f"could not remove the memory region {name}")
    return False


def _add_region(bv, plan: RegionPlan, summary: ApplySummary) -> bool:
    flags = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable | bn.SegmentFlag.SegmentContainsData
    if plan.executable:
        flags |= bn.SegmentFlag.SegmentExecutable | bn.SegmentFlag.SegmentContainsCode
    if plan.data is not None:
        added = bv.memory_map.add_memory_region(plan.name, plan.start, plan.data, flags)
    else:
        added = bv.memory_map.add_memory_region(plan.name, plan.start, None, flags, fill=0, length=plan.length)
    if not added:
        _error(summary, f"Binary Ninja refused the memory region {plan.name} at {plan.start:#x}")
    return bool(added)


#: Addresses in the order they were first marked (a dict keeps the order and answers membership in O(1)).
Marks = Dict[int, None]


def _comment(bv, addr: int, lines: Sequence[str], summary, comments: Marks) -> None:
    existing = bv.get_comment_at(addr) or ""
    merged = merge_comment(existing, lines)
    if merged != existing:
        bv.set_comment_at(addr, merged)
        summary.comments += 1
    comments.setdefault(addr, None)


def _tag(bv, addr: int, text: str, summary: ApplySummary, tags: Marks) -> None:
    if bv.get_tag_type(TAG_TYPE) is None:
        bv.create_tag_type(TAG_TYPE, TAG_ICON)
    bv.add_tag(addr, TAG_TYPE, text, True)
    summary.tags += 1
    tags.setdefault(addr, None)


def _name(bv, addr: int, name: str, symbol_type, summary: ApplySummary) -> None:
    current = bv.get_symbol_at(addr)
    if current is not None:
        if current.name == name:
            return
        if not (getattr(current, "auto", False) and is_default_name(str(current.name))):
            summary.names_kept += 1
            return
    bv.define_user_symbol(bn.Symbol(symbol_type, addr, name))
    summary.symbols += 1


def _layout(type_obj) -> Optional[Tuple[int, Tuple[Tuple[str, int, int], ...]]]:
    """``(width, ((member name, offset, width), ...))`` of a structure type; ``None`` for any other type."""
    try:
        members = list(getattr(type_obj, "members", None) or [])
        if not members:
            return None
        return int(type_obj.width), tuple((str(m.name), int(m.offset), int(m.type.width)) for m in members)
    except Exception:  # not a structure, or an API difference: the layouts cannot be compared
        return None


def _ensure_type(bv, name: str, ours: Set[str], summary: ApplySummary) -> bool:
    """Define ``name`` (``ScatterloadEntry`` or ``IarInitRecord``) unless a different type of that name exists.

    A type of that name that the state does not list as ours (Remove drops
    the state, and the types stay) is used when its layout is the plugin's
    own (:data:`TYPE_LAYOUTS`: the same members at the same offsets with the
    same widths); any other one is kept and the table is left untyped.  The
    source is parsed only when the view has no type of that name, because
    the type parser refuses a definition of a name the view already defines.
    """
    existing = bv.get_type_by_name(name)
    if existing is not None:
        if name in ours:
            return True
        if _layout(existing) != dict(TYPE_LAYOUTS)[name]:
            summary.notes.append(f"the existing type {name} was kept, so the table is not typed")
            return False
        ours.add(name)  # this plugin's own type from an earlier run: it is used as it is
        return True
    source = dict(TYPE_SOURCES)[name]
    parsed = bv.parse_types_from_string(source)
    type_obj = next((t for n, t in dict(getattr(parsed, "types", None) or {}).items() if str(n) == name), None)
    if type_obj is None:
        raise ValueError(f"the type parser did not define {name}")
    bv.define_user_type(name, type_obj)
    ours.add(name)
    summary.types += 1
    return True


def _type_key(text: object) -> str:
    """A type's text compared loosely: no ``struct`` keyword, no spaces, decimal array counts."""
    text = re.sub(r"\[(0x[0-9a-fA-F]+|\d+)\]", lambda m: f"[{int(m.group(1), 0)}]", str(text))
    return text.replace("struct ", "").replace(" ", "")


def _define_var(bv, addr: int, text: str, summary: ApplySummary) -> None:
    existing = bv.get_data_var_at(addr)
    if existing is not None and not getattr(existing, "auto_discovered", True) and \
            _type_key(getattr(existing, "type", "")) != _type_key(text):
        summary.data_vars_kept += 1
        return
    bv.define_user_data_var(addr, text)
    summary.data_vars += 1


def _annotate(bv, notes: Sequence[Annotation], summary: ApplySummary, types: Set[str], comments: Marks,
              cancelled: Cancelled = None) -> None:
    for index, note in enumerate(notes):
        if not index % POLL_EDITS:
            _check_cancel(cancelled)
        try:
            if note.name:
                kind = bn.SymbolType.FunctionSymbol if note.what == "function" else bn.SymbolType.DataSymbol
                _name(bv, note.addr, note.name, kind, summary)
            if note.type_name and _ensure_type(bv, note.type_name, types, summary):
                _define_var(bv, note.addr, f"{note.type_name}[{note.count}]" if note.count > 1 else note.type_name,
                            summary)
            if note.comment:
                _comment(bv, note.addr, [note.comment], summary, comments)
        except AnalysisCancelled:
            raise
        except Exception as exc:
            _error(summary, f"could not annotate {note.addr:#x}: {exc}")


def _attempt(summary, what: str, action: Callable[[], object]) -> object:
    """Run one edit; a failure is logged and counted, and the command goes on."""
    try:
        return action()
    except AnalysisCancelled:
        raise
    except Exception as exc:
        _error(summary, f"could not {what}: {exc}")
        return None


def _own_marks(bv, state: State) -> Tuple[List[int], List[int]]:
    """Addresses of this plugin's tags and comment lines: the recorded ones and those found in the view."""
    tags = list(state.tags)
    comments = list(state.comments)
    try:
        tags += [int(addr) for addr, tag in (bv.get_tags() or [])
                 if str(getattr(getattr(tag, "type", None), "name", "")) == TAG_TYPE]
    except Exception as exc:  # an API difference: only the recorded tags are known
        log("debug", f"could not list the tags: {exc}")
    try:
        comments += [int(addr) for addr, text in dict(bv.address_comments or {}).items()
                     if any(line.startswith(COMMENT_PREFIX) for line in str(text).split("\n"))]
    except Exception as exc:  # an API difference: only the recorded comments are known
        log("debug", f"could not list the comments: {exc}")
    return list(dict.fromkeys(tags)), list(dict.fromkeys(comments))


def _foreign_section_at(bv, addr: int) -> bool:
    """A section this plugin did not create already covers ``addr`` (an ELF view's ``.data`` or ``.bss``)."""
    try:
        return any(not str(section.name).startswith(REGION_PREFIX) for section in (bv.get_sections_at(addr) or []))
    except Exception as exc:  # an API difference: add the section as usual
        log("debug", f"could not list the sections at {addr:#x}: {exc}")
        return False


def _section_names(bv, state: State) -> List[str]:
    try:
        present = [str(name) for name in dict(getattr(bv, "sections", None) or {})]
    except Exception as exc:  # an API difference: only the recorded sections are known
        log("debug", f"could not list the sections: {exc}")
        present = []
    return list(dict.fromkeys(list(state.sections) + [name for name in present if name.startswith(REGION_PREFIX)]))


def _remove_section(bv, name: str) -> bool:
    if bv.get_section_by_name(name) is None:
        return False
    bv.remove_user_section(name)
    return True


def _strip_comment(bv, addr: int) -> bool:
    text = bv.get_comment_at(addr) or ""
    stripped = strip_comment(text)
    if stripped == text:
        return False
    bv.set_comment_at(addr, stripped)
    return True


def _clear_previous(bv, state: State, plans: Sequence[RegionPlan], merge: bool, summary: ApplySummary,
                    cancelled: Cancelled = None) -> State:
    """Remove what earlier runs created (``merge``: only the regions and sections the plans replace).

    Every loop polls ``cancelled`` each :data:`POLL_EDITS` edits.
    """
    planned = {plan.name for plan in plans}
    names = [name for name, _s, _e in own_regions(bv)] + list(state.regions)
    for index, name in enumerate(dict.fromkeys(names)):
        if not index % POLL_EDITS:
            _check_cancel(cancelled)
        if merge and name not in planned:
            continue
        if _attempt(summary, f"remove the region {name}", lambda name=name: _remove_region(bv, name, summary)):
            summary.regions_removed += 1
    for index, name in enumerate(_section_names(bv, state)):
        if not index % POLL_EDITS:
            _check_cancel(cancelled)
        if not merge or name in planned:
            _attempt(summary, f"remove the section {name}", lambda name=name: _remove_section(bv, name))
    if merge:
        # The plans tag these addresses again.  The plugin's tag type is removed there whatever the state says, so
        # a missing or unreadable state cannot leave an earlier run's tag beside the new one.
        for index, addr in enumerate(dict.fromkeys(plan.start for plan in plans)):
            if not index % POLL_EDITS:
                _check_cancel(cancelled)
            _attempt(summary, f"remove the tags at {addr:#x}",
                     lambda addr=addr: bv.remove_user_data_tags_of_type(addr, TAG_TYPE))
        return State(tuple(n for n in state.regions if n not in planned),
                     tuple(n for n in state.sections if n not in planned), state.tags, state.comments, state.types)
    tags, comments = _own_marks(bv, state)
    for index, addr in enumerate(tags):
        if not index % POLL_EDITS:
            _check_cancel(cancelled)
        _attempt(summary, f"remove the tags at {addr:#x}",
                 lambda addr=addr: bv.remove_user_data_tags_of_type(addr, TAG_TYPE))
    for index, addr in enumerate(comments):
        if not index % POLL_EDITS:
            _check_cancel(cancelled)
        _attempt(summary, f"clean the comment at {addr:#x}", lambda addr=addr: _strip_comment(bv, addr))
    return State(types=state.types)


def apply(bv, plans: Sequence[RegionPlan], recovery: Recovery, options: ApplyOptions, *, progress: Progress = None,
          cancelled: Cancelled = None) -> ApplySummary:
    """Create one memory region (and section, tag and comments) per plan, all in one undo step.

    Earlier runs' regions, sections, tags and comment lines are removed first
    (``options.merge``: only those the plans replace), and the view's state
    records what now exists.  Cancellation reverts the step.
    """
    summary = ApplySummary()
    old = load_view_state(bv)
    regions: List[str] = []
    sections: List[str] = []
    tags: Marks = {}
    comments: Marks = {}
    types: Set[str] = set(old.types)
    try:
        with _undo_group(bv) as undo:
            try:
                kept = _clear_previous(bv, old, plans, options.merge, summary, cancelled)
                for index, plan in enumerate(plans):
                    if not index % 16:
                        _check_cancel(cancelled)
                        if progress is not None:
                            progress(f"Creating memory regions ({index}/{len(plans)})")
                    try:
                        if not _add_region(bv, plan, summary):
                            continue
                        summary.regions += 1
                        regions.append(plan.name)
                        if options.add_sections and _foreign_section_at(bv, plan.start):
                            summary.sections_kept += 1
                        elif options.add_sections:
                            semantics = (bn.SectionSemantics.ReadOnlyCodeSectionSemantics if plan.executable else
                                         bn.SectionSemantics.ReadWriteDataSectionSemantics)
                            bv.add_user_section(plan.section, plan.start, plan.length, semantics)
                            summary.sections += 1
                            sections.append(plan.section)
                        _tag(bv, plan.start, plan.tag, summary, tags)
                        _comment(bv, plan.start, [plan.comment], summary, comments)
                    except AnalysisCancelled:
                        raise
                    except Exception as exc:
                        _error(summary, f"could not create {plan.name}: {exc}")
                _check_cancel(cancelled)
                if len(recovery.entries) > MAX_ENTRY_COMMENTS:
                    summary.comments_skipped = len(recovery.entries) - MAX_ENTRY_COMMENTS
                    text = (f"only the first {MAX_ENTRY_COMMENTS} entries are commented; at least "
                            f"{summary.comments_skipped} more entries get no comment")
                    log("warn", text)
                    summary.notes.append(text)
                    summary.logged_notes.append(text)
                for count, entry in enumerate(recovery.entries[:MAX_ENTRY_COMMENTS]):
                    if count and not count % POLL_EDITS:
                        _check_cancel(cancelled)
                    if entry.entry_addr != entry.dst or not entry.applicable:
                        try:
                            _comment(bv, entry.entry_addr, [entry_comment_text(entry)], summary, comments)
                        except Exception as exc:
                            _error(summary, f"could not comment {entry.entry_addr:#x}: {exc}")
                if options.annotate:
                    _annotate(bv, annotations(recovery), summary, types, comments, cancelled)
                _check_cancel(cancelled)
            except AnalysisCancelled:
                summary.cancelled = True
                raise
            state = State(tuple(regions), tuple(sections), tuple(tags), tuple(comments), tuple(sorted(types)))
            final = merge_states(kept, state)
            dropped = merge_overflow(kept, state)
            if dropped:
                summary.state_items_dropped = dropped
                text = (f"the view's state keeps at most {MAX_ITEMS} items per list; at least {dropped} items are "
                        "not recorded (Remove Recovered RAM still finds the plugin's regions, sections, tags and "
                        "comments by their names)")
                log("warn", text)
                summary.notes.append(text)
                summary.logged_notes.append(text)
            try:
                bv.store_metadata(STATE_KEY, dump_state(final))
            except Exception as exc:
                _error(summary, f"could not store the view's state: {exc}")
    except AnalysisCancelled:
        summary.reverted = undo.reverted
        return summary
    try:
        bv.update_analysis()
    except Exception as exc:  # the regions exist; analysis picks them up on its next run
        log("debug", f"could not start analysis: {exc}")
    return summary


def _remove_tags(bv, addr: int) -> bool:
    """Remove the plugin's tags at ``addr``; ``True`` when there was one to remove."""
    try:
        had = any(str(getattr(getattr(tag, "type", None), "name", "")) == TAG_TYPE
                  for tag in (bv.get_tags_at(addr) or []))
    except Exception as exc:  # an API difference: count the address as before
        log("debug", f"could not list the tags at {addr:#x}: {exc}")
        had = True
    bv.remove_user_data_tags_of_type(addr, TAG_TYPE)
    return had


def remove(bv, *, progress: Progress = None, cancelled: Cancelled = None) -> RemoveSummary:
    """Remove this plugin's regions, sections, tags and comment lines in one undo group (names and types stay).

    The recorded state names what to remove; regions and sections are also
    found by their name prefix, tags by their type and comment lines by their
    prefix, so a lost or stale state still removes everything.
    """
    summary = RemoveSummary()
    state = load_view_state(bv)
    tags, comments = _own_marks(bv, state)
    try:
        with _undo_group(bv):
            names = [name for name, _s, _e in own_regions(bv)] + list(state.regions)
            for index, name in enumerate(dict.fromkeys(names)):
                if not index % POLL_EDITS:
                    _check_cancel(cancelled)
                if _attempt(summary, f"remove the region {name}", lambda name=name: _remove_region(bv, name, summary)):
                    summary.regions += 1
            for index, name in enumerate(_section_names(bv, state)):
                if not index % POLL_EDITS:
                    _check_cancel(cancelled)
                if _attempt(summary, f"remove the section {name}", lambda name=name: _remove_section(bv, name)):
                    summary.sections += 1
            for index, addr in enumerate(tags):
                if not index % POLL_EDITS:
                    _check_cancel(cancelled)
                if _attempt(summary, f"remove the tags at {addr:#x}", lambda addr=addr: _remove_tags(bv, addr)):
                    summary.tags += 1
            _check_cancel(cancelled)
            for index, addr in enumerate(comments):
                if index and not index % POLL_EDITS:
                    _check_cancel(cancelled)
                if _attempt(summary, f"clean the comment at {addr:#x}", lambda addr=addr: _strip_comment(bv, addr)):
                    summary.comments += 1
            _check_cancel(cancelled)  # a late cancel still reverts the undo group before it is committed
            try:
                bv.remove_metadata(STATE_KEY)
            except Exception as exc:  # the state is harmless once everything it lists is gone
                log("debug", f"could not remove the view's state: {exc}")
    except AnalysisCancelled:
        summary.cancelled = True
        return summary
    if progress is not None:
        progress("Removed")
    try:
        bv.update_analysis()
    except Exception as exc:
        log("debug", f"could not start analysis: {exc}")
    return summary
