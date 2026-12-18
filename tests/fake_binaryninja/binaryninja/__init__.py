"""Offline stand-in for the parts of the Binary Ninja Python API RAM Init Recovery uses (tests only).

Signatures follow the real API (``tests/test_api_conformance.py`` compares
them with Binary Ninja 6.0's Python sources when an installation is found),
so a wrong argument list fails here as it would in the product.  Module-level
lists record what the plugin did; ``_reset_all()`` clears the shared state
between tests.

The view models what the plugin reads and writes: segments with file-backed
and zero-filled parts, a memory map whose regions can be added and removed by
name (a newer region wins where regions overlap, as in the product; reads
resolve through it), sections, symbols, types parsed from the few declarations
the plugin uses, data variables, tag types and data tags, comments,
metadata, a parent (raw file) view, and undo groups (begin/commit/revert
restore snapshots).  As in the product, ``parse_type_string`` parses a single
type and refuses a named definition (``struct X { ... };``), which
``parse_types_from_string`` parses unless the view already defines that name.
A background task counts as running from
its construction until ``finish()`` (``RUNNING_TASKS``), as the product lists it
in the status bar.  Test hooks make a chosen call fail (``view.faults``).
"""

from __future__ import annotations

import enum
import itertools
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

FAKE = True

# --------------------------------------------------------------------------- enums (values as in enums.py)


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class MetadataStoreFlag(enum.IntFlag):
    MetadataStoreEphemeral = 0
    MetadataStorePersistent = 1
    MetadataStoreMarksAnalysisChanged = 2


# --------------------------------------------------------------------------- shared recorder state

LOG: List[tuple] = []  # (level, text, logger)
MESSAGES: List[tuple] = []  # (title, text, buttons, icon)
REPORTS: List[tuple] = []  # (view or None, title, contents, plaintext)
PROMPTS: List[tuple] = []  # (function name, args)
RUNNING_TASKS: List[Any] = []  # background tasks constructed and not finished
RESPONSES: Dict[str, List[Any]] = {}
STATE: Dict[str, Any] = {"ui": False}


def queue_response(function: str, value: Any) -> None:
    """Script the next answer of an interaction function (FIFO per function)."""
    RESPONSES.setdefault(function, []).append(value)


def _answer(function: str, args: tuple, default: Any = None) -> Any:
    PROMPTS.append((function, args))
    queue = RESPONSES.get(function)
    return queue.pop(0) if queue else default


def _reset_all() -> None:
    LOG.clear()
    MESSAGES.clear()
    REPORTS.clear()
    PROMPTS.clear()
    RESPONSES.clear()
    RUNNING_TASKS.clear()
    STATE["ui"] = False
    PluginCommand.reset()
    Settings.reset()
    BackgroundTaskThread.cancel_after = None


# --------------------------------------------------------------------------- logging


def _logger(level: str) -> Callable[..., None]:
    def write(text: Any, logger: str = "") -> None:
        LOG.append((level, str(text), logger))
    write.__name__ = f"log_{level}"
    return write


log_debug = _logger("debug")
log_info = _logger("info")
log_warn = _logger("warn")
log_error = _logger("error")
log_alert = _logger("alert")


# --------------------------------------------------------------------------- plugin commands


class PluginCommand:
    registered: List[Dict[str, Any]] = []

    @classmethod
    def reset(cls) -> None:
        cls.registered = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable, is_valid: Optional[Callable]) -> None:
        if not isinstance(name, str) or not isinstance(description, str) or not callable(action):
            raise TypeError("PluginCommand registration needs (str, str, callable[, callable])")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable")
        cls.registered.append({"kind": kind, "name": name, "description": description, "action": action,
                               "is_valid": is_valid})

    @classmethod
    def register(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable,
                             is_valid: Optional[Callable] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def register_for_range(cls, name: str, description: str, action: Callable,
                           is_valid: Optional[Callable] = None) -> None:
        cls._add("range", name, description, action, is_valid)

    @classmethod
    def find(cls, name: str) -> Dict[str, Any]:
        matches = [c for c in cls.registered if c["name"] == name]
        if len(matches) != 1:
            raise KeyError(f"{len(matches)} commands named {name!r}")
        return matches[0]


# --------------------------------------------------------------------------- settings


class Settings:
    """Dict-backed settings; values are stored per (key, resource id)."""

    _groups: Dict[str, str] = {}
    _schema: Dict[str, Dict[str, Any]] = {}
    _values: Dict[tuple, Any] = {}
    fail: bool = False  # test hook: every getter raises

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self.instance_id = instance_id

    @classmethod
    def reset(cls) -> None:
        cls._groups = {}
        cls._schema = {}
        cls._values = {}
        cls.fail = False

    def register_group(self, group: str, title: str) -> bool:
        self._groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        props = json.loads(properties)
        group = key.split(".", 1)[0]
        if group not in self._groups or "." not in key:
            return False
        for required in ("title", "type", "description"):
            if required not in props:
                raise ValueError(f"setting {key} lacks {required!r}")
        if props["type"] not in ("array", "boolean", "number", "string", "object"):
            raise ValueError(f"setting {key} has an invalid type")
        self._schema[key] = props
        return True

    def contains(self, key: str) -> bool:
        return key in self._schema

    def keys(self) -> List[str]:
        return sorted(self._schema)

    @staticmethod
    def _resource_id(resource: Any) -> Any:
        return None if resource is None else id(resource)

    def _get(self, key: str, resource: Any, expected: str) -> Any:
        if type(self).fail:
            raise RuntimeError("settings unavailable")
        props = self._schema[key]
        if props["type"] != expected:
            raise TypeError(f"{key} is a {props['type']} setting, not {expected}")
        for scope in (self._resource_id(resource), None):
            if (key, scope) in self._values:
                return self._values[(key, scope)]
        return props.get("default")

    def _set(self, key: str, value: Any, resource: Any, expected: str) -> bool:
        if self._schema.get(key, {}).get("type") != expected:
            raise TypeError(f"{key} is not a {expected} setting")
        self._values[(key, self._resource_id(resource))] = value
        return True

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, resource, "boolean"))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key, resource, "number"))

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value), resource, "boolean")

    def set_integer(self, key: str, value: int, resource: Any = None,
                    scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, int(value), resource, "number")


# --------------------------------------------------------------------------- background tasks


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self.progress_history: List[str] = []
        self.progress = initial_progress_text
        self.can_cancel = can_cancel
        self.cancelled = False
        self.finished = False
        RUNNING_TASKS.append(self)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "progress" and "progress_history" in self.__dict__:
            self.__dict__["progress_history"].append(value)
        object.__setattr__(self, name, value)

    def finish(self) -> None:
        self.finished = True
        if self in RUNNING_TASKS:
            RUNNING_TASKS.remove(self)

    def cancel(self) -> None:
        self.cancelled = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests can inspect the outcome right away."""

    #: Test hook: report cancelled once this many progress updates were made.
    cancel_after: Optional[int] = None

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        super().__init__(initial_progress_text, can_cancel)
        self.started = False

    def __getattribute__(self, name: str) -> Any:
        if name == "cancelled":
            limit = type(self).cancel_after
            if limit is not None and len(object.__getattribute__(self, "progress_history")) > limit:
                return True
        return object.__getattribute__(self, name)

    def run(self) -> None:
        pass

    def start(self) -> None:
        if self.started:
            raise RuntimeError("Can not call run more than once per thread")
        self.started = True
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        return None


# --------------------------------------------------------------------------- interaction


def core_ui_enabled() -> bool:
    return bool(STATE["ui"])


def show_message_box(title: str, text: str, buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
                     icon: MessageBoxIcon = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    MESSAGES.append((title, text, buttons, icon))
    ok = buttons == MessageBoxButtonSet.OKButtonSet
    default = MessageBoxButtonResult.OKButton if ok else MessageBoxButtonResult.YesButton
    return _answer("show_message_box", (title, text), default)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((None, title, contents, plaintext))


# --------------------------------------------------------------------------- core objects


class Architecture:
    def __init__(self, name: str = "thumb2", address_size: int = 4,
                 endianness: Endianness = Endianness.LittleEndian) -> None:
        self.name = name
        self.address_size = address_size
        self.endianness = endianness

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


class Platform:
    def __init__(self, name: str, arch: Optional[Architecture] = None) -> None:
        self.name = name
        self.arch = arch

    def __repr__(self) -> str:
        return f"<platform: {self.name}>"


_SESSIONS = itertools.count(1)


class FileMetadata:
    def __init__(self, filename: str = "") -> None:
        self.filename = filename
        self._session_id = next(_SESSIONS)

    @property
    def session_id(self) -> int:
        return self._session_id


class QualifiedName:
    """Just enough of ``types.QualifiedName``: hashable, compares equal to its string form."""

    def __init__(self, name: Any = None) -> None:
        self.name = [] if name is None else [str(name)]

    def __str__(self) -> str:
        return "::".join(self.name)

    def __hash__(self) -> int:
        return hash(str(self))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (QualifiedName, str)):
            return str(self) == str(other)
        return NotImplemented


@dataclass
class BasicTypeParserResult:
    """What ``parse_types_from_string`` returns: the types, variables and functions it parsed, by name."""

    types: Dict[Any, Any]
    variables: Dict[Any, Any]
    functions: Dict[Any, Any]


@dataclass
class StructureMember:
    """One member of a structure type, as ``types.StructureMember``: its type, name and byte offset."""

    type: "Type"
    name: str
    offset: int


class Type:
    """A parsed type: ``kind`` is struct, array, named or primitive; ``width`` is its size in bytes.

    A struct lists its ``members`` (:class:`StructureMember`), as ``StructureType.members`` does.
    """

    def __init__(self, kind: str, width: int, text: str, members: Sequence[StructureMember] = ()) -> None:
        self.kind = kind
        self.width = width
        self.text = text
        self.members = list(members)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f"<type: {self.text}>"

    def __len__(self) -> int:
        return self.width


_PRIMITIVES = {"uint8_t": 1, "int8_t": 1, "char": 1, "uint16_t": 2, "int16_t": 2, "uint32_t": 4, "int32_t": 4,
               "uint64_t": 8, "int64_t": 8}


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None, binding: Optional[SymbolBinding] = None, namespace: Any = None,
                 ordinal: int = 0, auto: bool = False) -> None:
        self.type = SymbolType(sym_type)
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name if full_name is not None else short_name
        self.raw_name = raw_name if raw_name is not None else self.full_name
        self.binding = binding if binding is not None else SymbolBinding.NoBinding
        self.namespace = namespace
        self.ordinal = ordinal
        self.auto = auto

    @property
    def name(self) -> str:
        return self.full_name

    def __repr__(self) -> str:
        return f"<{self.type.name}: {self.name!r} @ {self.address:#x}{' (auto)' if self.auto else ''}>"


class Symbol(CoreSymbol):
    def __init__(self, sym_type, addr, short_name, full_name=None, raw_name=None, binding=None, namespace=None,
                 ordinal=0):
        if not isinstance(short_name, str):
            raise TypeError("symbol names are strings")
        super().__init__(sym_type, addr, short_name, full_name, raw_name, binding, namespace, ordinal, auto=False)


class Segment:
    def __init__(self, start: int, length: int, flags: int, data_length: int) -> None:
        self._start = start
        self._length = length
        self._flags = int(flags)
        self._data_length = data_length

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def length(self) -> int:
        return self._length

    @property
    def data_length(self) -> int:
        return self._data_length

    @property
    def executable(self) -> bool:
        return bool(self._flags & SegmentFlag.SegmentExecutable)

    @property
    def writable(self) -> bool:
        return bool(self._flags & SegmentFlag.SegmentWritable)

    @property
    def readable(self) -> bool:
        return bool(self._flags & SegmentFlag.SegmentReadable)

    def __repr__(self) -> str:
        return f"<segment: {self.start:#x}-{self.end:#x}>"


class Section:
    def __init__(self, name: str, start: int, length: int, semantics: SectionSemantics) -> None:
        self._name = name
        self._start = start
        self._length = length
        self._semantics = semantics

    @property
    def name(self) -> str:
        return self._name

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def length(self) -> int:
        return self._length

    @property
    def semantics(self) -> SectionSemantics:
        return self._semantics


class TagType:
    def __init__(self, name: str, icon: str) -> None:
        self.name = name
        self.icon = icon


class Tag:
    def __init__(self, tag_type: TagType, data: str) -> None:
        self.type = tag_type
        self.data = data


class DataVariable:
    def __init__(self, view: "BinaryView", address: int, type: Type, auto_discovered: bool) -> None:
        self.view = view
        self.address = address
        self.type = type
        self.auto_discovered = auto_discovered


@dataclass(frozen=True)
class MemoryRegionInfo:
    name: str
    display_name: str
    start: int
    length: int
    flags: SegmentFlag
    enabled: bool
    rebaseable: bool
    fill: int
    has_target: bool
    absolute_address_mode: bool
    local: bool

    @property
    def end(self) -> int:
        return self.start + self.length


class _Region:
    """A memory map region: file-backed ``data`` (zero ``fill`` past it, up to ``length``) or unbacked fill."""

    def __init__(self, name: str, start: int, length: int, data: Optional[bytes], flags: int, fill: int,
                 origin: bool) -> None:
        self.name = name
        self.start = start
        self.length = length
        self.data = data
        self.flags = int(flags)
        self.fill = fill & 0xFF
        self.origin = origin

    @property
    def end(self) -> int:
        return self.start + self.length

    def info(self) -> MemoryRegionInfo:
        return MemoryRegionInfo(self.name, self.name, self.start, self.length, SegmentFlag(self.flags), True, True,
                                self.fill, self.data is not None, self.origin, False)


class MemoryMap:
    """The proxy ``bv.memory_map`` returns: regions by name; later regions take precedence where they overlap."""

    def __init__(self, handle: "BinaryView") -> None:
        self.handle = handle

    @property
    def regions(self) -> List[MemoryRegionInfo]:
        self.handle._fault("regions")
        return [region.info() for region in self.handle._regions]

    def get_region(self, name: str) -> Optional[MemoryRegionInfo]:
        for region in self.handle._regions:
            if region.name == name:
                return region.info()
        return None

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.get_region(name) is not None

    @property
    def is_activated(self) -> bool:
        return self.handle._activated

    def add_memory_region(self, name: str, start: int, source: Optional[Union[bytes, bytearray]] = None,
                          flags: SegmentFlag = 0, fill: int = 0, length: Optional[int] = None) -> bool:
        view = self.handle
        if view._fault("add_memory_region") is False:
            return False
        if source is None:
            if length is None:
                raise ValueError("Must specify `length` when `source` is None for unbacked memory region")
            data = None
            size = length
        elif isinstance(source, (bytes, bytearray)):
            data = bytes(source)
            size = len(data)
        else:
            raise NotImplementedError(f"Unsupported memory region source type: {type(source)}")
        if not name or size <= 0 or start < 0 or start + size > 1 << 64 or self.get_region(name) is not None:
            return False
        view._regions.append(_Region(name, start, size, data, flags, fill, False))
        return True

    def remove_memory_region(self, name: str) -> bool:
        view = self.handle
        if view._fault("remove_memory_region") is False:
            return False
        for index, region in enumerate(view._regions):
            if region.name == name and not region.origin:
                del view._regions[index]
                return True
        return False


_UNDO_IDS = itertools.count(1)


class BinaryView:
    """A mapped view built from ``(start, data, flags[, length])`` segments.

    ``length`` beyond ``len(data)`` is a zero-filled tail (``.bss``).  Every
    segment becomes an origin region of the memory map.
    """

    def __init__(self, segments: Sequence[tuple] = (), *, arch: Optional[Architecture] = None,
                 platform: Optional[Platform] = None, address_size: Optional[int] = None,
                 endianness: Optional[Endianness] = None, entry_point: Optional[int] = None,
                 filename: str = "firmware.bin", activated: bool = True,
                 parent: Optional["BinaryView"] = None) -> None:
        self.file = FileMetadata(filename)
        self._parent = parent
        self._arch = arch if arch is not None else Architecture()
        self._platform = platform if platform is not None else Platform(self._arch.name, self._arch)
        self._address_size = address_size
        self._endianness = endianness
        self._activated = activated
        self._regions: List[_Region] = []
        for spec in segments:
            start, data, flags = spec[0], bytes(spec[1]), spec[2]
            length = spec[3] if len(spec) > 3 and spec[3] is not None else len(data)
            self._regions.append(_Region(f"origin<Mapped>@{start:#x}", start, length, data, flags, 0, True))
        self._entry = entry_point if entry_point is not None else (self._regions[0].start if self._regions else 0)
        self._symbols: Dict[int, CoreSymbol] = {}
        self._sections: Dict[str, Section] = {}
        self._types: Dict[str, Type] = {}
        self._data_vars: Dict[int, DataVariable] = {}
        self._tag_types: Dict[str, TagType] = {}
        self._tags: Dict[int, List[Tag]] = {}
        self._comments: Dict[int, str] = {}
        self._metadata: Dict[str, Any] = {}
        self._session: Dict[str, Any] = {}
        self._undo: Dict[str, tuple] = {}
        self.undo_log: List[Tuple[str, str]] = []
        self.analysis_updates = 0
        self.reads: List[Tuple[int, int]] = []
        #: Test hooks: ``{method name: False}`` makes it return False, ``{name: exception}`` makes it raise.
        self.faults: Dict[str, Any] = {}

    def _fault(self, name: str) -> Any:
        if name not in self.faults:
            return None
        value = self.faults[name]
        if isinstance(value, BaseException):
            raise value
        return value

    # ------------------------------------------------------------------ facts

    @property
    def arch(self) -> Optional[Architecture]:
        return self._arch

    @property
    def platform(self) -> Optional[Platform]:
        return self._platform

    @property
    def address_size(self) -> int:
        if self._address_size is not None:
            return self._address_size
        return self._arch.address_size if self._arch is not None else 8

    @property
    def endianness(self) -> Endianness:
        if self._endianness is not None:
            return self._endianness
        return self._arch.endianness if self._arch is not None else Endianness.LittleEndian

    @property
    def entry_point(self) -> int:
        return self._entry

    @property
    def start(self) -> int:
        return min((r.start for r in self._regions), default=0)

    @property
    def end(self) -> int:
        return max((r.end for r in self._regions), default=0)

    @property
    def session_data(self) -> Dict[str, Any]:
        return self._session

    @property
    def parent_view(self) -> Optional["BinaryView"]:
        """The view holding the raw file data (``None`` for a raw view)."""
        self._fault("parent_view")
        return self._parent

    @property
    def memory_map(self) -> MemoryMap:
        return MemoryMap(self)

    @property
    def segments(self) -> List[Segment]:
        """One segment per memory map region (regions the plugin adds appear too, as in a database)."""
        self._fault("segments")
        return [Segment(region.start, region.length, region.flags,
                        min(len(region.data), region.length) if region.data is not None else 0)
                for region in self._regions]

    @property
    def sections(self) -> Dict[str, Section]:
        self._fault("sections")
        return dict(self._sections)

    # ------------------------------------------------------------------ bytes

    def read(self, addr: int, length: int) -> bytes:
        """The bytes at ``addr`` up to the first unmapped one (the newest region wins where regions overlap)."""
        self._fault("read")
        self.reads.append((addr, length))
        if length <= 0:
            return b""
        end = addr + length
        out = bytearray(length)
        covered: List[Tuple[int, int]] = []
        for region in self._regions:
            lo, hi = max(addr, region.start), min(end, region.end)
            if lo >= hi:
                continue
            if region.data is None:
                out[lo - addr:hi - addr] = bytes([region.fill]) * (hi - lo)
            else:
                chunk = region.data[lo - region.start:hi - region.start]
                chunk += bytes(hi - lo - len(chunk))
                out[lo - addr:hi - addr] = chunk
            covered.append((lo, hi))
        reach = addr
        for lo, hi in sorted(covered):
            if lo > reach:
                break
            reach = max(reach, hi)
        return bytes(out[:reach - addr])

    # ------------------------------------------------------------------ symbols

    def add_symbol(self, name: str, addr: int, sym_type: SymbolType = SymbolType.FunctionSymbol,
                   auto: bool = True) -> CoreSymbol:
        """Test helper: a symbol as a loader or analysis would define it."""
        symbol = CoreSymbol(sym_type, addr, name, auto=auto)
        self._symbols[addr] = symbol
        return symbol

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[CoreSymbol]:
        self._fault("get_symbol_at")
        return self._symbols.get(addr)

    def get_symbols_by_name(self, name: str, namespace: Any = None,
                            ordered_filter: Optional[List[SymbolType]] = None) -> List[CoreSymbol]:
        self._fault("get_symbols_by_name")
        return [s for _a, s in sorted(self._symbols.items()) if name in (s.name, s.raw_name)]

    def define_user_symbol(self, sym: CoreSymbol) -> None:
        self._fault("define_user_symbol")
        if not isinstance(sym, CoreSymbol):
            raise TypeError("define_user_symbol takes a Symbol")
        self._symbols[sym.address] = sym

    # ------------------------------------------------------------------ sections

    def add_user_section(self, name: str, start: int, length: int,
                         semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics, type: str = "",
                         align: int = 1, entry_size: int = 1, linked_section: str = "", info_section: str = "",
                         info_data: int = 0) -> None:
        self._fault("add_user_section")
        self._sections[name] = Section(name, start, length, SectionSemantics(semantics))

    def remove_user_section(self, name: str) -> None:
        self._fault("remove_user_section")
        self._sections.pop(name, None)

    def get_section_by_name(self, name: str) -> Optional[Section]:
        return self._sections.get(name)

    def get_sections_at(self, addr: int) -> List[Section]:
        self._fault("get_sections_at")
        return [s for s in self._sections.values() if s.start <= addr < s.end]

    def add_auto_section(self, name: str, start: int, length: int,
                         semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> None:
        """Test helper: a section a loader (the ELF view) created."""
        self._sections[name] = Section(name, start, length, SectionSemantics(semantics))

    # ------------------------------------------------------------------ types and data variables

    @staticmethod
    def _struct(name: str, body: str) -> Type:
        members = []
        width = 0
        for field in filter(None, (f.strip() for f in body.split(";"))):
            parts = field.split()
            if len(parts) != 2 or parts[0] not in _PRIMITIVES:
                raise SyntaxError(f"cannot parse member {field!r}")
            members.append(StructureMember(Type("primitive", _PRIMITIVES[parts[0]], parts[0]), parts[1], width))
            width += _PRIMITIVES[parts[0]]
        return Type("struct", width, f"struct {name}" if name else "struct", members)

    def parse_types_from_string(self, text: str, options: Optional[List[str]] = None,
                                include_dirs: Optional[List[str]] = None,
                                import_dependencies: bool = True) -> BasicTypeParserResult:
        """Named struct definitions (``struct X { ... };``, one or more); anything else is a SyntaxError.

        As in the product, which passes the core an empty list of names it may
        redefine, a definition of a name the view already defines is refused.
        """
        self._fault("parse_types_from_string")
        if not isinstance(text, str):
            raise ValueError("Source must be a string")
        types: Dict[Any, Any] = {}
        rest = text.strip()
        while rest:
            found = re.match(r"struct\s+(\w+)\s*\{([^{}]*)\}\s*;", rest, re.S)
            if found is None:
                raise SyntaxError("cannot parse " + repr(rest[:40]))
            if found.group(1) in self._types:
                raise SyntaxError(f"redefinition of '{found.group(1)}'")
            types[QualifiedName(found.group(1))] = self._struct(found.group(1), found.group(2))
            rest = rest[found.end():].strip()
        return BasicTypeParserResult(types, {}, {})

    def parse_type_string(self, text: str, import_dependencies: bool = True) -> Tuple[Type, QualifiedName]:
        """A single type, as in the product: a named definition is refused (``parse_types_from_string`` takes it)."""
        self._fault("parse_type_string")
        source = text.strip()
        if re.match(r"struct\s+\w+\s*\{", source) or source.endswith(";"):
            raise SyntaxError("parse_type_string parses one type, not the definition " + repr(source[:40]))
        anonymous = re.fullmatch(r"struct\s*\{(.*)\}", source, re.S)
        if anonymous:
            return self._struct("", anonymous.group(1)), QualifiedName()
        array = re.fullmatch(r"(?:struct\s+)?(\w+)\s*\[(\d+)\]", source)
        if array:
            base = self._named(array.group(1))
            count = int(array.group(2))
            return Type("array", base.width * count, f"{base.text}[{count}]"), QualifiedName()
        return self._named(source.replace("struct ", "").strip()), QualifiedName()

    def _named(self, name: str) -> Type:
        if name in _PRIMITIVES:
            return Type("primitive", _PRIMITIVES[name], name)
        if name in self._types:
            return Type("named", self._types[name].width, self._types[name].text)
        raise SyntaxError(f"unknown type {name!r}")

    def define_user_type(self, name: Any, type_obj: Any) -> None:
        self._fault("define_user_type")
        if not isinstance(type_obj, Type):
            raise TypeError("define_user_type takes a Type")
        self._types[str(name)] = type_obj

    def get_type_by_name(self, name: Any) -> Optional[Type]:
        return self._types.get(str(name))

    def define_user_data_var(self, addr: int, var_type: Any, name: Any = None) -> Optional[DataVariable]:
        self._fault("define_user_data_var")
        type_obj = self.parse_type_string(var_type)[0] if isinstance(var_type, str) else var_type
        if not isinstance(type_obj, Type):
            raise TypeError("a data variable needs a type")
        var = DataVariable(self, addr, type_obj, False)
        self._data_vars[addr] = var
        return var

    def define_auto_data_var(self, addr: int, text: str) -> None:
        """Test helper: a data variable analysis created."""
        self._data_vars[addr] = DataVariable(self, addr, self.parse_type_string(text)[0], True)

    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        return self._data_vars.get(addr)

    # ------------------------------------------------------------------ tags and comments

    def get_tag_type(self, name: str) -> Optional[TagType]:
        return self._tag_types.get(name)

    def create_tag_type(self, name: str, icon: str) -> TagType:
        self._fault("create_tag_type")
        tag_type = TagType(name, icon)
        self._tag_types[name] = tag_type
        return tag_type

    def add_tag(self, addr: int, tag_type_name: str, data: str, user: bool = True) -> None:
        self._fault("add_tag")
        tag_type = self.get_tag_type(tag_type_name)
        if tag_type is None:
            return
        self._tags.setdefault(addr, []).append(Tag(tag_type, data))

    def remove_user_data_tags_of_type(self, addr: int, tag_type: str) -> None:
        self._fault("remove_user_data_tags_of_type")
        kept = [tag for tag in self._tags.get(addr, []) if tag.type.name != tag_type]
        if kept:
            self._tags[addr] = kept
        else:
            self._tags.pop(addr, None)

    def data_tags(self, addr: int) -> List[Tag]:
        """Test helper: the data tags at ``addr``."""
        return list(self._tags.get(addr, []))

    def get_tags_at(self, addr: int, auto: Optional[bool] = None) -> List[Tag]:
        """The data tags at ``addr``."""
        self._fault("get_tags_at")
        return list(self._tags.get(addr, []))

    def get_tags(self, auto: Optional[bool] = None) -> List[Tuple[int, Tag]]:
        """Every data tag of the view as ``(address, tag)``."""
        self._fault("get_tags")
        return [(addr, tag) for addr, tags in sorted(self._tags.items()) for tag in tags]

    def get_comment_at(self, addr: int) -> str:
        return self._comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self._fault("set_comment_at")
        if comment:
            self._comments[addr] = comment
        else:
            self._comments.pop(addr, None)

    @property
    def address_comments(self) -> Dict[int, str]:
        self._fault("address_comments")
        return dict(self._comments)

    # ------------------------------------------------------------------ undo

    def _snapshot(self) -> tuple:
        return (list(self._regions), dict(self._symbols), dict(self._sections), dict(self._types),
                dict(self._data_vars), dict(self._tag_types), {a: list(t) for a, t in self._tags.items()},
                dict(self._comments))

    def begin_undo_actions(self, anonymous_allowed: bool = True) -> str:
        state = f"undo-{next(_UNDO_IDS)}"
        self._undo[state] = self._snapshot()
        self.undo_log.append(("begin", state))
        return state

    def commit_undo_actions(self, id: Optional[str] = None) -> None:
        self._undo.pop(id, None)
        self.undo_log.append(("commit", str(id)))

    def revert_undo_actions(self, id: Optional[str] = None) -> None:
        snapshot = self._undo.pop(id, None)
        if snapshot is not None:
            (self._regions, self._symbols, self._sections, self._types, self._data_vars, self._tag_types,
             self._tags, self._comments) = snapshot
        self.undo_log.append(("revert", str(id)))

    # ------------------------------------------------------------------ analysis, metadata, reports

    def update_analysis(self) -> None:
        self.analysis_updates += 1

    def store_metadata(self, key: str, md: Any,
                       flags: MetadataStoreFlag = MetadataStoreFlag.MetadataStorePersistent |
                       MetadataStoreFlag.MetadataStoreMarksAnalysisChanged,
                       isAuto: Optional[bool] = None) -> None:
        self._fault("store_metadata")
        if not isinstance(md, (str, int, float, bool, bytes, list, dict, type(None))):
            raise TypeError("metadata holds plain values")
        self._metadata[key] = md

    def query_metadata(self, key: str) -> Any:
        if key not in self._metadata:
            raise KeyError(key)
        return self._metadata[key]

    def remove_metadata(self, key: str) -> None:
        self._metadata.pop(key, None)

    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        REPORTS.append((self, title, contents, plaintext))
