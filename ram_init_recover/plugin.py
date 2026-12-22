"""Plugin registration (commands, settings) and the command implementations.

Every command that reads the view runs as a cancellable background task, and
only one task runs per view at a time.  The analysis finishes before any edit;
the edits of one command are one undo step.
"""

from __future__ import annotations

import functools
import json
import threading
import traceback
from dataclasses import dataclass, replace
from typing import Callable, Optional, Sequence, Set, Tuple

import binaryninja as bn

from . import bn_adapter as adapter
from .core.errors import AnalysisCancelled
from .core.model import MAX_REGION_LIMIT, AnalysisOptions, Recovery
from .core.recover import analyze, annotations, decode_selection, plan, scan_startup_at
from .core.report import markdown, plaintext

__all__ = ["COMMANDS", "MENU", "SETTINGS", "SETTINGS_GROUP", "Options", "RecoverTask", "RemoveTask",
           "SelectionTask", "StartupTask", "register"]

MENU = "RAM Init Recovery"
SETTINGS_GROUP = "ram_init_recover"
MAX_REGION_MIB = MAX_REGION_LIMIT >> 20
#: Warnings of one analysis written to the log at most (the report lists more).
MAX_LOGGED_WARNINGS = 50

_REGISTERED = False
_RUNNING: Set[object] = set()
_RUNNING_LOCK = threading.Lock()

SETTINGS: Tuple[Tuple[str, dict], ...] = (
    ("addSections", {
        "title": "Add sections",
        "type": "boolean",
        "default": True,
        "description": ("Add a section over each recovered RAM region (read-write data; code semantics for "
                        "regions made executable), unless a section of the view already covers it."),
    }),
    ("annotate", {
        "title": "Name and type tables and handlers",
        "type": "boolean",
        "default": True,
        "description": ("Name the init table and the init routines recognized from their code (only where no name "
                        "other than an analysis default exists), and type the table entries."),
    }),
    ("executableCopies", {
        "title": "Make copied regions executable",
        "type": "boolean",
        "default": False,
        "description": ("Mark the regions of copied and decompressed entries executable, for code the startup copies "
                        "into RAM (zero-filled regions stay data)."),
    }),
    ("maxRegionMiB", {
        "title": "Largest region (MiB)",
        "type": "number",
        "default": 64,
        "minValue": 1,
        "maxValue": MAX_REGION_MIB,
        "description": "Entries larger than this are reported and not applied (decoding stops at this size too).",
    }),
    ("showReport", {
        "title": "Show report",
        "type": "boolean",
        "default": True,
        "description": "Show a Markdown report after Recover RAM Init.",
        "ignore": ["SettingsProjectScope", "SettingsResourceScope"],
    }),
)
_DEFAULTS = {name: props["default"] for name, props in SETTINGS}


def _key(name: str) -> str:
    return f"{SETTINGS_GROUP}.{name}"


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, MENU)
    for name, props in SETTINGS:
        if settings.register_setting(_key(name), json.dumps(props)) is False and not settings.contains(_key(name)):
            adapter.log("warn", f"setting {_key(name)} could not be registered; its default is used")


@dataclass(frozen=True)
class Options:
    add_sections: bool = True
    annotate: bool = True
    executable_copies: bool = False
    max_region_mib: int = 64
    show_report: bool = True

    @classmethod
    def from_settings(cls, bv=None) -> "Options":
        settings = bn.Settings()

        def read(name: str, getter: str):
            try:
                if not settings.contains(_key(name)):
                    return _DEFAULTS[name]
                return getattr(settings, getter)(_key(name), bv)
            except Exception:  # API differences: fall back to the default
                return _DEFAULTS[name]

        try:
            mib = max(1, min(MAX_REGION_MIB, int(read("maxRegionMiB", "get_integer"))))
        except (TypeError, ValueError, OverflowError):
            mib = int(_DEFAULTS["maxRegionMiB"])
        return cls(add_sections=bool(read("addSections", "get_bool")), annotate=bool(read("annotate", "get_bool")),
                   executable_copies=bool(read("executableCopies", "get_bool")), max_region_mib=mib,
                   show_report=bool(read("showReport", "get_bool")))

    def analysis(self) -> AnalysisOptions:
        return AnalysisOptions(max_region=self.max_region_mib << 20, executable_copies=self.executable_copies)


def _file_name(bv) -> str:
    raw = str(getattr(getattr(bv, "file", None), "filename", "") or "view")
    return raw.replace("\\", "/").rsplit("/", 1)[-1] or "view"


def _title(bv, what: str = "") -> str:
    return f"{MENU}: {_file_name(bv)}{what}"


def _notify(text: str, *, level: str = "info") -> None:
    adapter.log(level, text)
    if adapter.ui_enabled():
        adapter.show_message(MENU, text, error=level == "error", warning=level == "warn")


# --------------------------------------------------------------------------- tasks


def _view_key(bv) -> object:
    session = getattr(getattr(bv, "file", None), "session_id", None)
    return ("session", session) if isinstance(session, int) else ("object", id(bv))


def _release(task: "_Task") -> None:
    """End a task that never ran, so Binary Ninja does not list it as running in the status bar."""
    try:
        task.finish()
    except Exception as exc:  # finishing is best effort; the task did nothing
        adapter.log("debug", f"could not finish an unused task: {exc}")


def _launch(bv, task: "_Task") -> Optional["_Task"]:
    """Start ``task`` unless a task of this plugin already runs on the view (the task is then finished unused).

    Building a ``BackgroundTaskThread`` already registers it with Binary
    Ninja, so a task that is not started is finished here.
    """
    key = _view_key(bv)
    with _RUNNING_LOCK:
        busy = key in _RUNNING
        if not busy:
            _RUNNING.add(key)
    if busy:
        _release(task)
        _notify(f"{MENU} is already running on {_file_name(bv)}. Wait for it to finish (or cancel it in the status "
                "bar) and try again.", level="warn")
        return None
    task.guard = key
    try:
        task.start()
    except Exception:
        with _RUNNING_LOCK:
            _RUNNING.discard(key)
        _release(task)
        raise
    return task


class _Task(bn.BackgroundTaskThread):
    """A cancellable background task that reports failures and releases the per-view guard."""

    def __init__(self, bv, label: str, options: Optional[Options] = None) -> None:
        super().__init__(f"{MENU}: {label}", True)
        self.bv = bv
        self.options = options or Options.from_settings(bv)
        self.guard: Optional[object] = None
        self.completed = False
        self.recovery: Optional[Recovery] = None
        self.summary: Optional[adapter.ApplySummary] = None

    def _progress(self, text: str) -> None:
        self.progress = f"{MENU}: {text}"

    def _cancelled(self) -> bool:
        return bool(self.cancelled)

    def run(self) -> None:
        try:
            self._run()
        except AnalysisCancelled:
            adapter.log("warn", f"cancelled; {_file_name(self.bv)} was not changed")
        except Exception:
            adapter.log("error", f"{type(self).__name__} failed:\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, "The command failed; the details are in the log.", error=True)
        finally:
            if self.guard is not None:
                with _RUNNING_LOCK:
                    _RUNNING.discard(self.guard)

    def _run(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _inputs(self) -> Optional[adapter.ViewInputs]:
        problem = adapter.view_problem(self.bv)
        if problem is not None:
            _notify(problem, level="warn")
            return None
        return adapter.view_inputs(self.bv, progress=self._progress, cancelled=self._cancelled)

    @staticmethod
    def _with_view_notes(recovery: Recovery, inputs: adapter.ViewInputs) -> Recovery:
        """``recovery`` with the notes of what could not be read from the view first among its warnings."""
        if not inputs.notes:
            return recovery
        return replace(recovery, warnings=tuple(dict.fromkeys(tuple(inputs.notes) + recovery.warnings)))

    def _apply(self, recovery: Recovery, merge: bool) -> Sequence[Tuple[str, str]]:
        """Write ``recovery`` to the view; the rows of what changed (empty when nothing was found)."""
        plans = plan(recovery, executable_copies=self.options.executable_copies)
        if merge and not plans and not (self.options.annotate and annotations(recovery)):
            return ()  # a manual command that found nothing to write leaves the earlier regions alone
        self._progress("Creating memory regions")
        summary = self.summary = adapter.apply(
            self.bv, plans, recovery,
            adapter.ApplyOptions(add_sections=self.options.add_sections, annotate=self.options.annotate,
                                 merge=merge),
            progress=self._progress, cancelled=self._cancelled)
        if summary.cancelled:
            raise AnalysisCancelled("cancelled")
        for note in summary.unlogged_notes():  # a degraded result (an untyped table) must not hide at info level
            adapter.log("warn", note)
        return summary.rows()

    def _finish(self, recovery: Recovery, title: str, applied: Sequence[Tuple[str, str]], report: bool) -> None:
        name = _file_name(self.bv)
        adapter.log("info", f"{name}: {len(recovery.tables)} init tables, {len(recovery.entries)} entries, "
                            f"{len(recovery.applicable)} applicable" +
                    (f"; {self.summary.regions} memory regions created" if self.summary is not None else ""))
        for warning in recovery.warnings[:MAX_LOGGED_WARNINGS]:
            adapter.log("warn", warning)
        if len(recovery.warnings) > MAX_LOGGED_WARNINGS:
            adapter.log("warn", f"at least {len(recovery.warnings) - MAX_LOGGED_WARNINGS} more warnings are not "
                                "logged; see the report")
        if report:
            adapter.show_report(self.bv, title, markdown(recovery, title, applied),
                                plaintext(recovery, title, applied))
        self.completed = True


class RecoverTask(_Task):
    """``apply``: find, decode and write the startup RAM; ``report``: only show what would be written."""

    MODES = ("apply", "report")

    def __init__(self, bv, mode: str = "apply", options: Optional[Options] = None) -> None:
        if mode not in self.MODES:
            raise ValueError(f"unknown mode {mode!r}")
        super().__init__(bv, "recovering RAM init" if mode == "apply" else "reading RAM init", options)
        self.mode = mode

    def _run(self) -> None:
        inputs = self._inputs()
        if inputs is None:
            return
        recovery = self.recovery = analyze(inputs.image, symbols=inputs.symbols, name_at=inputs.name_at,
                                           entries=inputs.entries, default_thumb=inputs.default_thumb,
                                           options=self.options.analysis(), progress=self._progress,
                                           should_cancel=self._cancelled)
        recovery = self.recovery = self._with_view_notes(recovery, inputs)
        applied: Sequence[Tuple[str, str]] = ()
        if self.mode == "apply" and recovery.tables:
            applied = self._apply(recovery, merge=False)
        report = self.mode == "report" or self.options.show_report
        if not recovery.tables and not report:
            _notify(f"No startup RAM initialization was found in {_file_name(self.bv)}; nothing was changed.")
        self._finish(recovery, _title(self.bv), applied, report)


class SelectionTask(_Task):
    """Decode the selected bytes as an armlink or IAR init table and apply what decodes."""

    def __init__(self, bv, start: int, length: int, options: Optional[Options] = None) -> None:
        super().__init__(bv, "decoding the selection", options)
        self.start_address = start
        self.length = length

    def _run(self) -> None:
        inputs = self._inputs()
        if inputs is None:
            return
        recovery = self.recovery = decode_selection(inputs.image, self.start_address, self.length,
                                                    name_at=inputs.name_at, default_thumb=inputs.default_thumb,
                                                    options=self.options.analysis(), progress=self._progress,
                                                    should_cancel=self._cancelled)
        recovery = self.recovery = self._with_view_notes(recovery, inputs)
        applied = self._apply(recovery, merge=True) if recovery.tables else ()
        end = self.start_address + self.length
        self._finish(recovery, _title(self.bv, f" selection {self.start_address:#x} to {end:#x}"), applied, True)


class StartupTask(_Task):
    """Read the routine at an address as the startup code: its table anchors and GNU copy loops."""

    def __init__(self, bv, address: int, options: Optional[Options] = None) -> None:
        super().__init__(bv, "reading the startup code", options)
        self.address = address

    def _run(self) -> None:
        inputs = self._inputs()
        if inputs is None:
            return
        recovery = self.recovery = scan_startup_at(inputs.image, self.address, name_at=inputs.name_at,
                                                   default_thumb=inputs.default_thumb,
                                                   options=self.options.analysis(), progress=self._progress,
                                                   should_cancel=self._cancelled)
        recovery = self.recovery = self._with_view_notes(recovery, inputs)
        applied = self._apply(recovery, merge=True) if recovery.tables else ()
        self._finish(recovery, _title(self.bv, f" startup code at {self.address:#x}"), applied, True)


class RemoveTask(_Task):
    def __init__(self, bv, options: Optional[Options] = None) -> None:
        super().__init__(bv, "removing recovered RAM", options)
        self.removed: Optional[adapter.RemoveSummary] = None

    def _run(self) -> None:
        summary = self.removed = adapter.remove(self.bv, progress=self._progress, cancelled=self._cancelled)
        name = _file_name(self.bv)
        if summary.cancelled:
            adapter.log("warn", f"cancelled; {name} was not changed")
            return
        if summary.total:
            _notify(f"Removed {summary.regions} memory regions, {summary.sections} sections, {summary.tags} tag "
                    f"addresses and {summary.comments} comments of {MENU} from {name}.")
        else:
            _notify(f"{name} holds nothing {MENU} created; nothing was removed.")
        self.completed = True


# --------------------------------------------------------------------------- commands


def _safe(action: Callable) -> Callable:
    @functools.wraps(action)
    def wrapper(*args):
        try:
            return action(*args)
        except Exception as exc:
            adapter.log("error", f"{action.__name__} failed: {exc}\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, str(exc), error=True)
            return None
    return wrapper


def _safe_check(check: Callable) -> Callable:
    @functools.wraps(check)
    def wrapper(*args) -> bool:
        try:
            return bool(check(*args))
        except Exception:
            return False
    return wrapper


def recover_command(bv) -> Optional[RecoverTask]:
    """Command: find the init tables and startup loops and create the initialized RAM."""
    return _launch(bv, RecoverTask(bv, "apply"))  # type: ignore[return-value]


def report_command(bv) -> Optional[RecoverTask]:
    """Command: report what would be created, without changing the view."""
    return _launch(bv, RecoverTask(bv, "report"))  # type: ignore[return-value]


def selection_command(bv, address: int, length: int) -> Optional[SelectionTask]:
    """Command: decode the selected bytes as an init table."""
    if bv is None or not isinstance(address, int) or not isinstance(length, int) or length <= 0:
        raise ValueError("Decode Table in Selection needs a view and a selection")
    return _launch(bv, SelectionTask(bv, address, length))  # type: ignore[return-value]


def startup_command(bv, address: int) -> Optional[StartupTask]:
    """Command: treat the routine at the address as the startup code."""
    if bv is None or not isinstance(address, int):
        raise ValueError("Scan Startup Code Here needs a view and an address")
    return _launch(bv, StartupTask(bv, address))  # type: ignore[return-value]


def remove_command(bv) -> Optional[RemoveTask]:
    """Command: remove the regions, sections, tags and comment lines this plugin created (asks first in the UI)."""
    if bv is None:
        raise ValueError("Remove Recovered RAM needs a view")
    if adapter.ui_enabled():
        answer = bn.show_message_box(MENU, "Remove every memory region, section, tag and [ram-init] comment line that "
                                     "RAM Init Recovery created in this view? Names and types are kept.",
                                     bn.MessageBoxButtonSet.YesNoButtonSet, bn.MessageBoxIcon.QuestionIcon)
        if answer != bn.MessageBoxButtonResult.YesButton:
            return None
    return _launch(bv, RemoveTask(bv))  # type: ignore[return-value]


def _has_view(bv) -> bool:
    return bv is not None


def _has_address(bv, address) -> bool:
    return bv is not None and isinstance(address, int)


def _has_range(bv, address, length) -> bool:
    return bv is not None and isinstance(address, int) and isinstance(length, int) and length > 0


COMMANDS = (
    ("register", "Recover RAM Init",
     "Decode the startup RAM init tables and create the initialized RAM as memory regions", recover_command,
     _has_view),
    ("register", "Show Report (No Changes)", "Report the startup RAM init tables without changing the view",
     report_command, _has_view),
    ("register_for_range", "Decode Table in Selection", "Decode the selected bytes as an armlink or IAR init table",
     selection_command, _has_range),
    ("register_for_address", "Scan Startup Code Here",
     "Read the routine here as startup code: its init table anchors and GNU copy loops", startup_command,
     _has_address),
    ("register", "Remove Recovered RAM", "Remove the memory regions, sections, tags and comments this plugin created",
     remove_command, _has_view),
)


def register() -> None:
    """Register the settings and commands once; later calls do nothing."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    try:
        _register_settings()
    except Exception as exc:  # the commands work with the defaults; do not lose them over a settings problem
        adapter.log("warn", f"the settings could not be registered ({exc}); their defaults are used")
    for method, name, description, action, check in COMMANDS:
        getattr(bn.PluginCommand, method)(f"{MENU}\\{name}", description, _safe(action), _safe_check(check))
