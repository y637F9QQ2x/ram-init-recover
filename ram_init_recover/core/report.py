"""Markdown and plain-text reports, and the texts of the tags and comments the plugin adds."""

from __future__ import annotations

import unicodedata
from typing import Dict, List, Sequence, Tuple

from .model import (ARMLINK, FINGERPRINT, GNU, IAR, LZ_COMPLEX, LZ_RLE, NULL, PAYLOAD_KINDS, SHAPE, SYMBOL,
                    UNCLASSIFIED, UNKNOWN, UNSUPPORTED, ZERO, InitEntry, InitTable, Recovery)

__all__ = ["COMMENT_PREFIX", "MAX_ROWS", "MAX_TEXT", "comment_text", "describe", "dialect_label",
           "entry_comment_text", "kind_label", "markdown", "merge_comment", "plaintext", "strip_comment",
           "table_comment", "tag_text"]

#: Every comment line the plugin writes starts with this; Remove deletes exactly these lines.
COMMENT_PREFIX = "[ram-init]"
#: Entry rows a report lists before it says how many more there are.
MAX_ROWS = 2000
#: Characters a report holds at most.
MAX_TEXT = 1 << 20
MAX_CELL = 200
MAX_WARNINGS = 200

_KIND_LABELS = (("copy", "copy"), (ZERO, "zero-init"), (LZ_RLE, "compressed (format A)"),
                (LZ_COMPLEX, "compressed (format B)"), (NULL, "null"), (UNSUPPORTED, "unsupported"),
                (UNKNOWN, "unrecognized"))
_DIALECT_LABELS = ((ARMLINK, "Arm Compiler (armlink)"), (IAR, "IAR"), (GNU, "GNU"))
_HANDLER_HINT = ("name the routine with its library name (`__scatterload_copy`, `__scatterload_zeroinit`, "
                 "`__scatterload_null`, `__decompress1` or `__decompress2`) and run Recover RAM Init again")


def _label(table: Tuple[Tuple[str, str], ...], key: str) -> str:
    for candidate, label in table:
        if candidate == key:
            return label
    return key


def kind_label(kind: str) -> str:
    return _label(_KIND_LABELS, kind)


def dialect_label(dialect: str) -> str:
    return _label(_DIALECT_LABELS, dialect)


def _hex(value: object) -> str:
    return f"{value:#x}" if isinstance(value, int) and not isinstance(value, bool) else "-"


def _clip(text: str, limit: int = MAX_CELL) -> str:
    """One line of at most ``limit`` characters, without control or invisible formatting characters."""
    text = " ".join(str(text)[:4 * limit + 64].split())
    text = "".join(c for c in text if unicodedata.category(c) not in ("Cc", "Cf"))
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _cell(text: object) -> str:
    """Table cell text: one line, clipped, with the characters Markdown tables use escaped."""
    return _clip(str(text)).replace("\\", "\\\\").replace("|", "\\|").replace("`", "'")


def describe(entry: InitEntry) -> str:
    """``copy 0x8000600 -> 0x20000000, 0x40 bytes`` and the like."""
    if entry.kind in PAYLOAD_KINDS and entry.src is not None:
        text = f"{kind_label(entry.kind)} {entry.src:#x} -> {entry.dst:#x}, {entry.size:#x} bytes"
        if entry.kind != "copy" and entry.packed_size is not None:
            text += f" ({entry.packed_size:#x} packed)"
        return text
    return f"{kind_label(entry.kind)} {entry.dst:#x}, {entry.size:#x} bytes"


def _origin(entry: InitEntry) -> str:
    if entry.dialect == GNU:
        return f"GNU startup {entry.table:#x} entry {entry.index}"
    return f"{entry.dialect} table {entry.table:#x} entry {entry.index}"


def tag_text(entry: InitEntry) -> str:
    return _clip(f"{_origin(entry)}: {describe(entry)}", 400)


def comment_text(entry: InitEntry) -> str:
    """The comment line at the destination of an applied entry."""
    return f"{COMMENT_PREFIX} {tag_text(entry)}"


def entry_comment_text(entry: InitEntry) -> str:
    """The comment line at the table entry (or the startup code) that produced the region."""
    return f"{COMMENT_PREFIX} {_clip(_origin(entry) + ': ' + describe(entry), 400)} [{entry.status}]"


def merge_comment(existing: str, lines: Sequence[str]) -> str:
    """``existing`` with the new ``lines`` it does not already hold appended."""
    have = (existing or "").split("\n") if existing else []
    added = [line for line in lines if line and line not in have]
    return "\n".join(have + added)


def strip_comment(text: str) -> str:
    """``text`` without the plugin's lines."""
    return "\n".join(line for line in (text or "").split("\n") if not line.startswith(COMMENT_PREFIX))


# --------------------------------------------------------------------------- reports


def _summary(recovery: Recovery) -> str:
    tables = len(recovery.tables)
    if not tables:
        return "No startup RAM initialization was found."
    entries = len(recovery.entries)
    applicable = len(recovery.applicable)
    return (f"Found {tables} init table{'s' if tables != 1 else ''} with {entries} "
            f"entr{'ies' if entries != 1 else 'y'}; {applicable} can be applied.")


def _table_rows(recovery: Recovery) -> List[Tuple[str, ...]]:
    rows = []
    for table in recovery.tables:
        span = f"{table.base:#x}" if table.base == table.limit else f"{table.base:#x} to {table.limit:#x}"
        flags = " (partial)" if table.partial else ""
        rows.append((dialect_label(table.dialect), span + flags, table.anchor, str(len(table.entries)),
                     str(table.applicable)))
    return rows


def _entry_rows(recovery: Recovery) -> List[Tuple[str, ...]]:
    rows = []
    for entry in recovery.entries:
        load = _hex(entry.src) if entry.kind in PAYLOAD_KINDS else "-"
        rows.append((_hex(entry.table), str(entry.index), kind_label(entry.kind), load, _hex(entry.dst),
                     _hex(entry.size), _hex(entry.packed_size) if entry.kind in PAYLOAD_KINDS else "-",
                     entry.evidence or "-", entry.status, entry.note or ""))
    return rows


def _unrecognized(recovery: Recovery) -> List[str]:
    found: Dict[int, List[str]] = {}
    for entry in recovery.entries:
        if entry.status == UNCLASSIFIED and entry.handler is not None and entry.dialect == ARMLINK:
            found.setdefault(entry.handler & ~1, []).append(f"{entry.table:#x}/{entry.index}")
    return [f"Handler {addr:#x} (entries {', '.join(refs[:8])}{', ...' if len(refs) > 8 else ''}): {_HANDLER_HINT}."
            for addr, refs in sorted(found.items())]


def _warnings(recovery: Recovery) -> List[str]:
    out = list(recovery.warnings)
    for table in recovery.tables:
        out.extend(table.warnings)
    if recovery.budget_note:
        out.append(recovery.budget_note)
    return out


def _bounded(text: str) -> str:
    if len(text) <= MAX_TEXT:
        return text
    note = "\n\n(The report was cut at 1 MiB.)\n"
    return text[:MAX_TEXT - len(note)] + note


def _evidence_note() -> str:
    return (f"Evidence: `{SYMBOL}` (a library or linker symbol name), `{FINGERPRINT}` (the routine's "
            f"instructions), `{SHAPE}` (the IAR record layout), `pattern` (startup code literal loads).")


def markdown(recovery: Recovery, title: str, applied: Sequence[Tuple[str, str]] = ()) -> str:
    """The Markdown report of ``recovery`` (``applied``: ``(change, count)`` rows of what was written)."""
    lines = [f"# {_cell(title)}", "", _summary(recovery), ""]
    if recovery.tables:
        lines += ["| Toolchain | Table | Found by | Entries | Applicable |", "|---|---|---|---|---|"]
        lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in _table_rows(recovery)]
        lines += ["", "## Entries", "",
                  "| Table | # | Kind | Load | Exec | Size | Packed | Evidence | Status | Note |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        rows = _entry_rows(recovery)
        lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows[:MAX_ROWS]]
        if len(rows) > MAX_ROWS:
            lines += ["", f"{len(rows) - MAX_ROWS} more entries are not shown."]
        lines += ["", _evidence_note()]
    hints = _unrecognized(recovery)
    if hints:
        lines += ["", "## Unrecognized handlers", ""] + [f"- {_cell(h)}" for h in hints[:MAX_WARNINGS]]
        if len(hints) > MAX_WARNINGS:
            lines.append(f"- {len(hints) - MAX_WARNINGS} more handlers are not shown.")
    warnings = _warnings(recovery)
    if warnings:
        lines += ["", "## Warnings", ""] + [f"- {_cell(w)}" for w in warnings[:MAX_WARNINGS]]
        if len(warnings) > MAX_WARNINGS:
            lines.append(f"- {len(warnings) - MAX_WARNINGS} more warnings are not shown.")
    if applied:
        lines += ["", "## Changes", "", "| Change | Count |", "|---|---|"]
        lines += [f"| {_cell(label)} | {_cell(value)} |" for label, value in applied]
    if recovery.stats:
        lines += ["", "## Statistics", "", "| Measure | Value |", "|---|---|"]
        lines += [f"| {_cell(label)} | {_cell(value)} |" for label, value in recovery.stats]
    return _bounded("\n".join(lines) + "\n")


def plaintext(recovery: Recovery, title: str, applied: Sequence[Tuple[str, str]] = ()) -> str:
    """The plain-text form of :func:`markdown`."""
    lines = [_clip(title, 400), "", _summary(recovery)]
    for row in _table_rows(recovery):
        lines.append(f"  {row[0]} table {row[1]}, found by {_clip(row[2])}: {row[3]} entries, {row[4]} applicable")
    rows = _entry_rows(recovery)
    if rows:
        lines += ["", "Entries:"]
        for row in rows[:MAX_ROWS]:
            note = f" ({_clip(row[9])})" if row[9] else ""
            lines.append(f"  {row[0]}/{row[1]} {row[2]} load {row[3]} exec {row[4]} size {row[5]} packed {row[6]} "
                         f"[{row[7]}] {row[8]}{note}")
        if len(rows) > MAX_ROWS:
            lines.append(f"  {len(rows) - MAX_ROWS} more entries are not shown.")
    hints = _unrecognized(recovery)
    warnings = _warnings(recovery)
    if hints or warnings:
        lines += ["", "Warnings:"] + [f"  {_clip(w, 400)}" for w in (hints + warnings)[:MAX_WARNINGS]]
        if len(hints) + len(warnings) > MAX_WARNINGS:
            lines.append(f"  {len(hints) + len(warnings) - MAX_WARNINGS} more warnings are not shown.")
    if applied:
        lines += ["", "Changes:"] + [f"  {_clip(label)}: {_clip(value)}" for label, value in applied]
    if recovery.stats:
        lines += ["", "Statistics:"] + [f"  {_clip(label)}: {_clip(value)}" for label, value in recovery.stats]
    return _bounded("\n".join(lines) + "\n")


def table_comment(table: InitTable) -> str:
    """The comment line at the start of a decoded table."""
    return (f"{COMMENT_PREFIX} {dialect_label(table.dialect)} init table, {len(table.entries)} "
            f"entr{'ies' if len(table.entries) != 1 else 'y'}{', partial' if table.partial else ''}")
