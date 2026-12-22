"""Reports and the texts of tags and comments."""

from __future__ import annotations

import fwgen
from ram_init_recover.core import recover, report
from ram_init_recover.core.model import (ARMLINK, COPY, GNU, LZ_RLE, UNCLASSIFIED, UNKNOWN, ZERO, AnalysisOptions,
                                         InitEntry, InitTable, Recovery)

RAM = 0x20000000


def _recovery():
    fw = fwgen.armlink_firmware(items=fwgen.default_items(RAM, 4, ("copy", "A", "zero")))
    return recover.analyze(fw.image(), symbols={}, name_at=None, entries=[], default_thumb=True,
                           options=AnalysisOptions())


def test_markdown_and_plaintext():
    recovery = _recovery()
    text = report.markdown(recovery, "RAM Init Recovery: fw.bin", [("Memory regions created", "3")])
    assert text.startswith("# RAM Init Recovery: fw.bin\n") and "Found 1 init table with 3 entries; 3 can be" in text
    assert "| Arm Compiler (armlink) |" in text and "## Entries" in text and "compressed (format A)" in text
    assert "## Changes" in text and "| Memory regions created | 3 |" in text and "## Statistics" in text
    plain = report.plaintext(recovery, "title", [("Memory regions created", "3")])
    assert "Entries:" in plain and "Changes:" in plain and "Statistics:" in plain and "|" not in plain.split("\n")[0]


def test_empty_report():
    text = report.markdown(Recovery(), "t")
    assert "No startup RAM initialization was found." in text and "## Entries" not in text
    assert "No startup RAM initialization" in report.plaintext(Recovery(), "t")


def _entry(index: int, **changes) -> InitEntry:
    values = dict(dialect=ARMLINK, table=0x8000100, index=index, entry_addr=0x8000100 + 16 * index, kind=COPY,
                  handler=0x8000201, src=0x8000400, dst=RAM + 16 * index, size=16, packed_size=16)
    values.update(changes)
    return InitEntry(**values)


def test_unrecognized_handlers_and_warnings():
    entries = tuple(_entry(i, kind=UNKNOWN, status=UNCLASSIFIED) for i in range(10))
    table = InitTable(ARMLINK, 0x8000100, 0x80001A0, "pair | at `x`", entries, partial=True, warnings=("w1",))
    recovery = Recovery((table,), entries, ("w0",), budget_note="spent")
    text = report.markdown(recovery, "t")
    assert "## Unrecognized handlers" in text and "Handler 0x8000200" in text and ", ..." in text
    assert "__scatterload_copy" in text and "(partial)" in text
    assert "pair \\| at 'x'" in text  # table cell text is escaped
    assert "- w0" in text and "- w1" in text and "- spent" in text
    plain = report.plaintext(recovery, "t")
    assert "Warnings:" in plain and "Handler 0x8000200" in plain


def test_truncation():
    entries = tuple(_entry(i % 5000, dst=RAM + i) for i in range(2100))
    table = InitTable(ARMLINK, 0x8000100, 0x8000100, "t", entries)
    recovery = Recovery((table,), entries, tuple(f"warning {i}" for i in range(250)))
    text = report.markdown(recovery, "t")
    assert "100 more entries are not shown." in text and "50 more warnings are not shown." in text
    assert "100 more entries are not shown." in report.plaintext(recovery, "t")
    noted = tuple(_entry(i % 5000, dst=RAM + i, note="n" * 300) for i in range(2100))
    tables = tuple(InitTable(ARMLINK, i, i, "a" * 300, ()) for i in range(3000))
    huge = Recovery(tables, noted, tuple("x" * 150 + str(i) for i in range(200)))
    long_title = "y" * (1 << 21)
    assert len(report.markdown(huge, long_title)) <= report.MAX_TEXT
    assert report.markdown(huge, long_title).endswith("(The report was cut at 1 MiB.)\n")
    assert len(report.plaintext(huge, long_title)) <= report.MAX_TEXT


def test_tag_and_comment_texts():
    copy = _entry(2)
    packed = _entry(3, kind=LZ_RLE, packed_size=9)
    zero = _entry(4, kind=ZERO, src=None, packed_size=None)
    gnu = _entry(0, dialect=GNU, table=0x8000040)
    assert report.describe(copy) == f"copy 0x8000400 -> {RAM + 32:#x}, 0x10 bytes"
    assert report.describe(packed).endswith("(0x9 packed)")
    assert report.describe(zero) == f"zero-init {RAM + 64:#x}, 0x10 bytes"
    assert report.tag_text(copy) == f"armlink table 0x8000100 entry 2: {report.describe(copy)}"
    assert report.comment_text(gnu).startswith("[ram-init] GNU startup 0x8000040 entry 0: ")
    assert report.entry_comment_text(copy).endswith("[ok]")
    assert report.kind_label("other") == "other" and report.dialect_label("iar") == "IAR"
    table = InitTable(ARMLINK, 0, 16, "t", (copy,), partial=True)
    assert report.table_comment(table) == "[ram-init] Arm Compiler (armlink) init table, 1 entry, partial"


def test_comment_merging():
    assert report.merge_comment("", ["[ram-init] a"]) == "[ram-init] a"
    assert report.merge_comment("user note", ["[ram-init] a", ""]) == "user note\n[ram-init] a"
    assert report.merge_comment("user note\n[ram-init] a", ["[ram-init] a"]) == "user note\n[ram-init] a"
    assert report.strip_comment("user\n[ram-init] a\n[ram-init] b\nmore") == "user\nmore"
    assert report.strip_comment("") == "" and report.strip_comment(None) == ""


def test_reports_name_no_paths():
    text = report.markdown(_recovery(), "RAM Init Recovery: firmware.bin")
    assert ":\\" not in text and "/" + "home/" not in text


def test_plaintext_and_handler_hints_say_how_many_are_not_shown():
    hinted = tuple(_entry(i, kind=UNKNOWN, status=UNCLASSIFIED, handler=0x8001001 + 4 * i)
                   for i in range(report.MAX_WARNINGS + 30))
    table = InitTable(ARMLINK, 0x8000100, 0x8000100, "t", hinted)
    recovery = Recovery((table,), hinted, tuple(f"warning {i}" for i in range(100)))
    plain = report.plaintext(recovery, "t")
    assert f"  {report.MAX_WARNINGS + 30 + 100 - report.MAX_WARNINGS} more warnings are not shown." in plain
    text = report.markdown(recovery, "t")
    assert "- 30 more handlers are not shown." in text
    warned = Recovery(warnings=tuple(f"warning {i}" for i in range(report.MAX_WARNINGS + 100)))
    assert "  100 more warnings are not shown." in report.plaintext(warned, "t")
    few = Recovery(warnings=("only one",))
    assert "not shown" not in report.plaintext(few, "t") and "not shown" not in report.markdown(few, "t")
