"""armlink scatter-load tables: every kind and status, strict and lenient anchors, bounds and caps."""

from __future__ import annotations

import pytest

import fwgen
import lzenc
from fwgen import Asm, copy_routine, iar_zero_routine, lz_routine, null_routine, zero_routine
from ram_init_recover.core import armlink, handlers
from ram_init_recover.core.errors import AnalysisCancelled, LimitError, ParseError
from ram_init_recover.core.image import MemoryImage, Region
from ram_init_recover.core.model import (BACKED, COPY, FINGERPRINT, IN_PLACE, INVALID, LZ_COMPLEX, LZ_RLE, NULL, OK,
                                         OVERLAPS_FILE, SKIPPED, SYMBOL, TOO_LARGE, UNCLASSIFIED, UNKNOWN,
                                         UNSUPPORTED, ZERO, Budget)

BASE = 0x08000000
RAM = 0x20000000
DATA = bytes(range(256)) * 2


def _build(rows, *, extra_regions=(), names=None):
    """Flash with the five routines, a table of ``rows`` (load, exec, size, handler label or int) and payloads."""
    asm = Asm()
    copy_routine(asm, "v7m", "copy")
    zero_routine(asm, "v7m", "zero")
    null_routine(asm, "v7m", "null")
    lz_routine(asm, "v7m", "A", "A")
    lz_routine(asm, "v7m", "B", "B")
    iar_zero_routine(asm, "other")
    asm.align(16)
    asm.label("table")
    for load, dest, size, handler in rows:
        asm.word(load)
        asm.word(dest)
        asm.word(size)
        asm.word(handler if not isinstance(handler, str) else (lambda L, h=handler: L[h] | 1))
    asm.label("limit")
    asm.label("data")
    asm.raw(DATA)
    asm.label("packedA")
    asm.raw(lzenc.encode_a(DATA))
    asm.label("packedB")
    asm.raw(lzenc.encode_b(DATA, trailing=True))
    asm.align(4)
    data, labels = asm.assemble(BASE)
    image = MemoryImage([Region(BASE, data, executable=True), *extra_regions])
    return image, labels


def _parse(image, labels, *, strict=False, names=None, max_region=1 << 20, budget=None, decode=True):
    cache = {}
    name_at = (lambda addr: names.get(addr)) if names else None

    def classify(handler):
        return handlers.classify(handler, name_at, image, True, cache)

    return armlink.parse_table(image, labels["table"], labels["limit"], classify, budget or Budget(), anchor="test",
                               strict=strict, max_region=max_region, decode=decode)


def test_every_kind_decodes():
    image, labels = _build([("data", RAM, 0x200, "copy"), ("packedA", RAM + 0x400, 0x200, "A"),
                            ("packedB", RAM + 0x800, 0x200, "B"), (0, RAM + 0xC00, 0x100, "zero"),
                            (0, 0, 0x10, "null")])
    table = _parse(image, labels, strict=True)
    kinds = [(e.kind, e.status, e.evidence) for e in table.entries]
    assert kinds == [(COPY, OK, FINGERPRINT), (LZ_RLE, OK, FINGERPRINT), (LZ_COMPLEX, OK, FINGERPRINT),
                     (ZERO, OK, FINGERPRINT), (NULL, SKIPPED, FINGERPRINT)]
    assert [e.data for e in table.entries[:3]] == [DATA, DATA, DATA]
    assert table.entries[3].data is None and table.entries[1].packed_size == len(lzenc.encode_a(DATA))
    assert table.entries[0].entry_addr == labels["table"] and table.entries[4].entry_addr == labels["table"] + 64
    assert table.applicable == 4 and table.base == labels["table"] and not table.partial
    # the load data of the three payloads is not contiguous with this layout's padding-free order? It is: no warning
    assert not [w for w in table.warnings if "entry 1" in w]


def test_statuses():
    image, labels = _build([("data", "data", 0x10, "copy"), (0, RAM, 0, "zero"), (0, BASE + 0x10, 0x10, "zero"),
                            ("data", RAM, 0x2000000, "copy"), (0, 0xFFFFFFF0, 0x20, "zero"),
                            ("data", RAM, 0x10, "other"), (0, 0x30000000, 0x10, "zero"),
                            ("data", RAM, 0x80000000, "copy")],
                           extra_regions=[Region(0x30000000, bytes(0x10), writable=True)])
    table = _parse(image, labels)
    statuses = [e.status for e in table.entries]
    assert statuses == [IN_PLACE, SKIPPED, OVERLAPS_FILE, TOO_LARGE, INVALID, UNCLASSIFIED, BACKED, INVALID]
    assert table.entries[5].kind == UNKNOWN and table.applicable == 0


def test_strict_rejects_unsound_entries():
    image, labels = _build([("data", RAM, 0x10, "copy"), (0, BASE + 0x10, 0x10, "zero")])
    with pytest.raises(ParseError, match="entry 1"):
        _parse(image, labels, strict=True)
    image, labels = _build([(0x09000000, RAM, 0x10, "copy")])
    with pytest.raises(ParseError, match="entry 0"):
        _parse(image, labels, strict=True)  # a copy from outside the file
    lenient = _parse(image, labels)
    assert lenient.entries[0].status == "failed"


def test_strict_needs_a_recognized_handler():
    image, labels = _build([("data", RAM, 0x10, "other")])
    with pytest.raises(ParseError, match="no handler"):
        _parse(image, labels, strict=True)
    mixed, labels = _build([("data", RAM, 0x10, "other"), (0, RAM + 0x100, 0x10, "zero")])
    table = _parse(mixed, labels, strict=True)
    assert [e.status for e in table.entries] == [UNCLASSIFIED, OK]


def test_handler_outside_the_code():
    image, labels = _build([("data", RAM, 0x10, 0x09000001), (0, RAM + 0x100, 0x10, "zero")])
    with pytest.raises(ParseError):
        _parse(image, labels, strict=True)
    table = _parse(image, labels)
    assert table.entries[0].status == INVALID and "not code" in table.entries[0].note


def test_names_and_unsupported_handlers():
    image, labels = _build([("data", RAM, 0x10, "other"), ("data", RAM + 0x40, 0x10, "A")])
    names = {labels["other"]: "__scatterload_copy", labels["A"]: "__decompress0"}
    table = _parse(image, labels, names=names)
    assert [(e.kind, e.evidence, e.status) for e in table.entries] == [(COPY, SYMBOL, OK),
                                                                       (UNSUPPORTED, SYMBOL, UNSUPPORTED)]


def test_contiguity_warning():
    image, labels = _build([("data", RAM, 0x100, "copy"), ("packedA", RAM + 0x400, 0x200, "A")])
    table = _parse(image, labels)
    assert any("does not follow entry 0" in w for w in table.warnings)
    image, labels = _build([("data", RAM, 0x200, "copy"), ("packedA", RAM + 0x400, 0x200, "A")])
    assert not _parse(image, labels).warnings


def test_bounds():
    image, labels = _build([("data", RAM, 0x10, "copy")])
    table = labels["table"]
    for base, limit in ((table + 2, table + 18), (table, table + 12), (table, table), (table + 16, table),
                        (BASE + 0x100000, BASE + 0x100010), (-16, 0)):
        with pytest.raises(ParseError):
            armlink.parse_table(image, base, limit, lambda h: (COPY, SYMBOL), Budget(), anchor="t", strict=False,
                                max_region=1 << 20)
    with pytest.raises(TypeError):
        armlink.table_bounds(image, table, "x")
    big = MemoryImage([Region(0, bytes(16 * 1100))])
    with pytest.raises(LimitError):
        armlink.table_bounds(big, 0, 16 * 1025)
    assert armlink.table_bounds(big, 0, 16 * 1024) == 1024


def test_decode_later_with_finish_table():
    image, labels = _build([("packedB", RAM, 0x200, "B")])
    pending = _parse(image, labels, decode=False)
    assert pending.entries[0].status == OK and pending.entries[0].data is None
    done = armlink.finish_table(pending, image, Budget(), max_region=1 << 20)
    assert done.entries[0].data == DATA


def test_destination_status_checks():
    image = MemoryImage([Region(0x1000, bytes(16)), Region(0x2000, bytes(16), writable=True)])
    assert armlink.destination_status(image, COPY, 1, 0x3000, 0, 64) == (SKIPPED, "size 0")
    assert armlink.destination_status(image, ZERO, None, 0x3000, 16, 64) is None
    assert armlink.destination_status(image, ZERO, None, 0x2000, 16, 64)[0] == BACKED
    assert armlink.destination_status(image, ZERO, None, 0x0FF0, 32, 64)[0] == OVERLAPS_FILE
    assert armlink.destination_status(image, COPY, 0x1000, 0x1000, 16, 64)[0] == IN_PLACE
    assert armlink.destination_status(image, ZERO, None, 0x3000, 128, 64)[0] == TOO_LARGE


def test_unbacked_handlers_hint():
    image, labels = _build([("data", RAM, 0x10, 0x18000001), (0, RAM, 0x10, 0x18000101)])
    assert armlink.unbacked_handlers(image, labels["table"], labels["limit"]) == [0x18000001, 0x18000101]
    image, labels = _build([("data", RAM, 0x10, 0x18000001)])
    assert armlink.unbacked_handlers(image, labels["table"], labels["limit"]) is None  # one entry says little
    image, labels = _build([("data", RAM, 0x10, 0x18000001), (0, RAM, 0x10, "zero")])
    assert armlink.unbacked_handlers(image, labels["table"], labels["limit"]) is None
    assert armlink.unbacked_handlers(image, labels["table"] + 2, labels["limit"]) is None


def test_firmware_tables_from_every_style():
    for style in ("v7m", "v6m", "a32"):
        fw = fwgen.armlink_firmware(style=style, anchor="absolute",
                                    items=fwgen.default_items(RAM, 3, ("copy", "A", "B", "zero", "null")))
        image = fw.image()
        cache = {}
        table = armlink.parse_table(image, fw.labels["Region$$Table$$Base"], fw.labels["Region$$Table$$Limit"],
                                    lambda h, i=image: handlers.classify(h, None, i, fw.thumb, cache), Budget(),
                                    anchor="t", strict=True, max_region=1 << 20)
        assert {e.dst: e.data if e.data is not None else bytes(e.size) for e in table.entries if e.applicable} == \
            fw.ram(), style


# --------------------------------------------------------------------------- strict scans


def test_strict_entries_are_word_aligned():
    image, labels = _build([(lambda L: L["data"] + 2, RAM, 0x10, "copy"), (0, RAM + 0x100, 0x10, "zero")])
    with pytest.raises(ParseError, match="entry 0"):
        _parse(image, labels, strict=True)
    image, labels = _build([("data", RAM + 2, 0x10, "copy"), (0, RAM + 0x100, 0x10, "zero")])
    with pytest.raises(ParseError, match="entry 0"):
        _parse(image, labels, strict=True)
    assert _parse(image, labels).entries[0].status == OK  # lenient: kept and applied


def test_strict_needs_a_strong_recognition():
    image, labels = _build([("data", RAM, 0x10, "copy"), (0, 0, 0x10, "null")])
    with pytest.raises(ParseError, match="no handler"):
        _parse(image, labels, strict=True)  # a copy and a null routine recognized from code are not enough
    names = {labels["copy"]: "__scatterload_copy"}
    assert _parse(image, labels, strict=True, names=names).entries[0].evidence == SYMBOL
    assert armlink.strong(ZERO, FINGERPRINT) and armlink.strong(COPY, SYMBOL)
    assert not armlink.strong(COPY, FINGERPRINT) and not armlink.strong(UNKNOWN, SYMBOL)


def test_overlaps_with_read_only_data_can_be_tolerated():
    image, labels = _build([("data", RAM, 0x10, "copy"), (0, BASE + 0x10, 0x10, "zero"),
                            (0, RAM + 0x100, 0x10, "zero")])
    cache = {}
    table = armlink.parse_table(image, labels["table"], labels["limit"],
                                lambda h: handlers.classify(h, None, image, True, cache), Budget(), anchor="t",
                                strict=True, max_region=1 << 20, tolerate_overlap=True)
    assert [e.status for e in table.entries] == [OK, OVERLAPS_FILE, OK]


def _memo_check(image, labels, memo, budget=None, **kwargs):
    cache = {}
    armlink.precheck(image, labels["table"], labels["limit"], lambda h: handlers.classify(h, None, image, True, cache),
                     budget or Budget(), memo, max_region=1 << 20, **kwargs)


def test_precheck_shares_work_between_candidates():
    rows = [(0, RAM + 0x100 * i, 0x10, "zero") for i in range(8)]
    image, labels = _build(rows)
    memo = armlink.ScanMemo()
    _memo_check(image, labels, memo)
    assert memo.assessed == 8 and memo.skip[labels["table"]][0] == labels["limit"]
    budget = Budget(entries=0)
    _memo_check(image, labels, memo, budget)  # answered from the memo: nothing is charged
    shorter = dict(labels, table=labels["table"] + 32)
    _memo_check(image, shorter, memo, budget)
    with pytest.raises(LimitError):
        _memo_check(image, labels, armlink.ScanMemo(), Budget(entries=3))


def test_precheck_failures():
    image, labels = _build([(0, RAM, 0x10, "zero"), (0, BASE + 0x10, 0x10, 0x09000001), (0, RAM, 0x10, "zero")])
    memo = armlink.ScanMemo()
    with pytest.raises(ParseError, match="not a plausible"):
        _memo_check(image, labels, memo)
    with pytest.raises(ParseError, match="not a plausible"):
        _memo_check(image, labels, memo)  # the bad entry is remembered
    image, labels = _build([("data", RAM, 0x10, "copy"), (0, 0, 0, "null")])
    with pytest.raises(ParseError, match="no handler"):
        _memo_check(image, labels, armlink.ScanMemo())
    rows = [(0, RAM + 0x100 * i, 0x10, "other") for i in range(40)] + [(0, RAM + 0x8000, 0x10, "zero")]
    image, labels = _build(rows)
    memo = armlink.ScanMemo()
    tail = dict(labels, limit=labels["limit"] - 16)
    with pytest.raises(ParseError, match="no handler"):
        _memo_check(image, tail, memo)  # the strong entry lies past this table's limit
    _memo_check(image, labels, memo)


def test_long_tables_poll_for_cancellation(monkeypatch):
    monkeypatch.setattr(armlink, "POLL_ENTRIES", 4)
    image, labels = _build([(0, RAM + 0x100 * i, 0x10, "zero") for i in range(10)])
    with pytest.raises(AnalysisCancelled):
        armlink.parse_table(image, labels["table"], labels["limit"], lambda h: (ZERO, SYMBOL), Budget(),
                            anchor="t", strict=False, max_region=1 << 20, should_cancel=lambda: True)
    with pytest.raises(AnalysisCancelled):
        _memo_check(image, labels, armlink.ScanMemo(), should_cancel=lambda: True)
    with pytest.raises(LimitError):
        armlink.parse_table(image, labels["table"], labels["limit"], lambda h: (ZERO, SYMBOL), Budget(entries=5),
                            anchor="t", strict=False, max_region=1 << 20)


def test_zero_fill_over_memory_the_view_already_zero_fills():
    image = MemoryImage([Region(0x1000, bytes(16))], unbacked=[(0x2000, 0x3000)])
    assert armlink.destination_status(image, ZERO, None, 0x2000, 0x100, 1 << 20)[0] == OK
    assert "zero-filled" in armlink.destination_status(image, ZERO, None, 0x2000, 0x100, 1 << 20)[1]
    assert armlink.destination_status(image, COPY, 0x1000, 0x2000, 0x10, 1 << 20) is None
    assert armlink.destination_status(image, ZERO, None, 0x2F00, 0x200, 1 << 20) is None
    mixed = MemoryImage([Region(0x1000, bytes(16), writable=True)])
    assert armlink.destination_status(mixed, ZERO, None, 0x0FF0, 0x40, 1 << 20)[0] == BACKED  # partly in the file
