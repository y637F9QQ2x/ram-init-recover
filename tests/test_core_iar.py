"""IAR init3 tables: named and shape-classified routines, SB-relative data, partial walks and strict anchors."""

from __future__ import annotations

import pytest

import fwgen
from fwgen import Asm, IarRecord, iar_copy_routine, iar_zero_routine, null_routine
from ram_init_recover.core import handlers, iar
from ram_init_recover.core.errors import AnalysisCancelled, LimitError, ParseError
from ram_init_recover.core.image import MemoryImage, Region
from ram_init_recover.core.model import (BACKED, COPY, IN_PLACE, INVALID, OK, OVERLAPS_FILE, SB_RELATIVE, SHAPE,
                                         SYMBOL, TOO_LARGE, ZERO, Budget)

BASE = 0x08000000
RAM = 0x20000000
PAYLOAD = bytes(range(64))


def _classify(image, names=None):
    cache = {}
    name_at = (lambda addr: names.get(addr)) if names else None
    return lambda handler: handlers.classify(handler, name_at, image, True, cache)


def _parse(fw_or_image, base=None, limit=None, *, names=None, strict=False, features_of=None, max_region=1 << 20):
    if isinstance(fw_or_image, fwgen.Firmware):
        image = fw_or_image.image()
        base = fw_or_image.labels["Region$$Table$$Base"]
        limit = fw_or_image.labels["Region$$Table$$Limit"]
    else:
        image = fw_or_image
    return iar.parse_table(image, base, limit, _classify(image, names), Budget(), anchor="test", strict=strict,
                           max_region=max_region, features_of=features_of)


def _ram(table):
    return {e.dst: e.data if e.data is not None else bytes(e.size) for e in table.entries if e.applicable}


def test_default_firmware_by_shape():
    fw = fwgen.iar_firmware()
    table = _parse(fw)
    assert not table.partial and table.dialect == "iar"
    assert [(e.kind, e.evidence) for e in table.entries] == [(ZERO, SHAPE)] * 2 + [(COPY, SHAPE)] * 2
    assert _ram(table) == fw.ram()
    assert table.records == (fw.labels["record0"], fw.labels["record1"])
    assert table.entries[0].handler == fw.labels["__iar_zero_init3"] | 1
    assert table.entries[2].packed_size == 0x80 and table.entries[0].packed_size is None


def test_named_routines():
    fw = fwgen.iar_firmware(routine_names=True)
    names = {addr & ~1: name for name, addr in fw.symbols.items()}
    table = _parse(fw, names=names)
    assert {e.evidence for e in table.entries} == {SYMBOL} and _ram(table) == fw.ram()


def test_strict_needs_routines_that_read_words_through_r0():
    fw = fwgen.iar_firmware()
    image = fw.image()
    cache = {}
    from ram_init_recover.core.insn import features

    def features_of(handler):
        key = handler & ~1
        if key not in cache:
            cache[key] = features(image, key, True)
        return cache[key]

    table = _parse(fw, strict=True, features_of=features_of)
    assert _ram(table) == fw.ram()
    with pytest.raises(ParseError, match="parameters"):
        _parse(fw, strict=True, features_of=lambda h: frozenset())


def test_sb_relative_destinations_are_reported():
    records = [IarRecord("zero", [(0x40, RAM | 1, None), (0x20, RAM + 0x100, None)]),
               IarRecord("copy", [(0x40, 0x200 | 1, PAYLOAD)])]
    fw = fwgen.iar_firmware(records=records)
    table = _parse(fw)
    assert [e.status for e in table.entries] == [SB_RELATIVE, OK, SB_RELATIVE]
    assert _ram(table) == {RAM + 0x100: bytes(0x20)}


def test_named_unsupported_routine_makes_the_table_partial():
    records = [IarRecord("zero", [(0x40, RAM, None)]), IarRecord("lz77", [(0x40, RAM + 0x100, PAYLOAD)]),
               IarRecord("copy", [(0x40, RAM + 0x200, PAYLOAD)])]
    fw = fwgen.iar_firmware(records=records, routine_names=True)
    names = {addr & ~1: name for name, addr in fw.symbols.items()}
    table = _parse(fw, names=names)
    assert table.partial and len(table.entries) == 1 and "lz77" in table.warnings[0]
    with pytest.raises(ParseError):
        _parse(fw, names=names, strict=True)


def _table(words, *, extra=()):
    """Flash with the IAR routines (labels zero, copy, other) and a table of ``words`` (ints or callables)."""
    asm = Asm()
    iar_zero_routine(asm, "zero")
    iar_copy_routine(asm, "copy")
    null_routine(asm, "v7m", "other")
    asm.align(4)
    asm.label("table")
    for index, word in enumerate(words):
        asm.label(f"w{index}")
        asm.word(word)
    asm.label("limit")
    asm.label("payload")
    asm.raw(PAYLOAD)
    data, labels = asm.assemble(BASE)
    return MemoryImage([Region(BASE, data, executable=True), *extra]), labels


def _rel(target, word):
    return lambda L: (L[target] | 1) - L[f"w{word}"]


def test_both_shapes_fit_is_ambiguous():
    image, labels = _table([_rel("zero", 0), 16, lambda L: L["payload"] - L["w2"], 0, 0, _rel("zero", 5), 4,
                            RAM + 0x1000, 0])
    table = _parse(image, labels["table"], labels["limit"])
    assert table.partial and not table.entries and "both" in table.warnings[0]


def test_routine_with_two_shapes():
    image, labels = _table([_rel("zero", 0), 8, RAM, 0,
                            _rel("zero", 4), 8, lambda L: L["payload"] - L["w6"], RAM + 0x100, 0])
    table = _parse(image, labels["table"], labels["limit"])
    assert table.partial and len(table.entries) == 1 and "different shapes" in table.warnings[0]


def test_unknown_shape_and_short_tails():
    image, labels = _table([_rel("zero", 0), 6, RAM, 0])
    table = _parse(image, labels["table"], labels["limit"])
    assert table.partial and "no known shape" in table.warnings[0]
    image, labels = _table([_rel("zero", 0), 8, RAM, 0, 0x55])
    table = _parse(image, labels["table"], labels["limit"])
    assert table.partial and not table.entries and "no known shape" in table.warnings[0]  # nothing valid follows
    table = _parse(image, labels["table"], labels["limit"], names={labels["zero"]: "__iar_zero_init3"})
    assert table.partial and len(table.entries) == 1 and "cannot hold a record" in table.warnings[0]
    image, labels = _table([0x7000000, 8, RAM, 0])
    table = _parse(image, labels["table"], labels["limit"])
    assert table.partial and "not code" in table.warnings[0]


def test_named_routine_statuses():
    image, labels = _table([_rel("zero", 0), 6, RAM, 8, BASE, 0x2000000, RAM + 0x100, 8, 0x30000000, 0,
                            _rel("copy", 10), 8, lambda L: L["payload"] - L["w12"], lambda L: L["payload"], 0],
                           extra=[Region(0x30000000, bytes(8), writable=True)])
    names = {labels["zero"]: "__iar_zero_init3", labels["copy"]: "__iar_copy_init3"}
    table = _parse(image, labels["table"], labels["limit"], names=names)
    assert [e.status for e in table.entries] == [INVALID, OVERLAPS_FILE, TOO_LARGE, BACKED, IN_PLACE]
    with pytest.raises(ParseError):
        _parse(image, labels["table"], labels["limit"], names=names, strict=True)


def test_named_record_without_terminator():
    image, labels = _table([_rel("zero", 0), 8, RAM])
    names = {labels["zero"]: "__iar_zero_init3"}
    table = _parse(image, labels["table"], labels["limit"], names=names)
    assert table.partial and "does not decode" in table.warnings[0]


def test_records_without_items_or_a_copy_from_outside():
    image, labels = _table([_rel("zero", 0), 0])
    assert "no known shape" in _parse(image, labels["table"], labels["limit"]).warnings[0]
    image, labels = _table([_rel("copy", 0), 8, 0x10000000, RAM, 0])
    assert _parse(image, labels["table"], labels["limit"]).partial


def test_bounds():
    image, labels = _table([_rel("zero", 0), 8, RAM, 0])
    table = labels["table"]
    for base, limit in ((table + 2, table + 18), (table, table + 4), (table + 8, table),
                        (BASE - 0x100, BASE - 0x80), (0, 0x20000)):
        with pytest.raises(ParseError):
            _parse(image, base, limit)
    with pytest.raises(TypeError):
        iar.parse_table(image, table, None, _classify(image), Budget(), anchor="t", strict=False, max_region=1)


# --------------------------------------------------------------------------- scans


def _chain(records: int, *, overlap: bool = False):
    asm = Asm()
    iar_zero_routine(asm, "zero")
    asm.align(4)
    asm.label("table")
    for index in range(records):
        asm.label(f"r{index}")
        asm.word(lambda L, h=f"r{index}": (L["zero"] | 1) - L[h])
        asm.word(4)
        asm.word(RAM if overlap else RAM + 4 * index)
        asm.word(0)
    asm.label("limit")
    data, labels = asm.assemble(BASE)
    return MemoryImage([Region(BASE, data, executable=True)]), labels


def _scan(image, labels, **kwargs):
    return iar.parse_table(image, labels["table"], labels["limit"], _classify(image), kwargs.pop("budget", Budget()),
                           anchor="scan", strict=True, max_region=1 << 20, **kwargs)


def test_scans_share_the_item_walks():
    image, labels = _chain(4)
    memo = iar.ScanMemo()
    assert len(_scan(image, labels, memo=memo).entries) == 4
    assert len(memo.walks) >= 4
    shorter = dict(labels, limit=labels["r2"])
    assert len(_scan(image, shorter, memo=memo).entries) == 2
    with pytest.raises(ParseError, match="no known shape"):
        _scan(image, dict(labels, limit=labels["r1"] + 8), memo=memo)  # the limit cuts the second record


def test_scans_refuse_long_tables_and_overlapping_items():
    image, labels = _chain(iar.MAX_SCAN_RECORDS + 1)
    with pytest.raises(ParseError, match="more than"):
        _scan(image, labels)
    assert len(_parse(image, labels["table"], labels["limit"]).entries) == iar.MAX_SCAN_RECORDS + 1
    image, labels = _chain(2, overlap=True)
    with pytest.raises(ParseError, match="writes RAM"):
        _scan(image, labels)
    assert len(_parse(image, labels["table"], labels["limit"]).entries) == 2


def test_the_check_runs_before_entries_are_built():
    image, labels = _chain(3)
    calls = []

    def refuse():
        calls.append(1)
        raise ParseError("no code walks it")

    with pytest.raises(ParseError, match="no code walks it"):
        _scan(image, labels, check=refuse)
    assert calls == [1]
    with pytest.raises(ParseError):
        _scan(image, dict(labels, limit=labels["r1"] + 4), check=refuse)  # the walk fails first
    assert calls == [1]


def test_walks_are_charged_and_cancellable(monkeypatch):
    image, labels = _chain(3)
    with pytest.raises(LimitError):
        _scan(image, labels, budget=Budget(entries=4))
    with pytest.raises(LimitError):
        _scan(image, labels, budget=Budget(entries=4), memo=iar.ScanMemo())
    monkeypatch.setattr(iar, "POLL_STEPS", 2)
    with pytest.raises(AnalysisCancelled):
        _scan(image, labels, should_cancel=lambda: True)
