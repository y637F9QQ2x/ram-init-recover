"""CMSIS copy and zero tables and the NXP global section table: symbols, startup code and the count unit."""

from __future__ import annotations

import pytest

import fwgen
from fwgen import Asm, T16, thumb_ldr, w32
from ram_init_recover.core import recover, sectab
from ram_init_recover.core.errors import LimitError
from ram_init_recover.core.image import MemoryImage, Region
from ram_init_recover.core.lz import load_payloads
from ram_init_recover.core.model import COPY, GNU, OK, PATTERN, SYMBOL, ZERO, AnalysisOptions, Budget

BASE = 0x08000000
RAM = 0x20000000
MAX = 1 << 24
LAYOUTS = [("cmsis", sectab.WORDS), ("cmsis", sectab.BYTES), ("nxp", sectab.BYTES)]
IDS = ["cmsis-words", "cmsis-bytes", "nxp"]


def _ram(table, image):
    table = load_payloads(table, image, Budget(), max_region=MAX)
    return {e.dst: e.data if e.data is not None else bytes(e.size) for e in table.entries if e.applicable}


def _analyze(fw, symbols=None, image=None):
    return recover.analyze(image or fw.image(), symbols=fw.symbol_map() if symbols is None else symbols,
                           name_at=fw.name_at(), entries=[], default_thumb=True, options=AnalysisOptions())


@pytest.mark.parametrize("layout, unit", LAYOUTS, ids=IDS)
def test_tables_from_the_startup_code(layout, unit):
    fw = fwgen.section_table_firmware(layout=layout, unit=unit)
    image = fw.image()
    table, warnings = sectab.match_startup(image, fw.labels["Reset_Handler"], True, Budget(), max_region=MAX)
    assert not warnings and table.dialect == GNU and table.anchor_kind == PATTERN
    assert [e.kind for e in table.entries] == [COPY, COPY, ZERO] and {e.evidence for e in table.entries} == {PATTERN}
    assert ("word counts" if unit == sectab.WORDS else "byte sizes") in table.anchor
    assert table.base == fw.labels["copy_table"] and table.limit == fw.labels["zero_table_end"]
    assert [e.entry_addr for e in table.entries] == [fw.labels["copy_table"], fw.labels["copy_table"] + 12,
                                                     fw.labels["zero_table"]]
    assert _ram(table, image) == fw.ram()
    recovery = _analyze(fw)
    assert fwgen.ram_after(recovery, fw) == fw.ram() and not recovery.warnings
    manual = recover.scan_startup_at(image, fw.labels["Reset_Handler"] | 1, name_at=None, default_thumb=True,
                                     options=AnalysisOptions())
    assert fwgen.ram_after(manual, fw) == fw.ram()


@pytest.mark.parametrize("layout, unit", LAYOUTS, ids=IDS)
def test_tables_from_the_symbols(layout, unit):
    fw = fwgen.section_table_firmware(layout=layout, unit=unit, symbols=True)
    image = fw.image()
    tables, warnings = sectab.from_symbols(fw.symbol_map(), image, Budget(), max_region=MAX)
    assert not warnings and len(tables) == 1 and tables[0].anchor_kind == SYMBOL
    assert tables[0].anchor.startswith("symbols ") and ("NXP" if layout == "nxp" else "CMSIS") in tables[0].anchor
    assert _ram(tables[0], image) == fw.ram()
    recovery = _analyze(fw)
    assert fwgen.ram_after(recovery, fw) == fw.ram() and not recovery.warnings
    assert {e.evidence for e in recovery.entries} == {SYMBOL}


def test_counts_that_fit_both_units_are_reported_not_applied():
    fw = fwgen.section_table_firmware(unit=sectab.WORDS, data_size=0x40, bss_size=0x120)
    image = fw.image()
    table, warnings = sectab.match_startup(image, fw.labels["Reset_Handler"], True, Budget(), max_region=MAX)
    assert table is None and "decode both with word counts and with byte sizes" in warnings[0]
    recovery = _analyze(fw)
    assert not recovery.entries and any("decode both" in w for w in recovery.warnings)
    fw = fwgen.section_table_firmware(unit=sectab.WORDS, data_size=0x40, bss_size=0x120, symbols=True)
    tables, warnings = sectab.from_symbols(fw.symbol_map(), fw.image(), Budget(), max_region=MAX)
    assert tables == [] and "decode both" in warnings[0] and "nothing is applied" in warnings[0]


def test_single_section_symbols_decide_the_unit_and_their_ranges_are_listed_once():
    fw = fwgen.section_table_firmware(unit=sectab.WORDS, data_size=0x40, bss_size=0x120, symbols=True)
    symbols = dict(fw.symbol_map(), __etext=[fw.labels["data_init"]], __data_start__=[RAM],
                   __data_end__=[RAM + 0x40], __bss_start__=[RAM + 0x40], __bss_end__=[RAM + 0x160])
    image = fw.image()
    known = {(RAM, RAM + 0x40), (RAM + 0x40, RAM + 0x160)}
    tables, warnings = sectab.from_symbols(symbols, image, Budget(), max_region=MAX, known=known)
    assert not warnings and "word counts" in tables[0].anchor
    recovery = _analyze(fw, symbols)
    assert fwgen.ram_after(recovery, fw) == fw.ram() and not recovery.warnings
    assert sorted(e.dst for e in recovery.entries) == [fwgen.SECOND_BANK, RAM, RAM + 0x40]  # each range once
    # symbols that name a different .data than the table: the symbols win and the table is reported
    fw = fwgen.section_table_firmware(unit=sectab.WORDS, symbols=True)
    symbols = dict(fw.symbol_map(), __etext=[fw.labels["data_init"]], __data_start__=[RAM],
                   __data_end__=[RAM + 0x20])
    recovery = _analyze(fw, symbols)
    assert any("and the linker symbols disagree; the symbols are used" in w for w in recovery.warnings)


def test_symbol_edge_cases():
    fw = fwgen.section_table_firmware(symbols=True)
    image = fw.image()
    symbols = fw.symbol_map()
    copy, zero, end = fw.labels["copy_table"], fw.labels["zero_table"], fw.labels["zero_table_end"]
    tables, warnings = sectab.from_symbols(dict(symbols, __copy_table_start__=[copy, copy + 4]), image, Budget(),
                                           max_region=MAX)
    assert "__copy_table_start__ names 2 addresses" in warnings[0]
    assert [e.kind for e in tables[0].entries] == [ZERO]  # the zero table alone
    tables, warnings = sectab.from_symbols({"__copy_table_start__": [copy], "__zero_table_end__": [end]}, image,
                                           Budget(), max_region=MAX)
    assert tables == [] and "no complete table bounds" in warnings[0]
    tables, warnings = sectab.from_symbols(dict(symbols, __copy_table_end__=[zero - 4]), image, Budget(),
                                           max_region=MAX)
    assert tables == [] and "are not whole records in the file" in warnings[0]
    tables, warnings = sectab.from_symbols({"__data_section_table": [copy], "__data_section_table_end": [zero]},
                                           image, Budget(), max_region=MAX)
    assert [e.kind for e in tables[0].entries] == [COPY, COPY] and not warnings
    tables, warnings = sectab.from_symbols({"__data_section_table": [copy], "__data_section_table_end": [copy]},
                                           image, Budget(), max_region=MAX)
    assert tables == [] and warnings == [f"the NXP section tables at {copy:#x} are empty"]
    tables, warnings = sectab.from_symbols({"__zero_table_start__": [-8], "__zero_table_end__": [0]}, image,
                                           Budget(), max_region=MAX)
    assert tables == [] and "not whole records" in warnings[0]
    # word counts that would read past the file and byte sizes that are not whole words: neither unit fits
    bad = MemoryImage([Region(BASE, w32(BASE + 0x20) + w32(RAM) + w32(0x40001) + bytes(0x40))])
    tables, warnings = sectab.from_symbols({"__copy_table_start__": [BASE], "__copy_table_end__": [BASE + 12]}, bad,
                                           Budget(), max_region=MAX)
    assert tables == [] and "decode neither" in warnings[0]


def _routine(values, words):
    """A routine that loads ``values`` (labels: ``data``, the start of ``words``), then the table ``words`` (each an
    integer or ``"payload"``) and 256 bytes of payload."""
    asm = Asm()
    asm.label("start")
    for index, value in enumerate(values):
        thumb_ldr(asm, index % 8, value)
    asm.t16(T16.BX_LR)
    asm.pool()
    asm.label("data")
    asm.raw(lambda L: b"".join(w32(L["payload"] if w == "payload" else w) for w in words), 4 * len(words))
    asm.label("payload")
    asm.raw(bytes(range(1, 256)) + b"\x01")
    data, _labels = asm.assemble(BASE)
    return MemoryImage([Region(BASE, data, executable=True)])


def _at(offset):
    return lambda L: L["data"] + offset


def _match(values, words):
    return sectab.match_startup(_routine(values, words), BASE, True, Budget(), max_region=MAX)


BOUNDS = [_at(0), _at(12), _at(12), _at(20)]


def test_startup_code_candidates_that_do_not_qualify():
    table, warnings = _match(BOUNDS, ["payload", RAM, 0x10, RAM + 0x20, 0x10])
    assert table is not None and not warnings and [e.size for e in table.entries] == [0x10, 0x10]
    assert "byte sizes" in table.anchor  # 0x10 words would overlap the fill
    for words in (["payload", 0x40000000, 0x10, RAM + 0x40, 0x10],   # a peripheral destination
                  ["payload", 0xE0000000, 0x10, RAM + 0x40, 0x10],   # a system destination
                  ["payload", RAM + 2, 0x10, RAM + 0x40, 0x10],      # an unaligned destination
                  ["payload", RAM, 0x80, RAM + 0x20, 0x10],          # the copy and the fill overlap either way
                  ["payload", BASE, 0x10, RAM + 0x40, 0x10],         # a destination in the file
                  [0x30000000, RAM, 0x10, RAM + 0x40, 0x10],         # a source outside the file
                  ["payload", RAM, 0, RAM + 0x40, 0]):               # nothing to write
        assert _match(BOUNDS, words) == (None, []), words
    # the copy table bounds alone, or zero bounds that are no whole records, are not a table
    assert _match(BOUNDS[:2], ["payload", RAM, 0x10, RAM + 0x40, 0x10]) == (None, [])
    assert _match(BOUNDS[:2] + [_at(18)], ["payload", RAM, 0x10, RAM + 0x40, 0x10]) == (None, [])
    assert _match([_at(0), _at(0), _at(12), _at(20)], ["payload", RAM, 0x10, RAM + 0x40, 0x10])[0] is None


def test_two_zero_tables_after_one_copy_table_are_ambiguous():
    words = ["payload", RAM, 0x10, RAM + 0x40, 0x10, RAM + 0x100, 0x10]
    table, warnings = _match([_at(0), _at(12), _at(20), _at(28)], words)
    assert table is None and "more than one zero table" in warnings[0]


def test_the_entry_budget_bounds_the_work():
    fw = fwgen.section_table_firmware()
    with pytest.raises(LimitError):
        sectab.match_startup(fw.image(), fw.labels["Reset_Handler"], True, Budget(entries=1), max_region=MAX)


def _two_routines(gnu_values, section_values, words):
    """Routine ``gnu`` loads ``gnu_values``, routine ``sect`` loads ``section_values`` (as in :func:`_routine`); then
    the table ``words`` and 256 bytes of payload.  Returns the image and the labels."""
    asm = Asm()
    for name, values in (("gnu", gnu_values), ("sect", section_values)):
        asm.label(name)
        for index, value in enumerate(values):
            thumb_ldr(asm, index % 8, value)
        asm.t16(T16.BX_LR)
        asm.pool()
    asm.label("data")
    asm.raw(lambda L: b"".join(w32(L["payload"] if w == "payload" else w) for w in words), 4 * len(words))
    asm.label("payload")
    asm.raw(bytes(range(1, 256)) + b"\x01")
    data, labels = asm.assemble(BASE)
    return MemoryImage([Region(BASE, data, executable=True)]), labels


def _analyze_routines(image, labels):
    return recover.analyze(image, symbols={}, name_at=None, entries=[labels["gnu"] | 1, labels["sect"] | 1],
                           default_thumb=True, options=AnalysisOptions())


def test_rejected_section_candidates_do_not_spend_the_budget_of_the_copy_loops(monkeypatch):
    gnu = ["payload", RAM, RAM + 0x10, RAM + 0x10, RAM + 0x20]
    rejected = ["payload", 0x40000000, 0x10, RAM + 0x200, 0x10]  # a peripheral destination: not a section table
    image, labels = _two_routines(gnu, BOUNDS, rejected)
    small = Budget.fresh

    def tiny(self, instructions=1 << 20):
        later = small(self, instructions)
        later.entries = 1  # the rejected candidate spends it
        return later

    monkeypatch.setattr(Budget, "fresh", tiny)
    recovery = _analyze_routines(image, labels)
    assert [(e.kind, e.dst, e.status) for e in recovery.entries] == [(COPY, RAM, OK), (ZERO, RAM + 0x10, OK)]
    assert [e.dst for e in recovery.applicable] == [RAM, RAM + 0x10]
    assert "entries work budget ran out" in recovery.budget_note


def test_a_rejected_candidate_is_charged_for_its_first_records_only():
    words = ["payload", 0x40000000, 0x10] + [0] * (3 * 9) + [RAM + 0x200, 0x10]  # 10 copy records, rejected
    image = _routine([_at(0), _at(120), _at(120), _at(128)], words)
    budget = Budget()
    assert sectab.match_startup(image, BASE, True, budget, max_region=MAX) == (None, [])
    assert Budget().entries - budget.entries == 2


def test_section_tables_from_code_that_disagree_with_a_copy_loop_are_not_applied():
    gnu = ["payload", RAM, RAM + 0x40, RAM + 0x40, RAM + 0x80]
    overlapping = ["payload", RAM + 0x30, 0x10, RAM + 0x50, 0x10]  # byte sizes: RAM + 0x30 and RAM + 0x50
    image, labels = _two_routines(gnu, BOUNDS, overlapping)
    assert sectab.match_startup(image, labels["sect"], True, Budget(), max_region=MAX)[0] is not None
    recovery = _analyze_routines(image, labels)
    assert not recovery.entries
    assert "startup routines disagree about the RAM they initialize; nothing is applied from them" in \
        recovery.warnings
    # tables of two routines that write separate RAM are both applied
    image, labels = _two_routines(gnu, BOUNDS, ["payload", RAM + 0x100, 0x10, RAM + 0x120, 0x10])
    recovery = _analyze_routines(image, labels)
    assert sorted(e.dst for e in recovery.applicable) == [RAM, RAM + 0x40, RAM + 0x100, RAM + 0x120]
    assert not any("disagree" in w for w in recovery.warnings)


@pytest.mark.parametrize("copies, zeros", [(sectab.MAX_RECORDS + 1, 1), (1, sectab.MAX_RECORDS + 1)],
                         ids=["copy", "zero"])
def test_tables_past_the_record_cap_from_code_are_reported(copies, zeros):
    words = ["payload", RAM, 0x10] + [0] * (3 * (copies - 1)) + [RAM + 0x20, 0x10] + [0] * (2 * (zeros - 1))
    copy_end = 12 * copies
    image = _routine([_at(0), _at(copy_end), _at(copy_end), _at(copy_end + 8 * zeros)], words)
    table, warnings = sectab.match_startup(image, BASE, True, Budget(), max_region=MAX)
    assert table is None and len(warnings) == 1
    assert f"with more than {sectab.MAX_RECORDS} records in a table" in warnings[0] and "not read" in warnings[0]
    # the same tables within the cap are read
    words = ["payload", RAM, 0x10] + [0] * 3 + [RAM + 0x20, 0x10] + [0] * 2
    image = _routine([_at(0), _at(24), _at(24), _at(40)], words)
    table, warnings = sectab.match_startup(image, BASE, True, Budget(), max_region=MAX)
    assert table is not None and not warnings
