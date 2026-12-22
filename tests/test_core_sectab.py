"""CMSIS copy and zero tables and the NXP global section table: symbols, startup code and the count unit."""

from __future__ import annotations

import pytest

import fwgen
from fwgen import Asm, T16, thumb_ldr, w32
from ram_init_recover.core import recover, sectab
from ram_init_recover.core.errors import LimitError
from ram_init_recover.core.image import MemoryImage, Region
from ram_init_recover.core.lz import load_payloads
from ram_init_recover.core.model import COPY, GNU, PATTERN, SYMBOL, ZERO, AnalysisOptions, Budget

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
