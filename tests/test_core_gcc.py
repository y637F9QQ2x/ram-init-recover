"""GNU startup: linker-script symbols and reset-handler literal loads."""

from __future__ import annotations

import pytest

import fwgen
from fwgen import Asm, T16, thumb_ldr
from ram_init_recover.core import gcc
from ram_init_recover.core.image import MemoryImage, Region
from ram_init_recover.core.model import (BACKED, COPY, FAILED, IN_PLACE, INVALID, OK, PATTERN, SKIPPED, SYMBOL,
                                         ZERO, Budget)

BASE = 0x08000000
RAM = 0x20000000
MAX = 1 << 24


def _ram(table):
    return {e.dst: e.data if e.data is not None else bytes(e.size) for e in table.entries if e.applicable}


def _loaded(table, image):
    from ram_init_recover.core.lz import load_payloads
    return load_payloads(table, image, Budget(), max_region=MAX)


@pytest.mark.parametrize("order", fwgen.GNU_ORDERS)
def test_symbol_families(order):
    fw = fwgen.gnu_firmware(order=order, symbols=True)
    image = fw.image()
    tables, warnings = gcc.from_symbols(fw.symbol_map(), image, max_region=MAX)
    assert not warnings and len(tables) == 1
    table = _loaded(tables[0], image)
    assert [(e.kind, e.evidence, e.status) for e in table.entries] == [(COPY, SYMBOL, OK), (ZERO, SYMBOL, OK)]
    assert _ram(table) == fw.ram() and table.anchor.startswith("symbols ")
    assert table.entries[0].entry_addr == fw.labels["data_init"]


def test_symbol_edge_cases():
    image = MemoryImage([Region(BASE, bytes(0x100)), Region(0x30000000, bytes(0x40), writable=True)])
    tables, warnings = gcc.from_symbols({"_sidata": [BASE], "_sdata": [BASE], "_edata": [BASE + 0x10],
                                         "_sbss": [RAM + 0x40], "_ebss": [RAM + 0x40]}, image, max_region=MAX)
    assert [e.status for e in tables[0].entries] == [IN_PLACE, SKIPPED]
    tables, _ = gcc.from_symbols({"__etext": [BASE], "__data_start__": [0x30000000], "__data_end__": [0x30000040],
                                  "__bss_start__": [RAM + 8], "__bss_end__": [RAM]}, image, max_region=MAX)
    assert [e.status for e in tables[0].entries] == [BACKED, INVALID]
    tables, _ = gcc.from_symbols({"_sidata": [0x9000000], "_sdata": [RAM], "_edata": [RAM - 4]}, image,
                                 max_region=MAX)
    assert tables[0].entries[0].status == INVALID
    tables, _ = gcc.from_symbols({"_sidata": [0x9000000], "_sdata": [RAM], "_edata": [RAM + 4]}, image,
                                 max_region=MAX)
    assert tables[0].entries[0].status == FAILED
    tables, warnings = gcc.from_symbols({"_sidata": [BASE, BASE + 4], "_sdata": [RAM], "_edata": [RAM + 4],
                                         "_sbss": [RAM + 4], "_ebss": [RAM + 8]}, image, max_region=MAX)
    assert "2 addresses" in warnings[0] and [e.kind for e in tables[0].entries] == [ZERO]
    assert gcc.from_symbols({"_edata": [RAM]}, image, max_region=MAX) == ([], [])
    assert gcc.from_symbols({"_sdata": [RAM]}, image, max_region=MAX) == ([], [])


@pytest.mark.parametrize("order", fwgen.GNU_ORDERS)
@pytest.mark.parametrize("vector", [True, False])
def test_reset_handler_orders(order, vector):
    fw = fwgen.gnu_firmware(order=order, vector=vector)
    image = fw.image()
    sp = RAM + 0x20000 if vector else None
    table, warnings = gcc.match_startup(image, fw.labels["Reset_Handler"], True, sp, Budget(), max_region=MAX)
    assert not warnings and table is not None
    table = _loaded(table, image)
    assert _ram(table) == fw.ram() and {e.evidence for e in table.entries} == {PATTERN}
    assert table.base == fw.labels["Reset_Handler"] and table.anchor.startswith("startup code")


def test_second_data_bank():
    fw = fwgen.gnu_firmware(order="st_new", ccm=True)
    image = fw.image()
    table, _ = gcc.match_startup(image, fw.labels["Reset_Handler"], True, RAM + 0x20000, Budget(), max_region=MAX)
    table = _loaded(table, image)
    assert [e.kind for e in table.entries] == [COPY, COPY, ZERO] and _ram(table) == fw.ram()


def _routine(values):
    asm = Asm()
    asm.label("start")
    for index, value in enumerate(values):
        thumb_ldr(asm, index % 8, value)
    asm.t16(T16.BX_LR)
    asm.pool()
    asm.label("init")
    asm.raw(bytes(range(256)) * 2)
    data, labels = asm.assemble(BASE)
    return MemoryImage([Region(BASE, data, executable=True)]), labels


def test_stack_pointer_check():
    image, labels = _routine([RAM, RAM + 0x40, "init", RAM + 0x40, RAM + 0x80])
    sp = RAM + 0x60
    table, _ = gcc.match_startup(image, labels["start"], True, sp, Budget(), max_region=MAX)
    assert table is not None and [e.kind for e in table.entries] == [COPY]  # the zero range ends above the stack
    table, _ = gcc.match_startup(image, labels["start"], True, RAM + 0x30, Budget(), max_region=MAX)
    assert table is None
    table, _ = gcc.match_startup(image, labels["start"], True, RAM + 0x8000000, Budget(), max_region=MAX)
    assert table is None  # more than 64 MiB below the stack pointer


def test_ambiguous_and_overlapping_candidates():
    # two triples share loads and both have a zero pair after them
    image, labels = _routine([RAM, RAM + 0x40, "init", RAM + 0x40, RAM + 0x80, RAM + 0x100, RAM + 0x200])
    table, warnings = gcc.match_startup(image, labels["start"], True, None, Budget(), max_region=MAX)
    assert table is None and "more than one copy loop" in warnings[0]
    image, labels = _routine([RAM, RAM + 0x40, "init", RAM + 0x20, RAM + 0x80])
    table, warnings = gcc.match_startup(image, labels["start"], True, None, Budget(), max_region=MAX)
    assert table is None and "overlapping" in warnings[0]


def test_triples_that_do_not_qualify():
    for values in ([RAM, RAM + 0x40, RAM + 0x80],          # nothing from the file
                   ["init", RAM + 0x40, RAM],             # start above end
                   [RAM + 2, RAM + 0x42, "init"],          # unaligned RAM
                   [lambda L: L["init"] + 2, RAM, RAM + 4],  # unaligned source
                   ["init", RAM, RAM + 0x10000],          # the source is shorter than the range
                   [RAM, "init", "start"]):                # two addresses in the file
        image, labels = _routine(values)
        assert gcc.match_startup(image, labels["start"], True, None, Budget(), max_region=MAX) == (None, [])
    image, labels = _routine([0x07FFFFF0, 0x08000100, "init"])  # the range covers the flash
    assert gcc.match_startup(image, labels["start"], True, None, Budget(), max_region=MAX)[0] is None


def test_empty_zero_pair_and_large_ranges():
    image, labels = _routine(["init", RAM, RAM + 0x40, RAM + 0x40, RAM + 0x40])
    table, _ = gcc.match_startup(image, labels["start"], True, None, Budget(), max_region=MAX)
    assert [e.status for e in table.entries] == [OK, SKIPPED]
    image, labels = _routine(["init", RAM, RAM + 0x100, RAM + 0x100, RAM + 0x2000000])
    table, _ = gcc.match_startup(image, labels["start"], True, None, Budget(), max_region=MAX)
    assert [e.status for e in table.entries] == [OK, "too-large"]



def test_asf_and_cortex_m_rt_symbol_families():
    fw = fwgen.gnu_firmware(order="st_new")
    image = fw.image()
    init = fw.labels["data_init"]
    for names in (gcc.ASF_SYMBOLS, gcc.CORTEX_M_RT_SYMBOLS):
        symbols = dict(zip(names, ([init], [RAM], [RAM + 0x60], [RAM + 0x60], [RAM + 0x180])))
        tables, warnings = gcc.from_symbols(symbols, image, max_region=MAX)
        assert not warnings and _ram(_loaded(tables[0], image)) == fw.ram(), names


def test_zero_pair_before_the_copy_and_empty_data():
    image, labels = _routine([RAM + 0x40, RAM + 0x80, RAM, RAM + 0x40, "init"])  # .bss first (cortex-m-rt)
    table, _ = gcc.match_startup(image, labels["start"], True, None, Budget(), max_region=MAX)
    assert [(e.kind, e.dst, e.size) for e in table.entries] == [(COPY, RAM, 0x40), (ZERO, RAM + 0x40, 0x40)]
    image, labels = _routine(["init", RAM, RAM, RAM, RAM + 0x40])  # empty .data, then .bss
    table, _ = gcc.match_startup(image, labels["start"], True, None, Budget(), max_region=MAX)
    assert [(e.kind, e.status) for e in table.entries] == [(COPY, SKIPPED), (ZERO, OK)]
    image, labels = _routine(["init", RAM, RAM, RAM + 0x10, RAM + 0x10])  # empty .data and an empty pair
    assert gcc.match_startup(image, labels["start"], True, None, Budget(), max_region=MAX) == (None, [])
