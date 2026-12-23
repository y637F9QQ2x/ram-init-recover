"""GNU startup: linker-script symbols and reset-handler literal loads."""

from __future__ import annotations

import pytest

import fwgen
from fwgen import Asm, T16, thumb_ldr
from ram_init_recover.core import gcc, recover
from ram_init_recover.core.image import MemoryImage, Region
from ram_init_recover.core.model import (BACKED, COPY, FAILED, IN_PLACE, INVALID, OK, PATTERN, SKIPPED, SYMBOL,
                                         ZERO, AnalysisOptions, Budget)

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


# --------------------------------------------------------------------------- linker scripts that alias families


def _alias_image() -> MemoryImage:
    """16 bytes of ``.data`` start values at ``BASE + 0x300``; ``.bss`` mapped without file data."""
    return MemoryImage([Region(BASE, bytes(0x300) + bytes(range(1, 17)) + bytes(0xF0))],
                       unbacked=[(RAM + 0x10, RAM + 0x110)])


#: As an STM32CubeIDE ELF exposes them: the ST names and the CMSIS names of the same ``.bss``.
CUBE_IDE = {"_sidata": [BASE + 0x300], "_sdata": [RAM], "_edata": [RAM + 0x10], "_sbss": [RAM + 0x10],
            "_ebss": [RAM + 0x110], "__bss_start__": [RAM + 0x10], "__bss_end__": [RAM + 0x110]}
#: As an ASF4 ELF exposes them: the ASF names, and ``_sbss``/``_ebss`` beside ``_szero``/``_ezero``.
ASF4 = {"_etext": [BASE + 0x300], "_srelocate": [RAM], "_erelocate": [RAM + 0x10], "_szero": [RAM + 0x10],
        "_ezero": [RAM + 0x110], "_sbss": [RAM + 0x10], "_ebss": [RAM + 0x110]}


@pytest.mark.parametrize("symbols, anchors", [
    (CUBE_IDE, ["symbols _sidata, _sdata, _edata, _sbss, _ebss"]),
    (ASF4, ["symbols _sbss, _ebss", "symbols _etext, _srelocate, _erelocate"]),
], ids=["stm32cubeide", "asf4"])
def test_aliased_symbol_families_name_each_range_once(symbols, anchors):
    image = _alias_image()
    tables, warnings = gcc.from_symbols(symbols, image, max_region=MAX)
    assert not warnings and [t.anchor for t in tables] == anchors
    assert sorted((e.kind, e.dst, e.size) for t in tables for e in t.entries) == [(COPY, RAM, 0x10),
                                                                                   (ZERO, RAM + 0x10, 0x100)]
    assert all([e.index for e in t.entries] == list(range(len(t.entries))) for t in tables)
    recovery = recover.analyze(image, symbols=symbols, name_at=None, entries=[], default_thumb=True,
                               options=AnalysisOptions())
    assert sorted((e.kind, e.dst) for e in recovery.applicable) == [(COPY, RAM), (ZERO, RAM + 0x10)]
    assert not any("overlapping RAM" in w for w in recovery.warnings)
    plans = recover.plan(recovery)
    assert sorted(p.start for p in plans) == [RAM, RAM + 0x10]  # one region per destination
    assert [p.data for p in plans if p.start == RAM] == [bytes(range(1, 17))]


def test_families_that_name_different_ranges_are_all_kept():
    image = _alias_image()
    symbols = dict(CUBE_IDE, __bss_start__=[RAM + 0x10], __bss_end__=[RAM + 0x100])  # a different .bss end
    tables, _warnings = gcc.from_symbols(symbols, image, max_region=MAX)
    assert [(e.kind, e.dst, e.size) for t in tables for e in t.entries] == [
        (COPY, RAM, 0x10), (ZERO, RAM + 0x10, 0x100), (ZERO, RAM + 0x10, 0xF0)]
    symbols = dict(CUBE_IDE, __etext=[BASE + 0x300], __data_start__=[RAM], __data_end__=[RAM + 0x10])
    tables, _warnings = gcc.from_symbols(symbols, image, max_region=MAX)
    assert len(tables) == 1 and len(tables[0].entries) == 2  # the CMSIS family repeats the ST ranges only


def test_a_symbol_with_several_addresses_skips_only_the_range_it_bounds():
    image = MemoryImage([Region(BASE, bytes(0x100))])
    tables, warnings = gcc.from_symbols({"_sidata": [BASE, BASE + 4], "_sdata": [RAM], "_edata": [RAM + 4],
                                         "_sbss": [RAM + 4], "_ebss": [RAM + 8]}, image, max_region=MAX)
    assert warnings == ["_sidata names 2 addresses, so it is not used; the ST range it bounds is skipped"]
    assert [(e.kind, e.status) for e in tables[0].entries] == [(ZERO, OK)]  # the rest of the family is used


# --------------------------------------------------------------------------- flip-link: the stack below the data


@pytest.mark.parametrize("order", fwgen.GNU_ORDERS)
def test_flipped_layout_reset_handler(order):
    fw = fwgen.gnu_firmware(order=order, flip=True)
    image = fw.image()
    sp = RAM + 0x1000
    table, warnings = gcc.match_startup(image, fw.labels["Reset_Handler"], True, sp, Budget(), max_region=MAX)
    assert not warnings and table is not None
    assert _ram(_loaded(table, image)) == fw.ram()
    recovery = recover.analyze(image, symbols=fw.symbol_map(), name_at=fw.name_at(), entries=[], default_thumb=True,
                               options=AnalysisOptions())
    assert fwgen.ram_after(recovery, fw) == fw.ram()


def test_flipped_layout_rules():
    sp = RAM + 0x1000
    cases = (
        ([sp, sp + 0x40, "init", sp + 0x40, sp + 0x100], [(COPY, sp, 0x40), (ZERO, sp + 0x40, 0xC0)]),
        ([sp + 8, sp + 0x48, "init", sp + 0x48, sp + 0x100], [(COPY, sp + 8, 0x40), (ZERO, sp + 0x48, 0xB8)]),
        ([sp + 0x40, sp + 0x80, sp, sp + 0x40, "init"], [(COPY, sp, 0x40), (ZERO, sp + 0x40, 0x40)]),  # .bss first
        ([sp, sp + 0x40, "init", sp - 0x40, sp + 0x100], [(COPY, sp, 0x40)]),  # a zero range from below the stack
    )
    for values, expected in cases:
        image, labels = _routine(values)
        table, warnings = gcc.match_startup(image, labels["start"], True, sp, Budget(), max_region=MAX)
        assert not warnings and [(e.kind, e.dst, e.size) for e in table.entries] == expected, values
    image, labels = _routine(["init", sp, sp, sp, sp + 0x40])  # an empty .data at the stack pointer
    table, _ = gcc.match_startup(image, labels["start"], True, sp, Budget(), max_region=MAX)
    assert [(e.kind, e.status) for e in table.entries] == [(COPY, SKIPPED), (ZERO, OK)]


@pytest.mark.parametrize("values", [
    [RAM + 0x1100, RAM + 0x1140, "init", RAM + 0x1140, RAM + 0x1200],  # .data far above the stack pointer
    [RAM + 0xF00, RAM + 0x1040, "init"],                                # .data across the stack pointer
], ids=["far-above", "across"])
def test_a_copy_that_fits_only_without_the_stack_pointer_is_reported(values):
    sp = RAM + 0x1000
    image, labels = _routine(values)
    table, warnings = gcc.match_startup(image, labels["start"], True, sp, Budget(), max_region=MAX)
    assert table is None and len(warnings) == 1
    assert f"does not fit the initial stack pointer {sp:#x}" in warnings[0] and "nothing is applied" in warnings[0]
    assert gcc.match_startup(image, labels["start"], True, None, Budget(), max_region=MAX)[0] is not None


def test_a_copy_that_fits_only_without_the_stack_pointer_is_quiet_when_the_symbols_name_it():
    sp = RAM + 0x1000
    image, labels = _routine([RAM + 0x1100, RAM + 0x1140, "init", RAM + 0x1140, RAM + 0x1200])
    init = labels["init"]
    named = {(COPY, init, RAM + 0x1100, 0x40), (ZERO, -1, RAM + 0x1140, 0xC0)}
    assert gcc.match_startup(image, labels["start"], True, sp, Budget(), max_region=MAX, known=named) == (None, [])
    table, warnings = gcc.match_startup(image, labels["start"], True, sp, Budget(), max_region=MAX,
                                        known={(COPY, init, RAM + 0x1100, 0x40)})  # the zero range is not named
    assert table is None and "does not fit the initial stack pointer" in warnings[0]
    # end to end: the symbols name exactly what the startup code writes, so nothing is reported
    symbols = {"_sidata": [init], "_sdata": [RAM + 0x1100], "_edata": [RAM + 0x1140], "_sbss": [RAM + 0x1140],
               "_ebss": [RAM + 0x1200]}
    ctx = recover._Context(image, None, True, AnalysisOptions(), None, None)
    ctx.vector = (sp, labels["start"] | 1)
    warnings = []
    tables = recover._gnu_tables(ctx, symbols, [labels["start"] | 1], [], warnings)
    assert warnings == [] and [(e.kind, e.dst, e.status) for t in tables for e in t.entries] == [
        (COPY, RAM + 0x1100, OK), (ZERO, RAM + 0x1140, OK)]
    del symbols["_sbss"], symbols["_ebss"]  # the zero range the code clears is named by nothing: reported
    warnings = []
    recover._gnu_tables(ctx, symbols, [labels["start"] | 1], [], warnings)
    assert any("does not fit the initial stack pointer" in w for w in warnings)
