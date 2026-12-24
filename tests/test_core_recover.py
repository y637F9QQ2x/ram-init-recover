"""End to end on synthetic firmware: the recovered RAM equals what the startup code would write."""

from __future__ import annotations

import pytest

import fwgen
from fwgen import Asm, T16, Item
from ram_init_recover.core import recover
from ram_init_recover.core.errors import AnalysisCancelled
from ram_init_recover.core.image import MemoryImage, Region
from ram_init_recover.core.model import (ARMLINK, BACKED, COPY, GNU, IAR, LZ_COMPLEX, PATTERN, REGION_PREFIX,
                                         SELECTION, SYMBOL, AnalysisOptions, Budget, InitEntry, InitTable)

RAM = 0x20000000
OPTIONS = AnalysisOptions()


def _analyze(fw, *, symbols=None, image=None, default_thumb=None, entries=(), options=OPTIONS, **kwargs):
    return recover.analyze(image or fw.image(), symbols=symbols if symbols is not None else {},
                           name_at=kwargs.pop("name_at", None), entries=list(entries),
                           default_thumb=fw.thumb if default_thumb is None else default_thumb, options=options,
                           **kwargs)


def test_keil_style_cortex_m_with_format_a_and_zero_init():
    fw = fwgen.armlink_firmware(style="v7m", items=fwgen.default_items(RAM, 21, ("copy", "A", "zero", "null")))
    recovery = _analyze(fw)
    assert fwgen.ram_after(recovery, fw) == fw.ram()
    (table,) = recovery.tables
    assert table.dialect == ARMLINK and table.anchor_kind == PATTERN and "self-relative" in table.anchor
    assert dict(recovery.stats)["Applicable entries"] == "3" and not recovery.budget_note


def test_baseband_style_a32_with_format_b_and_no_vector_table():
    items = [Item("B", 0x800, 0x40000000, bytes(range(256)) * 8), Item("B", 0x300, 0x40001000, b"\x11" * 0x300),
             Item("zero", 0x1000, 0x40002000)]
    fw = fwgen.armlink_firmware(style="a32", items=items, base=0x40010000)
    recovery = _analyze(fw, default_thumb=False)
    assert fwgen.ram_after(recovery, fw) == fw.ram()
    assert {e.kind for e in recovery.entries} == {LZ_COMPLEX, "zero"}


@pytest.mark.parametrize("style", ["v6m", "v7m", "a32"])
@pytest.mark.parametrize("anchor", ["absolute", "self-relative"])
def test_every_style_and_anchor(style, anchor):
    fw = fwgen.armlink_firmware(style=style, anchor=anchor,
                                items=fwgen.default_items(RAM, 5, ("copy", "A", "B", "zero", "null")))
    assert fwgen.ram_after(_analyze(fw), fw) == fw.ram()


def test_symbol_anchors_skip_the_scan():
    fw = fwgen.armlink_firmware(symbols=True)
    recovery = _analyze(fw, symbols=fw.symbol_map())
    assert recovery.tables[0].anchor_kind == SYMBOL and dict(recovery.stats)["Anchor candidates tried"] == "0"
    assert fwgen.ram_after(recovery, fw) == fw.ram()


@pytest.mark.parametrize("symbols", [False, True])
def test_iar_image(symbols):
    fw = fwgen.iar_firmware(symbols=symbols)
    recovery = _analyze(fw, symbols=fw.symbol_map())
    assert [t.dialect for t in recovery.tables] == [IAR]
    assert fwgen.ram_after(recovery, fw) == fw.ram()


@pytest.mark.parametrize("order", fwgen.GNU_ORDERS)
def test_gnu_images_from_code(order):
    fw = fwgen.gnu_firmware(order=order)
    recovery = _analyze(fw, symbols={"Reset_Handler": [fw.labels["Reset_Handler"]]})
    assert [t.dialect for t in recovery.tables] == [GNU] and fwgen.ram_after(recovery, fw) == fw.ram()
    assert [e.kind for e in recovery.entries] == [COPY, "zero"]


def test_gnu_without_a_vector_table_uses_the_entry_point():
    fw = fwgen.gnu_firmware(order="nordic", vector=False)
    assert not _analyze(fw).tables
    recovery = _analyze(fw, entries=[fw.labels["Reset_Handler"] | 1])
    assert fwgen.ram_after(recovery, fw) == fw.ram()


def test_gnu_symbols_win_over_disagreeing_code():
    fw = fwgen.gnu_firmware(order="st_new", symbols=True)
    symbols = fw.symbol_map()
    recovery = _analyze(fw, symbols=symbols)
    assert len(recovery.tables) == 1 and recovery.tables[0].anchor_kind == SYMBOL  # the code says the same
    symbols["_edata"] = [RAM + 0x20]
    recovery = _analyze(fw, symbols=symbols)
    assert len(recovery.tables) == 1 and recovery.tables[0].anchor_kind == SYMBOL
    assert any("disagree" in w for w in recovery.warnings)


def _aliased(fw, aliasing):
    """The linker symbols of an ST-order GNU image as a script that aliases two families defines them."""
    st = fw.symbol_map()
    sidata, sdata, edata, sbss, ebss = (st[name] for name in ("_sidata", "_sdata", "_edata", "_sbss", "_ebss"))
    if aliasing == "asf4":  # the ASF names, and _sbss/_ebss beside _szero/_ezero
        return {"Reset_Handler": st["Reset_Handler"], "_etext": sidata, "_srelocate": sdata, "_erelocate": edata,
                "_szero": sbss, "_ezero": ebss, "_sbss": sbss, "_ebss": ebss}
    return dict(st, __bss_start__=sbss, __bss_end__=ebss)  # STM32CubeIDE: the CMSIS names of the same .bss


@pytest.mark.parametrize("aliasing", ["asf4", "stm32cubeide"])
def test_aliased_gnu_symbols_and_a_matched_reset_handler_agree(aliasing):
    fw = fwgen.gnu_firmware(order="st_new", symbols=True)
    symbols = _aliased(fw, aliasing)
    recovery = _analyze(fw, symbols=symbols)
    assert not recovery.warnings  # the routine and the symbols name the same ranges, split across two tables or not
    assert sorted(e.kind for e in recovery.entries) == [COPY, "zero"]
    assert all(t.anchor_kind == SYMBOL for t in recovery.tables) and fwgen.ram_after(recovery, fw) == fw.ram()
    if aliasing == "asf4":
        symbols.update(_ezero=[symbols["_ezero"][0] + 0x20], _ebss=[symbols["_ebss"][0] + 0x20])
        recovery = _analyze(fw, symbols=symbols)  # now the code clears less than the symbols name
        assert any("and the linker symbols disagree" in w for w in recovery.warnings)
        assert all(t.anchor_kind == SYMBOL for t in recovery.tables)


def test_mixed_armlink_table_and_gnu_symbols():
    fw = fwgen.armlink_firmware(symbols=True)
    symbols = fw.symbol_map()
    symbols.update({"_sbss": [0x30000000], "_ebss": [0x30000100]})
    recovery = _analyze(fw, symbols=symbols)
    assert [t.dialect for t in recovery.tables] == [ARMLINK, GNU]
    assert recovery.entries[-1].dst == 0x30000000


def test_wrong_base_address_gives_a_hint():
    fw = fwgen.armlink_firmware(style="v7m")
    image = MemoryImage([Region(0, fw.data, executable=True)])  # linked at 0x08000000, loaded at 0
    recovery = _analyze(fw, image=image)
    assert not recovery.tables
    assert any("0x8000000" in w and "base address" in w for w in recovery.warnings)
    named = {"Region$$Table$$Base": [fw.labels["Region$$Table$$Base"] - fw.base],
             "Region$$Table$$Limit": [fw.labels["Region$$Table$$Limit"] - fw.base]}
    recovery = _analyze(fw, image=image, symbols=named)
    assert recovery.tables and not recovery.applicable
    assert any("base address may be wrong" in w for w in recovery.warnings)


def test_symbol_anchor_problems():
    fw = fwgen.armlink_firmware(symbols=True)
    image = fw.image()
    base = fw.labels["Region$$Table$$Base"]
    cases = (
        ({"Region$$Table$$Base": [base, base + 16], "Region$$Table$$Limit": [base + 64]}, "not used"),
        ({"Region$$Table$$Base": [base], "Region$$Table$$Limit": [base]}, "is empty"),
        ({"Region$$Table$$Base": [base + 2], "Region$$Table$$Limit": [base + 18]}, "could not be decoded"),
    )
    for symbols, text in cases:
        recovery = _analyze(fw, symbols=symbols, image=image, options=AnalysisOptions(scan=False))
        assert not recovery.tables and any(text in w for w in recovery.warnings), text


def test_symbol_anchor_with_iar_names_and_without_dialect_hints():
    fw = fwgen.iar_firmware(symbols=True)
    symbols = fw.symbol_map()
    del symbols["__iar_data_init3"]
    recovery = _analyze(fw, symbols=symbols)  # no dialect names: both are tried, IAR decodes
    assert [t.dialect for t in recovery.tables] == [IAR] and recovery.tables[0].anchor_kind == SYMBOL


def test_overlapping_destinations_are_listed():
    items = [Item("copy", 0x40, RAM, b"\x01" * 0x40), Item("zero", 0x40, RAM + 0x20)]
    fw = fwgen.armlink_firmware(items=items)
    recovery = _analyze(fw)
    assert len(recovery.applicable) == 2 and any("overlapping RAM" in w for w in recovery.warnings)


def test_scanned_tables_are_deduplicated():
    fw = fwgen.armlink_firmware(anchor="absolute")
    # also put a pool-relative copy of the anchor into the image (as a second __scatterload would)
    base, limit = fw.labels["Region$$Table$$Base"], fw.labels["Region$$Table$$Limit"]
    at = fw.end
    extra = (base - at).to_bytes(4, "little", signed=True) + (limit - at).to_bytes(4, "little", signed=True)
    image = MemoryImage([Region(fw.base, fw.data + extra, executable=True)])
    recovery = _analyze(fw, image=image)
    assert len(recovery.tables) == 1


def test_budget_and_cancellation(monkeypatch):
    fw = fwgen.armlink_firmware()
    with pytest.raises(AnalysisCancelled):
        _analyze(fw, should_cancel=lambda: True)
    monkeypatch.setattr(recover, "Budget", lambda: Budget(candidates=0))
    recovery = _analyze(fw)
    assert "candidates" in recovery.budget_note and not recovery.tables


def test_progress_is_reported():
    seen = []
    _analyze(fwgen.gnu_firmware(), progress=seen.append)
    assert any("startup code" in text for text in seen)


# --------------------------------------------------------------------------- manual fallbacks


def test_decode_selection():
    fw = fwgen.armlink_firmware(symbols=True)
    base, limit = fw.labels["Region$$Table$$Base"], fw.labels["Region$$Table$$Limit"]
    recovery = recover.decode_selection(fw.image(), base, limit - base, name_at=None, default_thumb=True,
                                        options=OPTIONS)
    assert recovery.tables[0].anchor_kind == SELECTION and fwgen.ram_after(recovery, fw) == fw.ram()
    iar_fw = fwgen.iar_firmware()
    base, limit = iar_fw.labels["Region$$Table$$Base"], iar_fw.labels["Region$$Table$$Limit"]
    recovery = recover.decode_selection(iar_fw.image(), base, limit - base, name_at=None, default_thumb=True,
                                        options=OPTIONS)
    assert recovery.tables[0].dialect == IAR and fwgen.ram_after(recovery, iar_fw) == iar_fw.ram()


def test_decode_selection_rejections():
    fw = fwgen.armlink_firmware()
    image = fw.image()
    for start, length in ((fw.base, 0), (-4, 8), (0xFFFFFFF0, 0x20)):
        recovery = recover.decode_selection(image, start, length, name_at=None, default_thumb=True, options=OPTIONS)
        assert not recovery.tables and "empty or outside" in recovery.warnings[0]
    recovery = recover.decode_selection(image, fw.base + 2, 6, name_at=None, default_thumb=True, options=OPTIONS)
    assert not recovery.tables and "is not an init table" in recovery.warnings[0]


def test_scan_startup_at():
    gnu = fwgen.gnu_firmware(order="st_old", vector=False)
    recovery = recover.scan_startup_at(gnu.image(), gnu.labels["Reset_Handler"] | 1, name_at=None,
                                       default_thumb=True, options=OPTIONS)
    assert fwgen.ram_after(recovery, gnu) == gnu.ram()
    for anchor in ("self-relative", "absolute"):
        arm = fwgen.armlink_firmware(anchor=anchor)
        recovery = recover.scan_startup_at(arm.image(), arm.labels["__scatterload"], name_at=None,
                                           default_thumb=True, options=OPTIONS)
        assert fwgen.ram_after(recovery, arm) == arm.ram(), anchor
    iar_fw = fwgen.iar_firmware()
    recovery = recover.scan_startup_at(iar_fw.image(), iar_fw.labels["__iar_data_init3"], name_at=None,
                                       default_thumb=True, options=OPTIONS)
    assert fwgen.ram_after(recovery, iar_fw) == iar_fw.ram()
    recovery = recover.scan_startup_at(gnu.image(), gnu.labels["SystemInit"], name_at=None, default_thumb=True,
                                       options=OPTIONS)
    assert not recovery.tables and "no init table" in recovery.warnings[-1]


def test_choose_and_ambiguous_anchors(monkeypatch):
    fw = fwgen.armlink_firmware()
    ctx = recover._Context(fw.image(), None, True, OPTIONS, None, None)
    entry = InitEntry(ARMLINK, 0, 0, 0, COPY, 1, 0, RAM, 4, evidence=SYMBOL)
    a = InitTable(ARMLINK, 0, 16, "a", (entry,))
    b = InitTable(IAR, 0, 16, "b", (entry,))
    warnings = []
    assert recover._choose(ctx, [a, b], "here", warnings) is None and "both" in warnings[0]
    c = InitTable(IAR, 0, 16, "c", (entry, entry))
    assert recover._choose(ctx, [a, c], "here", []) is c
    assert recover._choose(ctx, [], "here", []) is None
    monkeypatch.setattr(ctx, "parse", lambda *args, **kwargs: a)
    warnings = []
    assert recover._try_anchor(ctx, 0, 16, "pair", warnings) is None and "both" in warnings[0]


# --------------------------------------------------------------------------- plans and annotations


def test_plan_and_annotations():
    fw = fwgen.armlink_firmware(items=fwgen.default_items(RAM, 9, ("copy", "A", "B", "zero", "null")))
    recovery = _analyze(fw)
    plans = recover.plan(recovery, executable_copies=True)
    assert len(plans) == 4
    first = plans[0]
    table = fw.labels["Region$$Table$$Base"]
    assert first.name == f"{REGION_PREFIX}armlink/{table:#x}/0@{RAM:#x}" and first.section == first.name
    assert first.executable and first.data == fw.ram()[RAM] and first.comment.startswith("[ram-init] ")
    zero = [p for p in plans if p.data is None][0]
    assert not zero.executable and zero.length == fw.ram()[zero.start].__len__()
    assert not recover.plan(recovery)[0].executable
    notes = recover.annotations(recovery)
    assert notes[0].name == "Region$$Table$$Base" and notes[0].type_name == "ScatterloadEntry"
    assert notes[0].count == 5 and notes[0].comment.startswith("[ram-init]")
    functions = {n.name: n.addr for n in notes if n.what == "function"}
    assert functions == {"__scatterload_copy": fw.labels["__scatterload_copy"],
                         "__scatterload_zeroinit": fw.labels["__scatterload_zeroinit"],
                         "__scatterload_null": fw.labels["__scatterload_null"],
                         "__decompress1": fw.labels["__decompress1"], "__decompress2": fw.labels["__decompress2"]}


def test_annotations_for_iar_and_conflicts():
    fw = fwgen.iar_firmware()
    notes = recover.annotations(_analyze(fw))
    assert [(n.addr, n.type_name) for n in notes if n.type_name] == [
        (fw.labels["record0"], "IarInitRecord"), (fw.labels["record1"], "IarInitRecord")]
    assert {n.name for n in notes if n.what == "function"} == {"__iar_zero_init3", "__iar_copy_init3"}
    one = InitEntry(ARMLINK, 0, 0, 0, COPY, 0x101, 0, RAM, 4, evidence="fingerprint")
    two = InitEntry(ARMLINK, 0, 1, 16, "zero", 0x101, 0, RAM, 4, evidence="fingerprint")
    from ram_init_recover.core.model import Recovery
    assert [n for n in recover.annotations(Recovery((), (one, two))) if n.what == "function"] == []


def test_symbol_names_cover_every_family():
    names = set(recover.SYMBOL_NAMES)
    assert {"Region$$Table$$Base", "_sidata", "__bss_end__", "__decompress2", "__iar_zero_init3",
            "Reset_Handler"} <= names


def test_routines_only_include_code():
    fw = fwgen.gnu_firmware()
    ctx = recover._Context(fw.image(), None, True, OPTIONS, None, None)
    routines = recover._routines(ctx, {"_start": [0x30000000], "Reset_Handler": [fw.labels["Reset_Handler"]]},
                                 [fw.labels["Reset_Handler"] | 1, -4])
    assert routines == [fw.labels["Reset_Handler"] | 1, fw.labels["Reset_Handler"]]


def test_unused_helpers():
    asm = Asm()
    asm.t16(T16.BX_LR)
    data, _labels = asm.assemble(0x1000)
    assert data == b"\x70\x47"


# --------------------------------------------------------------------------- GNU copies, Thumb handlers, scanned tables, ELF destinations and budgets


@pytest.mark.parametrize("seed", [5, 7, 11])
@pytest.mark.parametrize("named", [False, True])
def test_gnu_data_is_copied_from_flash(seed, named):
    fw = fwgen.gnu_firmware(order="st_new", seed=seed, symbols=named)
    recovery = _analyze(fw, symbols=fw.symbol_map())
    (copy,) = [e for e in recovery.applicable if e.kind == COPY]
    start = fw.labels["data_init"] - fw.base
    assert copy.data == fw.data[start:start + copy.size] and all(copy.data)
    assert fwgen.ram_after(recovery, fw) == fw.ram()
    found = recover.scan_startup_at(fw.image(), fw.labels["Reset_Handler"] | 1, name_at=None, default_thumb=True,
                                    options=OPTIONS)
    assert fwgen.ram_after(found, fw) == fw.ram()


def test_even_thumb_handlers_are_found_without_a_thumb_platform():
    fw = fwgen.armlink_firmware(style="v7m", vector=False, even_handlers=True)
    recovery = _analyze(fw, default_thumb=False)
    assert fwgen.ram_after(recovery, fw) == fw.ram()
    assert {e.evidence for e in recovery.entries} == {"fingerprint"}


def test_scanned_tables_need_the_code_that_walks_them():
    fw = fwgen.armlink_firmware(anchor="absolute")
    start = fw.labels["__scatterload_walk"] - fw.base
    stub = bytearray(fw.data)
    stub[start:start + 6] = bytes([0x70, 0x47]) * 3  # BX LR before the call through the table
    recovery = _analyze(fw, image=MemoryImage([Region(fw.base, bytes(stub), executable=True)]))
    assert not [t for t in recovery.tables if t.dialect == ARMLINK]
    iar_fw = fwgen.iar_firmware()
    start = iar_fw.labels["__iar_data_init3_loop"] - iar_fw.base
    stub = bytearray(iar_fw.data)
    stub[start:start + 4] = bytes([0x70, 0x47]) * 2
    recovery = _analyze(iar_fw, image=MemoryImage([Region(iar_fw.base, bytes(stub), executable=True)]))
    assert not recovery.tables


def test_gnu_startup_code_runs_next_to_other_tables_unless_they_overlap():
    fw = fwgen.gnu_firmware(order="st_new")
    ctx = recover._Context(fw.image(), None, True, OPTIONS, None, None)
    routine = [fw.labels["Reset_Handler"]]
    apart = InitTable(ARMLINK, 0, 16, "t", (InitEntry(ARMLINK, 0, 0, 0, "zero", 1, None, 0x30000000, 0x10),))
    clash = InitTable(ARMLINK, 0, 16, "t", (InitEntry(ARMLINK, 0, 0, 0, "zero", 1, None, RAM + 0x10, 0x10),))
    warnings = []
    tables = recover._gnu_tables(ctx, {}, routine, [apart], warnings)
    assert [t.dialect for t in tables] == [GNU] and not warnings
    assert all(e.data is not None for e in tables[0].entries if e.kind == COPY)
    assert recover._gnu_tables(ctx, {}, routine, [clash], warnings) == []
    assert any("found otherwise" in w for w in warnings)


def test_destinations_the_file_already_fills():
    items = [Item("A", 0x100, RAM, bytes(range(256)))]
    fw = fwgen.armlink_firmware(items=items, symbols=True)
    stream = MemoryImage([fw.region(), Region(RAM, b"\x5a" * 0x100, writable=True)])  # an AXF maps the stream here
    recovery = _analyze(fw, image=stream, symbols=fw.symbol_map())
    (entry,) = recovery.applicable
    assert entry.data == bytes(range(256)) and "replace" in entry.note
    same = MemoryImage([fw.region(), Region(RAM, bytes(range(256)), writable=True)])
    recovery = _analyze(fw, image=same, symbols=fw.symbol_map())
    assert not recovery.applicable and recovery.entries[0].status == BACKED


def test_compressed_axf_load_images_are_read_at_their_load_address():
    from test_core_elf import build_elf
    from ram_init_recover.core import elf

    items = [Item("A", 0x100, RAM, bytes(range(256))), Item("zero", 0x80, RAM + 0x100)]
    fw = fwgen.armlink_firmware(items=items, symbols=True, vector=True)
    split = fw.labels["payload0"] - fw.base
    rw = fw.data[split:]
    data = build_elf([(elf.PT_LOAD, fw.base, fw.base, fw.data[:split], split, 5),
                      (elf.PT_LOAD, RAM, fw.base + split, rw, 0x100, 6),
                      (elf.PT_LOAD, RAM + 0x100, RAM + 0x100, b"", 0x80, 6)])
    regions, unbacked = elf.file_regions(data)
    recovery = _analyze(fw, image=MemoryImage(regions, unbacked=unbacked), symbols=fw.symbol_map())
    assert fwgen.ram_after(recovery, fw) == fw.ram()
    zero = [e for e in recovery.entries if e.kind == "zero"][0]
    assert "zero-filled" in zero.note


def test_the_scan_budget_and_the_gnu_budget_are_separate(monkeypatch):
    fw = fwgen.gnu_firmware(order="nordic")
    pair = (fw.base).to_bytes(4, "little") + (fw.base + 16).to_bytes(4, "little")  # one candidate anchor
    image = MemoryImage([Region(fw.base, fw.data + pair, executable=True)])
    monkeypatch.setattr(recover, "Budget", lambda: Budget(candidates=0))
    recovery = _analyze(fw, image=image)
    assert "candidates" in recovery.budget_note and fwgen.ram_after(recovery, fw) == fw.ram()
