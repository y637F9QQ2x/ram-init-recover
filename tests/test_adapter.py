"""The Binary Ninja adapter against the fake API: view inputs, refusals, applying, re-applying and removing."""

from __future__ import annotations

import binaryninja as bn
import pytest

import fwgen
from bnviews import FLASH, RAM, firmware_view, own_regions
from ram_init_recover import bn_adapter as adapter
from ram_init_recover.core import recover
from ram_init_recover.core.errors import AnalysisCancelled
from ram_init_recover.core.model import AnalysisOptions
from ram_init_recover.core.report import table_comment
from ram_init_recover.core.state import load_state

RAM_BASE = 0x20000000


def _recover(view, **kwargs):
    inputs = adapter.view_inputs(view)
    return recover.analyze(inputs.image, symbols=inputs.symbols, name_at=inputs.name_at, entries=inputs.entries,
                           default_thumb=inputs.default_thumb, options=AnalysisOptions(**kwargs))


def _apply(view, recovery=None, **options):
    recovery = recovery or _recover(view)
    plans = recover.plan(recovery, executable_copies=options.pop("executable", False))
    return adapter.apply(view, plans, recovery, adapter.ApplyOptions(**options)), recovery


# --------------------------------------------------------------------------- view -> inputs


def test_view_problems():
    fw = fwgen.armlink_firmware()
    assert adapter.view_problem(firmware_view(fw)) is None
    assert adapter.view_problem(None) == "No view is open."
    assert "64-bit" in adapter.view_problem(bn.BinaryView([(0, b"x", FLASH)], arch=bn.Architecture("aarch64", 8)))
    assert "non-32" in adapter.view_problem(bn.BinaryView([(0, b"x", FLASH)], address_size=None,
                                                          arch=bn.Architecture("weird", None)))
    big = bn.BinaryView([(0, b"x", FLASH)], arch=bn.Architecture("armv7eb", 4, bn.Endianness.BigEndian))
    assert "big-endian" in adapter.view_problem(big)
    assert "Raw view" in adapter.view_problem(firmware_view(fw, activated=False))
    x86 = bn.BinaryView([(0, b"x", FLASH)], arch=bn.Architecture("x86", 4))
    assert "x86 view" in adapter.view_problem(x86)
    no_arch = firmware_view(fw)
    no_arch._arch = None
    no_arch._address_size = 4
    assert "no architecture" in adapter.view_problem(no_arch)


def test_image_reads_backed_bytes_in_windows_and_skips_our_regions():
    big = bytes(range(256)) * 9000  # more than two 1 MiB windows
    view = bn.BinaryView([(0x08000000, big, FLASH), (0x20000000, b"", RAM, 0x1000)])
    view.memory_map.add_memory_region("ram_init_recover/armlink/0x0/0@0x20000000", 0x20000000, b"\x01" * 0x100,
                                      bn.SegmentFlag.SegmentReadable)
    view.memory_map.add_memory_region("user", 0x30000000, b"\x02" * 0x10, bn.SegmentFlag.SegmentReadable)
    regions = adapter.own_regions(view)
    assert regions == [("ram_init_recover/armlink/0x0/0@0x20000000", 0x20000000, 0x20000100)]
    image = adapter.image_from_view(view, protected=[(s, e) for _n, s, e in regions])
    assert image.read(0x08000000, len(big)) == big
    assert image.region_at(0x20000000) is None and image.read(0x30000000, 4) == b"\x02" * 4
    assert (0x20000000, 0x20001000) in image.unbacked
    assert [length for addr, length in view.reads if addr >= 0x08000000 and addr < 0x09000000] == \
        [1 << 20, 1 << 20, len(big) - (2 << 20)]
    progress = []
    adapter.image_from_view(view, progress=progress.append)
    assert progress and progress[-1].startswith("Reading the view")
    with pytest.raises(AnalysisCancelled):
        adapter.image_from_view(view, cancelled=lambda: True)


def test_image_limits_and_short_reads():
    view = bn.BinaryView([(0x1000, b"a" * 64, FLASH), (0x2000, b"b" * 64, FLASH),
                          (0x3000, b"c" * 64, bn.SegmentFlag.SegmentExecutable)])
    image = adapter.image_from_view(view, max_bytes=100)
    assert [r.start for r in image.regions] == [0x1000]  # the second would pass the limit, the third is unreadable
    assert any("not read" in text for _l, text, _g in bn.LOG)
    view.faults["read"] = None
    short = bn.BinaryView([(0x1000, b"a" * 64, FLASH)])
    short.read = lambda addr, length: b"a" * 10
    assert adapter.image_from_view(short).regions[0].data == b"a" * 10


def test_symbols_names_and_thumb():
    fw = fwgen.armlink_firmware(symbols=True, handler_names=True)
    view = firmware_view(fw)
    symbols = adapter.view_symbols(view)
    assert symbols["Region$$Table$$Base"] == [fw.labels["Region$$Table$$Base"]]
    assert symbols["__scatterload_copy"] == [fw.labels["__scatterload_copy"]]
    inputs = adapter.view_inputs(view)
    assert inputs.name_at(fw.labels["__scatterload_copy"]) == "__scatterload_copy"
    assert inputs.name_at(0x1234) is None and inputs.entries == [fw.base] and inputs.default_thumb
    view.faults["get_symbol_at"] = RuntimeError("no")
    view.faults["get_symbols_by_name"] = RuntimeError("no")
    assert adapter.view_inputs(view).name_at(fw.labels["__scatterload_copy"]) is None
    assert adapter.view_symbols(view) == {}
    assert not adapter.default_thumb(bn.BinaryView([], arch=bn.Architecture("armv7")))
    assert adapter.default_thumb(bn.BinaryView([], arch=bn.Architecture("armv7"),
                                               platform=bn.Platform("thumb2-cortex-m")))


def test_state_reading_is_tolerant():
    view = firmware_view(fwgen.gnu_firmware())
    assert adapter.load_view_state(view).empty
    view.store_metadata(adapter.STATE_KEY, "{broken")
    assert adapter.load_view_state(view).empty
    view.query_metadata = None
    assert adapter.load_view_state(view).empty


# --------------------------------------------------------------------------- apply


def test_apply_creates_regions_sections_tags_comments_names_and_types():
    fw = fwgen.armlink_firmware(items=fwgen.default_items(RAM_BASE, 2, ("copy", "A", "zero")))
    view = firmware_view(fw, ram=(RAM_BASE, 0x4000))
    view.add_symbol("sub_" + format(fw.labels["__scatterload_copy"], "x"), fw.labels["__scatterload_copy"])
    view.add_symbol("my_zero", fw.labels["__scatterload_zeroinit"], auto=False)
    summary, recovery = _apply(view)
    assert summary.regions == 3 and summary.sections == 3 and summary.errors == 0
    for dst, expected in fw.ram().items():
        assert view.read(dst, len(expected)) == expected
    regions = own_regions(view)
    assert len(regions) == 3 and all(r.name.startswith("ram_init_recover/armlink/") for r in regions)
    zero = [r for r in regions if not r.has_target]
    assert len(zero) == 1 and zero[0].flags == (bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable |
                                                bn.SegmentFlag.SegmentContainsData)
    assert len(view.sections) == 3 and all(s.semantics == bn.SectionSemantics.ReadWriteDataSectionSemantics
                                           for s in view.sections.values())
    first = recovery.applicable[0]
    assert view.data_tags(first.dst)[0].type.name == "RAM init" and view.get_tag_type("RAM init").icon
    assert view.get_comment_at(first.dst).startswith("[ram-init] armlink table")
    assert view.get_comment_at(first.entry_addr).startswith("[ram-init] armlink table")
    assert view.get_symbol_at(fw.labels["__scatterload_copy"]).name == "__scatterload_copy"
    assert view.get_symbol_at(fw.labels["__scatterload_zeroinit"]).name == "my_zero"  # user names stay
    assert view.get_symbol_at(fw.labels["Region$$Table$$Base"]).name == "Region$$Table$$Base"
    assert str(view.get_data_var_at(fw.labels["Region$$Table$$Base"]).type) == "struct ScatterloadEntry[3]"
    assert summary.names_kept == 1 and summary.types == 1
    assert [kind for kind, _id in view.undo_log] == ["begin", "commit"] and view.analysis_updates == 1
    state = load_state(view.query_metadata(adapter.STATE_KEY))
    assert set(state.regions) == {r.name for r in regions} and state.types == ("ScatterloadEntry",)
    assert first.dst in state.tags and first.entry_addr in state.comments
    rows = dict(summary.rows())
    assert rows["Memory regions created"] == "3"


def test_executable_copies_and_no_sections():
    fw = fwgen.armlink_firmware(items=fwgen.default_items(RAM_BASE, 2, ("copy", "zero")))
    view = firmware_view(fw)
    summary, _recovery = _apply(view, executable=True, add_sections=False, annotate=False)
    flags = {r.has_target: r.flags for r in own_regions(view)}
    assert flags[True] & bn.SegmentFlag.SegmentExecutable and flags[True] & bn.SegmentFlag.SegmentContainsCode
    assert not flags[False] & bn.SegmentFlag.SegmentExecutable
    assert summary.sections == 0 and not view.sections and summary.types == 0


def test_reapply_replaces_instead_of_duplicating():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    _apply(view)
    first = {r.name for r in own_regions(view)}
    comment = view.get_comment_at(next(iter(fw.ram())))
    summary, recovery = _apply(view)  # the earlier regions are not read as flash and are replaced
    assert {r.name for r in own_regions(view)} == first and summary.regions_removed == len(first)
    assert view.get_comment_at(next(iter(fw.ram()))) == comment
    assert len(view.data_tags(next(iter(fw.ram())))) == 1
    assert fwgen.ram_after(recovery, fw) == fw.ram()


def test_merge_keeps_other_regions():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    view.memory_map.add_memory_region("ram_init_recover/manual/0x0/0@0x30000000", 0x30000000, b"\x00" * 4,
                                      bn.SegmentFlag.SegmentReadable)
    _apply(view, merge=True)
    _apply(view, merge=True)
    names = {r.name for r in own_regions(view)}
    assert "ram_init_recover/manual/0x0/0@0x30000000" in names and len(names) == 1 + len(fw.ram())
    for dst in fw.ram():
        assert len(view.data_tags(dst)) == 1


def test_refused_regions_and_failing_edits_are_counted():
    fw = fwgen.armlink_firmware(items=fwgen.default_items(RAM_BASE, 2, ("copy", "zero")))
    view = firmware_view(fw)
    view.faults["add_memory_region"] = False
    summary, _recovery = _apply(view)
    assert summary.regions == 0 and summary.errors == 2 and not own_regions(view)
    view = firmware_view(fw)
    view.faults["add_user_section"] = RuntimeError("section refused")
    view.faults["define_user_symbol"] = RuntimeError("symbol refused")
    summary, _recovery = _apply(view)
    assert summary.regions == 2 and summary.errors >= 3
    assert any("section refused" in text for _l, text, _g in bn.LOG)


def test_cancelling_reverts_everything():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    recovery = _recover(view)
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) > 1

    summary = adapter.apply(view, recover.plan(recovery), recovery, adapter.ApplyOptions(), cancelled=cancelled)
    assert summary.cancelled and summary.reverted
    assert not own_regions(view) and not view.sections and [k for k, _i in view.undo_log] == ["begin", "revert"]
    with pytest.raises(KeyError):
        view.query_metadata(adapter.STATE_KEY)


@pytest.mark.parametrize("build, name, source, label", [
    (fwgen.armlink_firmware, "ScatterloadEntry", "struct ScatterloadEntry { uint32_t a; };", "Region$$Table$$Base"),
    (fwgen.iar_firmware, "IarInitRecord", "struct IarInitRecord { uint16_t routine; };", "record0"),
], ids=["armlink", "iar"])
def test_conflicting_user_type_leaves_the_table_untyped(build, name, source, label):
    fw = build()
    view = firmware_view(fw)
    type_obj = view.parse_types_from_string(source).types[name]
    view.define_user_type(name, type_obj)
    summary, recovery = _apply(view)
    addr = fw.labels[label]
    assert view.get_data_var_at(addr) is None and view.get_type_by_name(name) is type_obj
    assert any(f"existing type {name} was kept" in note for note in summary.notes)
    # the type is a note, not an error, and the table's comment is still written
    assert summary.errors == 0 and summary.types == 0
    (table,) = recovery.tables
    assert table_comment(table) in view.get_comment_at(addr).split("\n")


def test_user_data_variables_are_kept():
    fw = fwgen.iar_firmware()
    view = firmware_view(fw)
    view.define_user_data_var(fw.labels["record1"], "uint32_t")
    summary, _recovery = _apply(view)
    assert str(view.get_data_var_at(fw.labels["record1"]).type) == "uint32_t"
    assert str(view.get_data_var_at(fw.labels["record0"]).type) == "struct IarInitRecord"
    view.define_auto_data_var(fw.labels["record1"], "uint32_t")
    _apply(view)
    assert str(view.get_data_var_at(fw.labels["record1"]).type) == "struct IarInitRecord"
    assert summary.data_vars == 1


def test_annotation_errors_are_logged():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    view.faults["parse_type_string"] = RuntimeError("no parser")
    summary, _recovery = _apply(view)
    assert summary.errors >= 1 and summary.regions == len(fw.ram())


def test_state_store_failure_is_an_error():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    view.faults["store_metadata"] = RuntimeError("read-only")
    summary, _recovery = _apply(view)
    assert summary.errors == 1 and own_regions(view)


def test_many_errors_are_logged_once():
    summary = adapter.ApplySummary()
    for index in range(adapter.MAX_LOGGED_ERRORS + 5):
        adapter._error(summary, f"problem {index}")
    texts = [text for _l, text, _g in bn.LOG]
    assert summary.errors == adapter.MAX_LOGGED_ERRORS + 5 and sum("more errors follow" in t for t in texts) == 1


# --------------------------------------------------------------------------- remove


def test_remove_restores_the_view():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    view.set_comment_at(fw.labels["Region$$Table$$Base"], "my note")
    _apply(view)
    summary = adapter.remove(view)
    assert summary.regions == len(fw.ram()) and summary.sections == len(fw.ram()) and summary.comments >= 3
    assert not own_regions(view) and not view.sections and not view.data_tags(next(iter(fw.ram())))
    assert view.get_comment_at(fw.labels["Region$$Table$$Base"]) == "my note"
    assert view.get_symbol_at(fw.labels["Region$$Table$$Base"]).name == "Region$$Table$$Base"  # names stay
    with pytest.raises(KeyError):
        view.query_metadata(adapter.STATE_KEY)
    assert adapter.remove(view).total == 0


def test_remove_finds_regions_by_prefix_without_state():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    _apply(view)
    view.store_metadata(adapter.STATE_KEY, "garbage")
    summary = adapter.remove(view)
    assert summary.regions == len(fw.ram()) and summary.sections == len(fw.ram())


def test_remove_failures_and_cancellation():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    _apply(view)
    view.faults["remove_memory_region"] = False
    summary = adapter.remove(view)
    assert summary.regions == 0 and summary.errors == len(fw.ram())
    view.faults.clear()
    summary = adapter.remove(view, cancelled=lambda: True)
    assert summary.cancelled and own_regions(view)
    progress = []
    adapter.remove(view, progress=progress.append)
    assert progress == ["Removed"] and not own_regions(view)


def test_listing_regions_can_fail():
    view = firmware_view(fwgen.gnu_firmware())
    view.faults["regions"] = RuntimeError("no list")
    assert adapter.own_regions(view) == []
    view.memory_map  # still usable
    no_map = type("NoMap", (), {})()
    assert adapter.own_regions(no_map) == []


def test_reports_and_messages():
    view = firmware_view(fwgen.gnu_firmware())
    adapter.show_report(view, "t", "# md", "plain")
    adapter.show_report(None, "t2", "# md", "plain")
    assert bn.REPORTS[0][0] is view and bn.REPORTS[1][0] is None
    adapter.show_message("t", "x", error=True)
    adapter.show_message("t", "x", warning=True)
    adapter.show_message("t", "x")
    assert [m[3] for m in bn.MESSAGES] == [bn.MessageBoxIcon.ErrorIcon, bn.MessageBoxIcon.WarningIcon,
                                           bn.MessageBoxIcon.InformationIcon]
    assert adapter.ui_enabled() is False
    bn.STATE["ui"] = True
    assert adapter.ui_enabled() is True
    adapter.log("info", "hello")
    assert bn.LOG[-1] == ("info", "hello", "RAM Init Recovery")


def test_default_names():
    assert adapter.is_default_name("sub_8000120") and adapter.is_default_name("data_20000000")
    assert not adapter.is_default_name("sub_") and not adapter.is_default_name("main")


def test_single_failing_edits_do_not_stop_a_reapply_or_a_removal():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    _apply(view)
    view.faults["remove_user_data_tags_of_type"] = RuntimeError("tags locked")
    view.faults["sections"] = RuntimeError("no section list")
    summary, _recovery = _apply(view)
    assert summary.regions == len(fw.ram()) and summary.errors >= 1
    assert any("tags locked" in text for _l, text, _g in bn.LOG)
    view.faults = {"remove_user_section": RuntimeError("section locked")}
    removed = adapter.remove(view)
    assert removed.regions == len(fw.ram()) and removed.sections == 0 and removed.errors == len(fw.ram())


def test_types_printed_with_hex_counts_are_the_same_type():
    fw = fwgen.armlink_firmware(items=fwgen.default_items(RAM_BASE, 2, ("copy", "zero")))
    view = firmware_view(fw)
    _apply(view)
    base = fw.labels["Region$$Table$$Base"]
    printed = bn.Type("array", 32, "struct ScatterloadEntry[0x2]")
    view._data_vars[base] = bn.DataVariable(view, base, printed, False)
    summary, _recovery = _apply(view)
    assert summary.data_vars == 1 and summary.data_vars_kept == 0
    view._data_vars[base] = bn.DataVariable(view, base, bn.Type("primitive", 4, "uint32_t"), False)
    summary, _recovery = _apply(view)
    assert summary.data_vars == 0 and summary.data_vars_kept == 1



# --------------------------------------------------------------------------- raw views, sections, types, ELF load images and removal without state


def test_a_raw_view_is_named_as_such_first():
    raw = bn.BinaryView([(0, b"x", FLASH)], activated=False)
    raw._arch = None  # a Raw view has no architecture and is not a 32-bit view
    assert "Raw view" in adapter.view_problem(raw) and "thumb2 (Cortex-M)" in adapter.view_problem(raw)


def test_section_semantics_follow_the_region():
    fw = fwgen.armlink_firmware(items=fwgen.default_items(RAM_BASE, 2, ("copy", "zero")))
    view = firmware_view(fw)
    _apply(view, executable=True)
    semantics = {s.start: s.semantics for s in view.sections.values()}
    copy, zero = (e.dst for e in _recover(view).applicable)
    assert semantics[copy] == bn.SectionSemantics.ReadOnlyCodeSectionSemantics
    assert semantics[zero] == bn.SectionSemantics.ReadWriteDataSectionSemantics


def test_sections_the_view_already_has_are_kept():
    fw = fwgen.armlink_firmware(items=fwgen.default_items(RAM_BASE, 2, ("copy", "zero")))
    view = firmware_view(fw, ram=(RAM_BASE, 0x4000))
    view.add_auto_section(".data", RAM_BASE, 0x4000, bn.SectionSemantics.ReadWriteDataSectionSemantics)
    summary, _recovery = _apply(view)
    assert summary.sections == 0 and summary.sections_kept == 2 and list(view.sections) == [".data"]
    assert summary.regions == 2 and dict(summary.rows())["Existing sections kept"] == "2"
    view.faults["get_sections_at"] = RuntimeError("no list")
    summary, _recovery = _apply(view)
    assert summary.sections == 2


def test_types_come_from_the_multi_type_parser():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    summary, _recovery = _apply(view)
    assert str(view.get_type_by_name("ScatterloadEntry")) == "struct ScatterloadEntry" and summary.types == 1
    with pytest.raises(SyntaxError):
        view.parse_type_string(adapter.TYPE_SOURCES[0][1])  # what the single-type parser refuses
    other = firmware_view(fw)
    other.parse_types_from_string = lambda text: bn.BasicTypeParserResult({}, {}, {})
    summary, _recovery = _apply(other)
    assert summary.errors >= 1 and other.get_type_by_name("ScatterloadEntry") is None
    assert any("did not define ScatterloadEntry" in text for _l, text, _g in bn.LOG)


def test_remove_counts_only_what_it_removed_and_drops_the_state_in_its_undo_group():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    _apply(view)
    seen = []
    real = view.remove_metadata

    def remove_metadata(key):
        seen.append([kind for kind, _id in view.undo_log])
        real(key)

    view.remove_metadata = remove_metadata
    view.faults["remove_user_data_tags_of_type"] = RuntimeError("tags locked")
    summary = adapter.remove(view)
    assert summary.tags == 0 and summary.errors == len(fw.ram())
    assert seen and seen[0][-1] == "begin"  # removed inside the group, before it was committed
    assert view.undo_log[-1][0] == "commit"


def test_remove_finds_tags_and_comments_without_the_state():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    view.set_comment_at(fw.labels["Region$$Table$$Base"], "my note")
    _apply(view)
    view.remove_metadata(adapter.STATE_KEY)
    summary = adapter.remove(view)
    assert summary.tags == len(fw.ram()) and summary.comments >= len(fw.ram())
    assert not view.get_tags() and view.get_comment_at(fw.labels["Region$$Table$$Base"]) == "my note"
    assert not [t for t in view.address_comments.values() if "[ram-init]" in t]
    _apply(view)
    view.faults["get_tags"] = RuntimeError("no tags")
    view.faults["address_comments"] = RuntimeError("no comments")
    assert adapter.remove(view).tags == len(fw.ram())  # the recorded state still names them


def test_rerun_without_state_replaces_tags_and_comments():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    _apply(view)
    view.remove_metadata(adapter.STATE_KEY)
    _apply(view)
    dst = next(iter(fw.ram()))
    assert len(view.data_tags(dst)) == 1 and view.get_comment_at(dst).count("[ram-init]") == 1


def _axf_view(fw, split, *, parent=True):
    from test_core_elf import build_elf
    from ram_init_recover.core import elf

    rw = fw.data[split:]
    data = build_elf([(elf.PT_LOAD, fw.base, fw.base, fw.data[:split], split, 5),
                      (elf.PT_LOAD, RAM_BASE, fw.base + split, rw, 0x100, 6)])
    raw = bn.BinaryView([(0, data, FLASH)]) if parent else None
    view = bn.BinaryView([(fw.base, fw.data[:split], FLASH), (RAM_BASE, rw, RAM, 0x100)],
                         arch=bn.Architecture("thumb2"), parent=raw)
    for name, addr in fw.symbols.items():
        view.add_symbol(name, addr, bn.SymbolType.DataSymbol)
    return view


def test_axf_load_images_are_read_from_the_file():
    items = [fwgen.Item("A", 0x100, RAM_BASE, bytes(range(256)))]
    fw = fwgen.armlink_firmware(items=items, symbols=True)
    split = fw.labels["payload0"] - fw.base
    view = _axf_view(fw, split)
    inputs = adapter.view_inputs(view)
    assert inputs.image.region_at(fw.base + split).name == "load image"
    summary, recovery = _apply(view)
    assert fwgen.ram_after(recovery, fw) == fw.ram() and view.read(RAM_BASE, 0x100) == bytes(range(256))
    assert not adapter.view_inputs(_axf_view(fw, split, parent=False)).image.region_at(fw.base + split)
    assert adapter.elf_load_images(firmware_view(fw)) == []
    broken = _axf_view(fw, split)
    broken.faults["parent_view"] = RuntimeError("no parent")
    assert adapter.elf_load_images(broken) == []
    assert any("could not be opened" in text for _l, text, _g in bn.LOG)
    unreadable = _axf_view(fw, split)
    unreadable.parent_view.faults["read"] = RuntimeError("closed")
    assert adapter.elf_load_images(unreadable) == []
    assert adapter.elf_load_images(_axf_view(fw, split), max_bytes=4) == []
    with pytest.raises(AnalysisCancelled):
        adapter.elf_load_images(_axf_view(fw, split), cancelled=lambda: True)


def test_elf_headers_that_say_nothing_useful():
    from test_core_elf import build_elf

    fw = fwgen.gnu_firmware()
    plain = bn.BinaryView([(0, build_elf([]), FLASH)])
    assert adapter.elf_load_images(bn.BinaryView([], parent=plain)) == []
    wrong = bn.BinaryView([(0, b"\x7fELF" + bytes(60), FLASH)])
    assert adapter.elf_load_images(bn.BinaryView([], parent=wrong)) == []
    assert any("program headers were not read" in text for _l, text, _g in bn.LOG)
    assert adapter.elf_load_images(firmware_view(fw)) == []


def test_own_zero_regions_are_not_memory_the_view_already_had():
    fw = fwgen.armlink_firmware(items=fwgen.default_items(RAM_BASE, 2, ("zero",)))
    view = firmware_view(fw)
    _apply(view)
    (zero,) = own_regions(view)
    inputs = adapter.view_inputs(view)
    assert not inputs.image.in_unbacked(zero.start)
    recovery = _recover(view)
    assert "zero-filled" not in recovery.applicable[0].note


def test_remove_counts_only_addresses_that_still_had_a_tag():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    _apply(view)
    first = next(iter(fw.ram()))
    view.remove_user_data_tags_of_type(first, adapter.TAG_TYPE)  # the user already deleted this one
    assert adapter.remove(view).tags == len(fw.ram()) - 1
    _apply(view)
    view.faults["get_tags_at"] = RuntimeError("no list")
    assert adapter.remove(view).tags == len(fw.ram())  # unknown: every recorded address counts


# --------------------------------------------------------------------------- cancellation during long edit loops


def _zero_firmware(count: int):
    return fwgen.armlink_firmware(items=[fwgen.Item("zero", 0x10, RAM_BASE + 0x10 * i) for i in range(count)])


def _marks(view) -> int:
    """The plugin's comment lines in the view."""
    return sum(text.count("[ram-init]") for text in view.address_comments.values())


@pytest.mark.parametrize("count, late", [(80, False), (1, True)], ids=["during-the-strip", "after-the-strip"])
def test_a_cancel_while_remove_strips_comments_reverts_it(count, late):
    fw = _zero_firmware(count)
    view = firmware_view(fw)
    _apply(view)
    marked, regions = _marks(view), len(own_regions(view))
    assert regions == count and marked > (0 if late else adapter.POLL_EDITS)
    wanted = marked if late else 1  # cancelled once every line (late) or the first line is stripped
    summary = adapter.remove(view, cancelled=lambda: marked - _marks(view) >= wanted)
    assert summary.cancelled and view.undo_log[-1][0] == "revert"
    assert _marks(view) == marked and len(own_regions(view)) == regions and view.data_tags(RAM_BASE)
    assert load_state(view.query_metadata(adapter.STATE_KEY)).regions  # the state stays with what it lists


def test_apply_stops_soon_after_a_cancel_while_commenting_entries():
    fw = _zero_firmware(300)
    view = firmware_view(fw)
    recovery = _recover(view)
    plans = recover.plan(recovery)
    writes = []
    real = view.set_comment_at

    def set_comment_at(addr, comment):
        writes.append(addr)
        real(addr, comment)

    view.set_comment_at = set_comment_at
    # every plan writes one comment first; the cancel comes with the first entry comment after them
    summary = adapter.apply(view, plans, recovery, adapter.ApplyOptions(), cancelled=lambda: len(writes) > len(plans))
    assert summary.cancelled and summary.reverted and not own_regions(view)
    assert len(writes) - len(plans) <= adapter.POLL_EDITS


def test_a_cancel_before_an_earlier_run_is_cleared_removes_nothing():
    fw = _zero_firmware(80)
    view = firmware_view(fw)
    _apply(view)
    recovery = _recover(view)
    present = []

    def cancelled():
        present.append(len(own_regions(view)))
        return True

    summary = adapter.apply(view, recover.plan(recovery), recovery, adapter.ApplyOptions(), cancelled=cancelled)
    assert summary.cancelled and summary.reverted
    assert present == [80] and len(own_regions(view)) == 80  # polled before the first removal
    merged = adapter.apply(view, recover.plan(recovery), recovery, adapter.ApplyOptions(merge=True),
                           cancelled=cancelled)
    assert merged.cancelled and present == [80, 80]


def test_annotating_polls_for_cancellation():
    view = firmware_view(fwgen.armlink_firmware())
    notes = [recover.Annotation(0x08000000 + 4 * i, "data", f"name_{i}") for i in range(300)]
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) > 1

    summary = adapter.ApplySummary()
    with pytest.raises(AnalysisCancelled):
        adapter._annotate(view, notes, summary, set(), {}, cancelled)
    assert len(calls) == 2 and summary.symbols + summary.names_kept == adapter.POLL_EDITS


# --------------------------------------------------------------------------- state lost between runs


@pytest.mark.parametrize("build, type_name, label", [
    (fwgen.armlink_firmware, "ScatterloadEntry", "Region$$Table$$Base"),
    (fwgen.iar_firmware, "IarInitRecord", "record0"),
], ids=["armlink", "iar"])
def test_types_left_by_remove_are_used_by_the_next_run(build, type_name, label):
    fw = build()
    view = firmware_view(fw)
    first, recovery = _apply(view)
    assert first.types == 1 and first.data_vars >= 1
    adapter.remove(view)
    addr = fw.labels[label]
    assert view.get_type_by_name(type_name) is not None  # Remove leaves names and types
    with pytest.raises(SyntaxError, match="redefinition"):  # so the type's source cannot be parsed again
        view.parse_types_from_string(dict(adapter.TYPE_SOURCES)[type_name])
    view._data_vars.pop(addr, None)  # the user cleared the table's data variable
    summary, _recovery = _apply(view)
    assert summary.errors == 0 and summary.data_vars == first.data_vars and summary.types == 0
    assert not any("existing type" in note for note in summary.notes)
    assert str(view.get_data_var_at(addr).type).startswith(f"struct {type_name}")
    assert table_comment(recovery.tables[0]) in view.get_comment_at(addr).split("\n")
    assert load_state(view.query_metadata(adapter.STATE_KEY)).types == (type_name,)


def test_the_static_type_layouts_are_the_ones_the_sources_define():
    view = firmware_view(fwgen.armlink_firmware())
    for name, source in adapter.TYPE_SOURCES:
        parsed = view.parse_types_from_string(source).types[name]
        assert adapter._layout(parsed) == dict(adapter.TYPE_LAYOUTS)[name], name


def test_an_existing_type_is_compared_without_parsing_its_source():
    view = firmware_view(fwgen.armlink_firmware())
    for name, source in adapter.TYPE_SOURCES:
        view.define_user_type(name, view.parse_types_from_string(source).types[name])
    parsed = []
    view.parse_types_from_string = lambda text, *args, **kwargs: parsed.append(text)
    summary = adapter.ApplySummary()
    ours = set()
    assert all(adapter._ensure_type(view, name, ours, summary) for name, _source in adapter.TYPE_SOURCES)
    assert parsed == [] and ours == {"ScatterloadEntry", "IarInitRecord"} and not summary.notes


def test_type_layouts_that_cannot_be_compared_are_not_ours():
    assert adapter._layout(bn.Type("primitive", 4, "uint32_t")) is None
    assert adapter._layout(bn.Type("struct", 4, "struct X", [object()])) is None
    for source in ("struct ScatterloadEntry { uint32_t load; uint32_t exec; uint32_t size; uint16_t handler; };",
                   "struct ScatterloadEntry { uint32_t a; uint32_t b; uint32_t c; uint32_t d; };"):
        fw = fwgen.armlink_firmware()
        view = firmware_view(fw)
        foreign = view.parse_types_from_string(source)  # one width differs, or every member name
        view.define_user_type("ScatterloadEntry", foreign.types["ScatterloadEntry"])
        summary, recovery = _apply(view)
        addr = fw.labels["Region$$Table$$Base"]
        assert view.get_data_var_at(addr) is None and summary.types == 0 and summary.errors == 0
        assert any("existing type ScatterloadEntry was kept" in note for note in summary.notes)
        assert table_comment(recovery.tables[0]) in view.get_comment_at(addr).split("\n")


@pytest.mark.parametrize("stored", ["corrupt", '{"version": 99, "tags": [536870912]}', None],
                         ids=["corrupt", "newer-version", "missing"])
def test_manual_runs_without_a_readable_state_do_not_duplicate_tags(stored):
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    _apply(view)
    if stored is None:
        view.remove_metadata(adapter.STATE_KEY)
    else:
        view.store_metadata(adapter.STATE_KEY, stored)
    _apply(view, merge=True)  # as Decode Table in Selection and Scan Startup Code Here run
    for dst in fw.ram():
        assert [tag.type.name for tag in view.data_tags(dst)] == [adapter.TAG_TYPE], hex(dst)


def test_skipped_and_short_view_reads_are_noted_for_the_report():
    view = bn.BinaryView([(0x1000, b"a" * 64, FLASH), (0x2000, b"b" * 64, FLASH)])
    notes = []
    image = adapter.image_from_view(view, max_bytes=100, notes=notes)
    assert [r.start for r in image.regions] == [0x1000]
    assert any("segment at 0x2000 (64 bytes) is not read" in note for note in notes)
    assert any("segment at 0x2000" in text for _l, text, _g in bn.LOG)
    short = bn.BinaryView([(0x1000, b"a" * 64, FLASH)])
    short.read = lambda addr, length: b"a" * 10
    notes = []
    assert adapter.image_from_view(short, notes=notes).regions[0].data == b"a" * 10
    assert notes == ["only 0xa of the 0x40 bytes at 0x1000 could be read; at least 0x36 bytes there are not analyzed"]
    full = bn.BinaryView([(0x1000, b"a" * 64, FLASH)])
    notes = []
    adapter.image_from_view(full, notes=notes)
    assert notes == []


def test_skipped_load_images_and_program_headers_are_noted(monkeypatch):
    items = [fwgen.Item("A", 0x100, RAM_BASE, bytes(range(256)))]
    fw = fwgen.armlink_firmware(items=items, symbols=True)
    split = fw.labels["payload0"] - fw.base
    notes = []
    assert adapter.elf_load_images(_axf_view(fw, split), max_bytes=4, notes=notes) == []
    assert len(notes) == 1 and "the load image at" in notes[0] and "is not read" in notes[0]
    shortened = _axf_view(fw, split)
    real = shortened.parent_view.read
    shortened.parent_view.read = lambda addr, length: real(addr, length)[:max(0, length - 3)] \
        if addr >= 0x100 else real(addr, length)
    notes = []
    regions = adapter.elf_load_images(shortened, notes=notes)
    assert regions and any("at least 0x3 bytes there are not analyzed" in note for note in notes)
    monkeypatch.setattr(adapter, "MAX_PHDR_BYTES", 8)
    notes = []
    assert adapter.elf_load_images(_axf_view(fw, split), notes=notes) == []
    assert len(notes) == 1 and "program header table" in notes[0] and "no load image is read" in notes[0]
    inputs = adapter.view_inputs(_axf_view(fw, split))
    assert inputs.notes == notes


def test_entries_past_the_comment_cap_are_counted(monkeypatch):
    fw = _zero_firmware(30)
    view = firmware_view(fw)
    recovery = _recover(view)
    monkeypatch.setattr(adapter, "MAX_ENTRY_COMMENTS", 10)
    summary = adapter.apply(view, recover.plan(recovery), recovery, adapter.ApplyOptions())
    skipped = len(recovery.entries) - 10
    assert summary.comments_skipped == skipped > 0
    assert any(f"at least {skipped} more entries get no comment" in note for note in summary.notes)
    assert dict(summary.rows())["Entries not commented (past the first 10)"] == f"at least {skipped}"
    assert any(f"at least {skipped} more entries get no comment" in text for _l, text, _g in bn.LOG)
    monkeypatch.setattr(adapter, "MAX_ENTRY_COMMENTS", 10_000)
    again = adapter.apply(firmware_view(fw), recover.plan(recovery), recovery, adapter.ApplyOptions())
    assert again.comments_skipped == 0 and not any(label.startswith("Entries not commented")
                                                   for label, _v in again.rows())


def test_notes_become_report_rows_once_and_logged_notes_do_not(monkeypatch):
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    type_obj = view.parse_types_from_string("struct ScatterloadEntry { uint32_t a; };").types["ScatterloadEntry"]
    view.define_user_type("ScatterloadEntry", type_obj)
    summary, _recovery = _apply(view)
    note = "the existing type ScatterloadEntry was kept, so the table is not typed"
    summary.notes.append(note)  # a repeated note is listed once
    assert summary.unlogged_notes() == [note]
    assert [value for label, value in summary.rows() if label == "Note"] == [note]
    summary.logged_notes.append(note)
    assert summary.unlogged_notes() == [] and not any(label == "Note" for label, _v in summary.rows())


def test_a_state_past_the_item_cap_is_noted(monkeypatch):
    from ram_init_recover.core import state as state_module

    fw = _zero_firmware(6)
    view = firmware_view(fw)
    monkeypatch.setattr(state_module, "MAX_ITEMS", 3)
    monkeypatch.setattr(adapter, "MAX_ITEMS", 3)
    summary, _recovery = _apply(view)
    assert summary.state_items_dropped > 0
    rows = dict(summary.rows())
    assert rows["Items the view's state does not record (past 3 per list)"] == f"at least {summary.state_items_dropped}"
    text = f"at least {summary.state_items_dropped} items are not recorded"
    assert any(text in note for note in summary.logged_notes) and summary.unlogged_notes() == []
    assert any(text in t for level, t, _g in bn.LOG if level == "warn")
    assert len(load_state(view.query_metadata(adapter.STATE_KEY)).regions) == 3
    summary = adapter.remove(view)  # the regions the state could not list are still found by their names
    assert summary.regions == 6 and not own_regions(view)
