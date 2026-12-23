"""The instruction feature decoder: each encoding it reads, PC alignment, widths, scans and their stops."""

from __future__ import annotations

import pytest

import fwgen
from fwgen import A32, T16, T32, Asm, a32_ldr, copy_routine, h16, h32, lz_routine, null_routine, thumb_ldr, w32, \
    zero_routine
from ram_init_recover.core import insn, recover
from ram_init_recover.core.errors import LimitError, ParseError
from ram_init_recover.core.image import MemoryImage, Region
from ram_init_recover.core.model import AnalysisOptions, Budget

BASE = 0x08000000


def _image(data: bytes, base: int = BASE) -> MemoryImage:
    return MemoryImage([Region(base, data, executable=True)])


def _t16(hw: int, addr: int = BASE) -> insn.Insn:
    return insn.decode_t16(hw, addr)


def _t32(pair, addr: int = BASE) -> insn.Insn:
    return insn.decode_t32(pair[0], pair[1], addr)


# --------------------------------------------------------------------------- Thumb 16-bit


def test_t16_literal_load_aligns_the_pc():
    assert _t16(T16.ldr_lit(3, BASE, BASE + 8), BASE).target == BASE + 8
    found = _t16(T16.ldr_lit(3, BASE + 2, BASE + 8), BASE + 2)  # Align(PC, 4) of 0x...2 is 0x...4
    assert (found.op, found.rd, found.target) == ("ldr_lit", 3, BASE + 8)
    assert _t16(T16.adr(5, BASE + 2, BASE + 12), BASE + 2).target == BASE + 12


@pytest.mark.parametrize("hw, op, fields", [
    (T16.movs(4, 7), "mov_imm", {"rd": 4, "imm": 7}),
    (T16.ldm(0, [3, 4]), "load", {"rn": 0}),
    (T16.stm(1, [3, 4]), "store", {"rn": 1}),
    (T16.ldr_imm(3, 0, 4), "load", {"rd": 3, "rn": 0, "byte": False}),
    (T16.str_imm(3, 1), "store", {"rn": 1, "byte": False}),
    (T16.ldrb_imm(3, 0), "load", {"rn": 0, "byte": True}),
    (T16.strb_imm(3, 1), "store", {"rn": 1, "byte": True}),
    (T16.ldr_reg(4, 2, 3), "load", {"rn": 2, "rm": 3}),
    (T16.str_reg(4, 0, 3), "store", {"rn": 0}),
    (T16.ldrb_reg(4, 0, 3), "load", {"byte": True}),
    (T16.strb_reg(4, 1, 3), "store", {"byte": True}),
    (T16.add_hi(10, 0), "add_reg", {"rd": 10, "rn": 10, "rm": 0}),
    (T16.adds_reg(2, 2, 1), "add_reg", {"rd": 2, "rn": 2, "rm": 1}),
    (T16.ands(4, 3), "and_reg", {"rd": 4, "rm": 3}),
    (T16.tst(3, 6), "tst_reg", {"rn": 3, "rm": 6}),
    (T16.BX_LR, "bx_lr", {}),
    (T16.pop([4]), "pop_pc", {}),
    (T16.pop([4], pc=False), "other", {}),
    (T16.NOP, "other", {}),
    (T16.bx(0), "other", {}),
])
def test_t16_forms(hw, op, fields):
    found = _t16(hw)
    assert found.op == op and found.size == 2
    for name, value in fields.items():
        assert getattr(found, name) == value, name


def test_t16_branches():
    assert _t16(T16.b(BASE + 8, BASE + 8), BASE + 8).target == BASE + 8
    assert _t16(T16.b(BASE + 8, BASE), BASE + 8).target == BASE
    back = _t16(T16.bcond(1, BASE + 0x20, BASE + 4), BASE + 0x20)
    assert back.op == "bcond" and back.target == BASE + 4
    assert _t16(0xDE00).op == "other" and _t16(0xDF01).op == "other"  # UDF and SVC are not branches


# --------------------------------------------------------------------------- Thumb 32-bit


def test_t32_literal_both_directions():
    ahead = _t32(T32.ldr_lit(9, BASE + 2, BASE + 0x100), BASE + 2)
    assert (ahead.op, ahead.rd, ahead.target, ahead.size) == ("ldr_lit", 9, BASE + 0x100, 4)
    behind = _t32(T32.ldr_lit(1, BASE + 0x200, BASE + 0x10), BASE + 0x200)
    assert behind.target == BASE + 0x10


def test_t32_adr_both_directions():
    assert _t32(T32.adr(2, BASE, BASE + 0x804), BASE).target == BASE + 0x804
    found = _t32(T32.adr(2, BASE + 0x900, BASE + 0x100), BASE + 0x900)
    assert (found.op, found.rd, found.target) == ("adr", 2, BASE + 0x100)


@pytest.mark.parametrize("pair, op, fields", [
    (T32.and_imm(4, 3, 7), "and_imm", {"rd": 4, "rn": 3, "imm": 7}),
    (T32.and_imm(4, 3, 3, s=False), "and_imm", {"imm": 3}),
    (T32.tst_imm(3, 8), "tst_imm", {"rn": 3, "imm": 8}),
    (T32.tst_imm(3, 0x0C), "tst_imm", {"imm": 12}),
    (T32.mov_imm(5, 0), "mov_imm", {"rd": 5, "imm": 0}),
    (T32.movw(5, 0x1234), "mov_imm", {"rd": 5, "imm": 0x1234}),
    (T32.ldr_post(3, 0), "load", {"rd": 3, "rn": 0, "byte": False}),
    (T32.str_post(3, 1), "store", {"rn": 1, "byte": False}),
    (T32.ldrb_post(3, 0), "load", {"rn": 0, "byte": True}),
    (T32.strb_post(6, 1), "store", {"rn": 1, "byte": True}),
    (T32.ldr_w(1, 0, 8), "load", {"rn": 0}),
    (T32.ldm(10, [0, 1, 2, 3]), "load", {"rn": 10}),
    (T32.stm(1, [3, 4]), "store", {"rn": 1}),
    (T32.pop_w([4, 5]), "pop_pc", {}),
    ((0xF85D, 0xFB04), "pop_pc", {}),
    ((0xF81F, 0x0004), "other", {}),  # LDRB (literal) is not a load from a base register
    ((0xEA4F, 0x0000), "other", {}),
])
def test_t32_forms(pair, op, fields):
    found = _t32(pair)
    assert found.op == op and found.size == 4
    for name, value in fields.items():
        assert getattr(found, name) == value, name


def test_t32_modified_immediates():
    assert insn.thumb_expand_imm(0x0AB) == 0xAB
    assert insn.thumb_expand_imm(0x1AB) == 0x00AB00AB
    assert insn.thumb_expand_imm(0x2AB) == 0xAB00AB00
    assert insn.thumb_expand_imm(0x3AB) == 0xABABABAB
    assert insn.thumb_expand_imm(0x4FF) == 0x7F800000
    found = insn.decode_t32(0xF000 | 0x10 | 3, (1 << 12) | (4 << 8) | 0x07, BASE)  # i:imm3 = 1: 0x00070007
    assert found.op == "and_imm" and found.imm == 0x00070007


def test_t32_branches():
    forward = _t32(T32.bl(BASE + 0x10, BASE + 0x123456), BASE + 0x10)
    assert (forward.op, forward.target) == ("bl", BASE + 0x123456)
    backward = _t32(T32.b_w(BASE + 0x2000, BASE + 0x10), BASE + 0x2000)
    assert (backward.op, backward.target) == ("b", BASE + 0x10)
    assert _t32((0xF000, 0x8000)).op == "other"  # B<c>.W (T3) is not decoded


# --------------------------------------------------------------------------- A32


def test_a32_literals_and_adr():
    found = insn.decode_a32(A32.ldr_lit(2, BASE, BASE + 0x40), BASE)
    assert (found.op, found.rd, found.target) == ("ldr_lit", 2, BASE + 0x40)
    assert insn.decode_a32(A32.ldr_lit(2, BASE + 0x100, BASE + 0x10), BASE + 0x100).target == BASE + 0x10
    assert insn.decode_a32(A32.adr(0, BASE, BASE + 0x400), BASE).target == BASE + 0x400
    assert insn.decode_a32(A32.adr(0, BASE + 0x400, BASE + 0x10), BASE + 0x400).target == BASE + 0x10
    assert insn.arm_expand_imm(0x4FF) == 0xFF000000


@pytest.mark.parametrize("word, op, fields", [
    (A32.and_imm(4, 3, 7), "and_imm", {"rd": 4, "rn": 3, "imm": 7}),
    (A32.tst_imm(3, 0x0C), "tst_imm", {"rn": 3, "imm": 12}),
    (A32.mov_imm(3, 0), "mov_imm", {"rd": 3, "imm": 0}),
    (A32.movw(3, 0xBEEF), "mov_imm", {"imm": 0xBEEF}),
    (A32.ldr_post(3, 0), "load", {"rd": 3, "rn": 0, "byte": False}),
    (A32.str_post(3, 1), "store", {"rn": 1}),
    (A32.ldrb_post(3, 0), "load", {"byte": True}),
    (A32.strb_post(3, 1), "store", {"byte": True}),
    (A32.ldr_reg(3, 0, 4), "load", {"rn": 0}),
    (A32.ldm(0, [3, 4, 5]), "load", {"rn": 0}),
    (A32.stm(1, [3, 4, 5]), "store", {"rn": 1}),
    (A32.pop([4]), "pop_pc", {}),
    (0xE49DF004, "pop_pc", {}),
    (A32.add_reg(2, 2, 1), "add_reg", {"rd": 2, "rn": 2, "rm": 1}),
    (A32.BX_LR, "bx_lr", {}),
    (A32.bl(BASE, BASE + 0x100), "bl", {"target": BASE + 0x100}),
    (A32.b(BASE, BASE), "b", {"target": BASE}),
    (0xE5DF0004, "other", {}),  # LDRB (literal)
    (0xF57FF01F, "other", {}),  # unconditional space
    (0xE1A00000, "other", {}),  # MOV r0, r0
    (0xE6000010, "other", {}),  # media instruction space
])
def test_a32_forms(word, op, fields):
    found = insn.decode_a32(word, BASE)
    assert found.op == op and found.size == 4
    for name, value in fields.items():
        assert getattr(found, name) == value, name


# --------------------------------------------------------------------------- decode over an image


def test_decode_reads_the_right_width():
    image = _image(h32(*T32.ldr_post(3, 0)) + h16(T16.BX_LR))
    assert insn.decode(image, BASE, True).size == 4
    assert insn.decode(image, BASE + 4, True).op == "bx_lr"
    with pytest.raises(ParseError):
        insn.decode(image, BASE + 1, True)
    with pytest.raises(ParseError):
        insn.decode(image, BASE + 2, False)
    with pytest.raises(ParseError):
        insn.decode(image, BASE + 6, True)
    with pytest.raises(ParseError):
        insn.decode(_image(h16(0xF000)), BASE, True)  # the second halfword is missing


def _assembled(build, thumb: bool = True) -> MemoryImage:
    asm = Asm()
    build(asm)
    data, _labels = asm.assemble(BASE)
    return _image(data)


@pytest.mark.parametrize("style", ["v7m", "v6m", "a32"])
def test_routine_features(style):
    thumb = style != "a32"
    for kind, expected, absent in (
            ("copy", {"word_load_r0", "word_store_r1"}, {"byte_load_r0", "const7", "const3"}),
            ("zero", {"zero_reg", "word_store_r1"}, {"word_load_r0", "byte_load_r0"}),
            ("A", {"byte_load_r0", "const7", "test8", "end_ptr_add"}, {"const3", "test12"}),
            ("B", {"byte_load_r0", "const3", "test12", "end_ptr_add"}, {"const7", "test8"})):
        def build(asm, kind=kind):
            if kind == "copy":
                copy_routine(asm, style, "r")
            elif kind == "zero":
                zero_routine(asm, style, "r")
            else:
                lz_routine(asm, style, "r", kind)
        found = insn.features(_assembled(build), BASE, thumb)
        assert expected <= found and not absent & found, (style, kind, sorted(found))


def test_null_routine_and_empty_scans():
    for style in ("v7m", "a32"):
        image = _assembled(lambda asm, style=style: null_routine(asm, style, "n"))
        assert insn.features(image, BASE, style != "a32") == frozenset({"bx_lr_first"})
    assert insn.features(_image(b""), BASE, True) == frozenset()
    image = _image(h16(T16.movs(3, 0)) + h16(T16.b(BASE + 2, BASE + 2)) + h16(T16.str_imm(3, 1)))
    assert insn.features(image, BASE, True) == frozenset({"zero_reg"})  # the scan stops at the branch to itself


def test_feature_constants_are_forgotten_when_overwritten():
    image = _image(h16(T16.movs(4, 7)) + h16(T16.ldr_imm(4, 2)) + h16(T16.ands(4, 3)) + h16(T16.BX_LR))
    assert "const7" not in insn.features(image, BASE, True)


def test_feature_scan_is_bounded_and_charged():
    image = _image(h16(T16.NOP) * 100)
    budget = Budget(instructions=10)
    insn.features(image, BASE, True, max_insns=5, budget=budget)
    assert budget.instructions == 5
    with pytest.raises(LimitError):
        insn.features(image, BASE, True, max_insns=24, budget=budget)


def test_routine_refs_collect_literals_and_adr_and_stop_at_the_pool():
    asm = Asm()
    thumb_ldr(asm, 0, 0x20000000)
    asm.t16(lambda a, L: T16.adr(1, a, L["table"]))
    thumb_ldr(asm, 2, 0x12345678)
    asm.t32(lambda a, L: T32.ldr_lit(3, a, L["far"]))
    asm.pool()
    asm.label("table")
    asm.word(0xAABBCCDD)
    asm.label("far")
    asm.word(0x0BADF00D)
    data, labels = asm.assemble(BASE)
    loads, adrs = insn.routine_refs(_image(data), BASE, True)
    assert [(load[1], load[3]) for load in loads] == [(0, 0x20000000), (2, 0x12345678), (3, 0x0BADF00D)]
    assert adrs == [(BASE + 2, 1, labels["table"])]
    assert insn.literal_loads(_image(data), BASE, True) == loads


def test_routine_refs_stops():
    asm = Asm()
    a32_ldr(asm, 0, 0x1234)
    asm.a32(A32.BX_LR)
    a32_ldr(asm, 1, 0x5678)  # after the return: not read
    asm.pool()
    data, _labels = asm.assemble(BASE)
    loads, _adrs = insn.routine_refs(_image(data), BASE, False)
    assert [load[3] for load in loads] == [0x1234]
    truncated = _image(h16(T16.ldr_lit(0, BASE, BASE + 0x40)) + h16(T16.NOP))
    assert insn.routine_refs(truncated, BASE, True) == ([], [])  # the literal is outside the image
    long = _image(h16(T16.NOP) * 400)
    budget = Budget()
    insn.routine_refs(long, BASE, True, max_bytes=64, budget=budget)
    assert budget.instructions == (1 << 20) - 32
    assert insn.routine_refs(long, BASE, True, max_bytes=-5) == ([], [])


def test_words_helpers():
    assert w32(0x11223344) == b"\x44\x33\x22\x11"


# --------------------------------------------------------------------------- writeback, immediates and shifts


@pytest.mark.parametrize("hw, op, fields", [
    (T16.adds_imm8(0, 4), "add_imm", {"rd": 0, "rn": 0, "imm": 4}),
    (T16.subs_imm8(2, 16), "sub_imm", {"rd": 2, "imm": 16}),
    (0x1C49, "add_imm", {"rd": 1, "rn": 1, "imm": 1}),      # ADDS r1, r1, #1
    (0x1E49, "sub_imm", {"rd": 1, "rn": 1, "imm": 1}),      # SUBS r1, r1, #1
    (T16.lsls(4, 3, 29), "lsl_imm", {"rd": 4, "rn": 3, "imm": 29}),
    (T16.lsrs(4, 4, 29), "lsr_imm", {"rd": 4, "rn": 4, "imm": 29}),
    (T16.movs_reg(4, 2), "other", {}),                       # LSLS #0 is a move
    (T16.ldm(0, [3, 4]), "load", {"rn": 0, "wb": True}),
    (T16.ldm(0, [0, 4]), "load", {"rn": 0, "wb": False}),    # the base is loaded: no writeback
    (T16.stm(1, [3]), "store", {"rn": 1, "wb": True}),
    (T16.ldr_imm(3, 0, 4), "load", {"wb": False}),
    (T16.bcond(4, BASE, BASE + 8), "bcond", {"imm": 4}),
])
def test_t16_writeback_immediates_and_shifts(hw, op, fields):
    found = _t16(hw)
    assert found.op == op
    for name, value in fields.items():
        assert getattr(found, name) == value, name


@pytest.mark.parametrize("pair, wb", [(T32.ldr_post(3, 0), True), (T32.str_post(3, 1), True),
                                      (T32.ldr_w(1, 0, 8), False), (T32.ldm(0, [3, 4]), True),
                                      (T32.ldm(0, [3, 4], writeback=False), False),
                                      ((0xF850, 0x3004), False)])  # LDR r3, [r0, r4]
def test_t32_writeback(pair, wb):
    assert _t32(pair).wb is wb


@pytest.mark.parametrize("word, op, fields", [
    (0xE2800004, "add_imm", {"rd": 0, "rn": 0, "imm": 4}),
    (A32.subs_imm(2, 2, 16), "sub_imm", {"rd": 2, "imm": 16}),
    (A32.ldr_post(3, 0), "load", {"wb": True}),
    (0xE5903004, "load", {"wb": False}),                      # LDR r3, [r0, #4]
    (0xE5B03004, "load", {"wb": True}),                       # LDR r3, [r0, #4]!
    (A32.ldm(0, [3, 4]), "load", {"wb": True}),
    (A32.ldm(0, [3, 4], writeback=False), "load", {"wb": False}),
])
def test_a32_immediates_and_writeback(word, op, fields):
    found = insn.decode_a32(word, BASE)
    assert found.op == op
    for name, value in fields.items():
        assert getattr(found, name) == value, name


def _features(*halfwords: int) -> frozenset:
    return insn.features(_image(b"".join(h16(h) for h in halfwords) + h16(T16.BX_LR)), BASE, True)


def test_shift_pairs_are_masks_and_sign_branches_test_bit_3():
    assert "const7" in _features(T16.lsls(4, 3, 29), T16.lsrs(4, 4, 29))
    assert "const3" in _features(T16.lsls(4, 3, 30), T16.lsrs(5, 4, 30))
    assert not {"const7", "const3"} & _features(T16.lsls(4, 3, 28), T16.lsrs(4, 4, 30))
    assert not {"const7", "const3"} & _features(T16.lsls(4, 3, 29), T16.movs(4, 1), T16.lsrs(4, 4, 29))
    assert "test8" in _features(T16.lsls(6, 3, 28), T16.bcond(4, BASE + 2, BASE + 8))
    assert "test8" not in _features(T16.lsls(6, 3, 27), T16.bcond(4, BASE + 2, BASE + 8))
    assert "test8" not in _features(T16.lsls(6, 3, 28), T16.NOP, T16.bcond(5, BASE + 4, BASE + 8))


def test_loops_and_pointer_walks():
    found = _features(T16.adds_imm8(0, 4), T16.adds_imm8(1, 4), T16.bcond(1, BASE + 4, BASE))
    assert {"loop", "walk_r0", "walk_r1"} <= found
    assert "loop" not in _features(T16.bcond(1, BASE, BASE + 8))  # forward
    assert "loop" not in _features(T16.NOP, T16.bcond(1, BASE + 2, BASE - 4))  # before the routine
    assert not {"walk_r0", "walk_r1"} & _features(T16.adds_imm8(2, 4), T16.ldr_imm(3, 0))


def _walker(style: str, anchor: str):
    fw = fwgen.armlink_firmware(style=style, anchor=anchor)
    return fw, fw.image()


@pytest.mark.parametrize("style", ["v7m", "v6m", "a32"])
@pytest.mark.parametrize("anchor", ["absolute", "self-relative"])
def test_the_scatterload_code_is_found_from_its_anchor(style, anchor):
    fw, image = _walker(style, anchor)
    thumb = style != "a32"
    index = insn.ReferenceIndex(image, thumb=True, arm=not thumb)
    if anchor == "absolute":
        load = next(a for a, *_r in insn.literal_loads(image, fw.labels["__scatterload"], thumb))
        at = insn.decode(image, load, thumb).target
    else:
        at = fw.labels["__scatterload_pool"]
    refs = index.refs(at) + [r for r in index.refs(at + 4) if r[2] == "load"]
    assert refs and all(r[1] is thumb for r in refs)
    assert any(insn.dispatches(image, addr, t, through_entry=True) for addr, t, _k in refs)


def test_dispatch_shapes():
    iar_fw = fwgen.iar_firmware()
    image = iar_fw.image()
    start = iar_fw.labels["__iar_data_init3"]
    assert insn.dispatches(image, start, True, through_entry=False)
    assert not insn.dispatches(image, start, True, through_entry=True)  # no entry handler word is loaded
    assert not insn.dispatches(_image(h16(T16.BX_LR) + h16(T16.blx(3))), BASE, True, through_entry=False)
    assert not insn.dispatches(_image(h16(T16.NOP) * 4), BASE, True, through_entry=False, max_insns=8)
    assert not insn.dispatches(_image(h16(T16.blx(3))), BASE + 2, True, through_entry=False)
    a32 = _image(w32(0xE5943004 | 0x8) + w32(A32.bx(3)))      # LDR r3, [r4, #12]; BX r3
    assert insn.dispatches(a32, BASE, False, through_entry=True)
    assert not insn.dispatches(_image(w32(A32.BX_LR)), BASE, False, through_entry=False)
    assert insn.dispatches(_image(h16(0x4687 | 3 << 3)), BASE, True, through_entry=False)  # MOV pc, r3
    budget = Budget(instructions=1)
    with pytest.raises(LimitError):
        insn.dispatches(_image(h16(T16.NOP) * 4), BASE, True, through_entry=False, budget=budget)


def test_the_reference_index_reads_code_only_and_charges_it():
    asm = Asm()
    thumb_ldr(asm, 0, 0x11111111)
    asm.t32(lambda a, L: T32.ldr_lit(1, a, L["far"]))
    asm.t32(lambda a, L: T32.adr(2, a, L["far"]))
    asm.t16(T16.BX_LR)
    asm.pool()
    asm.label("far")
    asm.word(0x22222222)
    data, labels = asm.assemble(BASE)
    image = MemoryImage([Region(BASE, data, executable=True), Region(BASE + 0x10000, data, executable=False)])
    budget = Budget()
    index = insn.ReferenceIndex(image, thumb=True, arm=False, budget=budget)
    kinds = sorted(k for _a, _t, k in index.refs(labels["far"]))
    assert kinds == ["adr", "load"] and budget.scanned == (256 << 20) - len(data)
    assert index.refs(labels["far"] + 0x10000) == []  # the copy is not executable
    assert index.refs(labels["far"]) and budget.scanned == (256 << 20) - len(data)  # each window once
    a32 = MemoryImage([Region(BASE, w32(A32.ldr_lit(0, BASE, BASE + 0x40)) + w32(A32.adr(1, BASE + 4, BASE + 0x40)) +
                              bytes(0x40), executable=True)])
    assert sorted(k for _a, _t, k in insn.ReferenceIndex(a32, thumb=False).refs(BASE + 0x40)) == ["adr", "load"]
    assert insn.ReferenceIndex(a32, thumb=True, arm=False).refs(BASE + 0x40) == []


# --------------------------------------------------------------------------- code fragments of 1 to 3 bytes

#: Fragment contents: zeros, a T16 literal load, the first halfword of a T32 literal load, an A32 literal load.
FRAGMENTS = (bytes(3), h16(0x4801) + b"\x00", h16(0xF85F) + b"\x00", w32(0xE59F0008)[:3])


@pytest.mark.parametrize("size", [1, 2, 3])
@pytest.mark.parametrize("align", [0, 1, 2, 3])
def test_code_fragments_of_1_to_3_bytes_are_read_at_every_alignment(align, size):
    start = BASE + 0x100 + align
    for fill in FRAGMENTS:
        image = MemoryImage([Region(start, fill[:size], executable=True)])
        for thumb, arm in ((True, True), (True, False), (False, True)):
            index = insn.ReferenceIndex(image, thumb=thumb, arm=arm, budget=Budget())
            for target in range(start - 8, start + 16):
                refs = index.refs(target)
                assert all(start <= addr < start + size and kind == "load" for addr, _t, kind in refs)
        for addr in range(start - 4, start + 4):
            for thumb in (True, False):
                assert insn.dispatches(image, addr, thumb, through_entry=False, budget=Budget()) is False


def test_fragments_left_by_overlap_trimming_are_read():
    code = h16(0x4801) * 0x80 + b"\x00"  # [0x1000, 0x1101)
    image = MemoryImage([Region(0x1000, code, executable=True), Region(0x1100, b"\x01\x48\x00", executable=True)])
    assert [(r.start, len(r.data)) for r in image.regions] == [(0x1000, 0x101), (0x1101, 2)]
    index = insn.ReferenceIndex(image, thumb=True, arm=True, budget=Budget())
    assert (0x1000, True, "load") in index.refs(0x1008)  # LDR r0, [pc, #4] at 0x1000
    assert all(isinstance(index.refs(target), list) for target in range(0x10F0, 0x1110))


def test_a_tiny_unaligned_code_fragment_does_not_hide_an_a32_table():
    fw = fwgen.armlink_firmware(style="a32")
    plain = recover.analyze(fw.image(), symbols={}, name_at=None, entries=[], default_thumb=False,
                            options=AnalysisOptions())
    for start, data in ((0x08000445, b"\x00\x00"), (0x08000446, b"\x00"), (0x08000447, b"\x9f\xe5\x00")):
        recovery = recover.analyze(fw.image([Region(start, data, True, False, True)]), symbols={}, name_at=None,
                                   entries=[], default_thumb=False, options=AnalysisOptions())
        assert len(recovery.tables) == len(plain.tables) == 1
        assert len(recovery.applicable) == len(plain.applicable) == 3
        assert fwgen.ram_after(recovery, fw) == fw.ram()


def _decoy_loads(count: int) -> tuple:
    """``count`` Thumb literal loads (each followed by a NOP) of one pool slot, and that slot's address."""
    slot = BASE + 4 * (count + 1)
    data = b""
    for i in range(count):
        addr = BASE + 4 * i
        data += h16(T16.ldr_lit(0, addr, slot)) + h16(0xBF00)
    data += bytes(4) + w32(0x20000000) + w32(0x20000100) + bytes(64)
    return MemoryImage([Region(BASE, data, executable=True)]), slot


def test_references_past_the_per_target_cap_are_counted():
    image, slot = _decoy_loads(insn.MAX_REFS_PER_TARGET + 16)
    index = insn.ReferenceIndex(image, thumb=True, arm=False)
    assert len(index.refs(slot)) == insn.MAX_REFS_PER_TARGET and index.dropped_at(slot) == 16
    image, slot = _decoy_loads(8)
    index = insn.ReferenceIndex(image, thumb=True, arm=False)
    assert len(index.refs(slot)) == 8 and index.dropped_at(slot) == 0


def test_an_anchor_with_unfollowed_references_is_reported():
    image, slot = _decoy_loads(insn.MAX_REFS_PER_TARGET + 16)
    ctx = recover._Context(image, None, True, AnalysisOptions(), None, None)
    assert not ctx.walked_by_code(slot, True)
    unfollowed = insn.MAX_REFS_PER_TARGET - recover.MAX_REFERENCES + 16
    assert ctx.capped == {slot: unfollowed}
    warnings = recover._recovery(ctx, [], []).warnings
    assert any(f"anchor pair at {slot:#x} has at least {unfollowed} more PC-relative references" in w
               for w in warnings)
    image, slot = _decoy_loads(4)  # every reference is followed: nothing to report
    ctx = recover._Context(image, None, True, AnalysisOptions(), None, None)
    assert not ctx.walked_by_code(slot, True) and ctx.capped == {}
    assert recover._recovery(ctx, [], []).warnings == ()


def test_dropped_adr_references_to_the_limit_word_are_not_unfollowed_loads():
    count = insn.MAX_REFS_PER_TARGET + 16
    slot = BASE + 4 * (count + 2)
    data = h16(T16.ldr_lit(0, BASE, slot)) + h16(0xBF00)  # one load of the anchor pair
    for i in range(count):  # ADRs of the limit word: never followed, so never "unfollowed"
        data += h16(T16.adr(1, BASE + 4 * (i + 1), slot + 4)) + h16(0xBF00)
    data += bytes(4) + w32(0x20000000) + w32(0x20000100) + bytes(64)
    image = MemoryImage([Region(BASE, data, executable=True)])
    index = insn.ReferenceIndex(image, thumb=True, arm=False)
    index.refs(slot + 4)
    assert index.dropped_at(slot + 4) == 16 and index.dropped_at(slot + 4, "adr") == 16
    assert index.dropped_at(slot + 4, "load") == 0
    ctx = recover._Context(image, None, True, AnalysisOptions(), None, None)
    assert not ctx.walked_by_code(slot, True) and ctx.capped == {}
    assert recover._recovery(ctx, [], []).warnings == ()


def test_the_unfollowed_anchor_list_is_capped():
    image, _slot = _decoy_loads(1)
    ctx = recover._Context(image, None, True, AnalysisOptions(), None, None)
    ctx.capped = {0x1000 + 8 * i: 3 for i in range(recover.MAX_LISTED_CAPPED + 5)}
    warnings = recover._recovery(ctx, [], []).warnings
    assert sum("PC-relative references than the" in w for w in warnings) == recover.MAX_LISTED_CAPPED
    assert "at least 5 more anchor pairs with unfollowed references are not listed" in warnings
