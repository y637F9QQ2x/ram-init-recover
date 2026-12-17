"""Handler classification: library names first, then the conservative feature rules."""

from __future__ import annotations

import pytest

from fwgen import Asm, copy_routine, iar_copy_routine, iar_zero_routine, lz_routine, null_routine, zero_routine
from ram_init_recover.core import handlers
from ram_init_recover.core.errors import LimitError
from ram_init_recover.core.image import MemoryImage, Region
from ram_init_recover.core.model import (COPY, FINGERPRINT, LZ_COMPLEX, LZ_RLE, NULL, SYMBOL, UNKNOWN, UNSUPPORTED,
                                         ZERO, Budget)

BASE = 0x08000000


@pytest.mark.parametrize("name, kind", [
    ("__scatterload_copy", COPY), ("__scatterload_zeroinit", ZERO), ("__scatterload_null", NULL),
    ("__decompress", LZ_RLE), ("__decompress1", LZ_RLE), ("__scatterload_decompress", LZ_RLE),
    ("__decompress2", LZ_COMPLEX), ("__scatterload_decompress2", LZ_COMPLEX),
    ("__iar_zero_init3", ZERO), ("__iar_copy_init3", COPY),
    ("__decompress0", UNSUPPORTED), ("__decompress3", UNSUPPORTED), ("__scatterload_decompress9", UNSUPPORTED),
    ("__iar_lz77_init3", UNSUPPORTED), ("__iar_packbits_init3", UNSUPPORTED), ("__iar_data_init3", UNSUPPORTED),
    ("$Ven$TT$L$$__scatterload_copy", COPY), ("j___decompress2", LZ_COMPLEX), ("  __scatterload_null ", NULL),
    ("memcpy", None), ("sub_8000120", None), ("", None), (None, None), ("__iar_program_start", None),
])
def test_kind_from_name(name, kind):
    assert handlers.kind_from_name(name) == kind


@pytest.mark.parametrize("features, kind", [
    ({"bx_lr_first"}, NULL),
    ({"word_load_r0", "word_store_r1"}, COPY),
    ({"word_load_r0", "word_store_r1", "zero_reg", "end_ptr_add"}, COPY),
    ({"zero_reg", "word_store_r1"}, ZERO),
    ({"byte_load_r0", "const7", "test8"}, LZ_RLE),
    ({"byte_load_r0", "const3"}, LZ_COMPLEX),
    ({"word_load_r0", "word_store_r1", "byte_load_r0"}, UNKNOWN),
    ({"word_load_r0", "word_store_r1", "const7"}, UNKNOWN),
    ({"zero_reg", "word_store_r1", "word_load_r0", "const3"}, UNKNOWN),
    ({"zero_reg", "word_store_r1", "byte_load_r0"}, UNKNOWN),
    ({"byte_load_r0", "const7", "const3"}, UNKNOWN),
    ({"const7"}, UNKNOWN),
    (set(), UNKNOWN),
])
def test_kind_from_features(features, kind):
    assert handlers.kind_from_features(frozenset(features)) == kind


def test_suggested_names():
    assert handlers.suggested_name("armlink", LZ_RLE) == "__decompress1"
    assert handlers.suggested_name("iar", ZERO) == "__iar_zero_init3"
    assert handlers.suggested_name("iar", LZ_RLE) is None and handlers.suggested_name("gnu", COPY) is None


def _routines(style: str):
    asm = Asm()
    copy_routine(asm, style, "copy")
    zero_routine(asm, style, "zero")
    null_routine(asm, style, "null")
    lz_routine(asm, style, "a", "A")
    lz_routine(asm, style, "b", "B")
    data, labels = asm.assemble(BASE)
    return MemoryImage([Region(BASE, data, executable=True)]), labels


@pytest.mark.parametrize("style", ["v7m", "v6m", "a32"])
def test_routines_are_recognized_from_their_code(style):
    image, labels = _routines(style)
    thumb_bit = 0 if style == "a32" else 1
    cache = {}
    for label, kind in (("copy", COPY), ("zero", ZERO), ("null", NULL), ("a", LZ_RLE), ("b", LZ_COMPLEX)):
        found = handlers.classify(labels[label] | thumb_bit, None, image, False, cache)
        assert found == (kind, FINGERPRINT), (style, label)


def test_m_profile_forces_thumb_and_the_cache_is_used():
    image, labels = _routines("v7m")
    cache = {}
    assert handlers.classify(labels["copy"], None, image, False, cache)[0] == UNKNOWN  # read as A32
    assert handlers.classify(labels["copy"], None, image, True, cache) == (COPY, FINGERPRINT)
    calls = []

    def name_at(addr):
        calls.append(addr)
        return None

    handlers.classify(labels["zero"] | 1, name_at, image, True, cache)
    handlers.classify(labels["zero"] | 1, name_at, image, True, cache)
    assert calls == [labels["zero"]]


def test_names_win_over_code():
    image, labels = _routines("v7m")
    names = {labels["copy"]: "__scatterload_zeroinit"}
    assert handlers.classify(labels["copy"] | 1, names.get, image, True, {}) == (ZERO, SYMBOL)
    unsupported = {labels["a"]: "__decompress0"}
    assert handlers.classify(labels["a"] | 1, unsupported.get, image, True, {}) == (UNSUPPORTED, SYMBOL)


def test_iar_routines_are_not_armlink_handlers():
    asm = Asm()
    iar_zero_routine(asm, "z")
    iar_copy_routine(asm, "c")
    data, labels = asm.assemble(BASE)
    image = MemoryImage([Region(BASE, data, executable=True)])
    for label in ("z", "c"):
        assert handlers.classify(labels[label] | 1, None, image, True, {}) == (UNKNOWN, FINGERPRINT)


def test_unreadable_code_and_a_spent_budget():
    image = MemoryImage([Region(BASE, b"\x70", executable=True)])
    assert handlers.classify(BASE | 1, None, image, True, {}) == (UNKNOWN, FINGERPRINT)
    image, labels = _routines("v7m")
    with pytest.raises(LimitError):
        handlers.classify(labels["copy"] | 1, None, image, True, {}, Budget(instructions=2))



def _code(*halfwords: int) -> MemoryImage:
    return MemoryImage([Region(BASE, b"".join(hw.to_bytes(2, "little") for hw in halfwords), executable=True)])


def test_accessors_are_not_init_routines():
    from fwgen import T16
    accessor = _code(T16.ldr_imm(2, 0), T16.str_imm(2, 1), T16.BX_LR)  # *(u32 *)r1 = *(u32 *)r0
    assert handlers.classify(BASE | 1, None, accessor, True, {}) == (UNKNOWN, FINGERPRINT)
    clear = _code(T16.movs(2, 0), T16.str_imm(2, 1), T16.BX_LR)  # *(u32 *)r1 = 0
    assert handlers.classify(BASE | 1, None, clear, True, {}) == (UNKNOWN, FINGERPRINT)
    loop = _code(T16.ldr_imm(2, 0), T16.adds_imm8(0, 4), T16.str_imm(2, 1), T16.adds_imm8(1, 4),
                 T16.subs_imm8(3, 1), T16.bcond(1, BASE + 10, BASE), T16.BX_LR)
    assert handlers.classify(BASE | 1, None, loop, True, {}) == (COPY, FINGERPRINT)


@pytest.mark.parametrize("found, kind, expected", [
    ({"word_load_r0", "word_store_r1", "loop", "walk_r1"}, COPY, True),
    ({"word_load_r0", "word_store_r1", "loop"}, COPY, False),
    ({"zero_reg", "word_store_r1", "loop", "walk_r0"}, ZERO, False),
    ({"zero_reg", "word_store_r1", "walk_r1"}, ZERO, False),
    ({"byte_load_r0", "const7"}, LZ_RLE, False),
    ({"byte_load_r0", "const3", "loop"}, LZ_COMPLEX, True),
    ({"bx_lr_first"}, NULL, True),
    (set(), UNKNOWN, True),
])
def test_shaped(found, kind, expected):
    assert handlers.shaped(kind, frozenset(found)) is expected


@pytest.mark.parametrize("style", ["v6m", "v6m-ands"])
def test_armv6m_decompressors_are_recognized(style):
    asm = Asm()
    lz_routine(asm, style, "a", "A")
    lz_routine(asm, style, "b", "B")
    data, labels = asm.assemble(BASE)
    image = MemoryImage([Region(BASE, data, executable=True)])
    assert handlers.classify(labels["a"] | 1, None, image, True, {}) == (LZ_RLE, FINGERPRINT)
    assert handlers.classify(labels["b"] | 1, None, image, True, {}) == (LZ_COMPLEX, FINGERPRINT)
