"""Synthetic firmware images for the tests (nothing here is copied from a toolchain).

A tiny two-pass assembler encodes the Thumb (16- and 32-bit) and A32 forms the
core's instruction decoder reads, from the Arm Architecture Reference Manual
encodings.  The builders lay out what each toolchain's startup leaves in a
flash image: a Cortex-M vector table, startup code with its literal pools, init
routines written for these tests in three styles (ARMv7-M Thumb-2, ARMv6-M
Thumb, A32), ``__scatterload`` and ``__iar_data_init3`` routines that load the
table bounds and call through each entry, armlink scatter-load tables with
absolute or pool-relative anchors and word-aligned load data (some of it
compressed), IAR init3 records with self-relative routine offsets, and GNU
reset handlers in four literal orders.  Every builder returns the image
together with the RAM contents the startup code would produce, which the tests
compare with what the analysis recovers.

The ARMv6-M decompressors are complete Thumb-1 decoders of the two formats
written for these tests: ARMv6-M has no AND immediate, so they extract the
token's fields with shift pairs (``LSLS r4, r3, #29; LSRS r4, r4, #29``).  The
``v6m-ands`` style keeps the ``MOVS``/``ANDS`` form.  No routine is copied from
a toolchain's library.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import lzenc
from ram_init_recover.core.image import MemoryImage, Region

MASK = 0xFFFFFFFF
Labels = Dict[str, int]
Value = Union[int, str, Callable[[Labels], int]]


# --------------------------------------------------------------------------- encoders


def _sext_fit(value: int, bits: int) -> int:
    assert -(1 << (bits - 1)) <= value < (1 << (bits - 1)), (value, bits)
    return value & ((1 << bits) - 1)


def _mask(regs: Sequence[int]) -> int:
    out = 0
    for reg in regs:
        out |= 1 << reg
    return out


def h16(value: int) -> bytes:
    return (value & 0xFFFF).to_bytes(2, "little")


def h32(hw1: int, hw2: int) -> bytes:
    return h16(hw1) + h16(hw2)


def w32(value: int) -> bytes:
    return (value & MASK).to_bytes(4, "little")


class T16:
    """Thumb 16-bit encodings."""

    BX_LR = 0x4770
    NOP = 0xBF00

    @staticmethod
    def movs(rd: int, imm: int) -> int:
        return 0x2000 | rd << 8 | imm

    @staticmethod
    def cmp_imm(rn: int, imm: int) -> int:
        return 0x2800 | rn << 8 | imm

    @staticmethod
    def adds_imm8(rdn: int, imm: int) -> int:
        return 0x3000 | rdn << 8 | imm

    @staticmethod
    def subs_imm8(rdn: int, imm: int) -> int:
        return 0x3800 | rdn << 8 | imm

    @staticmethod
    def ldr_lit(rt: int, addr: int, lit: int) -> int:
        offset = lit - ((addr + 4) & ~3)
        assert offset >= 0 and offset % 4 == 0 and offset < 1024, (hex(addr), hex(lit))
        return 0x4800 | rt << 8 | offset >> 2

    @staticmethod
    def adr(rd: int, addr: int, target: int) -> int:
        offset = target - ((addr + 4) & ~3)
        assert offset >= 0 and offset % 4 == 0 and offset < 1024
        return 0xA000 | rd << 8 | offset >> 2

    @staticmethod
    def ldm(rn: int, regs: Sequence[int]) -> int:
        return 0xC800 | rn << 8 | _mask(regs)

    @staticmethod
    def stm(rn: int, regs: Sequence[int]) -> int:
        return 0xC000 | rn << 8 | _mask(regs)

    @staticmethod
    def ldr_imm(rt: int, rn: int, imm: int = 0) -> int:
        return 0x6800 | (imm >> 2) << 6 | rn << 3 | rt

    @staticmethod
    def str_imm(rt: int, rn: int, imm: int = 0) -> int:
        return 0x6000 | (imm >> 2) << 6 | rn << 3 | rt

    @staticmethod
    def ldrb_imm(rt: int, rn: int, imm: int = 0) -> int:
        return 0x7800 | imm << 6 | rn << 3 | rt

    @staticmethod
    def strb_imm(rt: int, rn: int, imm: int = 0) -> int:
        return 0x7000 | imm << 6 | rn << 3 | rt

    @staticmethod
    def ldr_reg(rt: int, rn: int, rm: int) -> int:
        return 0x5800 | rm << 6 | rn << 3 | rt

    @staticmethod
    def str_reg(rt: int, rn: int, rm: int) -> int:
        return 0x5000 | rm << 6 | rn << 3 | rt

    @staticmethod
    def ldrb_reg(rt: int, rn: int, rm: int) -> int:
        return 0x5C00 | rm << 6 | rn << 3 | rt

    @staticmethod
    def strb_reg(rt: int, rn: int, rm: int) -> int:
        return 0x5400 | rm << 6 | rn << 3 | rt

    @staticmethod
    def adds_reg(rd: int, rn: int, rm: int) -> int:
        return 0x1800 | rm << 6 | rn << 3 | rd

    @staticmethod
    def subs_reg(rd: int, rn: int, rm: int) -> int:
        return 0x1A00 | rm << 6 | rn << 3 | rd

    @staticmethod
    def add_hi(rdn: int, rm: int) -> int:
        return 0x4400 | (rdn >> 3) << 7 | rm << 3 | (rdn & 7)

    @staticmethod
    def mov_hi(rd: int, rm: int) -> int:
        return 0x4600 | (rd >> 3) << 7 | rm << 3 | (rd & 7)

    @staticmethod
    def ands(rdn: int, rm: int) -> int:
        return 0x4000 | rm << 3 | rdn

    @staticmethod
    def tst(rn: int, rm: int) -> int:
        return 0x4200 | rm << 3 | rn

    @staticmethod
    def cmp_reg(rn: int, rm: int) -> int:
        return 0x4280 | rm << 3 | rn

    @staticmethod
    def lsrs(rd: int, rm: int, imm: int) -> int:
        return 0x0800 | imm << 6 | rm << 3 | rd

    @staticmethod
    def lsls(rd: int, rm: int, imm: int) -> int:
        assert 0 < imm < 32
        return imm << 6 | rm << 3 | rd

    @staticmethod
    def movs_reg(rd: int, rm: int) -> int:
        return rm << 3 | rd

    @staticmethod
    def cmp_hi(rn: int, rm: int) -> int:
        return 0x4500 | (rn >> 3) << 7 | rm << 3 | (rn & 7)

    @staticmethod
    def push(regs: Sequence[int], lr: bool = True) -> int:
        return 0xB400 | (0x100 if lr else 0) | _mask(regs)

    @staticmethod
    def pop(regs: Sequence[int], pc: bool = True) -> int:
        return 0xBC00 | (0x100 if pc else 0) | _mask(regs)

    @staticmethod
    def bx(rm: int) -> int:
        return 0x4700 | rm << 3

    @staticmethod
    def blx(rm: int) -> int:
        return 0x4780 | rm << 3

    @staticmethod
    def b(addr: int, target: int) -> int:
        return 0xE000 | _sext_fit((target - addr - 4) >> 1, 11)

    @staticmethod
    def bcond(cond: int, addr: int, target: int) -> int:
        return 0xD000 | cond << 8 | _sext_fit((target - addr - 4) >> 1, 8)


EQ, NE, CS, CC, MI, PL, GT, LE = 0, 1, 2, 3, 4, 5, 12, 13


class T32:
    """Thumb 32-bit encodings, as ``(hw1, hw2)``."""

    @staticmethod
    def ldr_lit(rt: int, addr: int, lit: int) -> Tuple[int, int]:
        offset = lit - ((addr + 4) & ~3)
        up = offset >= 0
        assert abs(offset) < 4096
        return 0xF85F | (0x80 if up else 0), rt << 12 | abs(offset)

    @staticmethod
    def adr(rd: int, addr: int, target: int) -> Tuple[int, int]:
        offset = target - ((addr + 4) & ~3)
        value = abs(offset)
        assert value < 4096
        hw1 = (0xF20F if offset >= 0 else 0xF2AF) | (value >> 11) << 10
        return hw1, ((value >> 8) & 7) << 12 | rd << 8 | (value & 0xFF)

    @staticmethod
    def and_imm(rd: int, rn: int, imm8: int, s: bool = True) -> Tuple[int, int]:
        return 0xF000 | (0x10 if s else 0) | rn, rd << 8 | imm8

    @staticmethod
    def tst_imm(rn: int, imm8: int) -> Tuple[int, int]:
        return T32.and_imm(15, rn, imm8, True)

    @staticmethod
    def mov_imm(rd: int, imm8: int) -> Tuple[int, int]:
        return 0xF04F, rd << 8 | imm8

    @staticmethod
    def movw(rd: int, imm16: int) -> Tuple[int, int]:
        return (0xF240 | (imm16 >> 12) | ((imm16 >> 11) & 1) << 10,
                ((imm16 >> 8) & 7) << 12 | rd << 8 | (imm16 & 0xFF))

    @staticmethod
    def _post(base: int, rt: int, rn: int, imm: int) -> Tuple[int, int]:
        return base | rn, rt << 12 | 0x0B00 | imm

    @staticmethod
    def ldr_post(rt: int, rn: int, imm: int = 4) -> Tuple[int, int]:
        return T32._post(0xF850, rt, rn, imm)

    @staticmethod
    def str_post(rt: int, rn: int, imm: int = 4) -> Tuple[int, int]:
        return T32._post(0xF840, rt, rn, imm)

    @staticmethod
    def ldrb_post(rt: int, rn: int, imm: int = 1) -> Tuple[int, int]:
        return T32._post(0xF810, rt, rn, imm)

    @staticmethod
    def strb_post(rt: int, rn: int, imm: int = 1) -> Tuple[int, int]:
        return T32._post(0xF800, rt, rn, imm)

    @staticmethod
    def ldr_w(rt: int, rn: int, imm12: int) -> Tuple[int, int]:
        return 0xF8D0 | rn, rt << 12 | imm12

    @staticmethod
    def ldm(rn: int, regs: Sequence[int], writeback: bool = True) -> Tuple[int, int]:
        return 0xE890 | (0x20 if writeback else 0) | rn, _mask(regs)

    @staticmethod
    def stm(rn: int, regs: Sequence[int], writeback: bool = True) -> Tuple[int, int]:
        return 0xE880 | (0x20 if writeback else 0) | rn, _mask(regs)

    @staticmethod
    def pop_w(regs: Sequence[int]) -> Tuple[int, int]:
        return 0xE8BD, _mask(regs) | 0x8000

    @staticmethod
    def _branch(addr: int, target: int, link: bool) -> Tuple[int, int]:
        offset = target - (addr + 4)
        value = _sext_fit(offset, 25)
        sign = value >> 24 & 1
        i1 = value >> 23 & 1
        i2 = value >> 22 & 1
        j1 = (1 - i1) ^ sign
        j2 = (1 - i2) ^ sign
        hw1 = 0xF000 | sign << 10 | (value >> 12) & 0x3FF
        hw2 = (0xD000 if link else 0x9000) | j1 << 13 | j2 << 11 | (value >> 1) & 0x7FF
        return hw1, hw2

    @staticmethod
    def bl(addr: int, target: int) -> Tuple[int, int]:
        return T32._branch(addr, target, True)

    @staticmethod
    def b_w(addr: int, target: int) -> Tuple[int, int]:
        return T32._branch(addr, target, False)


class A32:
    """A32 encodings (condition AL unless given)."""

    BX_LR = 0xE12FFF1E

    @staticmethod
    def expand(value: int) -> int:
        for rot in range(16):
            imm8 = ((value << (2 * rot)) | (value >> (32 - 2 * rot))) & MASK if rot else value
            if imm8 < 256:
                return rot << 8 | imm8
        raise AssertionError(f"{value:#x} is not an A32 immediate")

    @staticmethod
    def ldr_lit(rt: int, addr: int, lit: int) -> int:
        offset = lit - (addr + 8)
        assert abs(offset) < 4096
        return 0xE51F0000 | (0x00800000 if offset >= 0 else 0) | rt << 12 | abs(offset)

    @staticmethod
    def adr(rd: int, addr: int, target: int) -> int:
        offset = target - (addr + 8)
        base = 0xE28F0000 if offset >= 0 else 0xE24F0000
        return base | rd << 12 | A32.expand(abs(offset))

    @staticmethod
    def and_imm(rd: int, rn: int, imm: int, s: bool = True) -> int:
        return 0xE2000000 | (0x00100000 if s else 0) | rn << 16 | rd << 12 | A32.expand(imm)

    @staticmethod
    def tst_imm(rn: int, imm: int) -> int:
        return 0xE3100000 | rn << 16 | A32.expand(imm)

    @staticmethod
    def mov_imm(rd: int, imm: int) -> int:
        return 0xE3A00000 | rd << 12 | A32.expand(imm)

    @staticmethod
    def movw(rd: int, imm16: int) -> int:
        return 0xE3000000 | (imm16 >> 12) << 16 | rd << 12 | (imm16 & 0xFFF)

    @staticmethod
    def ldr_post(rt: int, rn: int, imm: int = 4) -> int:
        return 0xE4900000 | rn << 16 | rt << 12 | imm

    @staticmethod
    def str_post(rt: int, rn: int, imm: int = 4) -> int:
        return 0xE4800000 | rn << 16 | rt << 12 | imm

    @staticmethod
    def ldrb_post(rt: int, rn: int, imm: int = 1) -> int:
        return 0xE4D00000 | rn << 16 | rt << 12 | imm

    @staticmethod
    def strb_post(rt: int, rn: int, imm: int = 1) -> int:
        return 0xE4C00000 | rn << 16 | rt << 12 | imm

    @staticmethod
    def ldr_reg(rt: int, rn: int, rm: int) -> int:
        return 0xE7900000 | rn << 16 | rt << 12 | rm

    @staticmethod
    def ldm(rn: int, regs: Sequence[int], writeback: bool = True) -> int:
        return 0xE8900000 | (0x00200000 if writeback else 0) | rn << 16 | _mask(regs)

    @staticmethod
    def stm(rn: int, regs: Sequence[int], writeback: bool = True) -> int:
        return 0xE8800000 | (0x00200000 if writeback else 0) | rn << 16 | _mask(regs)

    @staticmethod
    def pop(regs: Sequence[int]) -> int:
        return 0xE8BD0000 | _mask(regs) | 0x8000

    @staticmethod
    def add_reg(rd: int, rn: int, rm: int) -> int:
        return 0xE0800000 | rn << 16 | rd << 12 | rm

    @staticmethod
    def sub_reg(rd: int, rn: int, rm: int) -> int:
        return 0xE0400000 | rn << 16 | rd << 12 | rm

    @staticmethod
    def subs_imm(rd: int, rn: int, imm: int) -> int:
        return 0xE2500000 | rn << 16 | rd << 12 | A32.expand(imm)

    @staticmethod
    def cmp_reg(rn: int, rm: int) -> int:
        return 0xE1500000 | rn << 16 | rm

    @staticmethod
    def lsr_imm(rd: int, rm: int, imm: int, s: bool = True) -> int:
        return 0xE1A00020 | (0x00100000 if s else 0) | rd << 12 | imm << 7 | rm

    @staticmethod
    def b(addr: int, target: int, cond: int = 0xE) -> int:
        return cond << 28 | 0x0A000000 | _sext_fit((target - addr - 8) >> 2, 24)

    @staticmethod
    def bl(addr: int, target: int) -> int:
        return 0xEB000000 | _sext_fit((target - addr - 8) >> 2, 24)

    @staticmethod
    def bx(rm: int) -> int:
        return 0xE12FFF10 | rm

    @staticmethod
    def blx(rm: int) -> int:
        return 0xE12FFF30 | rm


# --------------------------------------------------------------------------- assembler


class Asm:
    """Items of fixed size laid out from a base address; encoders see every label's address."""

    def __init__(self) -> None:
        self.items: List[Tuple[str, object]] = []
        self.pending: List[Tuple[str, Value]] = []
        self.counter = 0

    def label(self, name: str) -> None:
        self.items.append(("label", name))

    def align(self, n: int = 4) -> None:
        self.items.append(("align", n))

    def raw(self, data: Union[bytes, Callable[[Labels], bytes]], size: Optional[int] = None) -> None:
        if callable(data):
            assert size is not None
            self.items.append(("code", (size, lambda addr, labels: data(labels))))
        else:
            self.items.append(("code", (len(data), lambda addr, labels, d=bytes(data): d)))

    def t16(self, enc: Union[int, Callable[[int, Labels], int]]) -> None:
        self.items.append(("code", (2, lambda addr, labels: h16(enc(addr, labels) if callable(enc) else enc))))

    def t32(self, enc: Union[Tuple[int, int], Callable[[int, Labels], Tuple[int, int]]]) -> None:
        self.items.append(("code", (4, lambda addr, labels: h32(*(enc(addr, labels) if callable(enc) else enc)))))

    def a32(self, enc: Union[int, Callable[[int, Labels], int]]) -> None:
        self.items.append(("code", (4, lambda addr, labels: w32(enc(addr, labels) if callable(enc) else enc))))

    def word(self, value: Value) -> None:
        self.items.append(("code", (4, lambda addr, labels: w32(_resolve(value, labels)))))

    def literal(self, value: Value) -> str:
        """A pool slot for ``value`` (placed by the next :meth:`pool`); returns its label."""
        self.counter += 1
        name = f"__lit{self.counter}"
        self.pending.append((name, value))
        return name

    def pool(self) -> None:
        self.align(4)
        for name, value in self.pending:
            self.label(name)
            self.word(value)
        self.pending = []

    def assemble(self, base: int) -> Tuple[bytes, Labels]:
        assert not self.pending, "literals without a pool"
        labels: Labels = {}
        addr = base
        layout = []
        for kind, item in self.items:
            if kind == "label":
                assert item not in labels, item
                labels[item] = addr
            elif kind == "align":
                pad = (-addr) % item
                layout.append((addr, pad, None))
                addr += pad
            else:
                size, enc = item
                layout.append((addr, size, enc))
                addr += size
        out = bytearray()
        for at, size, enc in layout:
            chunk = b"\x00" * size if enc is None else enc(at, labels)
            assert len(chunk) == size
            out += chunk
        return bytes(out), labels


def _resolve(value: Value, labels: Labels) -> int:
    if callable(value):
        return value(labels) & MASK
    if isinstance(value, str):
        return labels[value]
    return value & MASK


def thumb_ldr(asm: Asm, rt: int, value: Value) -> None:
    slot = asm.literal(value)
    asm.t16(lambda a, L: T16.ldr_lit(rt, a, L[slot]))


def a32_ldr(asm: Asm, rt: int, value: Value) -> None:
    slot = asm.literal(value)
    asm.a32(lambda a, L: A32.ldr_lit(rt, a, L[slot]))


# --------------------------------------------------------------------------- routines


def copy_routine(asm: Asm, style: str, name: str) -> None:
    asm.align(4)
    asm.label(name)
    loop, tail, word, done = (f"{name}_{s}" for s in ("loop", "tail", "word", "done"))
    if style == "a32":
        asm.label(loop)
        asm.a32(A32.subs_imm(2, 2, 16))
        asm.a32(lambda a, L: A32.b(a, L[tail], cond=CC))
        asm.a32(A32.ldm(0, [3, 4, 5, 6]))
        asm.a32(A32.stm(1, [3, 4, 5, 6]))
        asm.a32(lambda a, L: A32.b(a, L[loop]))
        asm.label(tail)
        asm.a32(A32.BX_LR)
        return
    if style == "v6m":
        asm.label(loop)
        asm.t16(T16.cmp_imm(2, 0))
        asm.t16(lambda a, L: T16.bcond(EQ, a, L[done]))
        asm.t16(T16.ldr_imm(3, 0))
        asm.t16(T16.adds_imm8(0, 4))
        asm.t16(T16.str_imm(3, 1))
        asm.t16(T16.adds_imm8(1, 4))
        asm.t16(T16.subs_imm8(2, 4))
        asm.t16(lambda a, L: T16.b(a, L[loop]))
        asm.label(done)
        asm.t16(T16.BX_LR)
        return
    asm.t16(T16.subs_imm8(2, 16))
    asm.t16(lambda a, L: T16.bcond(CC, a, L[tail]))
    asm.label(loop)
    asm.t16(T16.ldm(0, [3, 4, 5, 6]))
    asm.t16(T16.stm(1, [3, 4, 5, 6]))
    asm.t16(T16.subs_imm8(2, 16))
    asm.t16(lambda a, L: T16.bcond(CS, a, L[loop]))
    asm.label(tail)
    asm.t16(T16.adds_imm8(2, 16))
    asm.label(word)
    asm.t16(T16.cmp_imm(2, 0))
    asm.t16(lambda a, L: T16.bcond(EQ, a, L[done]))
    asm.t32(T32.ldr_post(3, 0))
    asm.t32(T32.str_post(3, 1))
    asm.t16(T16.subs_imm8(2, 4))
    asm.t16(lambda a, L: T16.b(a, L[word]))
    asm.label(done)
    asm.t16(T16.BX_LR)


def zero_routine(asm: Asm, style: str, name: str) -> None:
    asm.align(4)
    asm.label(name)
    loop, done = f"{name}_loop", f"{name}_done"
    if style == "a32":
        asm.a32(A32.mov_imm(3, 0))
        asm.label(loop)
        asm.a32(A32.subs_imm(2, 2, 4))
        asm.a32(A32.str_post(3, 1))
        asm.a32(lambda a, L: A32.b(a, L[loop], cond=NE))
        asm.a32(A32.BX_LR)
        return
    asm.t16(T16.movs(3, 0))
    asm.label(loop)
    asm.t16(T16.cmp_imm(2, 0))
    asm.t16(lambda a, L: T16.bcond(EQ, a, L[done]))
    if style == "v6m":
        asm.t16(T16.str_imm(3, 1))
        asm.t16(T16.adds_imm8(1, 4))
    else:
        asm.t32(T32.str_post(3, 1))
    asm.t16(T16.subs_imm8(2, 4))
    asm.t16(lambda a, L: T16.b(a, L[loop]))
    asm.label(done)
    asm.t16(T16.BX_LR)


def null_routine(asm: Asm, style: str, name: str) -> None:
    asm.align(4)
    asm.label(name)
    if style == "a32":
        asm.a32(A32.BX_LR)
    else:
        asm.t16(T16.BX_LR)


def lz_routine(asm: Asm, style: str, name: str, fmt: str) -> None:
    """A decompressor shaped like the format's: format A masks the token with 7 and tests bit 3, B with 3 and 0x0C."""
    asm.align(4)
    asm.label(name)
    mask, test = (7, 8) if fmt == "A" else (3, 0x0C)
    loop, ext1, ext2, lit, match, done = (f"{name}_{s}" for s in ("loop", "e1", "e2", "lit", "m", "done"))
    if style == "a32":
        asm.a32(A32.add_reg(2, 2, 1))
        asm.label(loop)
        asm.a32(A32.ldrb_post(3, 0))
        asm.a32(A32.and_imm(4, 3, mask))
        asm.a32(lambda a, L: A32.b(a, L[ext1], cond=NE))
        asm.a32(A32.ldrb_post(4, 0))
        asm.label(ext1)
        asm.a32(A32.lsr_imm(5, 3, 4))
        asm.a32(lambda a, L: A32.b(a, L[ext2], cond=NE))
        asm.a32(A32.ldrb_post(5, 0))
        asm.label(ext2)
        asm.label(lit)
        asm.a32(A32.subs_imm(4, 4, 1))
        asm.a32(lambda a, L: A32.b(a, L[match], cond=EQ))
        asm.a32(A32.ldrb_post(6, 0))
        asm.a32(A32.strb_post(6, 1))
        asm.a32(lambda a, L: A32.b(a, L[lit]))
        asm.label(match)
        asm.a32(A32.tst_imm(3, test))
        asm.a32(A32.cmp_reg(1, 2))
        asm.a32(lambda a, L: A32.b(a, L[loop], cond=CC))
        asm.a32(A32.BX_LR)
        return
    if style == "v6m":
        _v6m_decompressor(asm, name, fmt)
        return
    if style == "v6m-ands":
        asm.t16(T16.adds_reg(2, 2, 1))
        asm.label(loop)
        asm.t16(T16.ldrb_imm(3, 0))
        asm.t16(T16.adds_imm8(0, 1))
        asm.t16(T16.movs(4, mask))
        asm.t16(T16.ands(4, 3))
        asm.t16(lambda a, L: T16.bcond(NE, a, L[ext1]))
        asm.t16(T16.ldrb_imm(4, 0))
        asm.t16(T16.adds_imm8(0, 1))
        asm.label(ext1)
        asm.t16(T16.lsrs(5, 3, 4))
        asm.label(lit)
        asm.t16(T16.subs_imm8(4, 1))
        asm.t16(lambda a, L: T16.bcond(EQ, a, L[match]))
        asm.t16(T16.ldrb_imm(6, 0))
        asm.t16(T16.adds_imm8(0, 1))
        asm.t16(T16.strb_imm(6, 1))
        asm.t16(T16.adds_imm8(1, 1))
        asm.t16(lambda a, L: T16.b(a, L[lit]))
        asm.label(match)
        asm.t16(T16.movs(6, test))
        asm.t16(T16.tst(3, 6))
        asm.t16(T16.cmp_reg(1, 2))
        asm.t16(lambda a, L: T16.bcond(CC, a, L[loop]))
        asm.t16(T16.BX_LR)
        return
    asm.t16(T16.add_hi(2, 1))
    asm.label(loop)
    asm.t32(T32.ldrb_post(3, 0))
    asm.t32(T32.and_imm(4, 3, mask))
    asm.t16(lambda a, L: T16.bcond(NE, a, L[ext1]))
    asm.t32(T32.ldrb_post(4, 0))
    asm.label(ext1)
    asm.t16(T16.lsrs(5, 3, 4))
    asm.t16(lambda a, L: T16.bcond(NE, a, L[ext2]))
    asm.t32(T32.ldrb_post(5, 0))
    asm.label(ext2)
    asm.label(lit)
    asm.t16(T16.subs_imm8(4, 1))
    asm.t16(lambda a, L: T16.bcond(EQ, a, L[match]))
    asm.t32(T32.ldrb_post(6, 0))
    asm.t32(T32.strb_post(6, 1))
    asm.t16(lambda a, L: T16.b(a, L[lit]))
    asm.label(match)
    asm.t32(T32.tst_imm(3, test))
    asm.label(done)
    asm.t16(T16.cmp_reg(1, 2))
    asm.t16(lambda a, L: T16.bcond(CC, a, L[loop]))
    asm.t16(T16.BX_LR)


def _v6m_decompressor(asm: Asm, name: str, fmt: str) -> None:
    """A complete ARMv6-M (Thumb-1) decoder of format A or B: ``r0`` source, ``r1`` destination, ``r2`` size.

    Thumb-1 has no AND immediate, so the token's literal count is taken with
    a shift pair (``LSLS r4, r3, #29; LSRS r4, r4, #29`` for ``T & 7``, ``#30``
    for ``T & 3``) and format A's back-reference flag (bit 3) by shifting it
    into the sign (``LSLS r6, r3, #28; BPL``).
    """
    lab = {k: f"{name}_{k}" for k in ("loop", "l_ok", "m_ok", "lits", "lit", "after", "zero", "zl", "copy", "next",
                                      "near", "cls", "dist", "far")}
    shift = 29 if fmt == "A" else 30
    asm.t16(T16.push([4, 5, 6, 7]))
    asm.t16(T16.adds_reg(2, 2, 1))                       # r2 = end of the output
    asm.label(lab["loop"])
    asm.t16(T16.ldrb_imm(3, 0))                          # T
    asm.t16(T16.adds_imm8(0, 1))
    if fmt == "B":                                       # r7 = the distance class (T >> 2) & 3
        asm.t16(T16.movs(7, 0x0C))
        asm.t16(T16.tst(3, 7))
        asm.t16(lambda a, L: T16.bcond(EQ, a, L[lab["near"]]))
        asm.t16(T16.lsls(7, 3, 28))
        asm.t16(T16.lsrs(7, 7, 30))
        asm.t16(lambda a, L: T16.b(a, L[lab["cls"]]))
        asm.label(lab["near"])
        asm.t16(T16.movs(7, 0))
        asm.label(lab["cls"])
    asm.t16(T16.lsls(4, 3, shift))                       # L = T & 7 (A) or T & 3 (B)
    asm.t16(T16.lsrs(4, 4, shift))
    asm.t16(lambda a, L: T16.bcond(NE, a, L[lab["l_ok"]]))
    asm.t16(T16.ldrb_imm(4, 0))
    asm.t16(T16.adds_imm8(0, 1))
    asm.label(lab["l_ok"])
    asm.t16(T16.lsrs(5, 3, 4))                           # M = T >> 4
    asm.t16(lambda a, L: T16.bcond(NE, a, L[lab["m_ok"]]))
    asm.t16(T16.ldrb_imm(5, 0))
    asm.t16(T16.adds_imm8(0, 1))
    asm.label(lab["m_ok"])
    asm.label(lab["lits"])
    asm.t16(T16.subs_imm8(4, 1))                         # L - 1 literals
    asm.t16(lambda a, L: T16.bcond(EQ, a, L[lab["after"]]))
    asm.t16(T16.ldrb_imm(6, 0))
    asm.t16(T16.adds_imm8(0, 1))
    asm.t16(T16.strb_imm(6, 1))
    asm.t16(T16.adds_imm8(1, 1))
    asm.t16(lambda a, L: T16.b(a, L[lab["lits"]]))
    asm.label(lab["after"])
    if fmt == "A":
        asm.t16(T16.lsls(6, 3, 28))                      # bit 3 into the sign
        asm.t16(lambda a, L: T16.bcond(PL, a, L[lab["zero"]]))
        asm.t16(T16.ldrb_imm(6, 0))                      # distance
        asm.t16(T16.adds_imm8(0, 1))
    else:
        asm.t16(T16.cmp_imm(5, 0))
        asm.t16(lambda a, L: T16.bcond(EQ, a, L[lab["next"]]))
        asm.t16(T16.ldrb_imm(6, 0))                      # offset byte
        asm.t16(T16.adds_imm8(0, 1))
        asm.t16(T16.cmp_imm(7, 0x03))                    # class 3: the next byte is the high byte instead
        asm.t16(lambda a, L: T16.bcond(NE, a, L[lab["dist"]]))
        asm.t16(T16.ldrb_imm(7, 0))
        asm.t16(T16.adds_imm8(0, 1))
        asm.label(lab["dist"])
        asm.t16(T16.lsls(7, 7, 8))                       # distance = offset + 256 * (class or high byte)
        asm.t16(T16.adds_reg(6, 6, 7))
    asm.t16(T16.subs_reg(6, 1, 6))                       # back-reference source
    asm.t16(T16.adds_imm8(5, 2))                         # M + 2 bytes
    asm.label(lab["copy"])
    asm.t16(T16.ldrb_imm(4, 6))
    asm.t16(T16.adds_imm8(6, 1))
    asm.t16(T16.strb_imm(4, 1))
    asm.t16(T16.adds_imm8(1, 1))
    asm.t16(T16.subs_imm8(5, 1))
    asm.t16(lambda a, L: T16.bcond(NE, a, L[lab["copy"]]))
    if fmt == "A":
        asm.t16(lambda a, L: T16.b(a, L[lab["next"]]))
        asm.label(lab["zero"])                           # M zero bytes
        asm.t16(T16.movs(4, 0))
        asm.t16(T16.cmp_imm(5, 0))
        asm.t16(lambda a, L: T16.bcond(EQ, a, L[lab["next"]]))
        asm.label(lab["zl"])
        asm.t16(T16.strb_imm(4, 1))
        asm.t16(T16.adds_imm8(1, 1))
        asm.t16(T16.subs_imm8(5, 1))
        asm.t16(lambda a, L: T16.bcond(NE, a, L[lab["zl"]]))
    asm.label(lab["next"])
    asm.t16(T16.cmp_reg(1, 2))
    asm.t16(lambda a, L: T16.bcond(CC, a, L[lab["loop"]]))
    asm.t16(T16.pop([4, 5, 6, 7]))


def iar_zero_routine(asm: Asm, name: str) -> None:
    """Reads ``(size, destination)`` pairs through r0 and returns r0 past the terminator."""
    asm.align(4)
    asm.label(name)
    loop, fill, done = f"{name}_loop", f"{name}_fill", f"{name}_done"
    asm.t16(T16.movs(1, 0))
    asm.label(loop)
    asm.t32(T32.ldr_post(2, 0))
    asm.t16(T16.cmp_imm(2, 0))
    asm.t16(lambda a, L: T16.bcond(EQ, a, L[done]))
    asm.t32(T32.ldr_post(3, 0))
    asm.label(fill)
    asm.t32(T32.str_post(1, 3))
    asm.t16(T16.subs_imm8(2, 4))
    asm.t16(lambda a, L: T16.bcond(NE, a, L[fill]))
    asm.t16(lambda a, L: T16.b(a, L[loop]))
    asm.label(done)
    asm.t16(T16.BX_LR)


def iar_copy_routine(asm: Asm, name: str) -> None:
    """Reads ``(size, source offset, destination)`` triples through r0."""
    asm.align(4)
    asm.label(name)
    loop, copy, done = f"{name}_loop", f"{name}_copy", f"{name}_done"
    asm.t16(T16.push([4, 5]))
    asm.label(loop)
    asm.t32(T32.ldr_post(1, 0))
    asm.t16(T16.cmp_imm(1, 0))
    asm.t16(lambda a, L: T16.bcond(EQ, a, L[done]))
    asm.t16(T16.ldr_imm(2, 0))
    asm.t16(T16.adds_reg(2, 2, 0))
    asm.t16(T16.ldr_imm(3, 0, 4))
    asm.t16(T16.adds_imm8(0, 8))
    asm.label(copy)
    asm.t32(T32.ldr_post(4, 2))
    asm.t32(T32.str_post(4, 3))
    asm.t16(T16.subs_imm8(1, 4))
    asm.t16(lambda a, L: T16.bcond(NE, a, L[copy]))
    asm.t16(lambda a, L: T16.b(a, L[loop]))
    asm.label(done)
    asm.t16(T16.pop([4, 5]))


# --------------------------------------------------------------------------- firmware


@dataclass
class Firmware:
    """A synthetic image: ``data`` at ``base`` plus what the startup code would leave in RAM."""

    base: int
    data: bytes
    labels: Labels
    symbols: Dict[str, int] = field(default_factory=dict)
    expected: List[Tuple[int, bytes]] = field(default_factory=list)
    thumb: bool = True
    executable: bool = True
    writable: bool = False

    @property
    def end(self) -> int:
        return self.base + len(self.data)

    def region(self) -> Region:
        return Region(self.base, self.data, True, self.writable, self.executable, "flash")

    def image(self, extra: Sequence[Region] = (), **kwargs) -> MemoryImage:
        return MemoryImage([self.region(), *extra], **kwargs)

    def symbol_map(self) -> Dict[str, List[int]]:
        return {name: [addr] for name, addr in self.symbols.items()}

    def name_at(self) -> Callable[[int], Optional[str]]:
        names = {addr & ~1: name for name, addr in self.symbols.items()}
        return names.get

    def ram(self) -> Dict[int, bytes]:
        """The expected contents of RAM, one entry per destination."""
        return dict(self.expected)


def _vector_table(asm: Asm, sp: int, count: int = 16) -> None:
    asm.label("vectors")
    asm.word(sp)
    asm.word(lambda L: L["Reset_Handler"] | 1)
    for _ in range(count - 2):
        asm.word(lambda L: L["Default_Handler"] | 1)


def _default_handler(asm: Asm, thumb: bool) -> None:
    asm.align(4)
    asm.label("Default_Handler")
    if thumb:
        asm.t16(lambda a, L: T16.b(a, a))
    else:
        asm.a32(lambda a, L: A32.b(a, a))


def _rng(seed: int) -> random.Random:
    return random.Random(seed)


@dataclass
class Item:
    """One planned table entry: ``kind`` copy, zero, A, B (compressed), null or a handler label for custom tests."""

    kind: str
    size: int
    dst: int
    data: Optional[bytes] = None


def default_items(ram: int, seed: int = 1, formats: Sequence[str] = ("copy", "A", "zero")) -> List[Item]:
    rng = _rng(seed)
    items = []
    cursor = ram
    for kind in formats:
        size = rng.choice((0x40, 0x100, 0x230, 0x400))
        data = None if kind in ("zero", "null") else lzenc.sample_data(rng, size)
        items.append(Item(kind, size, cursor, data))
        cursor += size + 0x40
    return items


def _scatterload(asm: Asm, style: str, anchor: str) -> None:
    """``__scatterload``: the table bounds (absolute literals or relative to a pool), then a loop that loads each
    entry and calls its handler (``LDR r3, [r4, #12]`` / ``LDM ..., {r0-r3}`` and ``BLX r3``)."""
    thumb = style != "a32"
    loop, check, done = "__scatterload_walk", "__scatterload_check", "__scatterload_done"
    if anchor == "self-relative":
        if thumb and style.startswith("v6m"):
            asm.t16(lambda a, L: T16.adr(0, a, L["__scatterload_pool"]))
            asm.t16(T16.ldm(0, [2, 3]))
            asm.t16(T16.adds_reg(2, 2, 0))
            asm.t16(T16.adds_reg(3, 3, 0))
            asm.t16(T16.movs_reg(4, 2))
            asm.t16(T16.movs_reg(5, 3))
        elif thumb:
            asm.t16(lambda a, L: T16.adr(0, a, L["__scatterload_pool"]))
            asm.t32(T32.ldm(0, [10, 11], writeback=False))
            asm.t16(T16.add_hi(10, 0))
            asm.t16(T16.add_hi(11, 0))
        else:
            asm.a32(lambda a, L: A32.adr(0, a, L["__scatterload_pool"]))
            asm.a32(A32.ldm(0, [10, 11], writeback=False))
            asm.a32(A32.add_reg(10, 10, 0))
            asm.a32(A32.add_reg(11, 11, 0))
    else:
        loader = thumb_ldr if thumb else a32_ldr
        loader(asm, 4, "Region$$Table$$Base")
        loader(asm, 5, "Region$$Table$$Limit")
    if not thumb:
        base, limit = (10, 11) if anchor == "self-relative" else (4, 5)
        asm.label(loop)
        asm.a32(A32.cmp_reg(base, limit))
        asm.a32(lambda a, L: A32.b(a, L[done], cond=EQ))
        asm.a32(A32.ldm(base, [0, 1, 2, 3]))
        asm.a32(A32.blx(3))
        asm.a32(lambda a, L: A32.b(a, L[loop]))
        asm.label(done)
        asm.a32(lambda a, L: A32.b(a, a))
    elif anchor == "self-relative" and not style.startswith("v6m"):
        asm.t16(lambda a, L: T16.b(a, L[check]))
        asm.label(loop)
        asm.t32(T32.ldm(10, [0, 1, 2, 3]))
        asm.t16(T16.blx(3))
        asm.label(check)
        asm.t16(T16.cmp_hi(10, 11))
        asm.t16(lambda a, L: T16.bcond(CC, a, L[loop]))
    else:
        asm.t16(lambda a, L: T16.b(a, L[check]))
        asm.label(loop)
        asm.t16(T16.ldr_imm(3, 4, 12))
        asm.t16(T16.ldm(4, [0, 1, 2]))
        asm.t16(T16.blx(3))
        asm.t16(T16.adds_imm8(4, 4))
        asm.label(check)
        asm.t16(T16.cmp_reg(4, 5))
        asm.t16(lambda a, L: T16.bcond(CC, a, L[loop]))
    if thumb:
        asm.label("__scatterload_loop")
        asm.t16(lambda a, L: T16.b(a, a))
    if anchor == "self-relative":
        asm.align(4)
        asm.label("__scatterload_pool")
        asm.word(lambda L: L["Region$$Table$$Base"] - L["__scatterload_pool"])
        asm.word(lambda L: L["Region$$Table$$Limit"] - L["__scatterload_pool"])
    else:
        asm.pool()


def armlink_firmware(*, style: str = "v7m", items: Optional[Sequence[Item]] = None, anchor: str = "self-relative",
                     base: int = 0x08000000, ram: int = 0x20000000, vector: Optional[bool] = None,
                     symbols: bool = False, seed: int = 7, handler_names: bool = False,
                     trailing_b: bool = True, even_handlers: bool = False) -> Firmware:
    """An Arm Compiler image: ``__scatterload`` with its table anchor, the handlers, the table and the load data.

    ``even_handlers`` stores Thumb handler addresses without the Thumb bit (the startup code sets it when it
    calls), as Cortex-M images often do.
    """
    thumb = style != "a32"
    vector = thumb if vector is None else vector
    items = list(items) if items is not None else default_items(ram, seed)
    rng = _rng(seed)
    asm = Asm()
    if vector:
        _vector_table(asm, ram + 0x20000)
    elif not thumb:
        asm.a32(lambda a, L: A32.b(a, L["Reset_Handler"]))
        asm.a32(lambda a, L: A32.b(a, L["Default_Handler"]))
    asm.align(4)
    asm.label("Reset_Handler")
    if thumb:
        thumb_ldr(asm, 0, lambda L: L["SystemInit"] | 1)
        asm.t16(T16.blx(0))
        thumb_ldr(asm, 0, lambda L: L["__main"] | 1)
        asm.t16(T16.bx(0))
        asm.pool()
    else:
        asm.a32(lambda a, L: A32.bl(a, L["SystemInit"]))
        asm.a32(lambda a, L: A32.b(a, L["__main"]))
    _default_handler(asm, thumb)
    null_routine(asm, style, "SystemInit")
    asm.align(4)
    asm.label("__main")
    asm.label("__scatterload")
    _scatterload(asm, style, anchor)
    routines = {"copy": "__scatterload_copy", "zero": "__scatterload_zeroinit", "null": "__scatterload_null",
                "A": "__decompress1", "B": "__decompress2"}
    used = sorted({item.kind for item in items if item.kind in routines})
    for kind in used:
        name = routines[kind]
        if kind == "copy":
            copy_routine(asm, style, name)
        elif kind == "zero":
            zero_routine(asm, style, name)
        elif kind == "null":
            null_routine(asm, style, name)
        else:
            lz_routine(asm, style, name, kind)
    asm.align(16)
    asm.label("Region$$Table$$Base")
    payloads: List[Tuple[str, bytes]] = []
    expected: List[Tuple[int, bytes]] = []
    for index, item in enumerate(items):
        payload_label = f"payload{index}"
        handler = routines.get(item.kind, item.kind)
        if item.kind == "copy":
            payloads.append((payload_label, item.data))
            expected.append((item.dst, item.data))
        elif item.kind in ("A", "B"):
            packed = lzenc.encode_a(item.data, rng) if item.kind == "A" else \
                lzenc.encode_b(item.data, rng, trailing=trailing_b)
            payloads.append((payload_label, packed))
            expected.append((item.dst, item.data))
        elif item.kind == "zero":
            expected.append((item.dst, bytes(item.size)))
        load: Value = payload_label if any(p[0] == payload_label for p in payloads) else 0
        asm.word(load)
        asm.word(item.dst)
        asm.word(item.size)
        asm.word(lambda L, h=handler: L[h] | (1 if thumb and not even_handlers else 0))
    asm.label("Region$$Table$$Limit")
    for label, payload in payloads:
        asm.align(4)  # armlink places each region's load data word aligned
        asm.label(label)
        asm.raw(payload)
    asm.align(4)
    data, labels = asm.assemble(base)
    names = {}
    if symbols:
        names = {"Region$$Table$$Base": labels["Region$$Table$$Base"],
                 "Region$$Table$$Limit": labels["Region$$Table$$Limit"], "__scatterload": labels["__scatterload"],
                 "Reset_Handler": labels["Reset_Handler"]}
    if handler_names:
        for kind in used:
            names[routines[kind]] = labels[routines[kind]] | (1 if thumb else 0)
    return Firmware(base, data, labels, names, expected, thumb)


@dataclass
class IarRecord:
    """A record for ``routine`` (zero, copy, lz77 or another label) with ``(size, dst, data)`` items."""

    routine: str
    items: List[Tuple[int, int, Optional[bytes]]]


def iar_firmware(*, records: Optional[Sequence[IarRecord]] = None, base: int = 0x00000000, ram: int = 0x20000000,
                 symbols: bool = False, routine_names: bool = False, seed: int = 11) -> Firmware:
    """An IAR image: ``__iar_data_init3`` with Base/Limit in its pool, the init routines, the table and the data."""
    rng = _rng(seed)
    if records is None:
        data1 = lzenc.sample_data(rng, 0x80)
        data2 = lzenc.sample_data(rng, 0x40)
        records = [IarRecord("zero", [(0x100, ram + 0x400, None), (0x20, ram + 0x600, None)]),
                   IarRecord("copy", [(0x80, ram, data1), (0x40, ram + 0x200, data2)])]
    asm = Asm()
    _vector_table(asm, ram + 0x8000)
    asm.align(4)
    asm.label("Reset_Handler")
    thumb_ldr(asm, 0, lambda L: L["__iar_program_start"] | 1)
    asm.t16(T16.bx(0))
    asm.pool()
    _default_handler(asm, True)
    asm.align(4)
    asm.label("__iar_program_start")
    asm.t32(lambda a, L: T32.bl(a, L["__iar_data_init3"]))
    asm.t16(lambda a, L: T16.b(a, a))
    asm.align(4)
    asm.label("__iar_data_init3")
    asm.t16(T16.push([4, 5]))
    thumb_ldr(asm, 4, "Region$$Table$$Base")
    thumb_ldr(asm, 5, "Region$$Table$$Limit")
    asm.t16(lambda a, L: T16.b(a, L["__iar_data_init3_check"]))
    asm.label("__iar_data_init3_loop")
    asm.t32(T32.ldr_post(1, 4))              # the routine's offset, relative to its record
    asm.t16(T16.adds_reg(1, 1, 4))
    asm.t16(T16.subs_imm8(1, 4))
    asm.t16(T16.movs_reg(0, 4))              # r0: the routine's parameters
    asm.t16(T16.blx(1))
    asm.t16(T16.movs_reg(4, 0))              # r0 returns past the parameters
    asm.label("__iar_data_init3_check")
    asm.t16(T16.cmp_reg(4, 5))
    asm.t16(lambda a, L: T16.bcond(CC, a, L["__iar_data_init3_loop"]))
    asm.t16(T16.pop([4, 5]))
    asm.pool()
    routines = {"zero": "__iar_zero_init3", "copy": "__iar_copy_init3", "lz77": "__iar_lz77_init3"}
    iar_zero_routine(asm, routines["zero"])
    iar_copy_routine(asm, routines["copy"])
    null_routine(asm, "v7m", routines["lz77"])
    asm.align(4)
    asm.label("Region$$Table$$Base")
    expected: List[Tuple[int, bytes]] = []
    payloads: List[Tuple[str, bytes]] = []
    for r_index, record in enumerate(records):
        here = f"record{r_index}"
        asm.label(here)
        routine = routines.get(record.routine, record.routine)
        asm.word(lambda L, h=here, r=routine: (L[r] | 1) - L[h])
        for i_index, (size, dst, data) in enumerate(record.items):
            asm.word(size)
            if record.routine in ("copy", "lz77"):
                field_label = f"field{r_index}_{i_index}"
                payload_label = f"idata{r_index}_{i_index}"
                asm.label(field_label)
                asm.word(lambda L, f=field_label, p=payload_label: L[p] - L[f])
                payloads.append((payload_label, data or b""))
                if record.routine == "copy" and not dst & 1:
                    expected.append((dst, data))
            elif record.routine == "zero" and not dst & 1:
                expected.append((dst, bytes(size)))
            asm.word(dst)
        asm.word(0)
    asm.label("Region$$Table$$Limit")
    for label, payload in payloads:
        asm.align(4)
        asm.label(label)
        asm.raw(payload)
    asm.align(4)
    data, labels = asm.assemble(base)
    names = {}
    if symbols:
        names.update({"Region$$Table$$Base": labels["Region$$Table$$Base"],
                      "Region$$Table$$Limit": labels["Region$$Table$$Limit"],
                      "__iar_data_init3": labels["__iar_data_init3"] | 1})
    if routine_names:
        for name in routines.values():
            names[name] = labels[name] | 1
    return Firmware(base, data, labels, names, expected, True)


GNU_ORDERS = ("st_new", "st_old", "nordic", "cortex_m_rt")


def _nonzero(rng: random.Random, size: int) -> bytes:
    """Initialized data with no zero bytes, so a copy that was never read cannot pass as zeros."""
    return bytes(b or 0xA5 for b in lzenc.sample_data(rng, size))


def gnu_firmware(*, order: str = "st_new", base: int = 0x08000000, ram: int = 0x20000000, data_size: int = 0x60,
                 bss_size: int = 0x120, ccm: bool = False, symbols: bool = False, vector: bool = True,
                 seed: int = 3, flip: bool = False) -> Firmware:
    """A GNU image whose reset handler copies ``.data`` and clears ``.bss`` in one of three literal orders.

    ``flip``: the stack lies below the static data (as Knurling's flip-link links it): ``.data`` starts 4 KiB into
    RAM, at the initial stack pointer.
    """
    rng = _rng(seed)
    init = _nonzero(rng, data_size)
    ccm_init = _nonzero(rng, 0x20)
    sdata = ram + 0x1000 if flip else ram
    edata = sdata + data_size
    sbss, ebss = edata, edata + bss_size
    sccm, eccm = 0x10000000, 0x10000020
    estack = sdata if flip else ram + 0x20000
    names = {"nordic": ("__etext", "__data_start__", "__data_end__", "__bss_start__", "__bss_end__"),
             "cortex_m_rt": ("__sidata", "__sdata", "__edata", "__sbss", "__ebss")}.get(
        order, ("_sidata", "_sdata", "_edata", "_sbss", "_ebss"))
    asm = Asm()
    if vector:
        _vector_table(asm, estack)
    asm.align(4)
    asm.label("Reset_Handler")
    if order == "st_new":
        thumb_ldr(asm, 0, estack)
        asm.t16(T16.mov_hi(13, 0))
        asm.t32(lambda a, L: T32.bl(a, L["SystemInit"]))
        thumb_ldr(asm, 0, sdata)
        thumb_ldr(asm, 1, edata)
        thumb_ldr(asm, 2, "data_init")
        asm.t16(T16.movs(3, 0))
        asm.t16(lambda a, L: T16.b(a, L["LoopCopyDataInit"]))
        asm.label("CopyDataInit")
        asm.t16(T16.ldr_reg(4, 2, 3))
        asm.t16(T16.str_reg(4, 0, 3))
        asm.t16(T16.adds_imm8(3, 4))
        asm.label("LoopCopyDataInit")
        asm.t16(T16.adds_reg(4, 0, 3))
        asm.t16(T16.cmp_reg(4, 1))
        asm.t16(lambda a, L: T16.bcond(CC, a, L["CopyDataInit"]))
        thumb_ldr(asm, 2, sbss)
        thumb_ldr(asm, 4, ebss)
        asm.t16(T16.movs(3, 0))
        asm.t16(lambda a, L: T16.b(a, L["LoopFillZerobss"]))
        asm.label("FillZerobss")
        asm.t16(T16.str_imm(3, 2))
        asm.t16(T16.adds_imm8(2, 4))
        asm.label("LoopFillZerobss")
        asm.t16(T16.cmp_reg(2, 4))
        asm.t16(lambda a, L: T16.bcond(CC, a, L["FillZerobss"]))
        if ccm:
            thumb_ldr(asm, 0, sccm)
            thumb_ldr(asm, 1, eccm)
            thumb_ldr(asm, 2, "ccm_init")
        asm.t32(lambda a, L: T32.bl(a, L["main"]))
        asm.t16(T16.BX_LR)
    elif order == "st_old":
        asm.t16(T16.movs(1, 0))
        asm.t16(lambda a, L: T16.b(a, L["LoopCopyDataInit"]))
        asm.label("CopyDataInit")
        thumb_ldr(asm, 3, "data_init")
        asm.t16(T16.ldr_reg(3, 3, 1))
        asm.t16(T16.str_reg(3, 0, 1))
        asm.t16(T16.adds_imm8(1, 4))
        asm.label("LoopCopyDataInit")
        thumb_ldr(asm, 0, sdata)
        thumb_ldr(asm, 3, edata)
        asm.t16(T16.adds_reg(2, 0, 1))
        asm.t16(T16.cmp_reg(2, 3))
        asm.t16(lambda a, L: T16.bcond(CC, a, L["CopyDataInit"]))
        thumb_ldr(asm, 2, sbss)
        asm.t16(lambda a, L: T16.b(a, L["LoopFillZerobss"]))
        asm.label("FillZerobss")
        asm.t16(T16.movs(3, 0))
        asm.t16(T16.str_imm(3, 2))
        asm.t16(T16.adds_imm8(2, 4))
        asm.label("LoopFillZerobss")
        thumb_ldr(asm, 3, ebss)
        asm.t16(T16.cmp_reg(2, 3))
        asm.t16(lambda a, L: T16.bcond(CC, a, L["FillZerobss"]))
        asm.t32(lambda a, L: T32.bl(a, L["SystemInit"]))
        asm.t32(lambda a, L: T32.bl(a, L["main"]))
        asm.t16(T16.BX_LR)
    elif order == "cortex_m_rt":
        # .bss first, then .data (the order of the cortex-m-rt reset handler)
        thumb_ldr(asm, 0, sbss)
        thumb_ldr(asm, 1, ebss)
        asm.t16(T16.movs(2, 0))
        asm.label("zero_loop")
        asm.t16(T16.cmp_reg(1, 0))
        asm.t16(lambda a, L: T16.bcond(EQ, a, L["zero_done"]))
        asm.t16(T16.stm(0, [2]))
        asm.t16(lambda a, L: T16.b(a, L["zero_loop"]))
        asm.label("zero_done")
        thumb_ldr(asm, 0, sdata)
        thumb_ldr(asm, 1, edata)
        thumb_ldr(asm, 2, "data_init")
        asm.label("copy_loop")
        asm.t16(T16.cmp_reg(1, 0))
        asm.t16(lambda a, L: T16.bcond(EQ, a, L["copy_done"]))
        asm.t16(T16.ldm(2, [3]))
        asm.t16(T16.stm(0, [3]))
        asm.t16(lambda a, L: T16.b(a, L["copy_loop"]))
        asm.label("copy_done")
        asm.t32(lambda a, L: T32.bl(a, L["main"]))
    else:
        thumb_ldr(asm, 1, "data_init")
        thumb_ldr(asm, 2, sdata)
        thumb_ldr(asm, 3, edata)
        asm.t16(T16.subs_reg(3, 3, 2))
        asm.t16(lambda a, L: T16.bcond(LE, a, L["done1"]))
        asm.label("loop1")
        asm.t16(T16.subs_imm8(3, 4))
        asm.t16(T16.ldr_reg(0, 1, 3))
        asm.t16(T16.str_reg(0, 2, 3))
        asm.t16(lambda a, L: T16.bcond(GT, a, L["loop1"]))
        asm.label("done1")
        thumb_ldr(asm, 1, sbss)
        thumb_ldr(asm, 2, ebss)
        asm.t16(T16.movs(0, 0))
        asm.t16(T16.subs_reg(2, 2, 1))
        asm.t16(lambda a, L: T16.bcond(LE, a, L["done3"]))
        asm.label("loop3")
        asm.t16(T16.subs_imm8(2, 4))
        asm.t16(T16.str_reg(0, 1, 2))
        asm.t16(lambda a, L: T16.bcond(GT, a, L["loop3"]))
        asm.label("done3")
        asm.t32(lambda a, L: T32.bl(a, L["SystemInit"]))
        asm.t32(lambda a, L: T32.bl(a, L["main"]))
    asm.pool()
    _default_handler(asm, True)
    null_routine(asm, "v7m", "SystemInit")
    null_routine(asm, "v7m", "main")
    asm.align(4)
    asm.label("data_init")
    asm.raw(init)
    asm.align(4)
    asm.label("ccm_init")
    asm.raw(ccm_init)
    asm.align(4)
    data, labels = asm.assemble(base)
    expected = [(sdata, init), (sbss, bytes(bss_size))]
    if ccm and order == "st_new":
        expected.append((sccm, ccm_init))
    syms: Dict[str, int] = {"Reset_Handler": labels["Reset_Handler"] | 1}
    if symbols:
        syms.update(dict(zip(names, (labels["data_init"], sdata, edata, sbss, ebss))))
    return Firmware(base, data, labels, syms, expected, True)


#: Where the second ``.data`` bank of :func:`section_table_firmware` executes (CCM-like RAM).
SECOND_BANK = 0x10000000


def section_table_firmware(*, layout: str = "cmsis", unit: int = 4, base: int = 0x08000000, ram: int = 0x20000000,
                           data_size: int = 0x44, bank_size: int = 0x20, bss_size: int = 0x124, symbols: bool = False,
                           seed: int = 5) -> Firmware:
    """A GNU image whose reset handler walks a copy table (two ``.data`` banks) and a zero table (``.bss``).

    ``layout`` ``cmsis`` loads the four bounds of ``__copy_table_start__`` to
    ``__zero_table_end__``; ``nxp`` loads ``__data_section_table``, its end
    and ``__bss_section_table_end`` (the zero table follows the copy table).
    ``unit`` 4 stores word counts (CMSIS 5.6 and later), 1 byte sizes (older
    CMSIS startup files, NXP).  Sizes are multiples of 4 bytes.
    """
    rng = _rng(seed)
    init = _nonzero(rng, data_size)
    bank = _nonzero(rng, bank_size)
    sdata, sbss = ram, ram + data_size
    asm = Asm()
    _vector_table(asm, ram + 0x20000)
    asm.align(4)
    asm.label("Reset_Handler")
    if layout == "nxp":
        for reg, value in enumerate(("copy_table", "zero_table", "zero_table_end")):
            thumb_ldr(asm, reg, value)
    else:
        for reg, value in enumerate(("copy_table", "zero_table", "zero_table", "zero_table_end")):
            thumb_ldr(asm, reg, value)
    asm.t32(lambda a, L: T32.bl(a, L["main"]))
    asm.t16(T16.BX_LR)
    asm.pool()
    _default_handler(asm, True)
    null_routine(asm, "v7m", "main")
    asm.align(4)
    asm.label("copy_table")
    for source, dst, size in (("data_init", sdata, data_size), ("bank_init", SECOND_BANK, bank_size)):
        asm.word(source)
        asm.word(dst)
        asm.word(size // unit)
    asm.label("zero_table")
    asm.word(sbss)
    asm.word(bss_size // unit)
    asm.label("zero_table_end")
    asm.label("data_init")
    asm.raw(init)
    asm.align(4)
    asm.label("bank_init")
    asm.raw(bank)
    asm.align(4)
    data, labels = asm.assemble(base)
    expected = [(sdata, init), (SECOND_BANK, bank), (sbss, bytes(bss_size))]
    syms: Dict[str, int] = {"Reset_Handler": labels["Reset_Handler"] | 1}
    if symbols:
        names = ("__data_section_table", "__data_section_table_end", "__bss_section_table",
                 "__bss_section_table_end") if layout == "nxp" else (
            "__copy_table_start__", "__copy_table_end__", "__zero_table_start__", "__zero_table_end__")
        syms.update(dict(zip(names, (labels["copy_table"], labels["zero_table"], labels["zero_table"],
                                     labels["zero_table_end"]))))
    return Firmware(base, data, labels, syms, expected, True)


def ram_after(recovery, firmware: Firmware) -> Dict[int, bytes]:
    """What the applicable entries of ``recovery`` write, per destination.

    Zero-init entries write zero bytes; an applicable copy or decompression
    entry without its bytes is an error of the analysis, never zeros.
    """
    out = {}
    for entry in recovery.applicable:
        if entry.kind == "zero":
            out[entry.dst] = bytes(entry.size)
        else:
            assert entry.data is not None, f"applicable {entry.kind} entry at {entry.dst:#x} has no bytes"
            assert len(entry.data) == entry.size, entry
            out[entry.dst] = entry.data
    return out
