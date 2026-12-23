"""Instruction features for recognizing startup routines: a small decoder, not a disassembler.

Only the encodings the recognizers need are decoded, written from the Arm
Architecture Reference Manual:

* Thumb 16-bit: LDR (literal), ADR, MOVS (immediate), LDM/STM, LDR/STR/LDRB/STRB
  (immediate and register), ADD (register, also high registers), ADDS/SUBS
  (immediate), LSLS/LSRS (immediate), ANDS and TST (register), BX LR, POP with PC,
  B (conditional and unconditional).
* Thumb 32-bit: LDR.W (literal), ADR.W, AND/TST (modified immediate), MOV.W and
  MOVW (immediate), LDR/STR/LDRB/STRB (immediate and register), LDM.W/STM.W,
  POP.W with PC, B.W and BL.
* A32: LDR (literal), ADD/SUB Rd, PC, #imm (ADR), ADD/SUB (immediate), AND/TST
  (immediate), MOV and MOVW (immediate), LDR/STR/LDRB/STRB (immediate and
  register), LDM/STM, POP with PC, ADD (register), BX LR, B and BL.

Loads and stores record whether they write the base register back.  Anything
else decodes as ``other`` with its correct width, so a scan steps over it.  A
read outside the backed image raises :class:`~.errors.ParseError` and ends a
scan; nothing else escapes.

:class:`ReferenceIndex` and :func:`dispatches` find the startup code that walks
an init table: an instruction that loads the table bounds PC-relative, followed
by an indirect call through a register.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from .errors import ParseError
from .image import ADDRESS_LIMIT, MemoryImage
from .model import MASK32, Budget

__all__ = [
    "FEATURES", "FEATURE_INSNS", "Insn", "LiteralLoad", "AdrRef", "MAX_REFS_PER_TARGET", "REF_REACH", "REF_WINDOW",
    "Reference",
    "ReferenceIndex", "arm_expand_imm", "decode", "decode_a32", "decode_t16", "decode_t32", "dispatches",
    "features", "literal_loads", "routine_refs", "thumb_expand_imm",
]

#: The features :func:`features` reports.
FEATURES = ("bx_lr_first", "word_load_r0", "word_store_r1", "byte_load_r0", "zero_reg", "const7", "const3",
            "test8", "test12", "end_ptr_add", "loop", "walk_r0", "walk_r1")
#: Instructions :func:`features` reads by default.
FEATURE_INSNS = 40
#: Bytes of code indexed at a time for PC-relative references.
REF_WINDOW = 1 << 16
#: How far a PC-relative literal load or ADR reaches (4095 bytes from the aligned PC, plus the PC offset).
REF_REACH = 4096 + 8
#: PC-relative references to one target the index keeps at most (the rest are counted, see ``dropped_at``).
MAX_REFS_PER_TARGET = 64
#: Condition codes MI and PL (a branch on the sign bit).
_SIGN_CONDITIONS = (4, 5)

#: ``(instruction address, register, literal address, value)``.
LiteralLoad = Tuple[int, int, int, int]
#: ``(instruction address, register, target address)``.
AdrRef = Tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class Insn:
    """One decoded instruction: ``op`` names the form, the other fields hold the operands it has."""

    addr: int
    size: int
    op: str
    rd: int = -1
    rn: int = -1
    rm: int = -1
    imm: int = 0
    target: int = -1
    byte: bool = False
    #: The base register is written back (LDM/STM with ``!``, pre- or post-indexed addressing).
    wb: bool = False


def _ror(value: int, amount: int) -> int:
    amount %= 32
    return ((value >> amount) | (value << (32 - amount))) & MASK32


def thumb_expand_imm(imm12: int) -> int:
    """ThumbExpandImm: the value of a Thumb-2 modified immediate ``i:imm3:imm8``."""
    imm8 = imm12 & 0xFF
    if imm12 >> 10 == 0:
        mode = (imm12 >> 8) & 3
        if mode == 0:
            return imm8
        if mode == 1:
            return (imm8 << 16) | imm8
        if mode == 2:
            return (imm8 << 24) | (imm8 << 8)
        return imm8 * 0x01010101
    return _ror(0x80 | (imm12 & 0x7F), imm12 >> 7)


def arm_expand_imm(imm12: int) -> int:
    """ARMExpandImm: an 8-bit value rotated right by twice the 4-bit rotation."""
    return _ror(imm12 & 0xFF, 2 * ((imm12 >> 8) & 0xF))


def _sext(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (value & (sign - 1)) - (value & sign)


def _lookup(table: Tuple[Tuple[int, Tuple[str, bool]], ...], key: int) -> Optional[Tuple[str, bool]]:
    for candidate, value in table:
        if candidate == key:
            return value
    return None


# --------------------------------------------------------------------------- Thumb 16-bit

#: ``(top five bits, (operation, byte access))`` of LDR/STR/LDRB/STRB (immediate).
_T16_SINGLE = ((0b01101, ("load", False)), (0b01100, ("store", False)), (0b01111, ("load", True)),
               (0b01110, ("store", True)))
#: ``(top seven bits, (operation, byte access))`` of LDR/STR/LDRB/STRB (register).
_T16_REGISTER = ((0b0101100, ("load", False)), (0b0101000, ("store", False)), (0b0101110, ("load", True)),
                 (0b0101010, ("store", True)))


def decode_t16(hw: int, addr: int) -> Insn:
    pc4 = (addr + 4) & ~3
    top5 = hw >> 11
    if hw == 0x4770:
        return Insn(addr, 2, "bx_lr")
    if top5 == 0b01001:
        return Insn(addr, 2, "ldr_lit", rd=(hw >> 8) & 7, target=(pc4 + ((hw & 0xFF) << 2)) & MASK32)
    if top5 == 0b10100:
        return Insn(addr, 2, "adr", rd=(hw >> 8) & 7, target=(pc4 + ((hw & 0xFF) << 2)) & MASK32)
    if top5 == 0b00100:
        return Insn(addr, 2, "mov_imm", rd=(hw >> 8) & 7, imm=hw & 0xFF)
    if top5 in (0b11001, 0b11000):
        rn = (hw >> 8) & 7
        load = top5 == 0b11001
        return Insn(addr, 2, "load" if load else "store", rn=rn, imm=hw & 0xFF,
                    wb=not (load and hw & (1 << rn)))
    if top5 in (0b00110, 0b00111):
        rdn = (hw >> 8) & 7
        return Insn(addr, 2, "add_imm" if top5 == 0b00110 else "sub_imm", rd=rdn, rn=rdn, imm=hw & 0xFF)
    if hw >> 9 in (0b0001110, 0b0001111):
        return Insn(addr, 2, "add_imm" if hw >> 9 == 0b0001110 else "sub_imm", rd=hw & 7, rn=(hw >> 3) & 7,
                    imm=(hw >> 6) & 7)
    if top5 in (0b00000, 0b00001) and (hw >> 6) & 0x1F:
        return Insn(addr, 2, "lsl_imm" if top5 == 0 else "lsr_imm", rd=hw & 7, rn=(hw >> 3) & 7,
                    imm=(hw >> 6) & 0x1F)
    single = _lookup(_T16_SINGLE, top5)
    if single is not None:
        return Insn(addr, 2, single[0], rd=hw & 7, rn=(hw >> 3) & 7, byte=single[1])
    register = _lookup(_T16_REGISTER, hw >> 9)
    if register is not None:
        return Insn(addr, 2, register[0], rd=hw & 7, rn=(hw >> 3) & 7, rm=(hw >> 6) & 7, byte=register[1])
    if hw >> 8 == 0b01000100:
        rdn = (((hw >> 7) & 1) << 3) | (hw & 7)
        return Insn(addr, 2, "add_reg", rd=rdn, rn=rdn, rm=(hw >> 3) & 0xF)
    if hw >> 9 == 0b0001100:
        return Insn(addr, 2, "add_reg", rd=hw & 7, rn=(hw >> 3) & 7, rm=(hw >> 6) & 7)
    if hw >> 6 == 0b0100000000:
        return Insn(addr, 2, "and_reg", rd=hw & 7, rn=hw & 7, rm=(hw >> 3) & 7)
    if hw >> 6 == 0b0100001000:
        return Insn(addr, 2, "tst_reg", rn=hw & 7, rm=(hw >> 3) & 7)
    if hw >> 8 == 0xBD:
        return Insn(addr, 2, "pop_pc")
    if top5 == 0b11100:
        return Insn(addr, 2, "b", target=(addr + 4 + (_sext(hw & 0x7FF, 11) << 1)) & MASK32)
    if hw >> 12 == 0xD and (hw >> 8) & 0xF < 0xE:
        return Insn(addr, 2, "bcond", imm=(hw >> 8) & 0xF,
                    target=(addr + 4 + (_sext(hw & 0xFF, 8) << 1)) & MASK32)
    return Insn(addr, 2, "other")


# --------------------------------------------------------------------------- Thumb 32-bit

#: ``(first halfword & 0xFFF0, (operation, byte access))`` of the single loads and stores.
_T32_SINGLE = (
    (0xF850, ("load", False)), (0xF8D0, ("load", False)), (0xF840, ("store", False)), (0xF8C0, ("store", False)),
    (0xF810, ("load", True)), (0xF890, ("load", True)), (0xF800, ("store", True)), (0xF880, ("store", True)),
)


def decode_t32(hw1: int, hw2: int, addr: int) -> Insn:
    pc4 = (addr + 4) & ~3
    data_processing = not hw2 & 0x8000
    if hw1 & 0xFF7F == 0xF85F:
        offset = hw2 & 0xFFF
        target = pc4 + offset if hw1 & 0x80 else pc4 - offset
        return Insn(addr, 4, "ldr_lit", rd=hw2 >> 12, target=target & MASK32)
    if hw1 & 0xFBFF in (0xF20F, 0xF2AF) and data_processing:
        offset = (((hw1 >> 10) & 1) << 11) | (((hw2 >> 12) & 7) << 8) | (hw2 & 0xFF)
        target = pc4 - offset if hw1 & 0xFBFF == 0xF2AF else pc4 + offset
        return Insn(addr, 4, "adr", rd=(hw2 >> 8) & 0xF, target=target & MASK32)
    if hw1 & 0xFBE0 == 0xF000 and data_processing:
        imm = thumb_expand_imm((((hw1 >> 10) & 1) << 11) | (((hw2 >> 12) & 7) << 8) | (hw2 & 0xFF))
        rd, rn = (hw2 >> 8) & 0xF, hw1 & 0xF
        if rd == 15 and hw1 & 0x10:
            return Insn(addr, 4, "tst_imm", rn=rn, imm=imm)
        return Insn(addr, 4, "and_imm", rd=rd, rn=rn, imm=imm)
    if hw1 & 0xFBEF == 0xF04F and data_processing:
        imm = thumb_expand_imm((((hw1 >> 10) & 1) << 11) | (((hw2 >> 12) & 7) << 8) | (hw2 & 0xFF))
        return Insn(addr, 4, "mov_imm", rd=(hw2 >> 8) & 0xF, imm=imm)
    if hw1 & 0xFBF0 == 0xF240 and data_processing:
        imm = ((hw1 & 0xF) << 12) | (((hw1 >> 10) & 1) << 11) | (((hw2 >> 12) & 7) << 8) | (hw2 & 0xFF)
        return Insn(addr, 4, "mov_imm", rd=(hw2 >> 8) & 0xF, imm=imm)
    if hw1 == 0xF85D and hw2 == 0xFB04:
        return Insn(addr, 4, "pop_pc")
    single = _lookup(_T32_SINGLE, hw1 & 0xFFF0)
    if single is not None and hw1 & 0xF != 15:
        writeback = not hw1 & 0x80 and hw2 & 0x0900 == 0x0900
        return Insn(addr, 4, single[0], rd=hw2 >> 12, rn=hw1 & 0xF, byte=single[1], wb=writeback)
    if hw1 == 0xE8BD and hw2 & 0x8000:
        return Insn(addr, 4, "pop_pc")
    if hw1 & 0xFFD0 in (0xE890, 0xE880, 0xE910, 0xE900):
        return Insn(addr, 4, "load" if hw1 & 0x10 else "store", rn=hw1 & 0xF, imm=hw2, wb=bool(hw1 & 0x20))
    if hw1 & 0xF800 == 0xF000 and hw2 & 0x8000:
        sign = (hw1 >> 10) & 1
        i1 = 1 - (((hw2 >> 13) & 1) ^ sign)
        i2 = 1 - (((hw2 >> 11) & 1) ^ sign)
        offset = (sign << 24) | (i1 << 23) | (i2 << 22) | ((hw1 & 0x3FF) << 12) | ((hw2 & 0x7FF) << 1)
        target = (addr + 4 + _sext(offset, 25)) & MASK32
        if hw2 & 0x5000 == 0x5000:
            return Insn(addr, 4, "bl", target=target)
        if hw2 & 0x5000 == 0x1000:
            return Insn(addr, 4, "b", target=target)
    return Insn(addr, 4, "other")


# --------------------------------------------------------------------------- A32


def decode_a32(word: int, addr: int) -> Insn:
    if word >> 28 == 0xF:
        return Insn(addr, 4, "other")
    pc8 = addr + 8
    if word & 0x0FFFFFFF == 0x012FFF1E:
        return Insn(addr, 4, "bx_lr")
    if word & 0x0F7F0000 == 0x051F0000:
        offset = word & 0xFFF
        target = pc8 + offset if word & 0x00800000 else pc8 - offset
        return Insn(addr, 4, "ldr_lit", rd=(word >> 12) & 0xF, target=target & MASK32)
    if word & 0x0FFF0000 in (0x028F0000, 0x024F0000):
        offset = arm_expand_imm(word & 0xFFF)
        target = pc8 + offset if word & 0x0FFF0000 == 0x028F0000 else pc8 - offset
        return Insn(addr, 4, "adr", rd=(word >> 12) & 0xF, target=target & MASK32)
    if word & 0x0FE00000 in (0x02400000, 0x02800000):
        return Insn(addr, 4, "add_imm" if word & 0x00800000 else "sub_imm", rd=(word >> 12) & 0xF,
                    rn=(word >> 16) & 0xF, imm=arm_expand_imm(word & 0xFFF))
    if word & 0x0FE00000 == 0x02000000:
        return Insn(addr, 4, "and_imm", rd=(word >> 12) & 0xF, rn=(word >> 16) & 0xF,
                    imm=arm_expand_imm(word & 0xFFF))
    if word & 0x0FF0F000 == 0x03100000:
        return Insn(addr, 4, "tst_imm", rn=(word >> 16) & 0xF, imm=arm_expand_imm(word & 0xFFF))
    if word & 0x0FEF0000 == 0x03A00000:
        return Insn(addr, 4, "mov_imm", rd=(word >> 12) & 0xF, imm=arm_expand_imm(word & 0xFFF))
    if word & 0x0FF00000 == 0x03000000:
        return Insn(addr, 4, "mov_imm", rd=(word >> 12) & 0xF, imm=((word >> 4) & 0xF000) | (word & 0xFFF))
    if word & 0x0FFF8000 == 0x08BD8000 or word & 0x0FFFFFFF == 0x049DF004:
        return Insn(addr, 4, "pop_pc")
    if word & 0x0E000000 == 0x08000000:
        return Insn(addr, 4, "load" if word & 0x00100000 else "store", rn=(word >> 16) & 0xF, imm=word & 0xFFFF,
                    wb=bool(word & 0x00200000))
    if word & 0x0C000000 == 0x04000000 and (not word & 0x02000000 or not word & 0x10):
        rn = (word >> 16) & 0xF
        if rn != 15:
            return Insn(addr, 4, "load" if word & 0x00100000 else "store", rd=(word >> 12) & 0xF, rn=rn,
                        byte=bool(word & 0x00400000), wb=not word & 0x01000000 or bool(word & 0x00200000))
        return Insn(addr, 4, "other")
    if word & 0x0FE00010 == 0x00800000:
        return Insn(addr, 4, "add_reg", rd=(word >> 12) & 0xF, rn=(word >> 16) & 0xF, rm=word & 0xF)
    if word & 0x0E000000 == 0x0A000000:
        target = (pc8 + (_sext(word & 0xFFFFFF, 24) << 2)) & MASK32
        return Insn(addr, 4, "bl" if word & 0x01000000 else "b", target=target)
    return Insn(addr, 4, "other")


# --------------------------------------------------------------------------- scans


def decode(image: MemoryImage, addr: int, thumb: bool) -> Insn:
    """The instruction at ``addr`` (raises :class:`ParseError` when its bytes are not backed)."""
    if thumb:
        if addr & 1:
            raise ParseError("Thumb instructions are 2-byte aligned", addr)
        hw1 = image.u16(addr)
        if hw1 >> 11 >= 0b11101:
            return decode_t32(hw1, image.u16(addr + 2), addr)
        return decode_t16(hw1, addr)
    if addr & 3:
        raise ParseError("A32 instructions are 4-byte aligned", addr)
    return decode_a32(image.u32(addr), addr)


class _Window:
    """The backed bytes from a routine's start, read once, that a scan decodes its instructions from.

    Reading one bounded window per routine instead of each instruction from
    the image keeps the scans cheap; a read past the window (bytes outside the
    image) raises :class:`ParseError` like :func:`decode` does.
    """

    __slots__ = ("start", "data")

    def __init__(self, image: MemoryImage, start: int, size: int) -> None:
        self.start = start
        end = image.contiguous_end(start) if 0 <= start < ADDRESS_LIMIT else start
        self.data = image.read(start, min(size, end - start)) if end > start else b""

    def u16(self, addr: int) -> int:
        offset = addr - self.start
        if offset < 0 or offset + 2 > len(self.data):
            raise ParseError("2 bytes are not backed by the file", addr)
        return self.data[offset] | self.data[offset + 1] << 8

    def u32(self, addr: int) -> int:
        offset = addr - self.start
        if offset < 0 or offset + 4 > len(self.data):
            raise ParseError("4 bytes are not backed by the file", addr)
        return int.from_bytes(self.data[offset:offset + 4], "little")

    def decode(self, addr: int, thumb: bool) -> Insn:
        """:func:`decode` from the window."""
        if thumb:
            if addr & 1:
                raise ParseError("Thumb instructions are 2-byte aligned", addr)
            hw1 = self.u16(addr)
            if hw1 >> 11 >= 0b11101:
                return decode_t32(hw1, self.u16(addr + 2), addr)
            return decode_t16(hw1, addr)
        if addr & 3:
            raise ParseError("A32 instructions are 4-byte aligned", addr)
        return decode_a32(self.u32(addr), addr)


def _charge(budget: Optional[Budget], addr: int) -> None:
    if budget is not None:
        budget.take("instructions", 1, addr)


def _ends(insn: Insn) -> bool:
    return insn.op in ("bx_lr", "pop_pc") or (insn.op == "b" and insn.target == insn.addr)


def _mask_features(value: int) -> Tuple[str, ...]:
    return ("const7",) if value == 7 else ("const3",) if value == 3 else ()


def _test_features(value: int) -> Tuple[str, ...]:
    return ("test8",) if value == 8 else ("test12",) if value == 0x0C else ()


def _walk_features(insn: Insn) -> Tuple[str, ...]:
    """``walk_r0``/``walk_r1`` when the instruction advances the source (r0) or destination (r1) pointer."""
    if insn.op in ("load", "store") and insn.wb:
        reg = insn.rn
    elif insn.op in ("add_imm", "sub_imm") and insn.rd == insn.rn and insn.imm:
        reg = insn.rd
    else:
        return ()
    return ("walk_r0",) if reg == 0 else ("walk_r1",) if reg == 1 else ()


def features(image: MemoryImage, addr: int, thumb: bool, max_insns: int = FEATURE_INSNS,
             budget: Optional[Budget] = None) -> FrozenSet[str]:
    """What the first ``max_insns`` instructions of the routine at ``addr`` do (see :data:`FEATURES`).

    A routine whose first instruction is ``BX LR`` is reported as just
    ``bx_lr_first``.  The scan follows the instructions in address order and
    stops at a return, a branch to itself, or bytes outside the image.
    Constants moved into low registers are tracked so ``MOVS r4, #7; ANDS
    r4, r3`` counts like ``AND r4, r3, #7``, and so are shift pairs:
    ``LSLS r4, r3, #29; LSRS r4, r4, #29`` (ARMv6-M has no AND immediate)
    counts as a mask of 7, and ``LSLS rX, rY, #28`` followed by a branch on
    the sign (``BMI``/``BPL``) as a test of bit 3.  ``loop`` is a branch back
    into the routine, and ``walk_r0``/``walk_r1`` an instruction that advances
    ``r0`` or ``r1`` (writeback addressing or an add or subtract immediate).
    """
    found: Set[str] = set()
    constants: Dict[int, int] = {}
    shifted: Dict[int, int] = {}
    start = addr & MASK32
    pos = start
    window = _Window(image, start, 4 * max(0, max_insns))
    sign_from_bit3 = False
    for count in range(max_insns):
        try:
            insn = window.decode(pos, thumb)
        except ParseError:
            break
        _charge(budget, pos)
        op = insn.op
        if count == 0 and op == "bx_lr":
            return frozenset(("bx_lr_first",))
        found.update(_walk_features(insn))
        if op == "load":
            if insn.rn == 0:
                found.add("byte_load_r0" if insn.byte else "word_load_r0")
        elif op == "store":
            if insn.rn == 1 and not insn.byte:
                found.add("word_store_r1")
        elif op == "mov_imm":
            if insn.imm == 0:
                found.add("zero_reg")
        elif op == "and_imm":
            found.update(_mask_features(insn.imm))
        elif op == "tst_imm":
            found.update(_test_features(insn.imm))
        elif op == "and_reg":
            for reg in (insn.rn, insn.rm):
                found.update(_mask_features(constants.get(reg, -1)))
        elif op == "tst_reg":
            for reg in (insn.rn, insn.rm):
                found.update(_test_features(constants.get(reg, -1)))
        elif op == "add_reg":
            if {insn.rn, insn.rm} == {1, 2}:
                found.add("end_ptr_add")
        elif op == "lsr_imm" and shifted.get(insn.rn) == insn.imm:
            found.update(_mask_features((1 << (32 - insn.imm)) - 1))
        elif op in ("b", "bcond") and start <= insn.target < insn.addr:
            found.add("loop")
        if op == "bcond" and sign_from_bit3 and insn.imm in _SIGN_CONDITIONS:
            found.add("test8")
        sign_from_bit3 = op == "lsl_imm" and insn.imm == 28
        if insn.rd >= 0 and op != "store":
            constants.pop(insn.rd, None)
            shifted.pop(insn.rd, None)
            if op == "mov_imm":
                constants[insn.rd] = insn.imm
            elif op == "lsl_imm":
                shifted[insn.rd] = insn.imm
        if _ends(insn):
            break
        pos += insn.size
    return frozenset(found)


def _in_pool(pool: Set[int], pos: int) -> bool:
    return any(slot in pool for slot in range(pos - 3, pos + 1))


def routine_refs(image: MemoryImage, addr: int, thumb: bool, max_bytes: int = 512,
                 budget: Optional[Budget] = None) -> Tuple[List[LiteralLoad], List[AdrRef]]:
    """The literal loads (with the loaded values) and the ADR targets of the routine at ``addr``, in address order.

    The scan follows the instructions in address order for at most
    ``max_bytes`` and stops at a return (``BX LR``, ``POP {..., PC}``), a branch
    to itself, a literal-pool slot an earlier load referenced, or bytes
    outside the image.
    """
    loads: List[LiteralLoad] = []
    adrs: List[AdrRef] = []
    pool: Set[int] = set()
    pos = addr & MASK32
    end = pos + max(0, max_bytes)
    window = _Window(image, pos, max(0, max_bytes) + 2)
    while pos < end:
        if _in_pool(pool, pos):
            break
        try:
            insn = window.decode(pos, thumb)
        except ParseError:
            break
        _charge(budget, pos)
        if insn.op == "ldr_lit" and image.is_backed(insn.target, 4):
            loads.append((pos, insn.rd, insn.target, image.u32(insn.target)))
            pool.add(insn.target)
        elif insn.op == "adr":
            adrs.append((pos, insn.rd, insn.target))
        if _ends(insn):
            break
        pos += insn.size
    return loads, adrs


def literal_loads(image: MemoryImage, addr: int, thumb: bool, max_bytes: int = 512,
                  budget: Optional[Budget] = None) -> List[LiteralLoad]:
    """``(instruction address, register, literal address, value)`` of every literal load of a routine."""
    return routine_refs(image, addr, thumb, max_bytes, budget)[0]


# --------------------------------------------------------------------------- the code that walks an init table

#: ``(instruction address, Thumb, "load" or "adr")`` of one PC-relative reference.
Reference = Tuple[int, bool, str]


class ReferenceIndex:
    """The PC-relative literal loads and ADRs of the executable code, by target address.

    The index is built one :data:`REF_WINDOW` of code at a time, the first
    time a target within reach of that window is asked for, and the bytes it
    reads are charged to the ``scanned`` budget.  ``thumb`` and ``arm`` say
    which instruction sets to read (M-profile images hold only Thumb code).
    """

    def __init__(self, image: MemoryImage, *, thumb: bool = True, arm: bool = True,
                 budget: Optional[Budget] = None) -> None:
        self.image = image
        self.thumb = thumb
        self.arm = arm
        self.budget = budget
        self.done: Set[int] = set()
        self.targets: Dict[int, List[Reference]] = {}
        #: References past :data:`MAX_REFS_PER_TARGET` that were not kept, by target and kind (``load`` or ``adr``).
        self.dropped: Dict[Tuple[int, str], int] = {}

    def refs(self, target: int) -> List[Reference]:
        """The references whose target is ``target``: at most :data:`MAX_REFS_PER_TARGET` (see :meth:`dropped_at`)."""
        lo = max(0, target - REF_REACH)
        hi = min(ADDRESS_LIMIT, target + REF_REACH)
        for window in range(lo // REF_WINDOW, (hi - 1) // REF_WINDOW + 1):
            self._index(window)
        return list(self.targets.get(target, ()))

    def dropped_at(self, target: int, kind: Optional[str] = None) -> int:
        """How many references to ``target`` (of ``kind`` only, when given) were found past the cap and not kept
        (call after :meth:`refs`)."""
        key = target & MASK32
        return sum(self.dropped.get((key, k), 0) for k in ((kind,) if kind is not None else ("load", "adr")))

    def _add(self, target: int, ref: Reference) -> None:
        key = target & MASK32
        bucket = self.targets.setdefault(key, [])
        if len(bucket) < MAX_REFS_PER_TARGET:
            bucket.append(ref)
        else:
            self.dropped[(key, ref[2])] = self.dropped.get((key, ref[2]), 0) + 1

    def _index(self, window: int) -> None:
        if window in self.done:
            return
        self.done.add(window)
        start, end = window * REF_WINDOW, (window + 1) * REF_WINDOW
        for region in self.image.regions_in(start, end):  # bisection: no walk over every region per window
            if not region.executable:
                continue
            lo, hi = max(start, region.start), min(end, region.end)
            data = region.data[lo - region.start:min(region.end, hi + 2) - region.start]
            if self.budget is not None:
                self.budget.take("scanned", len(data), lo)
            if self.thumb:
                self._thumb(lo, hi, data)
            if self.arm:
                self._arm(lo, hi, data)

    def _thumb(self, lo: int, hi: int, data: bytes) -> None:
        skip = lo & 1
        count = max(0, (len(data) - skip) // 2)
        if count == 0:  # a fragment too short for one halfword (unpack_from also refuses an offset past the end)
            return
        halfwords = struct.unpack_from(f"<{count}H", data, skip)
        first = lo + skip
        hits = [i for i, hw in enumerate(halfwords) if hw & 0xF800 in (0x4800, 0xA000) or hw & 0xFF7F == 0xF85F or
                hw & 0xFBFF in (0xF20F, 0xF2AF)]
        for i in hits:
            addr = first + 2 * i
            if addr >= hi:
                break
            hw = halfwords[i]
            pc4 = (addr + 4) & ~3
            if hw & 0xF800 in (0x4800, 0xA000):
                self._add(pc4 + ((hw & 0xFF) << 2), (addr, True, "load" if hw & 0xF800 == 0x4800 else "adr"))
            elif i + 1 < count:
                insn = decode_t32(hw, halfwords[i + 1], addr)
                if insn.op in ("ldr_lit", "adr"):
                    self._add(insn.target, (addr, True, "load" if insn.op == "ldr_lit" else "adr"))

    def _arm(self, lo: int, hi: int, data: bytes) -> None:
        first = (lo + 3) & ~3
        skip = first - lo
        count = max(0, (min(len(data), hi - lo) - skip) // 4)
        if count == 0:  # no whole aligned word: the alignment skip may lie past the end of a 1-3 byte fragment
            return
        words = struct.unpack_from(f"<{count}I", data, skip)
        hits = [i for i, w in enumerate(words) if w >> 28 != 0xF and (w & 0x0F7F0000 == 0x051F0000 or
                                                                    w & 0x0FFF0000 in (0x028F0000, 0x024F0000))]
        for i in hits:
            addr = first + 4 * i
            insn = decode_a32(words[i], addr)
            if insn.op in ("ldr_lit", "adr"):
                self._add(insn.target, (addr, False, "load" if insn.op == "ldr_lit" else "adr"))


def _thumb_shape(hw1: int, hw2: int) -> Tuple[bool, bool]:
    """``(loads an entry's handler word, calls through a register)`` for the Thumb instruction ``hw1[, hw2]``."""
    if hw1 & 0xFF87 == 0x4780 or (hw1 & 0xFF87 == 0x4700 and (hw1 >> 3) & 0xF != 14) or hw1 & 0xFF87 == 0x4687:
        return False, True
    if hw1 & 0xF800 == 0x6800 and (hw1 >> 6) & 0x1F == 3:
        return True, False  # LDR rX, [rY, #12]
    if hw1 & 0xF800 == 0xC800 and hw1 & 0xF == 0xF:
        return True, False  # LDM rY!, {r0-r3, ...}
    if hw1 & 0xFFF0 == 0xF8D0 and hw2 & 0xFFF == 12:
        return True, False  # LDR.W rX, [rY, #12]
    if hw1 & 0xFFD0 == 0xE890 and hw2 & 0xF == 0xF:
        return True, False  # LDM.W rY{!}, {r0-r3, ...}
    return False, False


def _arm_shape(word: int) -> Tuple[bool, bool]:
    """``(loads an entry's handler word, calls through a register)`` for the A32 instruction ``word``."""
    if word >> 28 == 0xF:
        return False, False
    low = word & 0x0FFFFFF0
    if low == 0x012FFF30 or (low == 0x012FFF10 and word & 0xF != 14) or low == 0x01A0F000:
        return False, True
    if word & 0x0FD00FFF == 0x0590000C:
        return True, False  # LDR rX, [rY, #12]{!}
    if word & 0x0E500000 == 0x08100000 and word & 0xF == 0xF:
        return True, False  # LDM rY{!}, {r0-r3, ...}
    return False, False


def dispatches(image: MemoryImage, addr: int, thumb: bool, *, through_entry: bool, max_insns: int = 48,
               budget: Optional[Budget] = None) -> bool:
    """The code from ``addr`` calls through a register within ``max_insns`` instructions.

    ``through_entry`` (armlink): the call must follow a load of the handler
    word of a 16-byte table entry, ``LDR rX, [rY, #12]`` or ``LDM rY, {r0-r3}``,
    as ``__scatterload`` does.  The walk follows the instructions in address
    order and stops at a return, a branch to itself or bytes outside the image.
    """
    pos = addr & MASK32
    window = _Window(image, pos, 4 * max(0, max_insns))
    loaded = False
    for _count in range(max_insns):
        try:
            insn = window.decode(pos, thumb)
        except ParseError:
            return False
        _charge(budget, pos)
        if thumb:
            hw1 = window.u16(pos)
            hw2 = window.u16(pos + 2) if insn.size == 4 else 0
            loads, calls = _thumb_shape(hw1, hw2)
        else:
            loads, calls = _arm_shape(window.u32(pos))
        loaded = loaded or loads
        if calls and (loaded or not through_entry):
            return True
        if _ends(insn):
            return False
        pos += insn.size
    return False
