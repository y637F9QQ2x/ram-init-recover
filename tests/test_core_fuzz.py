"""Seeded fuzzing of every parser: malformed input may only raise ParseError/LimitError, never anything else.

Each target runs :data:`ITERATIONS` (at least 2000) mutations of a valid input:
bit flips, random bytes, 32-bit fields inflated to boundary values, truncation
and length bytes forced to 0x00/0xFF.  The analysis entry points (``analyze``,
``decode_selection``, ``scan_startup_at``), the payload loader, the memory
image and the ELF reader each have a target of their own; their images are
split into regions with random permissions, protected and unbacked ranges,
half of their runs get mutated linker symbols (several addresses per name,
garbage addresses, every GNU symbol family) and routine names, and some
inputs are structured floods (entry floods, IAR record floods) instead of
random mutations.  Results must be JSON-serializable; a CPU-time bound
(``time.process_time``, which other processes competing for the CPU do not
perturb) per input (:data:`SECONDS_PER_INPUT`) and per target catches
algorithmic blow-ups (not a benchmark); it is asserted only when
``RAM_INIT_RECOVER_PERF`` is ``1``, since shared CI runners are too slow for it.
"""

from __future__ import annotations

import json
import os
import random
import struct
import time
from typing import Callable

import pytest

import fwgen
import lzenc
from ram_init_recover.core import armlink, elf, gcc, handlers, iar, insn, lz, recover, report, scan, sectab, state
from ram_init_recover.core.errors import LimitError, ParseError
from ram_init_recover.core.image import ADDRESS_LIMIT, MemoryImage, Region
from ram_init_recover.core.model import (BACKED, COPY, KINDS, LZ_COMPLEX, LZ_RLE, OK, ZERO, AnalysisOptions, Budget,
                                         InitEntry, InitTable, Recovery)
from ram_init_recover.core.reader import ByteReader
from test_core_elf import build_elf

ITERATIONS = 2400
#: CPU seconds per target: a CPU-time algorithmic-regression guard, not a benchmark.
SECONDS_PER_TARGET = 60.0
#: No single input may use more CPU time (the inputs are a few KiB; this catches blow-ups, not slowness).
SECONDS_PER_INPUT = 1.0
RAM = 0x20000000
INFLATE = (0, 1, 2, 3, 4, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0xFFFFFFF0, 0x10000, 0x20000000, 0x08000000)


def mutate(rng: random.Random, data: bytes, focus: tuple = ()) -> bytes:
    """One random mutation of ``data`` (``focus``: an offset range mutated more often)."""
    buf = bytearray(data)
    if not buf:
        return bytes(rng.randrange(256) for _ in range(rng.randint(0, 16)))
    lo, hi = focus if focus and rng.random() < 0.7 else (0, len(buf))
    hi = max(lo + 1, min(hi, len(buf)))

    def where() -> int:
        return rng.randrange(lo, hi)

    pick = rng.random()
    if pick < 0.25:
        for _ in range(rng.randint(1, 8)):
            at = where()
            buf[at] ^= 1 << rng.randrange(8)
    elif pick < 0.45:
        for _ in range(rng.randint(1, 6)):
            buf[where()] = rng.randrange(256)
    elif pick < 0.7:
        at = where() & ~3
        value = rng.choice(INFLATE + (len(buf) + 1, rng.randrange(1 << 32)))
        buf[at:at + 4] = value.to_bytes(4, "little")[:len(buf[at:at + 4])]
    elif pick < 0.85:
        del buf[rng.randrange(0, len(buf)):]
    else:
        for _ in range(rng.randint(1, 4)):
            buf[where()] = rng.choice((0x00, 0xFF))
    return bytes(buf)


def _run(target: Callable[[random.Random], object], seed: int) -> None:
    rng = random.Random(seed)
    # CPU time, not wall-clock: a CPU-time algorithmic-regression guard that load on the machine cannot trip.
    started = time.process_time()
    for _ in range(ITERATIONS):
        began = time.process_time()
        try:
            result = target(rng)
        except (ParseError, LimitError):
            result = None
        spent = time.process_time() - began
        if os.environ.get("RAM_INIT_RECOVER_PERF") == "1":  # opt-in: timing bounds are machine-dependent
            assert spent < SECONDS_PER_INPUT
        json.dumps(result)
    total = time.process_time() - started
    if os.environ.get("RAM_INIT_RECOVER_PERF") == "1":  # opt-in: timing bounds are machine-dependent
        assert total < SECONDS_PER_TARGET


def _summary(table) -> list:
    if table is None:
        return []
    return [[e.kind, e.status, e.src, e.dst, e.size, len(e.data) if e.data is not None else None]
            for e in table.entries]


# --------------------------------------------------------------------------- decoders


@pytest.mark.parametrize("encode, decode", [(lzenc.encode_a, lz.decode_rle), (lzenc.encode_b, lz.decode_complex)],
                         ids=["format-A", "format-B"])
def test_fuzz_decoders(encode, decode):
    base = random.Random(5)
    samples = [lzenc.sample_data(base, base.randint(16, 600)) for _ in range(8)]
    packed = [encode(sample, random.Random(i)) for i, sample in enumerate(samples)]

    def target(rng):
        index = rng.randrange(len(samples))
        stream = mutate(rng, packed[index])
        size = rng.choice((len(samples[index]), len(samples[index]) + rng.randint(-8, 8), rng.randrange(1 << 16)))
        data, used = decode(ByteReader(stream), max(0, size), 1 << 20)
        assert len(data) == max(0, size) and 0 <= used <= len(stream)
        return [len(data), used]

    _run(target, 11)


# --------------------------------------------------------------------------- tables


def _armlink_target(fw):
    base, limit = fw.labels["Region$$Table$$Base"], fw.labels["Region$$Table$$Limit"]
    focus = (base - fw.base, len(fw.data))

    def target(rng):
        data = mutate(rng, fw.data, focus)
        image = MemoryImage([Region(fw.base, data, executable=True)])
        cache = {}
        budget = Budget(output=rng.choice((1 << 20, 64)), instructions=rng.choice((1 << 20, 50)))
        lo = base + rng.choice((0, 0, 0, 4, -16, 2))
        hi = limit + rng.choice((0, 0, 0, 16, -16, 1 << 20))
        table = armlink.parse_table(image, lo, hi, lambda h: handlers.classify(h, None, image, True, cache, budget),
                                    budget, anchor="fuzz", strict=rng.random() < 0.5, max_region=1 << 16)
        return _summary(table) + list(table.warnings)

    return target


def test_fuzz_armlink_tables():
    fw = fwgen.armlink_firmware(anchor="absolute", items=fwgen.default_items(RAM, 2, ("copy", "A", "B", "zero")))
    _run(_armlink_target(fw), 12)


def test_fuzz_iar_tables():
    fw = fwgen.iar_firmware()
    base, limit = fw.labels["Region$$Table$$Base"], fw.labels["Region$$Table$$Limit"]
    focus = (base - fw.base, limit - fw.base)

    named = fwgen.iar_firmware(routine_names=True)

    def target(rng):
        data = mutate(rng, fw.data, focus)
        image = MemoryImage([Region(fw.base, data, executable=True)])
        cache = {}
        budget = Budget()
        name_at = _names(rng, named) if rng.random() < 0.5 else None
        table = iar.parse_table(image, base, limit + rng.choice((0, 0, 4, -4)),
                                lambda h: handlers.classify(h, name_at, image, True, cache, budget), budget,
                                anchor="fuzz", strict=rng.random() < 0.5, max_region=1 << 16,
                                features_of=lambda h: insn.features(image, h & ~1, True),
                                memo=iar.ScanMemo() if rng.random() < 0.5 else None)
        return _summary(table) + list(table.warnings) + [table.partial]

    _run(target, 13)


# --------------------------------------------------------------------------- instructions and startup code


def test_fuzz_instruction_scans():
    fw = fwgen.armlink_firmware(style="v7m")
    a32 = fwgen.armlink_firmware(style="a32")

    def target(rng):
        source = rng.choice((fw, a32))
        data = mutate(rng, source.data) if rng.random() < 0.7 else bytes(rng.randrange(256) for _ in range(256))
        image = MemoryImage([Region(source.base, data, executable=True)])
        thumb = rng.random() < 0.5
        addr = source.base + (rng.randrange(0, max(1, len(data))) & (~1 if thumb else ~3))
        budget = Budget(instructions=rng.choice((1 << 20, 10)))
        found = sorted(insn.features(image, addr, thumb, budget=budget))
        loads, adrs = insn.routine_refs(image, addr, thumb, budget=budget)
        return [found, [list(x) for x in loads], [list(x) for x in adrs]]

    _run(target, 14)


#: Encodings the reference index and the walk look for: T16 literal load and ADR, the first halfwords of T32
#: literal loads and ADRs, A32 literal load and ADR bytes, and a BLX r3.
_CODE_BITS = (b"\x01\x48", b"\x02\xa0", b"\x5f\xf8", b"\x0f\xf2", b"\xaf\xf2", b"\x08\x00\x9f\xe5",
              b"\x04\x00\x8f\xe2", b"\x98\x47", b"\xd8\x68")


def test_fuzz_tiny_executable_fragments():
    """Code regions of 1 to 7 bytes at every alignment, alone, adjacent or overlapping (overlap trimming leaves
    such fragments), read by the reference index, the walk, the feature scans and a whole A32 analysis."""
    a32 = fwgen.armlink_firmware(style="a32")

    def fragment(rng: random.Random) -> bytes:
        size = rng.randint(1, 7)
        if rng.random() < 0.6:
            stream = b"".join(rng.choice(_CODE_BITS) for _ in range(4))
            at = rng.randrange(0, 4)
            return stream[at:at + size]
        return bytes(rng.randrange(256) for _ in range(size))

    def target(rng):
        near = a32.end + rng.randrange(0, 0x100) if rng.random() < 0.3 else 0x08001000 + rng.randrange(0, 4)
        cursor = near
        regions = []
        for _ in range(rng.randint(1, 6)):
            data = fragment(rng)
            start = rng.choice((cursor, cursor, cursor + rng.randint(1, 3), max(0, cursor - rng.randint(1, 3))))
            regions.append(Region(start, data, True, rng.random() < 0.2, rng.random() < 0.9))
            cursor = start + len(data)
        image = MemoryImage(regions)
        for region in image.regions:
            assert len(region.data) >= 1
        out = []
        index = insn.ReferenceIndex(image, thumb=rng.random() < 0.8, arm=rng.random() < 0.8,
                                    budget=Budget(scanned=rng.choice((1 << 20, 1 << 20, 1 << 20, 4))))
        for _ in range(4):
            addr = near + rng.randrange(-8, 24)
            thumb = rng.random() < 0.5
            out.append([list(ref) for ref in index.refs(addr)])
            out.append(insn.dispatches(image, addr, thumb, through_entry=rng.random() < 0.5, budget=Budget()))
            try:
                out.append(sorted(insn.features(image, addr, thumb, budget=Budget())))
                loads, adrs = insn.routine_refs(image, addr, thumb, budget=Budget())
                out.append([[list(x) for x in loads], [list(x) for x in adrs]])
            except ParseError:
                out.append(None)
        if rng.random() < 0.08:
            recovery = recover.analyze(a32.image(regions), symbols={}, name_at=None, entries=[],
                                       default_thumb=rng.random() < 0.3, options=AnalysisOptions())
            out.append([[e.kind, e.status, e.dst, e.size] for e in recovery.entries] + list(recovery.warnings))
        return out

    _run(target, 27)


def test_fuzz_gnu_startup():
    images = [fwgen.gnu_firmware(order=order) for order in fwgen.GNU_ORDERS]

    def target(rng):
        fw = rng.choice(images)
        start = fw.labels["Reset_Handler"] - fw.base
        data = mutate(rng, fw.data, (start, start + 0x80))
        image = MemoryImage([Region(fw.base, data, executable=True)])
        table, warnings = gcc.match_startup(image, fw.labels["Reset_Handler"], True,
                                            rng.choice((None, RAM + 0x20000, 0)), Budget(), max_region=1 << 16)
        _label, names = rng.choice(gcc.FAMILIES)
        symbols = {name: [rng.choice((addr, rng.randrange(1 << 32))) for _ in range(rng.choice((1, 1, 1, 2, 3)))]
                   for name, addr in zip(names, (fw.base, RAM, RAM + 0x40, RAM + 0x40, RAM + 0x80))
                   if rng.random() < 0.9}
        tables, notes = gcc.from_symbols(symbols, image, max_region=1 << 16)
        return _summary(table) + warnings + notes + [_summary(t) for t in tables]

    _run(target, 15)


def test_fuzz_section_tables():
    """CMSIS and NXP section tables from mutated startup code, tables and symbols: only ParseError/LimitError, and
    every table that comes back writes no RAM twice."""
    images = [fwgen.section_table_firmware(layout=layout, unit=unit, symbols=True)
              for layout, unit in (("cmsis", 4), ("cmsis", 1), ("nxp", 1))]

    def target(rng):
        fw = rng.choice(images)
        start, end = fw.labels["Reset_Handler"] - fw.base, fw.labels["data_init"] - fw.base
        data = mutate(rng, fw.data, (start, end))
        image = MemoryImage([Region(fw.base, data, executable=True)])
        table, warnings = sectab.match_startup(image, fw.labels["Reset_Handler"], True, Budget(), max_region=1 << 16)
        symbols = {name: [rng.choice((addr, addr + rng.choice((-12, -8, -4, 4, 8)), rng.randrange(1 << 32)))
                          for _ in range(rng.choice((1, 1, 1, 2)))]
                   for name, addr in fw.symbols.items() if rng.random() < 0.9}
        known = [(RAM, RAM + rng.choice((0x44, 0x110))), (rng.randrange(1 << 32), rng.randrange(1 << 32))]
        tables, notes = sectab.from_symbols(symbols, image, Budget(), max_region=1 << 16, known=known)
        if table is not None:
            live = sorted((e.dst, e.end) for e in table.entries if e.size)
            assert all(a[1] <= b[0] for a, b in zip(live, live[1:]))
        out = _summary(table) + warnings + notes + [_summary(t) for t in tables]
        if rng.random() < 0.5:  # the whole analysis over the same input
            recovery = recover.analyze(image, symbols=symbols if rng.random() < 0.5 else {}, name_at=None, entries=[],
                                       default_thumb=True, options=AnalysisOptions(max_region=1 << 16))
            out.append(_result(recovery))
        return out

    _run(target, 29)


def test_fuzz_gnu_symbol_families_mixed():
    """Several symbol families at once, drawn from a few addresses (linker scripts alias the families): each range
    is listed once, tables are not empty and their entries are numbered from zero."""
    fw = fwgen.gnu_firmware(order="st_new")
    image = fw.image(unbacked=[(RAM, RAM + 0x400)])
    pool = (fw.labels["data_init"], RAM, RAM + 0x40, RAM + 0x60, RAM + 0x180, 0x30000000)
    names = [name for _label, family in gcc.FAMILIES for name in family]

    def target(rng):
        symbols = {name: [rng.choice(pool) if rng.random() < 0.95 else rng.randrange(1 << 32)
                          for _ in range(rng.choice((1, 1, 1, 1, 2)))]
                   for name in names if rng.random() < 0.6}
        tables, warnings = gcc.from_symbols(symbols, image, max_region=1 << 16)
        keys = [(e.kind, e.src, e.dst, e.size) for t in tables for e in t.entries]
        assert len(keys) == len(set(keys)) and all(t.entries for t in tables)
        assert all([e.index for e in t.entries] == list(range(len(t.entries))) for t in tables)
        assert all(t.anchor.startswith("symbols ") for t in tables)
        return [_summary(t) for t in tables] + warnings

    _run(target, 28)


def test_fuzz_anchor_scan():
    fw = fwgen.armlink_firmware(anchor="self-relative")

    def target(rng):
        data = mutate(rng, fw.data)
        image = MemoryImage([Region(fw.base, data, executable=True)])
        found = list(scan.anchor_pairs(image, Budget(candidates=rng.choice((1 << 20, 3)))))
        hint = scan.vector_table_hint(image)
        return [list(item) for item in found] + [list(hint) if hint else None]

    _run(target, 16)


def test_fuzz_end_to_end():
    images = [fwgen.armlink_firmware(items=fwgen.default_items(RAM, 8, ("copy", "A", "zero"))),
              fwgen.armlink_firmware(style="a32", items=fwgen.default_items(RAM, 9, ("B", "zero"))),
              fwgen.iar_firmware(), fwgen.gnu_firmware(order="st_old")]

    def target(rng):
        fw = rng.choice(images)
        data = mutate(rng, fw.data)
        image = MemoryImage([Region(fw.base, data, executable=True)])
        options = AnalysisOptions(max_region=rng.choice((1 << 20, 0x40)))
        if rng.random() < 0.15:
            start = fw.base + rng.randrange(0, len(fw.data))
            recovery = recover.decode_selection(image, start, rng.randrange(1, 0x100), name_at=None,
                                                default_thumb=fw.thumb, options=options)
        elif rng.random() < 0.15:
            recovery = recover.scan_startup_at(image, fw.base + rng.randrange(0, len(fw.data)), name_at=None,
                                               default_thumb=fw.thumb, options=options)
        else:
            recovery = recover.analyze(image, symbols={}, name_at=None, entries=[fw.base], default_thumb=fw.thumb,
                                       options=options)
        plans = recover.plan(recovery)
        notes = recover.annotations(recovery)
        text = report.markdown(recovery, "fuzz")
        assert len(text) <= report.MAX_TEXT
        return [[p.name, p.start, p.length] for p in plans] + [[n.addr, n.name] for n in notes] + \
            list(recovery.warnings)

    _run(target, 17)


# --------------------------------------------------------------------------- state and reports


def test_fuzz_state():
    text = state.dump_state(state.State(("ram_init_recover/a", "ram_init_recover/b"), ("ram_init_recover/a",),
                                        (1, 2, 3), (4,), ("ScatterloadEntry",)))

    def target(rng):
        mutated = mutate(rng, text.encode("utf-8"))
        loaded = state.load_state(mutated if rng.random() < 0.5 else mutated.decode("utf-8", "replace"))
        return state.dump_state(loaded)

    _run(target, 18)


def test_fuzz_reports_with_hostile_entries():
    texts = ("|", "`", "\n\n# x", "a" * 5000, "\\", chr(0x202E), "", "<b>")

    def value(rng):
        return rng.choice((None, 0, -1, 1 << 40, rng.randrange(1 << 32), True))

    def target(rng):
        entries = []
        for index in range(rng.randint(0, 20)):
            entries.append(InitEntry(rng.choice(texts + ("armlink", "iar", "gnu")), rng.randrange(1 << 32), index,
                                     rng.randrange(1 << 32), rng.choice(texts + ("copy", "zero", "lz_rle")),
                                     value(rng), value(rng), rng.randrange(1 << 32), rng.randrange(1 << 32),
                                     value(rng), rng.choice(texts), rng.choice(texts + ("ok", "unclassified")),
                                     rng.choice(texts)))
        table = InitTable(rng.choice(texts), 0, rng.randrange(1 << 32), rng.choice(texts), tuple(entries),
                          rng.random() < 0.5, tuple(rng.choice(texts) for _ in range(3)))
        recovery = Recovery((table,), tuple(entries), tuple(rng.choice(texts) for _ in range(5)),
                            (("a", rng.choice(texts)),), rng.choice(texts))
        md = report.markdown(recovery, rng.choice(texts), [(rng.choice(texts), rng.choice(texts))])
        plain = report.plaintext(recovery, rng.choice(texts))
        assert len(md) <= report.MAX_TEXT and len(plain) <= report.MAX_TEXT
        return [md[:100], plain[:100]]

    _run(target, 19)


# --------------------------------------------------------------------------- the analysis entry points


def _split(rng: random.Random, base: int, data: bytes) -> MemoryImage:
    """``data`` at ``base`` in up to four regions with random permissions, holes, an overlapping copy, and random
    protected and unbacked ranges."""
    cuts = sorted(rng.sample(range(1, len(data)), min(len(data) - 1, rng.randint(0, 3)))) if len(data) > 1 else []
    bounds = [0] + cuts + [len(data)]
    regions = []
    for lo, hi in zip(bounds, bounds[1:]):
        if rng.random() < 0.08:
            continue
        regions.append(Region(base + lo, data[lo:hi], True, rng.random() < 0.15, rng.random() < 0.85))
    if regions and rng.random() < 0.15:
        first = rng.choice(regions)
        regions.append(Region(first.start + rng.randrange(0, 64), first.data[:rng.randrange(1, 256)], True, True,
                              rng.random() < 0.5))
    protected = [(base + o, base + o + rng.randint(0, 128)) for o in
                 (rng.randrange(0, max(1, len(data))) for _ in range(rng.choice((0, 0, 1, 2))))]
    unbacked = [(RAM + o, RAM + o + rng.randint(0, 0x4000)) for o in
                (rng.randrange(0, 0x8000) for _ in range(rng.choice((0, 1, 2))))]
    return MemoryImage(regions, unbacked=unbacked, protected=protected)


def _symbols(rng: random.Random, fw) -> dict:
    """The firmware's symbols, mutated: dropped, doubled, moved, garbage names of every family added."""
    symbols = {}
    for name, addresses in fw.symbol_map().items():
        if rng.random() < 0.1:
            continue
        values = list(addresses)
        if rng.random() < 0.15:
            values.append(rng.randrange(1 << 32))
        if rng.random() < 0.1:
            values = [v + rng.choice((2, 4, -4, 16)) for v in values]
        symbols[name] = values
    for name in rng.sample(recover.SYMBOL_NAMES, rng.randint(0, 5)):
        symbols.setdefault(name, []).extend(rng.choice((fw.base + rng.randrange(len(fw.data)), RAM + 4 *
                                                        rng.randrange(0x400), rng.randrange(1 << 32), -4))
                                            for _ in range(rng.choice((1, 1, 2))))
    return symbols


def _names(rng: random.Random, fw):
    """A routine-name lookup: the firmware's names, some moved, plus library names at random addresses."""
    names = {addr & ~1: name for name, addr in fw.symbols.items() if rng.random() < 0.9}
    for name, _kind in rng.sample(handlers.HANDLER_NAMES + handlers.IAR_NAMES, 2):
        names[(fw.base + rng.randrange(len(fw.data))) & ~1] = name
    return names.get


def _entry_flood(rng: random.Random) -> fwgen.Firmware:
    """Structured hostile input: 16-byte entries whose load and execution words are anchor pairs."""
    base = 0x08000000
    asm = fwgen.Asm()
    fwgen.zero_routine(asm, "v7m", "zero")
    code, _labels = asm.assemble(base)
    code += bytes((-len(code)) % 16)
    words = []
    for k in range(rng.choice((32, 128, 256))):  # full-size floods: test_core_hostile.py
        at = base + len(code) + 16 * k
        words += [at, at + rng.choice((0x100, 0x4000, 0x10000)), rng.choice((0, 4, 0x40)),
                  rng.choice((base | 1, base, at))]
    data = code + struct.pack(f"<{len(words)}I", *words)
    return fwgen.Firmware(base, data, {}, {}, [], True)


def _record_flood(rng: random.Random) -> fwgen.Firmware:
    """Structured hostile input: an IAR zero-init record and a pool of anchors that end inside it."""
    base = 0x08000000
    asm = fwgen.Asm()
    fwgen.iar_zero_routine(asm, "zero")
    asm.align(4)
    asm.label("R")
    asm.word(lambda L: (L["zero"] | 1) - L["R"])
    for index in range(rng.choice((16, 256, 1024))):
        asm.word(4)
        asm.word(RAM + 4 * index)
    asm.word(0)
    data, labels = asm.assemble(base)
    pool = b"".join(struct.pack("<2I", labels["R"], labels["R"] + 8 * j) for j in range(1, rng.choice((8, 64, 256))))
    return fwgen.Firmware(base, data + pool, labels, {}, [], True)


def _corpus():
    return [fwgen.armlink_firmware(symbols=True, handler_names=True,
                                   items=fwgen.default_items(RAM, 8, ("copy", "A", "zero"))),
            fwgen.armlink_firmware(style="a32", anchor="absolute", symbols=True,
                                   items=fwgen.default_items(RAM, 9, ("B", "zero", "null"))),
            fwgen.armlink_firmware(style="v6m", even_handlers=True, items=fwgen.default_items(RAM, 4, ("A", "B"))),
            fwgen.iar_firmware(symbols=True, routine_names=True),
            fwgen.gnu_firmware(order="st_old", symbols=True), fwgen.gnu_firmware(order="nordic", symbols=True),
            fwgen.gnu_firmware(order="cortex_m_rt", symbols=True, vector=False)]


def _input(rng: random.Random, corpus):
    """``(firmware, image, symbols, name_at)`` for one run: a mutated firmware or a structured flood."""
    pick = rng.random()
    if pick < 0.06:
        fw = _entry_flood(rng)
    elif pick < 0.1:
        fw = _record_flood(rng)
    else:
        fw = rng.choice(corpus)
    data = mutate(rng, fw.data) if pick >= 0.1 and rng.random() < 0.9 else fw.data
    image = _split(rng, fw.base, data) if rng.random() < 0.6 else MemoryImage([Region(fw.base, data, executable=True)])
    named = rng.random() < 0.5
    symbols = _symbols(rng, fw) if named else {}
    name_at = _names(rng, fw) if named else None
    return fw, image, symbols, name_at


def _result(recovery: Recovery) -> list:
    plans = recover.plan(recovery, executable_copies=True)
    notes = recover.annotations(recovery)
    text = report.markdown(recovery, "fuzz")
    assert len(text) <= report.MAX_TEXT and len(report.plaintext(recovery, "fuzz")) <= report.MAX_TEXT
    for entry in recovery.applicable:
        assert entry.kind == ZERO or (entry.data is not None and len(entry.data) == entry.size)
    return [[p.name, p.start, p.length] for p in plans] + [[n.addr, n.name] for n in notes] + \
        list(recovery.warnings) + [recovery.budget_note]


def _options(rng: random.Random) -> AnalysisOptions:
    return AnalysisOptions(max_region=rng.choice((1 << 20, 0x40, 1)), scan=rng.random() < 0.9)


def test_fuzz_analyze():
    corpus = _corpus()

    def target(rng):
        fw, image, symbols, name_at = _input(rng, corpus)
        entries = [fw.base + rng.randrange(len(fw.data)) for _ in range(rng.choice((0, 1, 2)))]
        return _result(recover.analyze(image, symbols=symbols, name_at=name_at, entries=entries,
                                       default_thumb=rng.random() < 0.7, options=_options(rng)))

    _run(target, 21)


def test_fuzz_decode_selection():
    corpus = _corpus()

    def target(rng):
        fw, image, _symbols_, name_at = _input(rng, corpus)
        labels = fw.labels
        if "Region$$Table$$Base" in labels and rng.random() < 0.6:
            start = labels["Region$$Table$$Base"] + rng.choice((0, 0, 4, -4, 16))
            length = labels["Region$$Table$$Limit"] - labels["Region$$Table$$Base"] + rng.choice((0, 0, 4, -16, 64))
        else:
            start, length = fw.base + rng.randrange(len(fw.data)), rng.choice((rng.randrange(1, 0x200), 0, -4,
                                                                               1 << 32))
        return _result(recover.decode_selection(image, start, length, name_at=name_at,
                                                default_thumb=rng.random() < 0.7, options=_options(rng)))

    _run(target, 22)


def test_fuzz_scan_startup_at():
    corpus = _corpus()

    def target(rng):
        fw, image, _symbols_, name_at = _input(rng, corpus)
        known = [fw.labels[n] for n in ("__scatterload", "__iar_data_init3", "Reset_Handler") if n in fw.labels]
        addr = rng.choice(known) if known and rng.random() < 0.6 else fw.base + rng.randrange(len(fw.data))
        return _result(recover.scan_startup_at(image, addr | rng.choice((0, 1)), name_at=name_at,
                                               default_thumb=rng.random() < 0.7, options=_options(rng)))

    _run(target, 23)


def test_fuzz_load_payloads():
    flash = b"".join(lzenc.encode_a(lzenc.sample_data(random.Random(i), 300)) for i in range(4))
    flash += b"".join(lzenc.encode_b(lzenc.sample_data(random.Random(i), 300), trailing=True) for i in range(4))

    def target(rng):
        data = mutate(rng, flash)
        image = _split(rng, 0x1000, data) if data else MemoryImage([])
        entries = []
        for index in range(rng.randint(0, 8)):
            kind = rng.choice(KINDS + (COPY, LZ_RLE, LZ_COMPLEX))
            src = rng.choice((None, 0x1000 + rng.randrange(len(flash) + 64), rng.randrange(1 << 32)))
            dst = rng.choice((RAM + 0x1000 * index, 0x1000 + rng.randrange(len(flash) + 64), rng.randrange(1 << 32)))
            size = rng.choice((0, 1, 4, 300, rng.randrange(1 << 16), 1 << 31))
            entries.append(InitEntry("armlink", 0x100, index, 0x100 + 16 * index, kind, 0x201, src, dst, size,
                                     status=rng.choice((OK, OK, BACKED, "skipped"))))
        budget = Budget(output=rng.choice((1 << 20, 600, 0)))
        table = lz.load_payloads(InitTable("armlink", 0x100, 0x200, "fuzz", tuple(entries)), image, budget,
                                 max_region=rng.choice((1 << 16, 0x100)))
        for entry in table.entries:
            assert entry.data is None or entry.status in (OK, BACKED)
        return _summary(table)

    _run(target, 24)


def test_fuzz_memory_image():
    def target(rng):
        regions = []
        for _ in range(rng.randint(0, 6)):
            start = rng.choice((rng.randrange(0, 0x3000), ADDRESS_LIMIT - rng.randrange(1, 64), -8,
                                ADDRESS_LIMIT + 4))
            regions.append(Region(start, bytes(rng.randrange(256) for _ in range(rng.choice((0, 1, 3, 64, 300)))),
                                  rng.random() < 0.9, rng.random() < 0.3, rng.random() < 0.7))
        ranges = [(rng.randrange(-8, 0x4000), rng.randrange(-8, 0x4000)) for _ in range(rng.randint(0, 4))]
        image = MemoryImage(regions, unbacked=ranges[:2], protected=ranges[2:])
        out = [image.size, len(image.regions), list(image.runs())]
        for _ in range(8):
            addr = rng.choice((rng.randrange(-4, 0x4000), ADDRESS_LIMIT - rng.randrange(1, 8)))
            size = rng.choice((0, 1, 2, 4, 16, rng.randrange(1, 0x1000), -1))
            out.append([image.is_backed(addr, size), image.overlaps_backed(addr, size),
                        image.backed_writable(addr, size), image.backed_parts_writable(addr, size),
                        image.unbacked_covers(addr, size), image.is_code(addr), image.contiguous_end(addr)])
            try:
                out.append(len(image.read(addr, size)))
            except ParseError:
                out.append(None)
            try:
                out.append(len(image.view(addr, size)))
            except ParseError:
                out.append(None)
        out.append(sum(len(words) for _addr, words in image.word_windows(window=rng.choice((8, 64, 4096)))))
        return out

    _run(target, 25)


def test_fuzz_elf_program_headers():
    samples = [build_elf([(elf.PT_LOAD, 0x08000000, 0x08000000, bytes(range(64)), 64, 5),
                          (elf.PT_LOAD, RAM, 0x08000040, b"\x11" * 32, 64, 6),
                          (elf.PT_LOAD, RAM + 64, RAM + 64, b"", 0x100, 6), (4, 0, 0, b"note", 4, 4)]),
               build_elf([(elf.PT_LOAD, RAM, 0x08000000, bytes(range(200)), 256, 7)], entry_size=40)]

    def target(rng):
        data = mutate(rng, rng.choice(samples), (0, 52 + 2 * 40))
        regions, unbacked = elf.file_regions(data)
        image = MemoryImage(regions, unbacked=unbacked)
        return [[r.start, len(r.data), r.name] for r in regions] + [list(u) for u in unbacked] + [image.size]

    _run(target, 26)
