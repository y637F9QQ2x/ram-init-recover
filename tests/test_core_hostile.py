"""Explicit worst cases: maximal expansion, record floods, anchor floods, wraparound and table floods.

The flood images are built so that every adjacent word pair is a candidate
table and every candidate shares entries or records with the others; they run
with the analysis' default budget, must finish inside :data:`BOUND`, poll for
cancellation at least every :data:`POLL_GAP` seconds and stop within that
when cancelled.  Every bound is CPU time (``time.process_time``), which other
processes competing for the CPU do not perturb: these are CPU-time
algorithmic-regression guards, not benchmarks, and are asserted only when
``RAM_INIT_RECOVER_PERF`` is ``1`` (shared CI runners are too slow for them).  Data that only looks like an
init table (a parameter registry walked by a loop that calls through each
entry, a command table) must not be applied, and must not hide a GNU image's
real ``.data`` and ``.bss``.
"""

from __future__ import annotations

import os
import struct
import time

import pytest

import fwgen
from fwgen import CC, T16, Asm, iar_zero_routine, thumb_ldr, zero_routine
from ram_init_recover.core import handlers, iar, lz, recover, scan
from ram_init_recover.core.errors import AnalysisCancelled, LimitError, ParseError
from ram_init_recover.core.image import MemoryImage, Region
from ram_init_recover.core.model import BUDGET, MAX_ZERO_FILL, AnalysisOptions, Budget
from ram_init_recover.core.reader import ByteReader

BASE = 0x08000000
#: CPU seconds allowed between two cancellation polls, and from a cancel request to the end of the analysis.
POLL_GAP = 1.0

#: CPU seconds each case must finish well inside (a CPU-time algorithmic-regression guard, not a benchmark).
BOUND = 30.0


def _timed(function, *args, **kwargs):
    started = time.process_time()  # CPU time: load on the machine cannot trip the bound
    result = function(*args, **kwargs)
    elapsed = time.process_time() - started
    if os.environ.get("RAM_INIT_RECOVER_PERF") == "1":  # opt-in: timing bounds are machine-dependent
        assert elapsed < BOUND
    return result


@pytest.mark.parametrize("decode, token", [(lz.decode_rle, bytes([0x09, 0xFF, 0x01])),
                                           (lz.decode_complex, bytes([0x01, 0xFF, 0x01]))])
def test_maximum_expansion_streams(decode, token):
    size = 16 << 20
    count = -(-size // 257)
    stream = bytes([0x02, 0x00, 0x41]) if decode is lz.decode_complex else bytes([0x02, 0x00, 0x41])
    stream = (bytes([0x03, 0x00, 0x41, 0x42]) if decode is lz.decode_rle else stream) + token * count
    with pytest.raises(ParseError):  # the stream produces a little more than size: overshoot
        _timed(decode, ByteReader(stream), size, 1 << 30)
    with pytest.raises(LimitError):
        decode(ByteReader(stream), size, size - 1)


def test_expansion_is_capped_before_any_work():
    with pytest.raises(LimitError):
        lz.decode_rle(ByteReader(b""), 1 << 40, 256 << 20)


def test_64_kib_of_iar_records():
    asm = Asm()
    iar_zero_routine(asm, "zero")
    asm.align(4)
    asm.label("table")
    for index in range(4096):
        here = f"r{index}"
        asm.label(here)
        asm.word(lambda L, h=here: (L["zero"] | 1) - L[h])
        asm.word(4)
        asm.word(0x20000000 + 4 * index)
        asm.word(0)
    asm.label("limit")
    data, labels = asm.assemble(0x08000000)
    image = MemoryImage([Region(0x08000000, data, executable=True)])
    cache = {}
    table = _timed(iar.parse_table, image, labels["table"], labels["limit"],
                   lambda h: handlers.classify(h, None, image, True, cache), Budget(), anchor="t", strict=False,
                   max_region=1 << 20)
    assert len(table.entries) == 4096 and not table.partial
    with pytest.raises(ParseError):
        iar.parse_table(image, labels["table"], labels["limit"] + 16, lambda h: ("zero", "symbol"), Budget(),
                        anchor="t", strict=False, max_region=1 << 20)


def test_anchor_flood_hits_the_budget():
    words = struct.pack("<16384I", *range(0, 65536, 4))  # every adjacent pair is a candidate
    image = MemoryImage([Region(0, words, executable=True)])
    budget = Budget(candidates=5000)
    with pytest.raises(LimitError):
        _timed(lambda: list(scan.anchor_pairs(image, budget)))
    assert budget.spent == "candidates"


def test_anchor_flood_end_to_end(monkeypatch):
    words = struct.pack("<16384I", *range(0, 65536, 4))
    image = MemoryImage([Region(0, words, executable=True)])
    monkeypatch.setattr(recover, "Budget", lambda: Budget(candidates=10000))
    recovery = _timed(recover.analyze, image, symbols={}, name_at=None, entries=[0], default_thumb=True,
                      options=AnalysisOptions())
    assert not recovery.applicable and "candidates" in recovery.budget_note


def test_self_relative_wraparound():
    data = struct.pack("<4I", 0xFFFFFFF8, 0x8, 0x7FFFFFFF, 0x80000000) + bytes(64)
    image = MemoryImage([Region(0xFFFFFF00, data, executable=True)])
    for base, limit, _form, _at in scan.anchor_pairs(image, Budget()):
        assert 0 <= base < limit < 1 << 32
    recovery = recover.analyze(image, symbols={}, name_at=None, entries=[0xFFFFFF00], default_thumb=True,
                               options=AnalysisOptions())
    assert not recovery.tables


def test_table_flood_is_bounded(monkeypatch):
    fw = fwgen.armlink_firmware(anchor="absolute")
    base, limit = fw.labels["Region$$Table$$Base"], fw.labels["Region$$Table$$Limit"]
    pool = struct.pack("<2I", base, limit)
    image = MemoryImage([Region(fw.base, fw.data + pool * 40, executable=True)])
    monkeypatch.setattr(recover, "MAX_TABLES", 1)
    recovery = recover.analyze(image, symbols={}, name_at=None, entries=[], default_thumb=True,
                               options=AnalysisOptions())
    assert len(recovery.tables) == 1
    monkeypatch.setattr(recover, "MAX_TOTAL_ENTRIES", 1)
    recovery = recover.analyze(image, symbols={}, name_at=None, entries=[], default_thumb=True,
                               options=AnalysisOptions())
    assert not recovery.tables and any("tables are kept" in w for w in recovery.warnings)


def test_many_overlapping_entries_are_listed_briefly():
    items = [fwgen.Item("zero", 0x100, 0x20000000) for _ in range(300)]
    fw = fwgen.armlink_firmware(items=items)
    recovery = _timed(recover.analyze, fw.image(), symbols={}, name_at=None, entries=[], default_thumb=True,
                      options=AnalysisOptions())
    assert len(recovery.applicable) == 300
    assert sum("overlapping RAM" in w for w in recovery.warnings) == recover.MAX_LISTED_OVERLAPS


# --------------------------------------------------------------------------- flood images


def _entry_flood(size: int = 256 << 10, *, strong: bool = False) -> MemoryImage:
    """Entries ``(L_k, L_k + 0x4000, size, handler)`` filling the image: each entry is itself a candidate anchor
    pair whose table holds 1024 entries.  ``strong``: the handler is a real zero-init loop, so every entry is
    sound and recognized and only the missing table-walking code refuses the tables."""
    code = b""
    if strong:
        asm = Asm()
        zero_routine(asm, "v7m", "zero")
        code, _labels = asm.assemble(BASE)
        code += bytes((-len(code)) % 16)
    words = []
    for k in range((size - len(code)) // 16):
        at = BASE + len(code) + 16 * k
        words += [at, at + 0x4000, 4 if strong else 0, BASE | 1]
    return MemoryImage([Region(BASE, code + struct.pack(f"<{len(words)}I", *words), executable=True)])


def _iar_record_flood(candidates: int = 1000) -> MemoryImage:
    """One 64 KiB zero-init record and a pool of ``(R, R + 8 j)`` pairs, each naming a table that ends inside
    the record."""
    asm = Asm()
    iar_zero_routine(asm, "zero")
    asm.align(4)
    asm.label("R")
    asm.word(lambda L: (L["zero"] | 1) - L["R"])
    for index in range((64 << 10) // 8 - 1):
        asm.word(4)
        asm.word(0x20000000 + 4 * index)
    asm.word(0)
    data, labels = asm.assemble(BASE)
    pool = b"".join(struct.pack("<2I", labels["R"], labels["R"] + 8 * j) for j in range(1, candidates + 1))
    return MemoryImage([Region(BASE, data + pool, executable=True)])


def _iar_chain_flood(records: int = 4096) -> MemoryImage:
    """Chained one-item records and a pool naming a table at every record boundary."""
    asm = Asm()
    iar_zero_routine(asm, "zero")
    asm.align(4)
    asm.label("R")
    for index in range(records):
        asm.label(f"r{index}")
        asm.word(lambda L, h=f"r{index}": (L["zero"] | 1) - L[h])
        asm.word(4)
        asm.word(0x20000000 + 4 * index)
        asm.word(0)
    data, labels = asm.assemble(BASE)
    pool = b"".join(struct.pack("<2I", labels["R"], labels["R"] + 16 * j) for j in range(1, records + 1))
    return MemoryImage([Region(BASE, data + pool, executable=True)])


FLOODS = {"entries": _entry_flood, "strong-entries": lambda: _entry_flood(strong=True),
          "iar-record": _iar_record_flood, "iar-chain": _iar_chain_flood}


def _analyze(image, **kwargs):
    return recover.analyze(image, symbols=kwargs.pop("symbols", {}), name_at=None, entries=[BASE],
                           default_thumb=True, options=AnalysisOptions(), **kwargs)


@pytest.mark.parametrize("name", sorted(FLOODS))
def test_floods_finish_with_the_default_budget_and_poll_often(name):
    image = FLOODS[name]()
    polls = []

    # CPU time throughout: a CPU-time algorithmic-regression guard on the work between polls, not a benchmark.
    def should_cancel():
        polls.append(time.process_time())
        return False

    started = time.process_time()
    recovery = _analyze(image, should_cancel=should_cancel)
    elapsed = time.process_time() - started
    assert not recovery.tables
    marks = [started] + polls + [started + elapsed]
    assert len(polls) > 10
    if os.environ.get("RAM_INIT_RECOVER_PERF") == "1":  # opt-in: timing bounds are machine-dependent
        assert elapsed < BOUND
        assert max(b - a for a, b in zip(marks, marks[1:])) < POLL_GAP


@pytest.mark.parametrize("name", sorted(FLOODS))
def test_floods_stop_soon_after_a_cancel_request(name):
    image = FLOODS[name]()
    count = []
    _analyze(image, should_cancel=lambda: count.append(1) and False)
    asked = []

    def should_cancel():
        if len(count) // 2 <= 0:
            asked.append(time.process_time())  # CPU time: a CPU-time regression guard, not a benchmark
            return True
        count.pop()
        return False

    with pytest.raises(AnalysisCancelled):
        _analyze(image, should_cancel=should_cancel)
    stopped = time.process_time()
    assert asked
    if os.environ.get("RAM_INIT_RECOVER_PERF") == "1":  # opt-in: timing bounds are machine-dependent
        assert stopped - asked[0] < POLL_GAP


def test_thousands_of_adjacent_tiny_regions_cost_what_one_region_costs():
    """An ELF with thousands of small adjacent segments becomes thousands of regions: every adjacent word pair is
    still a candidate, and each candidate's span checks look up a few regions instead of walking the run."""
    from test_core_image import CountingRegions, _counted

    count = 2048
    words = struct.pack(f"<{4 * count}I", *(BASE + 4 * i for i in range(4 * count)))
    whole = _timed(_analyze, MemoryImage([Region(BASE, words, executable=True)]))
    image = _counted(MemoryImage([Region(BASE + 16 * i, words[16 * i:16 * i + 16], executable=True)
                                  for i in range(count)]))
    split = _timed(_analyze, image)
    assert (split.tables, split.stats, split.budget_note) == (whole.tables, whole.stats, whole.budget_note)
    assert dict(split.stats)["Anchor candidates tried"] == str(4 * count - 1)
    assert CountingRegions.visits <= 64 * count  # linear in the regions, not quadratic


def test_the_entry_flood_assesses_each_entry_once():
    image = _entry_flood(64 << 10)
    ctx = recover._Context(image, None, True, AnalysisOptions(), None, None)
    tables = recover._scan_tables(ctx, [])
    assert not tables and ctx.armlink_memo.assessed <= (64 << 10) // 16


# --------------------------------------------------------------------------- data that only looks like a table


def _walked_table(base: int, rows, *, routines=()) -> bytes:
    """A 16-byte-row table at ``begin``..``end``, a routine that walks it as ``__scatterload`` does (``LDR r3,
    [r4, #12]``, ``LDM r4!, {r0-r2}``, ``BLX r3``) and an accessor ``setter``: ``*(u32 *)r1 = *(u32 *)r0``."""
    asm = Asm()
    asm.label("walker")
    thumb_ldr(asm, 4, "begin")
    thumb_ldr(asm, 5, "end")
    asm.t16(lambda a, L: T16.b(a, L["check"]))
    asm.label("loop")
    asm.t16(T16.ldr_imm(3, 4, 12))
    asm.t16(T16.ldm(4, [0, 1, 2]))
    asm.t16(T16.blx(3))
    asm.t16(T16.adds_imm8(4, 4))
    asm.label("check")
    asm.t16(T16.cmp_reg(4, 5))
    asm.t16(lambda a, L: T16.bcond(CC, a, L["loop"]))
    asm.t16(T16.BX_LR)
    asm.pool()
    asm.align(4)
    asm.label("setter")
    asm.t16(T16.ldr_imm(2, 0))
    asm.t16(T16.str_imm(2, 1))
    asm.t16(T16.BX_LR)
    for build in routines:
        build(asm)
    asm.align(4)
    asm.label("name0")
    asm.raw(b"baud\0\0\0\0")
    asm.label("name1")
    asm.raw(b"mode\0\0\0\0")
    asm.align(16)
    asm.label("begin")
    for row in rows:
        for value in row:
            asm.word(value)
    asm.label("end")
    data, _labels = asm.assemble(base)
    return data


def _registry(base: int) -> bytes:
    """A parameter registry ``{name, &ram_variable, 4, setter}``: aligned, in the file, a loop calls each setter."""
    return _walked_table(base, [("name0", 0x20000800, 4, lambda L: L["setter"] | 1),
                                ("name1", 0x20000804, 4, lambda L: L["setter"] | 1)])


def _command_table(base: int) -> bytes:
    """A command table ``{name, id, flags, handler}`` with small command ids."""
    return _walked_table(base, [("name0", 0x101, 0, lambda L: L["setter"] | 1),
                                ("name1", 0x102, 1, lambda L: L["setter"] | 1)])


@pytest.mark.parametrize("build", [_registry, _command_table], ids=["parameter-registry", "command-table"])
def test_walked_tables_of_other_data_are_not_init_tables(build):
    fw = fwgen.gnu_firmware(order="st_new")
    at = (fw.end + 15) & ~15
    extra = build(at)
    image = MemoryImage([Region(fw.base, fw.data + bytes(at - fw.end) + extra, executable=True)])
    recovery = _analyze(image)
    assert [t.dialect for t in recovery.tables] == ["gnu"]
    assert fwgen.ram_after(recovery, fw) == fw.ram()  # the real .data and .bss are still recovered


# --------------------------------------------------------------------------- symbol floods and caps


def test_many_entry_symbols_are_capped_in_linear_time():
    fw = fwgen.gnu_firmware(order="st_new")
    starts = list(range(0x30000000, 0x30000000 + 4 * 40000, 4)) + [fw.labels["Reset_Handler"]]
    started = time.process_time()  # CPU time: a CPU-time algorithmic-regression guard, not a benchmark
    recovery = _analyze(fw.image(), symbols={"_start": starts, "Region$$Table$$Base": list(range(200000))})
    elapsed = time.process_time() - started
    if os.environ.get("RAM_INIT_RECOVER_PERF") == "1":  # opt-in: timing bounds are machine-dependent
        assert elapsed < 5.0
    assert any("_start names 40001 addresses" in w for w in recovery.warnings)
    assert any("200000" in w and "not used" in w for w in recovery.warnings)
    many = {"Reset_Handler": [fw.labels["Reset_Handler"] + 2 * i for i in range(recover.MAX_ROUTINES + 8)]}
    ctx = recover._Context(fw.image(), None, True, AnalysisOptions(), None, None)
    warnings = []
    routines = recover._routines(ctx, many, [fw.labels["Reset_Handler"] + 2 * i for i in range(16)] * 2, warnings)
    assert len(routines) <= recover.MAX_ROUTINES


def test_zero_fill_is_capped_in_all():
    size = 64 << 20
    items = [fwgen.Item("zero", size, 0x40000000 + i * size) for i in range(20)]
    fw = fwgen.armlink_firmware(items=items)
    recovery = recover.analyze(fw.image(), symbols={}, name_at=None, entries=[], default_thumb=True,
                               options=AnalysisOptions(max_region=size))
    applied = sum(e.size for e in recovery.applicable)
    assert applied == MAX_ZERO_FILL and sum(e.status == BUDGET for e in recovery.entries) == 4
    assert any("zero-init entries are not applied" in w for w in recovery.warnings)


def _candidate_count(image) -> int:
    return len(list(scan.anchor_pairs(image, Budget())))


def _pair_flood(at: int, count: int, target: int) -> bytes:
    return b"".join(struct.pack("<2I", target, target + 16 * (1 + i % 64)) for i in range(count))


def test_a_spent_scan_budget_keeps_the_tables_found_and_the_gnu_symbols(monkeypatch):
    fw = fwgen.armlink_firmware(anchor="absolute")
    flood = _pair_flood(fw.end, 4000, fw.base)
    image = MemoryImage([Region(fw.base, fw.data + flood, executable=True)])
    found_before = _candidate_count(fw.image())
    monkeypatch.setattr(recover, "Budget", lambda: Budget(candidates=found_before + 10))
    symbols = {"_sbss": [0x30000000], "_ebss": [0x30000100]}
    recovery = recover.analyze(image, symbols=symbols, name_at=None, entries=[], default_thumb=True,
                               options=AnalysisOptions())
    assert [t.dialect for t in recovery.tables] == ["armlink", "gnu"]
    found = {e.dst: bytes(e.size) if e.kind == "zero" else e.data for e in recovery.applicable
             if e.dialect == "armlink"}
    assert found == fw.ram()
    assert "candidates" in recovery.budget_note


def test_a_spent_scan_budget_still_reads_the_gnu_startup_code(monkeypatch):
    fw = fwgen.gnu_firmware(order="st_old")
    image = MemoryImage([Region(fw.base, fw.data + _pair_flood(fw.end, 4000, fw.base), executable=True)])
    monkeypatch.setattr(recover, "Budget", lambda: Budget(candidates=50))
    recovery = _analyze(image)
    assert "candidates" in recovery.budget_note
    assert fwgen.ram_after(recovery, fw) == fw.ram()


def test_overlaps_past_the_listed_ones_are_counted():
    items = [fwgen.Item("zero", 0x100, 0x20000000) for _ in range(80)]
    fw = fwgen.armlink_firmware(items=items)
    recovery = recover.analyze(fw.image(), symbols={}, name_at=None, entries=[], default_thumb=True,
                               options=AnalysisOptions())
    assert sum("overlapping RAM" in w for w in recovery.warnings) == recover.MAX_LISTED_OVERLAPS
    assert f"at least {79 - recover.MAX_LISTED_OVERLAPS} more overlapping entry pairs are not listed" in \
        recovery.warnings


def test_table_cap_says_how_much_is_not_kept(monkeypatch):
    fw = fwgen.armlink_firmware(anchor="absolute")
    base, limit = fw.labels["Region$$Table$$Base"], fw.labels["Region$$Table$$Limit"]
    pool = struct.pack("<2I", base, limit)
    image = MemoryImage([Region(fw.base, fw.data + pool * 40, executable=True)])
    full = recover.analyze(image, symbols={}, name_at=None, entries=[], default_thumb=True,
                           options=AnalysisOptions())
    first = len(full.tables[0].entries)
    monkeypatch.setattr(recover, "MAX_TOTAL_ENTRIES", first)
    tables = [recover.InitTable(t.dialect, t.base + i, t.limit, t.anchor, t.entries)
              for i, t in enumerate(full.tables[:1] * 3)]
    ctx = recover._Context(image, None, True, AnalysisOptions(), None, None)
    recovery = recover._recovery(ctx, tables, [])
    (warning,) = [w for w in recovery.warnings if "tables are kept" in w]
    assert len(recovery.tables) == 1
    assert f"{len(tables) - 1} more tables with at least {first * (len(tables) - 1)} entries are not kept" in warning


def test_entry_points_past_the_cap_are_noted():
    fw = fwgen.gnu_firmware()
    ctx = recover._Context(fw.image(), None, True, AnalysisOptions(), None, None)
    start = fw.labels["Reset_Handler"]
    warnings = []
    recover._routines(ctx, {}, [start + 2 * i for i in range(40)], warnings)
    assert f"40 entry points were given; the first {recover.MAX_ADDRESSES_PER_NAME} are read" in warnings
    quiet = []
    recover._routines(ctx, {}, [start], quiet)
    assert quiet == []
