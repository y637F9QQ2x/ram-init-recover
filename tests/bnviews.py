"""Fake Binary Ninja views of the synthetic firmware images (tests only)."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import binaryninja as bn

from fwgen import Firmware

FLASH = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentExecutable
RAM = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable
DATA_SYMBOL_PREFIXES = ("Region$$", "_si", "_sd", "_ed", "_sb", "_eb", "__etext", "__data", "__bss")


def firmware_view(fw: Firmware, *, arch: str = "thumb2", ram: Optional[Tuple[int, int]] = None,
                  extra: Sequence[tuple] = (), symbols: bool = True, entry: Optional[int] = None,
                  filename: str = "firmware.bin", activated: bool = True) -> bn.BinaryView:
    """A mapped view of ``fw`` (flash read-only and executable) plus an optional unbacked RAM segment."""
    flags = FLASH | (bn.SegmentFlag.SegmentWritable if fw.writable else 0)
    segments = [(fw.base, fw.data, flags)]
    if ram is not None:
        segments.append((ram[0], b"", RAM, ram[1]))
    segments.extend(extra)
    view = bn.BinaryView(segments, arch=bn.Architecture(arch), entry_point=fw.base if entry is None else entry,
                         filename=filename, activated=activated)
    if symbols:
        for name, addr in fw.symbols.items():
            kind = bn.SymbolType.DataSymbol if name.startswith(DATA_SYMBOL_PREFIXES) else bn.SymbolType.FunctionSymbol
            view.add_symbol(name, addr & ~1 if kind == bn.SymbolType.FunctionSymbol else addr, kind)
    return view


def own_regions(view: bn.BinaryView) -> list:
    return [r for r in view.memory_map.regions if r.name.startswith("ram_init_recover/")]
