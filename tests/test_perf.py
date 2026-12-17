"""Opt-in timing check (``RAM_INIT_RECOVER_PERF=1``): scanning a 64 MiB image stays within a CPU-time bound."""

from __future__ import annotations

import os
import random
import time

import pytest

import fwgen
from ram_init_recover.core import recover
from ram_init_recover.core.image import MemoryImage, Region
from ram_init_recover.core.model import AnalysisOptions

pytestmark = pytest.mark.skipif(os.environ.get("RAM_INIT_RECOVER_PERF") != "1",
                                reason="set RAM_INIT_RECOVER_PERF=1 to run the benchmark")

SIZE = 64 << 20
SECONDS = 120.0


def test_scan_of_a_64_mib_image():
    fw = fwgen.armlink_firmware(style="a32", base=0x40000000, vector=False,
                                items=fwgen.default_items(0x80000000, 4, ("B", "zero")))
    rng = random.Random(1)
    filler = bytes(rng.randrange(256) for _ in range(1 << 16)) * ((SIZE - len(fw.data)) >> 16)
    image = MemoryImage([Region(fw.base, fw.data + filler, executable=True)])
    # CPU time (time.process_time), not wall-clock, so other processes competing for the CPU cannot push the
    # analysis over the bound: a CPU-time algorithmic-regression guard, not a benchmark of the machine.
    started = time.process_time()
    recovery = recover.analyze(image, symbols={}, name_at=None, entries=[], default_thumb=False,
                               options=AnalysisOptions())
    elapsed = time.process_time() - started
    assert fwgen.ram_after(recovery, fw) == fw.ram()
    assert elapsed < SECONDS, f"{elapsed:.1f} s for {SIZE >> 20} MiB"
