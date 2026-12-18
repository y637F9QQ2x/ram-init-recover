"""Opt-in: real firmware images with known RAM contents (``RAM_INIT_RECOVER_SAMPLES=<dir>``).

Each image (``<name>.bin``, or an ELF file: ``<name>.elf``, ``<name>.axf`` or
``<name>.out``) needs a ``<name>.json`` sidecar prepared locally (from the
toolchain's map file, or by comparing with a build made with data compression
off); nothing of it is committed:

```
{"base": "0x08000000", "platform": "thumb2",
 "symbols": {"Region$$Table$$Base": "0x08001234"},
 "expected": [{"dst": "0x20000000", "size": 1024, "sha256": "..."}]}
```

``base`` is needed for ``.bin`` images only; an ELF file is mapped as an ELF
view maps it, with its load images at their load addresses.  ``symbols`` is
optional.  Every expected range must be recovered with exactly these bytes
(zero-filled ranges included), and nothing else may be applied: the sidecar
lists every range the startup code writes.  A sidecar may be saved with or
without a UTF-8 byte order mark (Windows PowerShell 5.1 writes one).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from ram_init_recover.core import elf, recover
from ram_init_recover.core.image import MemoryImage, Region
from ram_init_recover.core.model import AnalysisOptions

SAMPLES = os.environ.get("RAM_INIT_RECOVER_SAMPLES")
SUFFIXES = (".bin", ".elf", ".axf", ".out")
CASES = sorted(p for p in Path(SAMPLES).iterdir() if p.suffix.lower() in SUFFIXES) \
    if SAMPLES and Path(SAMPLES).is_dir() else []

needs_samples = pytest.mark.skipif(not SAMPLES, reason="set RAM_INIT_RECOVER_SAMPLES to a directory of samples")


def _number(value) -> int:
    return int(value, 0) if isinstance(value, str) else int(value)


def _sidecar(path: Path) -> dict:
    """The ``<name>.json`` beside ``path``, UTF-8 with or without a byte order mark."""
    return json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))


def _image(path: Path, sidecar: dict) -> MemoryImage:
    data = path.read_bytes()
    if path.suffix.lower() == ".bin":
        return MemoryImage([Region(_number(sidecar["base"]), data, True, False, True)])
    regions, unbacked = elf.file_regions(data)
    return MemoryImage(regions, unbacked=unbacked)


def test_sidecars_are_read_with_or_without_a_byte_order_mark(tmp_path):
    expected = {"base": "0x08000000", "expected": []}
    for name, prefix in (("plain", b""), ("bom", bytes([0xEF, 0xBB, 0xBF]))):
        (tmp_path / f"{name}.json").write_bytes(prefix + json.dumps(expected).encode("utf-8"))
        assert _sidecar(tmp_path / f"{name}.bin") == expected


@needs_samples
def test_the_sample_directory_holds_samples():
    assert CASES, f"no {', '.join(SUFFIXES)} files in {SAMPLES}"


@needs_samples
@pytest.mark.parametrize("path", CASES, ids=[p.name for p in CASES])
def test_sample_ram_matches(path):
    sidecar = _sidecar(path)
    image = _image(path, sidecar)
    symbols = {name: [_number(value)] for name, value in sidecar.get("symbols", {}).items()}
    thumb = "thumb" in str(sidecar.get("platform", "thumb2"))
    entries = [_number(sidecar["base"])] if "base" in sidecar else []
    recovery = recover.analyze(image, symbols=symbols, name_at=None, entries=entries, default_thumb=thumb,
                               options=AnalysisOptions(max_region=256 << 20))
    ram = {}
    for entry in recovery.applicable:
        ram[entry.dst] = bytes(entry.size) if entry.kind == "zero" else entry.data
    expected = {_number(item["dst"]): item for item in sidecar["expected"]}
    for dst, item in expected.items():
        assert dst in ram, f"{path.name}: nothing recovered at {dst:#x}"
        assert ram[dst] is not None and len(ram[dst]) == _number(item["size"]), f"{path.name}: {dst:#x}"
        assert hashlib.sha256(ram[dst]).hexdigest() == item["sha256"], f"{path.name}: {dst:#x}"
    extra = sorted(set(ram) - set(expected))
    assert not extra, f"{path.name}: applied at {', '.join(hex(d) for d in extra)} beyond the expected ranges"
