"""MemoryImage: regions, overlaps, protected ranges, reads across regions and the word windows."""

from __future__ import annotations

import pytest

from ram_init_recover.core.errors import ParseError
from ram_init_recover.core.image import ADDRESS_LIMIT, MemoryImage, Region


def _image(**kwargs) -> MemoryImage:
    return MemoryImage([Region(0x1000, bytes(range(16)) * 16, executable=True),
                        Region(0x1100, b"\xaa" * 0x100, writable=True),
                        Region(0x4000, b"\xbb" * 0x10)], **kwargs)


def test_geometry():
    image = _image()
    assert [r.start for r in image.regions] == [0x1000, 0x1100, 0x4000]
    assert image.size == 0x210
    assert image.region_at(0x10ff).start == 0x1000 and image.region_at(0x1100).start == 0x1100
    assert image.region_at(0xfff) is None and image.region_at(0x1200) is None
    assert image.contiguous_end(0x1004) == 0x1200 and image.contiguous_end(0x3000) == 0x3000
    assert image.is_backed(0x10f0, 0x20) and not image.is_backed(0x11f0, 0x20)
    assert not image.is_backed(0x1000, 0) and not image.is_backed(-4, 4)
    assert image.overlaps_backed(0x0f00, 0x101) and not image.overlaps_backed(0x0f00, 0x100)
    assert image.overlaps_backed(0x3ff0, 0x20) and not image.overlaps_backed(0x1200, 0x100)
    assert not image.overlaps_backed(0x1000, 0)
    assert image.is_executable(0x1000) and not image.is_executable(0x1100) and not image.is_executable(0)
    assert image.is_code(0x10fe) and not image.is_code(0x1100) and not image.is_code(0x10ff, 0x200)
    assert image.backed_writable(0x1100, 0x10) and not image.backed_writable(0x10f0, 0x20)
    assert not image.backed_writable(0x5000, 4)


def test_reads_inside_and_across_regions():
    image = _image()
    assert image.read(0x1000, 4) == b"\x00\x01\x02\x03"
    assert image.read(0x10fe, 4) == b"\x0e\x0f\xaa\xaa"
    assert image.read(0x1000, 0) == b""
    assert image.u8(0x1001) == 1 and image.u16(0x1000) == 0x0100 and image.u32(0x1000) == 0x03020100
    assert image.s32(0x1100) == int.from_bytes(b"\xaa" * 4, "little", signed=True)
    with pytest.raises(ParseError):
        image.read(0x11fe, 4)
    with pytest.raises(ParseError):
        image.read(0x1000, -1)
    with pytest.raises(TypeError):
        image.read(0x1000, 1.5)
    with pytest.raises(TypeError):
        image.region_at("0")


def test_views():
    image = _image()
    inside = image.view(0x1004, 8)
    assert inside.base == 0x1004 and inside.take(8) == bytes(range(4, 12))
    limited = image.view(0x10f8, 0x1000)  # stops where the backed run ends
    assert len(limited) == 0x108 and limited.take(9)[-1] == 0xaa
    clipped = image.view(0x4008, 0x100)
    assert len(clipped) == 8
    with pytest.raises(ParseError):
        image.view(0x3000, 4)
    with pytest.raises(ParseError):
        image.view(0x1000, -1)


def test_overlaps_resolve_in_address_order():
    image = MemoryImage([Region(0x100, b"\x01" * 0x20), Region(0x110, b"\x02" * 0x20), Region(0x104, b"\x03" * 4),
                         Region(0x200, b"")])
    assert [(r.start, r.end) for r in image.regions] == [(0x100, 0x120), (0x120, 0x130)]
    assert image.read(0x11e, 4) == b"\x01\x01\x02\x02"


def test_regions_are_clipped_to_the_address_space():
    image = MemoryImage([Region(ADDRESS_LIMIT - 4, b"\x01" * 8), Region(-4, b"\x02" * 8),
                         Region(ADDRESS_LIMIT, b"\x03")])
    assert [(r.start, len(r.data)) for r in image.regions] == [(ADDRESS_LIMIT - 4, 4)]
    assert not image.is_backed(ADDRESS_LIMIT - 4, 8)
    with pytest.raises(TypeError):
        MemoryImage([(0, b"x")])


def test_protected_ranges_are_cut_out():
    image = _image(protected=[(0x1010, 0x1020), (0x1180, 0x1400), (0x0, 0x10)])
    assert image.protected == ((0x0, 0x10), (0x1010, 0x1020), (0x1180, 0x1400))
    assert image.is_backed(0x1000, 0x10) and not image.is_backed(0x1000, 0x11)
    assert image.region_at(0x1015) is None and image.region_at(0x1020).start == 0x1020
    assert image.contiguous_end(0x1020) == 0x1180
    assert image.is_protected(0x1018, 4) and not image.is_protected(0x1020, 4)
    assert image.read(0x1020, 2) == bytes([0x00, 0x01])  # 0x1020 is the start of a 16-byte block


def test_unbacked_ranges_are_merged():
    image = MemoryImage([], unbacked=[(0x20000000, 0x20001000), (0x20000800, 0x20002000), (5, 5)])
    assert image.unbacked == ((0x20000000, 0x20002000),)
    assert image.in_unbacked(0x20001fff) and not image.in_unbacked(0x20002000)
    assert image.size == 0 and list(image.runs()) == [] and list(image.word_windows()) == []


def test_runs_join_adjacent_regions():
    assert list(_image().runs()) == [(0x1000, 0x1200), (0x4000, 0x4010)]


def test_word_windows_cover_every_adjacent_pair_once():
    data = b"".join(i.to_bytes(4, "little") for i in range(100))
    image = MemoryImage([Region(0x1002, b"\xff\xff" + data + b"\x01")])
    pairs = []
    for addr, words in image.word_windows(window=40):
        assert addr % 4 == 0
        pairs.extend((addr + 4 * i, words[i], words[i + 1]) for i in range(len(words) - 1))
    assert len(pairs) == len({p[0] for p in pairs}) == 99
    assert pairs[0] == (0x1004, 0, 1) and pairs[-1][1:] == (98, 99)
    with pytest.raises(ValueError):
        list(image.word_windows(window=6))


def test_word_windows_stop_at_the_last_whole_word():
    image = MemoryImage([Region(0x1000, b"\x01\x00\x00\x00\x02\x00\x00")])
    assert list(image.word_windows()) == [(0x1000, (1,))]
    assert list(MemoryImage([Region(0x1001, b"\x00\x00")]).word_windows()) == []



def test_unbacked_coverage_and_writable_parts():
    image = MemoryImage([Region(0x1000, bytes(16)), Region(0x1010, bytes(16), writable=True)],
                        unbacked=[(0x2000, 0x3000), (0x4000, 0x4010)])
    assert image.unbacked_covers(0x2000, 0x1000) and image.unbacked_covers(0x4008, 8)
    assert not image.unbacked_covers(0x2F00, 0x200) and not image.unbacked_covers(0x1FFF, 2)
    assert not image.unbacked_covers(0x2000, 0) and image.in_unbacked(0x4000) and not image.in_unbacked(0x3000)
    assert image.backed_parts_writable(0x1010, 0x100) and image.backed_parts_writable(0x5000, 4)
    assert not image.backed_parts_writable(0x0FF0, 0x30)
    with pytest.raises(TypeError):
        image.unbacked_covers(0x2000, "x")
