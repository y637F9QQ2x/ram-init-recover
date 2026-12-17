"""Independent encoders for the two armlink RW data compression formats (test fixtures only).

They are written from the format description in the core's documentation, not
from the decoders, so a round trip checks the decoders against a second
reading of the format.  ``greedy`` encoding takes the longest match at every
step; a ``random.Random`` makes every choice at random instead (literal runs,
zero runs, matches, distances, and needlessly extended length bytes and
distance classes), which exercises every token form.
"""

from __future__ import annotations

import bisect
import random
from typing import Dict, List, Optional, Tuple

MAX_LITERALS = 254  # a literal count L - 1 fits the extension byte
MAX_RUN_A = 255     # format A zero run
MAX_MATCH_A = 257   # format A match: M + 2 with M up to 255
MAX_MATCH_B = 257   # format B match: M + 2 with M from 1 to 255
MIN_MATCH_B = 3
MAX_DIST_A = 255
MAX_DIST_B = 65535


class _Index:
    """Positions of every 2-byte prefix, to find match candidates without trying every distance."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.positions: Dict[bytes, List[int]] = {}
        for pos in range(len(data) - 1):
            self.positions.setdefault(data[pos:pos + 2], []).append(pos)

    def matches(self, pos: int, max_dist: int, max_len: int, window: int, tries: int = 48) -> List[Tuple[int, int]]:
        """``(length, distance)`` of matches of at least 2 bytes at ``pos`` (the ``tries`` nearest starts)."""
        data = self.data
        starts = self.positions.get(data[pos:pos + 2], [])
        lowest = pos - min(max_dist, window)
        index = bisect.bisect_left(starts, pos)
        end = min(len(data), pos + max_len)
        found = []
        for start in reversed(starts[max(0, index - tries):index]):
            if start < lowest:
                break
            dist = pos - start
            length = 0
            while pos + length < end and data[pos + length] == data[pos + length - dist]:
                length += 1
            if length >= 2:
                found.append((length, dist))
        return found


def _zeros(data: bytes, pos: int, limit: int) -> int:
    count = 0
    while pos + count < len(data) and count < limit and data[pos + count] == 0:
        count += 1
    return count


def _ext(rng: Optional[random.Random]) -> bool:
    return rng is not None and rng.random() < 0.15


# --------------------------------------------------------------------------- format A


def _token_a(out: bytearray, literals: bytes, mode: str, count: int, dist: int, rng: Optional[random.Random]) -> None:
    lit = len(literals) + 1
    assert 1 <= lit <= 255
    if mode == "back":
        field = count - 2
        assert 0 <= field <= 255 and 1 <= dist <= MAX_DIST_A
    else:
        field = count
        assert 0 <= field <= 255
    assert literals or field or mode == "back"
    ext_lit = lit > 7 or _ext(rng)
    ext_field = field == 0 or field > 15 or _ext(rng)
    token = ((0 if ext_field else field) << 4) | (8 if mode == "back" else 0) | (0 if ext_lit else lit)
    out.append(token)
    if ext_lit:
        out.append(lit)
    if ext_field:
        out.append(field)
    out += literals
    if mode == "back":
        out.append(dist)


def encode_a(data: bytes, rng: Optional[random.Random] = None) -> bytes:
    """Encode ``data`` in format A (run-length coding with LZ77 on small repeats)."""
    out = bytearray()
    literals = bytearray()
    index = _Index(data)
    pos = 0
    while pos < len(data):
        zeros = _zeros(data, pos, MAX_RUN_A)
        matches = index.matches(pos, MAX_DIST_A, MAX_MATCH_A, 255)
        choice = None
        if rng is None:
            best = max(matches) if matches else None
            if zeros >= 2 and (best is None or zeros >= best[0]):
                choice = ("zero", zeros, 0)
            elif best is not None and best[0] >= 3:
                choice = ("back", best[0], best[1])
        else:
            options = []
            if zeros:
                options.append(("zero", rng.randint(1, zeros), 0))
            if matches:
                length, dist = rng.choice(matches)
                options.append(("back", rng.randint(2, length), dist))
            if options and rng.random() < 0.7:
                choice = rng.choice(options)
        if choice is None:
            literals.append(data[pos])
            pos += 1
            if len(literals) == MAX_LITERALS or (rng is not None and rng.random() < 0.1):
                _token_a(out, bytes(literals), "zero", 0, 0, rng)
                literals.clear()
            continue
        mode, count, dist = choice
        _token_a(out, bytes(literals), mode, count, dist, rng)
        literals.clear()
        pos += count
    if literals:
        _token_a(out, bytes(literals), "zero", 0, 0, rng)
    return bytes(out)


# --------------------------------------------------------------------------- format B


def _distance_b(dist: int, rng: Optional[random.Random]) -> Tuple[int, bytes]:
    """``(class bits, offset bytes)`` encoding ``dist``."""
    assert 1 <= dist <= MAX_DIST_B
    if not _ext(rng):
        if dist <= 255:
            return 0x00, bytes([dist])
        if 256 <= dist <= 511:
            return 0x04, bytes([dist - 256])
        if 512 <= dist <= 767:
            return 0x08, bytes([dist - 512])
    return 0x0C, bytes([dist & 0xFF, dist >> 8])


def _token_b(out: bytearray, literals: bytes, count: int, dist: int, rng: Optional[random.Random]) -> None:
    lit = len(literals) + 1
    assert 1 <= lit <= 255
    field = count - 2 if count else 0
    assert field == 0 or 1 <= field <= 255
    assert literals or field
    ext_lit = lit > 3 or _ext(rng)
    ext_field = field == 0 or field > 15 or _ext(rng)
    high, offset = _distance_b(dist, rng) if field else (0, b"")
    token = ((0 if ext_field else field) << 4) | high | (0 if ext_lit else lit)
    out.append(token)
    if ext_lit:
        out.append(lit)
    if ext_field:
        out.append(field)
    out += literals
    out += offset


def encode_b(data: bytes, rng: Optional[random.Random] = None, trailing: bool = False) -> bytes:
    """Encode ``data`` in format B (LZ77 with up to 16-bit distances).

    ``trailing`` appends the extra token byte the runtime reads after the last
    token (any value; the decoders must not need it).
    """
    out = bytearray()
    literals = bytearray()
    index = _Index(data)
    pos = 0
    while pos < len(data):
        matches = [m for m in index.matches(pos, MAX_DIST_B, MAX_MATCH_B, MAX_DIST_B) if m[0] >= MIN_MATCH_B]
        choice = None
        if rng is None:
            if matches:
                choice = max(matches)
        elif matches and rng.random() < 0.7:
            length, dist = rng.choice(matches)
            choice = (rng.randint(MIN_MATCH_B, length), dist)
        if choice is None:
            literals.append(data[pos])
            pos += 1
            if len(literals) == MAX_LITERALS or (rng is not None and rng.random() < 0.1):
                _token_b(out, bytes(literals), 0, 0, rng)
                literals.clear()
            continue
        count, dist = choice
        _token_b(out, bytes(literals), count, dist, rng)
        literals.clear()
        pos += count
    if literals:
        _token_b(out, bytes(literals), 0, 0, rng)
    if trailing:
        out.append(0x5A if rng is None else rng.randrange(256))
    return bytes(out)


def sample_data(rng: random.Random, size: int) -> bytes:
    """Data with the structure RW sections have: zero runs, repeats near and far, and noise."""
    out = bytearray()
    while len(out) < size:
        pick = rng.random()
        if pick < 0.25:
            out += bytes(rng.randint(1, 300))
        elif pick < 0.5 and len(out) > 4:
            dist = rng.choice((1, 2, 4, rng.randint(1, min(len(out), 255)), rng.randint(1, min(len(out), 800))))
            for _ in range(rng.randint(2, 120)):
                out.append(out[-dist])
        elif pick < 0.6:
            out += bytes([rng.randrange(256)]) * rng.randint(2, 40)
        else:
            out += bytes(rng.randrange(256) for _ in range(rng.randint(1, 40)))
    return bytes(out[:size])
