"""Strict decoders for the two armlink RW data compression formats, and the payload loader every dialect shares.

Arm publishes no specification of these formats (the armlink reference names
the compressors only).  The decoders implement them as SysSec Lab's
MIT-licensed BaseSpec (``basespec/scatterload.py``) also decodes them, for the
routines ``__decompress1`` / ``__scatterload_decompress`` (format A) and
``__decompress2`` / ``__scatterload_decompress2`` (format B); no code is copied,
and they are checked against the test suite's independent encoders, not yet
against images built by Arm's toolchain.  Both read a token byte whose low
bits give a literal count and whose high nibble gives a run or match length
(a zero field means "the next byte holds the value"), so a malformed stream is
caught by these checks, each a :class:`~.errors.ParseError`:

* a literal count of zero (the runtime would loop over the whole address space),
* a token that produces nothing,
* a back-reference distance of zero or beyond the bytes produced so far,
* running out of input, and producing more or fewer bytes than the entry size.

The output never exceeds the entry size, which the caller caps first.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, List, Optional, Tuple

from .errors import AnalysisCancelled, LimitError, ParseError
from .image import MemoryImage
from .model import (BACKED, BUDGET, COPY, FAILED, LZ_COMPLEX, LZ_RLE, OK, PAYLOAD_KINDS, TOO_LARGE, ZERO, Budget,
                    InitEntry, InitTable)
from .reader import ByteReader

__all__ = ["COMPARE_WINDOW", "POLL_BYTES", "decode", "decode_complex", "decode_rle", "load_payloads",
           "max_packed_size"]

#: Output bytes between two cancellation polls.
POLL_BYTES = 64 << 10
#: Bytes compared per step when a destination already holds file data.
COMPARE_WINDOW = 1 << 20

Cancel = Optional[Callable[[], bool]]


def max_packed_size(size: int) -> int:
    """An upper bound of the compressed size of ``size`` output bytes in either format.

    Every token produces at least one byte.  The costliest token is a single
    literal whose literal count and run (or match) length both use their
    extension bytes: four input bytes for one output byte.  A match produces
    at least two (format A) or three (format B) bytes for at most five input
    bytes beyond its literals, so no token costs more than four input bytes
    per output byte; 64 more bytes cover the token byte format B may read
    after the end.
    """
    return 4 * size + 64


def _check_size(size: int, cap: int) -> None:
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ValueError("an output size is a non-negative integer")
    if size > cap:
        raise LimitError(f"output of {size:#x} bytes is above the limit of {cap:#x}")


def _copy_back(out: bytearray, distance: int, count: int, offset: int) -> None:
    if distance < 1 or distance > len(out):
        raise ParseError(f"back-reference distance {distance} with {len(out)} bytes produced", offset)
    start = len(out) - distance
    if distance >= count:
        out += out[start:start + count]
        return
    # an overlapping reference repeats the last ``distance`` bytes
    pattern = bytes(out[start:])
    out += (pattern * (count // distance + 1))[:count]


def _poll(should_cancel: Cancel) -> None:
    if should_cancel is not None and should_cancel():
        raise AnalysisCancelled("cancelled")


def decode_rle(reader: ByteReader, size: int, cap: int, should_cancel: Cancel = None) -> Tuple[bytes, int]:
    """Decode format A: ``(bytes, input bytes consumed)``.

    Token ``T``: ``L = T & 7`` (0: next byte), ``M = T >> 4`` (0: next byte);
    then ``L - 1`` literal bytes; if ``T & 8`` a distance byte follows and
    ``M + 2`` bytes are copied from that far back (overlap allowed), else
    ``M`` zero bytes are written.
    """
    _check_size(size, cap)
    start = reader.pos
    out = bytearray()
    next_poll = POLL_BYTES
    while len(out) < size:
        token_at = reader.address
        token = reader.u8()
        literals = token & 7
        if literals == 0:
            literals = reader.u8()
        run = token >> 4
        if run == 0:
            run = reader.u8()
        if literals == 0:
            raise ParseError("literal count of zero", token_at)
        if literals > 1:
            out += reader.take(literals - 1)
        if token & 8:
            distance = reader.u8()
            _copy_back(out, distance, run + 2, token_at)
        elif run:
            out += bytes(run)
        elif literals == 1:
            raise ParseError("token produces no output", token_at)
        if len(out) > size:
            raise ParseError(f"stream produces more than {size:#x} bytes", token_at)
        if len(out) >= next_poll:
            _poll(should_cancel)
            next_poll = len(out) + POLL_BYTES
    return bytes(out), reader.pos - start


def decode_complex(reader: ByteReader, size: int, cap: int, should_cancel: Cancel = None) -> Tuple[bytes, int]:
    """Decode format B: ``(bytes, input bytes consumed)``.

    Token ``T``: ``L = T & 3`` (0: next byte), ``M = T >> 4`` (0: next byte);
    then ``L - 1`` literal bytes; when ``M`` is not zero an offset byte ``O``
    follows and ``M + 2`` bytes are copied from ``distance`` back, where
    ``distance`` is ``O + 256 * next byte`` when ``T & 0x0C == 0x0C`` and
    ``O + 64 * (T & 0x0C)`` otherwise.  The runtime reads the next token before
    it checks the end, so a stream may be followed by one more token byte (or
    end without it); decoding stops once ``size`` bytes are produced.
    """
    _check_size(size, cap)
    start = reader.pos
    out = bytearray()
    next_poll = POLL_BYTES
    while len(out) < size:
        token_at = reader.address
        token = reader.u8()
        literals = token & 3
        if literals == 0:
            literals = reader.u8()
        match = token >> 4
        if match == 0:
            match = reader.u8()
        if literals == 0:
            raise ParseError("literal count of zero", token_at)
        if literals > 1:
            out += reader.take(literals - 1)
        if match:
            offset = reader.u8()
            high = token & 0x0C
            distance = offset + 256 * reader.u8() if high == 0x0C else offset + 64 * high
            _copy_back(out, distance, match + 2, token_at)
        elif literals == 1:
            raise ParseError("token produces no output", token_at)
        if len(out) > size:
            raise ParseError(f"stream produces more than {size:#x} bytes", token_at)
        if len(out) >= next_poll:
            _poll(should_cancel)
            next_poll = len(out) + POLL_BYTES
    return bytes(out), reader.pos - start


def decode(kind: str, reader: ByteReader, size: int, cap: int, should_cancel: Cancel = None) -> Tuple[bytes, int]:
    if kind == LZ_RLE:
        return decode_rle(reader, size, cap, should_cancel)
    if kind == LZ_COMPLEX:
        return decode_complex(reader, size, cap, should_cancel)
    raise ValueError(f"{kind!r} is not a compression format")


def _load(entry: InitEntry, image: MemoryImage, budget: Budget, max_region: int, should_cancel: Cancel) -> InitEntry:
    if entry.size > max_region:
        return dataclasses.replace(entry, status=TOO_LARGE, note=f"larger than the {max_region >> 20} MiB limit")
    if entry.src is None:
        return dataclasses.replace(entry, status=FAILED, note="no source address")
    if entry.kind == COPY:
        if not image.is_backed(entry.src, entry.size):
            return dataclasses.replace(entry, status=FAILED,
                                       note=f"the source {entry.src:#x} (+{entry.size:#x}) is not in the file")
        try:
            budget.take("output", entry.size, entry.src)
        except LimitError as exc:
            return dataclasses.replace(entry, status=BUDGET, note=str(exc))
        return dataclasses.replace(entry, data=image.read(entry.src, entry.size), packed_size=entry.size)
    if image.region_at(entry.src) is None:
        return dataclasses.replace(entry, status=FAILED, note=f"decoding failed: the stream at {entry.src:#x} is not "
                                                              "in the file")
    try:
        # The output is reserved before any work, and a stream that fails to decode keeps its reservation: every
        # attempt spends the budget, so streams that decode almost all the way cannot repeat the work unbounded.
        budget.take("output", entry.size, entry.src)
    except LimitError as exc:
        return dataclasses.replace(entry, status=BUDGET, note=str(exc))
    try:  # the size is at most max_region (checked above), so the decoder's own cap never refuses it
        reader = image.view(entry.src, max_packed_size(entry.size))
        data, consumed = decode(entry.kind, reader, entry.size, max_region, should_cancel)
    except ParseError as exc:
        return dataclasses.replace(entry, status=FAILED, note=f"decoding failed: {exc}")
    return dataclasses.replace(entry, data=data, packed_size=consumed)


def _same_bytes(image: MemoryImage, addr: int, expected: Optional[bytes], size: int, budget: Budget,
                should_cancel: Cancel) -> bool:
    """The file bytes at ``[addr, addr + size)`` equal ``expected`` (zeros when ``None``), compared in windows.

    Each window compared is charged to the ``output`` budget first, so the
    bytes compared over one analysis are bounded as the bytes decoded are;
    a spent budget raises :class:`~.errors.LimitError`.
    """
    if not image.is_backed(addr, size):
        return False
    for offset in range(0, size, COMPARE_WINDOW):
        _poll(should_cancel)
        count = min(COMPARE_WINDOW, size - offset)
        budget.take("output", count, addr + offset)
        have = image.read(addr + offset, count)
        want = bytes(count) if expected is None else expected[offset:offset + count]
        if have != want:
            return False
    return True


def _resolve_backed(entry: InitEntry, image: MemoryImage, budget: Budget, max_region: int,
                    should_cancel: Cancel) -> InitEntry:
    """A destination the loader already filled (``backed``) is applied after all when its bytes differ.

    In an ELF or AXF view the bytes at the execution address are what the
    file holds there: the start values of an uncompressed image (nothing to
    do), but the compressed stream of an image built with RW data
    compression.  The entry's payload is loaded and compared; only bytes that
    differ make it applicable.  Loading and comparing both spend the
    ``output`` budget; an entry the spent budget leaves unchecked gets the
    ``budget`` status.
    """
    if entry.kind == ZERO:
        data: Optional[bytes] = None
    elif entry.kind in PAYLOAD_KINDS:
        loaded = _load(dataclasses.replace(entry, status=OK), image, budget, max_region, should_cancel)
        if loaded.status == BUDGET:
            return dataclasses.replace(entry, status=BUDGET, note=loaded.note)
        if loaded.status != OK:
            return dataclasses.replace(entry, note=f"the destination is in the file; its payload could not be "
                                                   f"checked: {loaded.note}")
        data = loaded.data
        entry = dataclasses.replace(entry, packed_size=loaded.packed_size)
    else:
        return entry
    try:
        same = _same_bytes(image, entry.dst, data, entry.size, budget, should_cancel)
    except LimitError as exc:
        return dataclasses.replace(entry, status=BUDGET, note=str(exc))
    if same:
        return entry
    return dataclasses.replace(entry, status=OK, data=data,
                               note="the file holds other bytes at the destination; these replace them")


def load_payloads(table: InitTable, image: MemoryImage, budget: Budget, *, max_region: int,
                  should_cancel: Cancel = None) -> InitTable:
    """Read or decode the bytes of every applicable copy and compressed entry of ``table``.

    An entry whose source is not in the file, whose stream does not decode
    exactly or that does not fit the limits gets the matching status and is
    not applied.  An entry whose destination the file already fills
    (``backed``) is applied only when the file's bytes there differ from what
    the entry writes.  Cancellation raises
    :class:`~.errors.AnalysisCancelled`.
    """
    entries: List[InitEntry] = []
    for entry in table.entries:
        if entry.status == OK and entry.kind in PAYLOAD_KINDS and entry.data is None:
            _poll(should_cancel)
            entry = _load(entry, image, budget, max_region, should_cancel)
        elif entry.status == BACKED and entry.data is None:
            _poll(should_cancel)
            entry = _resolve_backed(entry, image, budget, max_region, should_cancel)
        entries.append(entry)
    return dataclasses.replace(table, entries=tuple(entries))
