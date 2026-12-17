"""A bounds-checked little-endian reader over a read-only memoryview.

Every read checks the remaining length first and raises
:class:`~.errors.ParseError` on an overrun, so malformed input never surfaces
as ``IndexError`` or ``struct.error``.
"""

from __future__ import annotations

from .errors import ParseError

__all__ = ["ByteReader"]


class ByteReader:
    """Sequential reads from ``data``; ``base`` is the address of its first byte (for messages and offsets)."""

    __slots__ = ("_data", "_base", "_pos")

    def __init__(self, data: object, base: int = 0, pos: int = 0) -> None:
        view = memoryview(data)  # type: ignore[arg-type]
        if view.ndim != 1 or view.itemsize != 1:
            view = view.cast("B")
        if not isinstance(base, int) or isinstance(base, bool) or not isinstance(pos, int):
            raise TypeError("ByteReader needs an integer base and position")
        if not 0 <= pos <= len(view):
            raise ValueError(f"start position {pos} is outside the {len(view)} bytes")
        self._data = view.toreadonly()
        self._base = base
        self._pos = pos

    def __len__(self) -> int:
        return len(self._data)

    @property
    def base(self) -> int:
        return self._base

    @property
    def pos(self) -> int:
        """The offset of the next byte read."""
        return self._pos

    @property
    def address(self) -> int:
        """The address of the next byte read."""
        return self._base + self._pos

    @property
    def remaining(self) -> int:
        return len(self._data) - self._pos

    def _need(self, count: int) -> int:
        if not isinstance(count, int) or isinstance(count, bool):
            raise TypeError("a read length must be an integer")
        if count < 0:
            raise ParseError(f"negative read length {count}", self.address)
        if count > len(self._data) - self._pos:
            raise ParseError(f"read of {count} bytes runs past the end of the data", self.address)
        start = self._pos
        self._pos = start + count
        return start

    def seek(self, pos: int) -> None:
        if not isinstance(pos, int) or isinstance(pos, bool):
            raise TypeError("a position must be an integer")
        if not 0 <= pos <= len(self._data):
            raise ParseError(f"position {pos} is outside the {len(self._data)} bytes", self._base + max(pos, 0))
        self._pos = pos

    def skip(self, count: int) -> None:
        self._need(count)

    def take(self, count: int) -> bytes:
        start = self._need(count)
        return bytes(self._data[start:start + count])

    def _int(self, count: int, signed: bool = False) -> int:
        start = self._need(count)
        return int.from_bytes(self._data[start:start + count], "little", signed=signed)

    def u8(self) -> int:
        return self._int(1)

    def u16(self) -> int:
        return self._int(2)

    def u32(self) -> int:
        return self._int(4)

    def s32(self) -> int:
        return self._int(4, signed=True)
