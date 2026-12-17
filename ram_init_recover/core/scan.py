"""Find candidate table anchors: pairs of words that could be ``Region$$Table$$Base`` and ``...$$Limit``.

The startup code keeps the two table bounds next to each other in a literal
pool, either as absolute addresses or, in the armlink ``__scatterload`` code,
relative to the pool itself.  Every 4-aligned pair of adjacent words in the
file is read as both forms; a pair is a candidate when the base is 4-aligned,
the limit is above it by at most :data:`MAX_SPAN` bytes in steps of 4, and the
whole span is in the file.  The words are read in windows of
:data:`~.image.WINDOW` bytes overlapping by one word, the work is charged to the
analysis budget, and each ``(base, limit)`` is produced once.
"""

from __future__ import annotations

from typing import Callable, Iterator, Optional, Set, Tuple

from .errors import AnalysisCancelled
from .image import MemoryImage
from .model import MASK32, Budget

__all__ = ["ABSOLUTE", "MAX_SPAN", "SELF_RELATIVE", "anchor_pairs", "vector_table_hint"]

#: The largest table span a candidate may have.
MAX_SPAN = 64 << 10
ABSOLUTE = "absolute"
SELF_RELATIVE = "self-relative"

#: ``(base, limit, form, address of the pair)``.
Anchor = Tuple[int, int, str, int]


def anchor_pairs(image: MemoryImage, budget: Budget, progress: Optional[Callable[[str], None]] = None,
                 should_cancel: Optional[Callable[[], bool]] = None) -> Iterator[Anchor]:
    """Every distinct candidate ``(base, limit, form, pair address)``, in address order of the pairs.

    Raises :class:`~.errors.LimitError` once the scanned-bytes or candidate
    budget is spent and :class:`~.errors.AnalysisCancelled` when
    ``should_cancel`` says so (checked once per window).
    """
    visited: Set[int] = set()
    total = max(1, image.size)
    done = 0
    for addr, words in image.word_windows():
        if should_cancel is not None and should_cancel():
            raise AnalysisCancelled("cancelled")
        budget.take("scanned", 4 * len(words), addr)
        done += 4 * len(words)
        if progress is not None:
            progress(f"Scanning for init tables ({min(100, 100 * done // total)}%)")
        count = len(words)
        hits = [i for i in range(count - 1)
                if 0 < words[i + 1] - words[i] <= MAX_SPAN and not (words[i] | words[i + 1]) & 3]
        for i in hits:
            first, second = words[i], words[i + 1]
            at = addr + 4 * i
            for base, limit, form in ((first, second, ABSOLUTE),
                                      ((at + first) & MASK32, (at + second) & MASK32, SELF_RELATIVE)):
                if limit <= base:
                    continue
                key = (base << 32) | limit
                if key in visited:
                    continue
                if not image.is_backed(base, limit - base):
                    continue
                visited.add(key)
                budget.take("candidates", 1, at)
                yield base, limit, form, at


def vector_table_hint(image: MemoryImage) -> Optional[Tuple[int, int]]:
    """``(initial SP, reset vector)`` when the lowest backed region starts like a Cortex-M vector table.

    The stack pointer must be a 4-aligned, non-zero address outside the file
    (RAM), and the reset vector an odd (Thumb) address of code in the file.
    """
    if not image.regions:
        return None
    start = image.regions[0].start
    if not image.is_backed(start, 8):
        return None
    sp = image.u32(start)
    reset = image.u32(start + 4)
    if sp == 0 or sp % 4 or image.region_at(sp) is not None or image.region_at(sp - 4) is not None:
        return None
    if not reset & 1 or not image.is_code(reset & ~1):
        return None
    return sp, reset
