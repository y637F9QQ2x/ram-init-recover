"""What an init routine does: by its library name first, then by conservative instruction features.

The names are those of the Arm Compiler (armlink) and IAR runtime routines.
A routine without such a name is classified from the features
:func:`~.insn.features` reports, and only when exactly one rule matches and
the routine has the structure of the work it does: a copy, zero-init or
decompression routine must loop (a branch back into the routine), and a copy
or zero-init routine must also advance its destination (and a copy its
source) pointer.  Any other routine is ``unknown`` (the report then suggests
naming it and running again).
"""

from __future__ import annotations

from typing import Callable, Dict, FrozenSet, Optional, Tuple

from .image import MemoryImage
from .insn import features
from .model import (COPY, FINGERPRINT, LZ_COMPLEX, LZ_RLE, MASK32, NULL, SYMBOL, UNKNOWN, UNSUPPORTED, ZERO,
                    Budget)

__all__ = ["HANDLER_NAMES", "IAR_NAMES", "Classification", "classify", "kind_from_features", "kind_from_name",
           "shaped", "suggested_name"]

#: ``(routine name, kind)`` of the routines named in a scatter-load table.
HANDLER_NAMES = (
    ("__scatterload_copy", COPY),
    ("__scatterload_zeroinit", ZERO),
    ("__scatterload_null", NULL),
    ("__decompress", LZ_RLE),
    ("__decompress1", LZ_RLE),
    ("__scatterload_decompress", LZ_RLE),
    ("__decompress2", LZ_COMPLEX),
    ("__scatterload_decompress2", LZ_COMPLEX),
)
#: ``(routine name, kind)`` of the IAR init routines this plugin decodes.
IAR_NAMES = (
    ("__iar_zero_init3", ZERO),
    ("__iar_copy_init3", COPY),
)
#: The name a recognized routine gets, per dialect and kind.
SUGGESTED = (
    (("armlink", COPY), "__scatterload_copy"),
    (("armlink", ZERO), "__scatterload_zeroinit"),
    (("armlink", NULL), "__scatterload_null"),
    (("armlink", LZ_RLE), "__decompress1"),
    (("armlink", LZ_COMPLEX), "__decompress2"),
    (("iar", ZERO), "__iar_zero_init3"),
    (("iar", COPY), "__iar_copy_init3"),
)

#: ``(kind, evidence)``.
Classification = Tuple[str, str]
NameAt = Optional[Callable[[int], Optional[str]]]


def _clean(name: str) -> str:
    """The routine name without a veneer or thunk decoration (``$Ven$..$``, ``j_``)."""
    text = name.strip()
    if text.startswith("$Ven$") and text.count("$") >= 3:
        text = text.split("$")[-1] or text
    if text.startswith("j_"):
        text = text[2:]
    return text


def kind_from_name(name: Optional[str]) -> Optional[str]:
    """The kind of a routine called ``name`` (``None`` when the name says nothing)."""
    if not name:
        return None
    text = _clean(name)
    for candidate, kind in HANDLER_NAMES + IAR_NAMES:
        if text == candidate:
            return kind
    if text.startswith(("__decompress", "__scatterload_decompress")):
        return UNSUPPORTED
    if text.startswith("__iar_") and "init" in text:
        return UNSUPPORTED
    return None


def kind_from_features(found: FrozenSet[str]) -> str:
    """The kind the feature rules give; ``unknown`` unless one rule matches."""
    if "bx_lr_first" in found:
        return NULL
    words_in = "word_load_r0" in found
    bytes_in = "byte_load_r0" in found
    rle = "const7" in found
    complex_ = "const3" in found
    if words_in and "word_store_r1" in found and not bytes_in and not rle and not complex_:
        return COPY
    if "zero_reg" in found and "word_store_r1" in found and not words_in and not bytes_in:
        return ZERO
    if bytes_in and rle and not complex_:
        return LZ_RLE
    if bytes_in and complex_ and not rle:
        return LZ_COMPLEX
    return UNKNOWN


def shaped(kind: str, found: FrozenSet[str]) -> bool:
    """The routine whose features are ``found`` has the loop structure ``kind`` needs.

    A single load and store (an accessor such as ``*(u32 *)r1 = *(u32 *)r0``)
    fits the copy rule's features but does not loop; init routines do.
    """
    if kind in (COPY, ZERO, LZ_RLE, LZ_COMPLEX) and "loop" not in found:
        return False
    if kind == COPY:
        return "walk_r0" in found or "walk_r1" in found
    if kind == ZERO:
        return "walk_r1" in found
    return True


def suggested_name(dialect: str, kind: str) -> Optional[str]:
    for (candidate_dialect, candidate_kind), name in SUGGESTED:
        if candidate_dialect == dialect and candidate_kind == kind:
            return name
    return None


def classify(handler: int, name_at: NameAt, image: MemoryImage, thumb: bool,
             cache: Dict[Tuple[int, bool], Classification], budget: Optional[Budget] = None) -> Classification:
    """``(kind, evidence)`` of the routine at ``handler`` (its low bit selects Thumb).

    ``thumb`` forces Thumb decoding (M-profile cores execute only Thumb).
    ``cache`` is the caller's per-analysis memo, keyed by address and
    instruction set.  A budget that runs out raises
    :class:`~.errors.LimitError`.
    """
    addr = handler & (MASK32 & ~1)
    use_thumb = bool(thumb or handler & 1)
    key = (addr, use_thumb)
    found = cache.get(key)
    if found is not None:
        return found
    kind = kind_from_name(name_at(addr)) if name_at is not None else None
    if kind is not None:
        result: Classification = (kind, SYMBOL)
    else:  # features() ends its scan at bytes outside the image; only a spent budget raises
        found_features = features(image, addr, use_thumb, budget=budget)
        kind = kind_from_features(found_features)
        result = (kind if shaped(kind, found_features) else UNKNOWN, FINGERPRINT)
    cache[key] = result
    return result
