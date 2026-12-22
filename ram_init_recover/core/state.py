"""The per-view state: what the plugin created, so Remove Recovered RAM can take exactly that away.

The state is versioned JSON text.  Reading it never fails: a missing, foreign,
corrupt, oversized or newer value reads as an empty state (lists are cut to
:data:`MAX_ITEMS`), and region and section names that do not carry the
plugin's prefix are dropped, so a damaged value can never name a region the
plugin did not create.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, List, Tuple

from .model import REGION_PREFIX

__all__ = ["MAX_ITEMS", "MAX_STATE_TEXT", "STATE_VERSION", "State", "dump_state", "load_state", "merge_overflow",
           "merge_states"]

STATE_VERSION = 1
MAX_ITEMS = 100_000
#: Longer stored text is not parsed at all.
MAX_STATE_TEXT = 64 << 20
MAX_NAME = 512


@dataclass(frozen=True, slots=True)
class State:
    regions: Tuple[str, ...] = ()
    sections: Tuple[str, ...] = ()
    tags: Tuple[int, ...] = ()
    comments: Tuple[int, ...] = ()
    types: Tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not (self.regions or self.sections or self.tags or self.comments or self.types)


def _unique(items: Iterable) -> list:
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _names(value: object, prefixed: bool) -> Tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    names = [item for item in value[:MAX_ITEMS] if isinstance(item, str) and 0 < len(item) <= MAX_NAME]
    if prefixed:
        names = [name for name in names if name.startswith(REGION_PREFIX)]
    return tuple(_unique(names))


def _addresses(value: object) -> Tuple[int, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(_unique(item for item in value[:MAX_ITEMS]
                         if isinstance(item, int) and not isinstance(item, bool) and 0 <= item < (1 << 32)))


def dump_state(state: State) -> str:
    """The JSON text stored in the view."""
    return json.dumps({"version": STATE_VERSION, "regions": list(state.regions), "sections": list(state.sections),
                       "tags": list(state.tags), "comments": list(state.comments), "types": list(state.types)},
                      sort_keys=True)


def load_state(text: object) -> State:
    """The state stored as ``text``; anything unreadable gives an empty :class:`State` (never an exception)."""
    if isinstance(text, (bytes, bytearray)):
        try:
            text = bytes(text).decode("utf-8")
        except UnicodeDecodeError:
            return State()
    if not isinstance(text, str) or len(text) > MAX_STATE_TEXT:
        return State()
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return State()
    if not isinstance(value, dict):
        return State()
    version = value.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version != STATE_VERSION:
        return State()
    return State(regions=_names(value.get("regions"), True), sections=_names(value.get("sections"), True),
                 tags=_addresses(value.get("tags")), comments=_addresses(value.get("comments")),
                 types=_names(value.get("types"), False))


def merge_states(first: State, second: State) -> State:
    """Both states' items, ``first``'s order first, without duplicates."""
    def join(a: tuple, b: tuple) -> tuple:
        merged: List = _unique(list(a) + list(b))
        return tuple(merged[:MAX_ITEMS])

    return State(join(first.regions, second.regions), join(first.sections, second.sections),
                 join(first.tags, second.tags), join(first.comments, second.comments),
                 join(first.types, second.types))


def merge_overflow(first: State, second: State) -> int:
    """How many items :func:`merge_states` leaves out (each of its lists keeps :data:`MAX_ITEMS`)."""
    pairs = ((first.regions, second.regions), (first.sections, second.sections), (first.tags, second.tags),
             (first.comments, second.comments), (first.types, second.types))
    return sum(max(0, len(_unique(list(a) + list(b))) - MAX_ITEMS) for a, b in pairs)
