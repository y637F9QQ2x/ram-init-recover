"""The per-view state: round trips, and every malformed input reads as an empty state."""

from __future__ import annotations

import json

import pytest

from ram_init_recover.core.state import MAX_ITEMS, STATE_VERSION, State, dump_state, load_state, merge_states

GOOD = State(("ram_init_recover/armlink/0x100/0@0x20000000",), ("ram_init_recover/armlink/0x100/0@0x20000000",),
             (0x20000000,), (0x20000000, 0x8000100), ("ScatterloadEntry",))


def test_round_trip():
    text = dump_state(GOOD)
    assert json.loads(text)["version"] == STATE_VERSION
    assert load_state(text) == GOOD
    assert load_state(text.encode("utf-8")) == GOOD
    assert not GOOD.empty and State().empty


@pytest.mark.parametrize("text", [
    None, 42, b"\xff\xfe", "", "not json", "[1, 2]", "{}", '{"version": 2, "regions": []}',
    '{"version": true}', '{"version": "1"}', "[" * 100_000 + "]" * 100_000, " " * ((64 << 20) + 1),
])
def test_malformed_values_read_as_empty(text):
    assert load_state(text) == State()


def test_fields_are_filtered():
    text = json.dumps({"version": 1, "regions": ["ram_init_recover/x", "origin<Mapped>@0x0", 5, "", "x" * 600],
                       "sections": "ram_init_recover/x", "tags": [1, -1, True, 1 << 32, "2", 1],
                       "comments": None, "types": ["ScatterloadEntry", 7]})
    state = load_state(text)
    assert state.regions == ("ram_init_recover/x",) and state.sections == ()
    assert state.tags == (1,) and state.comments == () and state.types == ("ScatterloadEntry",)


def test_lists_are_cut():
    text = json.dumps({"version": 1, "tags": list(range(MAX_ITEMS + 50))})
    assert len(load_state(text).tags) == MAX_ITEMS


def test_merge():
    other = State(("ram_init_recover/b",), (), (0x20000000, 0x30000000), (), ("IarInitRecord",))
    merged = merge_states(GOOD, other)
    assert merged.regions == GOOD.regions + ("ram_init_recover/b",)
    assert merged.tags == (0x20000000, 0x30000000) and merged.types == ("ScatterloadEntry", "IarInitRecord")


def test_merge_overflow_counts_what_the_cap_leaves_out(monkeypatch):
    from ram_init_recover.core import state as state_module

    first = State(regions=("ram_init_recover/a", "ram_init_recover/b"), tags=(1, 2))
    second = State(regions=("ram_init_recover/b", "ram_init_recover/c"), tags=(3,), types=("T",))
    assert state_module.merge_overflow(first, second) == 0
    monkeypatch.setattr(state_module, "MAX_ITEMS", 2)
    merged = merge_states(first, second)
    assert merged.regions == ("ram_init_recover/a", "ram_init_recover/b") and merged.tags == (1, 2)
    assert state_module.merge_overflow(first, second) == 2  # one region and one tag are cut
