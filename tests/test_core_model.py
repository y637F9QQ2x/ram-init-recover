"""The data model and the work budget."""

from __future__ import annotations

import dataclasses

import pytest

from ram_init_recover.core.errors import LimitError
from ram_init_recover.core.model import (APPLICABLE, ARMLINK, COPY, DIALECTS, KINDS, OK, SKIPPED, STATUSES,
                                         AnalysisOptions, Budget, InitEntry, InitTable, Recovery, RegionPlan)


def _entry(**changes) -> InitEntry:
    values = dict(dialect=ARMLINK, table=0x100, index=0, entry_addr=0x100, kind=COPY, handler=0x201, src=0x400,
                  dst=0x20000000, size=0x10)
    values.update(changes)
    return InitEntry(**values)


def test_entries_are_frozen_and_slotted():
    entry = _entry()
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.size = 4  # type: ignore[misc]
    assert not hasattr(entry, "__dict__")
    assert entry.applicable and entry.end == 0x20000010 and entry.key == (ARMLINK, 0x100, 0, 0x20000000)
    assert not _entry(status=SKIPPED).applicable


def test_table_and_recovery_helpers():
    table = InitTable(ARMLINK, 0x100, 0x120, "test", (_entry(), _entry(index=1, status=SKIPPED)))
    assert table.applicable == 1 and table.records == () and not table.partial
    recovery = Recovery((table,), table.entries)
    assert recovery.applicable == (table.entries[0],)
    plan = RegionPlan("n", 0x10, 0x20, None, False, "n", "t", "c", 0, "e")
    assert plan.end == 0x30


def test_constants():
    assert OK in STATUSES and APPLICABLE == (OK,)
    assert len(set(KINDS)) == len(KINDS) and len(set(DIALECTS)) == 3
    assert AnalysisOptions().max_region == 64 << 20


def test_budget_counts_and_overdraw_spends_everything():
    budget = Budget(candidates=2, output=10)
    budget.take("candidates", 2)
    assert budget.left("candidates") == 0 and budget.left("output") == 10 and budget.note() == ""
    with pytest.raises(LimitError):
        budget.take("candidates", 1, 0x40)
    assert budget.spent == "candidates"
    with pytest.raises(LimitError, match="candidates"):
        budget.take("output", 1)  # every counter is spent now
    assert budget.left("output") == 0
    assert "candidates" in budget.note()


def test_budget_misuse():
    budget = Budget()
    with pytest.raises(ValueError):
        budget.take("bytes", 1)
    with pytest.raises(ValueError):
        budget.take("output", -1)
    with pytest.raises(ValueError):
        budget.left("bytes")
    budget.take("output", 0)
    assert budget.spent is None


def test_budgets_are_independent():
    first, second = Budget(output=4), Budget(output=4)
    with pytest.raises(LimitError):
        first.take("output", 5)
    second.take("output", 4)
    assert second.spent is None



def test_entries_budget_and_a_fresh_budget_for_a_later_step():
    budget = Budget(entries=2, output=100)
    budget.take("entries", 2)
    budget.take("output", 30)
    with pytest.raises(LimitError):
        budget.take("entries", 1)
    later = budget.fresh(instructions=5)
    assert later.spent is None and later.left("instructions") == 5 and later.left("output") == 70
    assert later.left("candidates") == 0 and later.left("scanned") == 0
    later.take("output", 70)
    with pytest.raises(LimitError):
        later.take("output", 1)
    assert Budget().left("entries") == 4 << 20
