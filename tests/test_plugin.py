"""The commands through the (synchronous) background tasks, the settings and the safety wrappers."""

from __future__ import annotations

import json

import binaryninja as bn
import pytest

import fwgen
from bnviews import FLASH, firmware_view, own_regions
from ram_init_recover import bn_adapter as adapter
from ram_init_recover import plugin

RAM = 0x20000000


@pytest.fixture(autouse=True)
def _settings():
    plugin._RUNNING.clear()
    plugin._register_settings()
    yield
    plugin._RUNNING.clear()


def _set(name: str, value) -> None:
    settings = bn.Settings()
    if isinstance(value, bool):
        settings.set_bool(f"ram_init_recover.{name}", value)
    else:
        settings.set_integer(f"ram_init_recover.{name}", value)


def test_settings_defaults_and_overrides():
    options = plugin.Options.from_settings()
    assert options == plugin.Options()
    for name, props in plugin.SETTINGS:
        assert bn.Settings().contains(f"ram_init_recover.{name}") and props["title"] and props["description"]
    _set("maxRegionMiB", 1000)
    _set("executableCopies", True)
    options = plugin.Options.from_settings()
    assert options.max_region_mib == 256 and options.executable_copies
    assert options.analysis().max_region == 256 << 20 and options.analysis().executable_copies
    _set("maxRegionMiB", 0)
    assert plugin.Options.from_settings().max_region_mib == 1
    bn.Settings.fail = True
    assert plugin.Options.from_settings() == plugin.Options()


def test_settings_without_registration_use_defaults():
    bn.Settings.reset()
    assert plugin.Options.from_settings() == plugin.Options()
    settings = bn.Settings()
    settings.register_setting = lambda key, props: False
    original = bn.Settings
    try:
        bn.Settings = lambda: settings
        plugin._register_settings()
    finally:
        bn.Settings = original
    assert any("could not be registered" in text for _l, text, _g in bn.LOG)


def test_bad_integer_setting_falls_back():
    bn.Settings._schema["ram_init_recover.maxRegionMiB"]["type"] = "number"
    bn.Settings._values[("ram_init_recover.maxRegionMiB", None)] = "x"
    assert plugin.Options.from_settings().max_region_mib == 64


def test_recover_command_applies_and_reports():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    task = plugin.recover_command(view)
    assert task.completed and len(own_regions(view)) == len(fw.ram())
    for dst, expected in fw.ram().items():
        assert view.read(dst, len(expected)) == expected
    (_view, title, contents, plain) = bn.REPORTS[-1]
    assert title == "RAM Init Recovery: firmware.bin" and "## Changes" in contents and "Memory regions created" in plain
    assert task.guard not in plugin._RUNNING
    assert any("memory regions created" in text for _l, text, _g in bn.LOG)


def test_report_command_changes_nothing():
    fw = fwgen.iar_firmware()
    view = firmware_view(fw)
    task = plugin.report_command(view)
    assert task.completed and not own_regions(view) and view.undo_log == []
    assert "IAR" in bn.REPORTS[-1][2] and "## Changes" not in bn.REPORTS[-1][2]


def test_recover_without_report_and_without_findings():
    _set("showReport", False)
    view = bn.BinaryView([(0x08000000, bytes(0x400), FLASH)], arch=bn.Architecture("thumb2"))
    task = plugin.recover_command(view)
    assert task.completed and not bn.REPORTS and not own_regions(view)
    assert any("nothing was changed" in text for _l, text, _g in bn.LOG)
    fw = fwgen.gnu_firmware()
    view = firmware_view(fw)
    plugin.recover_command(view)
    assert not bn.REPORTS and len(own_regions(view)) == 2


def test_refused_views_are_left_alone():
    view = bn.BinaryView([(0, b"\x00" * 16, FLASH)], arch=bn.Architecture("aarch64", 8))
    task = plugin.recover_command(view)
    assert task is not None and not task.completed and not view.undo_log
    assert any("64-bit" in text for level, text, _g in bn.LOG if level == "warn")
    bn.STATE["ui"] = True
    plugin.report_command(view)
    assert bn.MESSAGES and "64-bit" in bn.MESSAGES[-1][1]


def test_cancelled_analysis_leaves_no_edits():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    bn.BackgroundTaskThread.cancel_after = 1
    task = plugin.recover_command(view)
    assert not task.completed and not own_regions(view) and view.undo_log == []
    assert any("cancelled" in text for _l, text, _g in bn.LOG)


def test_cancelled_apply_is_reverted(monkeypatch):
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    real = adapter.apply

    def apply(*args, **kwargs):
        kwargs["cancelled"] = lambda: True
        return real(*args, **kwargs)

    monkeypatch.setattr(adapter, "apply", apply)
    task = plugin.recover_command(view)
    assert not task.completed and not own_regions(view) and view.undo_log[-1][0] == "revert"


def test_selection_command():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    base, limit = fw.labels["Region$$Table$$Base"], fw.labels["Region$$Table$$Limit"]
    task = plugin.selection_command(view, base, limit - base)
    assert task.completed and len(own_regions(view)) == len(fw.ram())
    assert "selection" in bn.REPORTS[-1][1]
    task = plugin.selection_command(view, fw.base, 8)
    assert task.completed and "is not an init table" in bn.REPORTS[-1][2]
    with pytest.raises(ValueError):
        plugin.selection_command(view, fw.base, 0)


def test_startup_command():
    fw = fwgen.gnu_firmware(order="nordic", vector=False)
    view = firmware_view(fw)
    task = plugin.startup_command(view, fw.labels["Reset_Handler"])
    assert task.completed and len(own_regions(view)) == 2 and "startup code at" in bn.REPORTS[-1][1]
    with pytest.raises(ValueError):
        plugin.startup_command(None, 0)


def test_manual_commands_refuse_bad_views():
    view = bn.BinaryView([(0, b"\x00" * 16, FLASH)], arch=bn.Architecture("x86", 4))
    assert not plugin.selection_command(view, 0, 8).completed
    assert not plugin.startup_command(view, 0).completed


def test_remove_command():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    plugin.recover_command(view)
    task = plugin.remove_command(view)
    assert task.completed and not own_regions(view) and task.removed.regions == len(fw.ram())
    assert any("Removed" in text for _l, text, _g in bn.LOG)
    task = plugin.remove_command(view)
    assert task.completed and any("nothing was removed" in text for _l, text, _g in bn.LOG)
    with pytest.raises(ValueError):
        plugin.remove_command(None)


def test_remove_asks_first_in_the_ui():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    plugin.recover_command(view)
    bn.STATE["ui"] = True
    bn.queue_response("show_message_box", bn.MessageBoxButtonResult.NoButton)
    assert plugin.remove_command(view) is None and own_regions(view)
    assert bn.MESSAGES[-1][2] == bn.MessageBoxButtonSet.YesNoButtonSet
    bn.queue_response("show_message_box", bn.MessageBoxButtonResult.YesButton)
    assert plugin.remove_command(view).completed and not own_regions(view)


def test_remove_cancelled():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    plugin.recover_command(view)
    bn.BackgroundTaskThread.cancel_after = 0
    task = plugin.remove_command(view)
    assert not task.completed and own_regions(view)


def test_one_task_per_view():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    plugin._RUNNING.add(plugin._view_key(view))
    assert plugin.recover_command(view) is None
    assert any("already running" in text for level, text, _g in bn.LOG if level == "warn")
    plugin._RUNNING.clear()
    other = firmware_view(fw)
    assert plugin._view_key(other) != plugin._view_key(view)
    no_file = type("V", (), {"file": None})()
    assert plugin._view_key(no_file) == ("object", id(no_file))


def test_failing_task_is_logged_and_releases_the_guard(monkeypatch):
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    monkeypatch.setattr(adapter, "view_inputs", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    bn.STATE["ui"] = True
    task = plugin.recover_command(view)
    assert not task.completed and not plugin._RUNNING
    assert any("RecoverTask failed" in text and "boom" in text for level, text, _g in bn.LOG if level == "error")
    assert "details are in the log" in bn.MESSAGES[-1][1]


def test_launch_failure_releases_the_guard(monkeypatch):
    view = firmware_view(fwgen.gnu_firmware())
    task = plugin.RecoverTask(view)
    monkeypatch.setattr(task, "start", lambda: (_ for _ in ()).throw(RuntimeError("no thread")))
    with pytest.raises(RuntimeError):
        plugin._launch(view, task)
    assert not plugin._RUNNING


def test_unknown_mode():
    with pytest.raises(ValueError):
        plugin.RecoverTask(firmware_view(fwgen.gnu_firmware()), "everything")


def test_safe_wrappers():
    def broken(bv):
        raise RuntimeError("bad")

    assert plugin._safe(broken)(None) is None
    assert any("broken failed: bad" in text for level, text, _g in bn.LOG if level == "error")
    bn.STATE["ui"] = True
    plugin._safe(broken)(None)
    assert bn.MESSAGES[-1][1] == "bad"
    assert plugin._safe_check(broken)(None) is False
    assert plugin._has_view(object()) and not plugin._has_view(None)
    assert plugin._has_address(object(), 4) and not plugin._has_address(object(), None)
    assert plugin._has_range(object(), 4, 4) and not plugin._has_range(object(), 4, 0)


def test_titles_use_the_file_name_only():
    view = firmware_view(fwgen.gnu_firmware(), filename="C:\\fw\\image.bin")
    assert plugin._title(view) == "RAM Init Recovery: image.bin"
    blank = firmware_view(fwgen.gnu_firmware(), filename="")
    assert plugin._title(blank) == "RAM Init Recovery: view"


def test_setting_descriptions_are_json():
    for _name, props in plugin.SETTINGS:
        json.dumps(props)



def test_refused_and_failed_launches_leave_no_running_task(monkeypatch):
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    plugin._RUNNING.add(plugin._view_key(view))
    assert plugin.recover_command(view) is None and plugin.report_command(view) is None
    assert bn.RUNNING_TASKS == []  # built, refused and finished: nothing in the status bar
    plugin._RUNNING.clear()
    task = plugin.RecoverTask(view)
    monkeypatch.setattr(task, "start", lambda: (_ for _ in ()).throw(RuntimeError("no thread")))
    with pytest.raises(RuntimeError):
        plugin._launch(view, task)
    assert bn.RUNNING_TASKS == [] and not plugin._RUNNING
    monkeypatch.setattr(task, "finish", lambda: (_ for _ in ()).throw(RuntimeError("gone")))
    plugin._release(task)
    assert any("could not finish" in text for _l, text, _g in bn.LOG)
    plugin.recover_command(view)
    assert bn.RUNNING_TASKS == []


def test_settings_describe_the_section_semantics():
    props = dict(plugin.SETTINGS)["addSections"]
    assert "code semantics" in props["description"] and "already covers" in props["description"]


def test_view_read_notes_reach_the_report():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    real = view.read
    view.read = lambda addr, length: real(addr, length)[:max(0, length - 4)]
    task = plugin.report_command(view)
    assert task.completed
    (_view, _title, contents, plain) = bn.REPORTS[-1]
    assert "could be read; at least 0x4 bytes there are not analyzed" in contents
    assert "could be read; at least 0x4 bytes there are not analyzed" in plain
    assert any("not analyzed" in w for w in task.recovery.warnings)


def test_apply_notes_are_logged_as_warnings_once_and_reported():
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    type_obj = view.parse_types_from_string("struct ScatterloadEntry { uint32_t a; };").types["ScatterloadEntry"]
    view.define_user_type("ScatterloadEntry", type_obj)
    task = plugin.recover_command(view)
    assert task.completed
    note = "the existing type ScatterloadEntry was kept, so the table is not typed"
    assert [level for level, text, _g in bn.LOG if text == note] == ["warn"]
    (_view, _title, contents, plain) = bn.REPORTS[-1]
    assert f"| Note | {note} |" in contents and f"Note: {note}" in plain


def test_entry_comment_cap_note_is_logged_once(monkeypatch):
    fw = fwgen.armlink_firmware(items=[fwgen.Item("zero", 0x10, RAM + 0x10 * i) for i in range(12)])
    view = firmware_view(fw)
    monkeypatch.setattr(adapter, "MAX_ENTRY_COMMENTS", 10)
    task = plugin.recover_command(view)
    assert task.completed and task.summary.comments_skipped > 0
    assert len([text for _l, text, _g in bn.LOG if "more entries get no comment" in text]) == 1
    (_view, _title, contents, _plain) = bn.REPORTS[-1]
    assert "| Note | only the first" not in contents and "| Entries not commented (past the first 10) |" in contents


def test_warnings_past_the_log_cap_are_counted(monkeypatch):
    from dataclasses import replace

    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    original = plugin.analyze

    def noisy(*args, **kwargs):
        recovery = original(*args, **kwargs)
        return replace(recovery, warnings=tuple(f"warning {i}" for i in range(plugin.MAX_LOGGED_WARNINGS + 7)))

    monkeypatch.setattr(plugin, "analyze", noisy)
    task = plugin.report_command(view)
    assert task.completed
    logged = [text for level, text, _g in bn.LOG if level == "warn" and text.startswith("warning ")]
    assert len(logged) == plugin.MAX_LOGGED_WARNINGS
    assert any(text == "at least 7 more warnings are not logged; see the report" for _l, text, _g in bn.LOG)
    (_view, _title, contents, _plain) = bn.REPORTS[-1]
    assert f"warning {plugin.MAX_LOGGED_WARNINGS + 6}" in contents
