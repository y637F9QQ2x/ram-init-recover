"""Load the repository's entry point the way Binary Ninja does: as a package with an arbitrary name."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path

import binaryninja as bn
import pytest

import fwgen
from bnviews import firmware_view

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_COMMANDS = [
    ("view", "RAM Init Recovery\\Recover RAM Init"),
    ("view", "RAM Init Recovery\\Show Report (No Changes)"),
    ("range", "RAM Init Recovery\\Decode Table in Selection"),
    ("address", "RAM Init Recovery\\Scan Startup Code Here"),
    ("view", "RAM Init Recovery\\Remove Recovered RAM"),
]


def load_entry_point(name=None):
    name = name or f"installed_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return name


@pytest.fixture
def unload():
    names = []
    yield names
    for name in names:
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[key]


def test_commands_registered_under_a_random_package_name(unload):
    name = load_entry_point()
    unload.append(name)
    assert [(c["kind"], c["name"]) for c in bn.PluginCommand.registered] == EXPECTED_COMMANDS
    assert all(callable(c["action"]) and callable(c["is_valid"]) for c in bn.PluginCommand.registered)
    assert all(c["description"] for c in bn.PluginCommand.registered)
    plugin = sys.modules[f"{name}.ram_init_recover.plugin"]
    assert sys.modules[f"{name}.ram_init_recover.bn_adapter"] is plugin.adapter
    assert f"{name}.ram_init_recover.core.recover" in sys.modules  # relative imports resolved inside the package
    for key, _props in plugin.SETTINGS:
        assert bn.Settings().contains(f"ram_init_recover.{key}")


def test_second_register_call_is_a_no_op(unload):
    name = load_entry_point()
    unload.append(name)
    plugin = sys.modules[f"{name}.ram_init_recover.plugin"]
    before = list(bn.PluginCommand.registered)
    plugin.register()
    plugin.register()
    assert bn.PluginCommand.registered == before and len(before) == len(EXPECTED_COMMANDS)


def test_entry_point_is_silent_without_binary_ninja(unload, monkeypatch):
    monkeypatch.setitem(sys.modules, "binaryninja", None)  # "import binaryninja" now raises ImportError
    name = load_entry_point()
    unload.append(name)
    assert bn.PluginCommand.registered == []
    assert f"{name}.ram_init_recover.plugin" not in sys.modules


def test_import_errors_inside_the_plugin_are_not_hidden(unload, monkeypatch):
    # Inside Binary Ninja a broken plugin module must show up in the log, not silently drop the commands.
    name = f"installed_{uuid.uuid4().hex}"
    unload.append(name)
    monkeypatch.setitem(sys.modules, f"{name}.ram_init_recover.core.report", None)
    with pytest.raises(ImportError, match="core.report"):
        load_entry_point(name)
    assert bn.PluginCommand.registered == []


def test_entry_point_imported_as_a_plain_module_is_silent():
    # pytest (--import-mode=importlib) may import the repository's __init__.py as a top-level module
    # without a parent package, so the relative import cannot work there.
    spec = importlib.util.spec_from_file_location("__init__", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    assert not module.__package__
    spec.loader.exec_module(module)
    assert bn.PluginCommand.registered == []


def test_registered_actions_work_through_the_wrappers(unload):
    name = load_entry_point()
    unload.append(name)
    commands = {c["name"]: c for c in bn.PluginCommand.registered}
    fw = fwgen.armlink_firmware()
    view = firmware_view(fw)
    report = commands["RAM Init Recovery\\Show Report (No Changes)"]
    assert report["is_valid"](view) is True and report["is_valid"](None) is False
    task = report["action"](view)
    assert task.completed and bn.REPORTS and "Arm Compiler (armlink)" in bn.REPORTS[-1][2]
    selection = commands["RAM Init Recovery\\Decode Table in Selection"]
    assert selection["is_valid"](view, 0, 16) is True and selection["is_valid"](view, 0, 0) is False
    here = commands["RAM Init Recovery\\Scan Startup Code Here"]
    assert here["is_valid"](view, 4) is True and here["is_valid"](view, "4") is False
    # an action that fails is logged, not raised
    assert commands["RAM Init Recovery\\Remove Recovered RAM"]["action"](None) is None
    assert any("remove_command failed" in t for lvl, t, _g in bn.LOG if lvl == "error")



def test_commands_register_when_the_settings_cannot(unload, monkeypatch):
    def broken(self, *args, **kwargs):
        raise RuntimeError("settings store unavailable")

    monkeypatch.setattr(bn.Settings, "register_group", broken)
    name = load_entry_point()
    unload.append(name)
    assert [(c["kind"], c["name"]) for c in bn.PluginCommand.registered] == EXPECTED_COMMANDS
    assert any("settings could not be registered" in text and level == "warn" for level, text, _g in bn.LOG)
