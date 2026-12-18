"""Keep the fake Binary Ninja API, and the plugin's use of it, honest against the real Python API sources.

The real sources are only parsed (``ast``), never imported, so no Binary Ninja
core or license is needed.  The module is skipped when no installation is found;
set ``BN_PYTHON_API`` to the directory that contains ``binaryninja/`` to point
it at a specific installation.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
from pathlib import Path
from typing import List, Set

import binaryninja as fake
import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "ram_init_recover"
SOURCES = (PACKAGE / "bn_adapter.py", PACKAGE / "plugin.py")


def _candidates():
    if os.environ.get("BN_PYTHON_API"):
        yield Path(os.environ["BN_PYTHON_API"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "Programs" / "Vector35" / "BinaryNinja" / "python"
    for env in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(env):
            yield Path(os.environ[env]) / "Vector35" / "BinaryNinja" / "python"
    yield Path("/Applications/Binary Ninja.app/Contents/Resources/python")
    yield Path.home() / "binaryninja" / "python"
    yield Path("/opt/binaryninja/python")


API = next((p / "binaryninja" for p in _candidates() if (p / "binaryninja" / "binaryview.py").is_file()), None)
pytestmark = pytest.mark.skipif(API is None, reason="no Binary Ninja Python API sources found")


@functools.lru_cache(maxsize=None)
def _tree(name: str) -> ast.Module:
    return ast.parse((API / name).read_text(encoding="utf-8"))


def _class(module: str, name: str) -> ast.ClassDef:
    return next(n for n in _tree(module).body if isinstance(n, ast.ClassDef) and n.name == name)


def _real_params(node: ast.FunctionDef) -> List[str]:
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return [n for n in names + [a.arg for a in args.kwonlyargs] if n != "handle"]


def _fake_params(func) -> List[str]:
    params = list(inspect.signature(func).parameters.values())
    names = [p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return [n for n in names if n != "handle"]


MODULE_FUNCTIONS = {
    "log.py": ["log_debug", "log_info", "log_warn", "log_error"],
    "interaction.py": ["show_message_box", "show_markdown_report"],
    "__init__.py": ["core_ui_enabled"],
}
CLASS_METHODS = {
    ("plugin.py", "PluginCommand"): ["register", "register_for_address", "register_for_range"],
    ("settings.py", "Settings"): ["__init__", "register_group", "register_setting", "contains", "keys", "get_bool",
                                  "get_integer", "set_bool", "set_integer"],
    ("plugin.py", "BackgroundTask"): ["__init__", "finish", "cancel"],
    ("plugin.py", "BackgroundTaskThread"): ["__init__", "run", "start", "join"],
    ("binaryview.py", "BinaryView"): [
        "read", "get_symbols_by_name", "get_symbol_at", "define_user_symbol", "add_user_section",
        "remove_user_section", "get_section_by_name", "parse_type_string", "define_user_type", "get_type_by_name",
        "define_user_data_var", "get_data_var_at", "get_tag_type", "create_tag_type", "add_tag",
        "remove_user_data_tags_of_type", "get_comment_at", "set_comment_at", "begin_undo_actions",
        "commit_undo_actions", "revert_undo_actions", "update_analysis", "store_metadata", "query_metadata",
        "remove_metadata", "show_markdown_report", "parse_types_from_string", "get_sections_at", "get_tags",
        "get_tags_at"],
    ("binaryview.py", "MemoryMap"): ["__init__", "add_memory_region", "remove_memory_region", "get_region"],
    ("types.py", "Symbol"): ["__init__"],
}
CLASS_ATTRIBUTES = {
    ("binaryview.py", "BinaryView"): ["start", "end", "arch", "platform", "file", "segments", "sections",
                                      "address_size", "endianness", "entry_point", "session_data", "memory_map",
                                      "parent_view", "address_comments"],
    ("typeparser.py", "BasicTypeParserResult"): ["types", "variables", "functions"],
    ("types.py", "StructureMember"): ["type", "name", "offset"],
    ("binaryview.py", "Segment"): ["start", "end", "executable", "readable", "writable", "data_length"],
    ("binaryview.py", "Section"): ["name", "start", "end", "semantics"],
    ("binaryview.py", "MemoryMap"): ["regions", "is_activated"],
    ("binaryview.py", "MemoryRegionInfo"): ["name", "start", "length", "end", "flags", "has_target"],
    ("binaryview.py", "TagType"): ["name", "icon"],
    ("binaryview.py", "CoreDataVariable"): ["type", "auto_discovered"],
    ("filemetadata.py", "FileMetadata"): ["filename", "session_id"],
    ("types.py", "CoreSymbol"): ["name", "raw_name", "address", "auto", "type"],
    ("plugin.py", "BackgroundTask"): ["progress", "cancelled", "finished", "can_cancel"],
}
ENUMS = ["Endianness", "SegmentFlag", "SectionSemantics", "SettingsScope", "SymbolType", "SymbolBinding",
         "MessageBoxButtonSet", "MessageBoxIcon", "MessageBoxButtonResult", "MetadataStoreFlag"]


@pytest.mark.parametrize("module, name", [(m, n) for m, names in MODULE_FUNCTIONS.items() for n in names])
def test_module_functions(module, name):
    real = next(n for n in _tree(module).body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert _fake_params(getattr(fake, name)) == _real_params(real)


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in CLASS_METHODS.items() for n in names])
def test_class_methods(module, cls, name):
    real = next(n for n in _class(module, cls).body if isinstance(n, ast.FunctionDef) and n.name == name)
    method = inspect.getattr_static(getattr(fake, cls), name)
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    fake_names = _fake_params(method)
    real_names = _real_params(real)
    assert fake_names[:len(real_names)] == real_names


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in CLASS_ATTRIBUTES.items() for n in names])
def test_attributes_exist(module, cls, name):
    real = _class(module, cls)
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    annotated = {n.target.id for n in real.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    assert name in defined | annotated, f"{cls}.{name} is not defined by the real API"
    fake_cls = getattr(fake, cls if cls not in ("CoreDataVariable",) else "DataVariable")
    instance_only = {"progress", "cancelled", "finished", "can_cancel", "name", "icon", "type", "auto_discovered",
                     "filename", "address", "auto", "raw_name", "file", "types", "variables", "functions"}
    fields = getattr(fake_cls, "__dataclass_fields__", {})
    assert hasattr(fake_cls, name) or name in fields or name in instance_only, f"the fake {cls} lacks {name}"


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values(name):
    real = _class("enums.py", name)
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in real.body
              if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}
    assert {m.name: int(m.value) for m in getattr(fake, name)}.items() <= values.items()


def test_memory_region_info_is_a_frozen_snapshot():
    decorators = [ast.unparse(d) for d in _class("binaryview.py", "MemoryRegionInfo").decorator_list]
    assert any("dataclass" in d and "frozen=True" in d for d in decorators)
    fields = [n.target.id for n in _class("binaryview.py", "MemoryRegionInfo").body if isinstance(n, ast.AnnAssign)]
    assert fields == [f.name for f in fake.MemoryRegionInfo.__dataclass_fields__.values()]


def _exported_names() -> Set[str]:
    names: Set[str] = set()
    for node in _tree("__init__.py").body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and (API / f"{node.module}.py").is_file():
            if any(alias.name == "*" for alias in node.names):
                tree = _tree(f"{node.module}.py")
                found = None
                for item in tree.body:
                    if isinstance(item, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in item.targets):
                        found = set(ast.literal_eval(item.value))
                names |= found if found is not None else {n.name for n in tree.body
                                                          if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            else:
                names.update(alias.asname or alias.name for alias in node.names)
    return names


def _sources() -> List[ast.Module]:
    return [ast.parse(source.read_text(encoding="utf-8")) for source in SOURCES]


def _uses(prefix: str) -> Set[str]:
    used = set()
    for tree in _sources():
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == prefix:
                used.add(node.attr)
    return used


def test_every_binaryninja_name_the_plugin_uses_is_exported():
    used = _uses("bn")
    assert {"PluginCommand", "Settings", "BackgroundTaskThread", "Symbol", "SymbolType", "SegmentFlag",
            "SectionSemantics"} <= used
    assert used <= _exported_names()
    assert used <= set(dir(fake))


def _calls_on(name: str) -> Set[str]:
    called = set()
    for tree in _sources():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Name) and node.func.value.id == name:
                called.add(node.func.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and \
                    len(node.args) >= 2 and isinstance(node.args[0], ast.Name) and node.args[0].id == name and \
                    isinstance(node.args[1], ast.Constant):
                called.add(node.args[1].value)
    return called


def test_view_methods_and_attributes_the_plugin_uses_exist():
    real = _class("binaryview.py", "BinaryView")
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    used = _calls_on("bv")
    assert {"read", "add_user_section", "add_tag", "store_metadata"} <= used
    assert used <= defined, used - defined
    for tree in _sources():
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bv":
                assert node.attr in defined, node.attr


def test_memory_map_calls_exist():
    real = _class("binaryview.py", "MemoryMap")
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    called = set()
    for tree in _sources():
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and (
                    (isinstance(node.value, ast.Attribute) and node.value.attr == "memory_map") or
                    (isinstance(node.value, ast.Name) and node.value.id == "memory_map")):
                called.add(node.attr)
    assert {"add_memory_region", "remove_memory_region", "get_region", "regions"} <= called
    assert called <= defined, called - defined
