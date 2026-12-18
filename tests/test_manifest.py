"""plugin.json, the repository files and the README must satisfy the extension-repository and suite rules."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
VALID_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "plugin", "extension")
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)(\.(0|[1-9]\d*))?$")
SERVER_VERSION_RE = re.compile(r"^v?(\d+)([.-](\d+))?([.-](\d+))?$")
MIT_TEXT = """MIT License

Copyright (c) 2026 Kazuma Matsumoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
INSTALL = "Install via the Extension Manager (Plugins > Manage Extensions)."
#: Claims of superiority that the README and the long description must not make.
BOASTS = re.compile(r"\b(?:the first|the only|best|better than|faster|superior|state[- ]of[- ]the[- ]art)\b", re.I)


def _no_duplicates(pairs):
    keys = [k for k, _v in pairs]
    assert len(keys) == len(set(keys)), f"duplicate keys: {keys}"
    return dict(pairs)


@pytest.fixture(scope="module")
def manifest():
    return json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates)


def _readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def test_required_keys_and_types(manifest):
    for key, kind in REQUIRED.items():
        assert key in manifest, key
        assert isinstance(manifest[key], kind) and not isinstance(manifest[key], bool), key
    assert set(manifest) == set(REQUIRED)


def test_metadata_values(manifest):
    assert manifest["pluginmetadataversion"] == 2
    assert manifest["api"] == ["python3"]
    assert manifest["type"] == ["helper"] and set(manifest["type"]) <= VALID_TYPES
    assert manifest["platforms"] == ["Darwin", "Linux", "Windows"]
    assert manifest["installinstructions"] == {platform: INSTALL for platform in manifest["platforms"]}
    assert manifest["dependencies"] == {}
    long = manifest["longdescription"]
    assert "## Features" in long and "## Usage" in long and "Plugins > RAM Init Recovery" in long
    assert "Settings > RAM Init Recovery" in long and 100 < len(long) < 4000
    limitations = long.split("## Limitations", 1)[1]  # the Extension Manager shows this, not the README
    assert "not yet verified" in limitations and "32-bit little-endian" in limitations
    assert "lz77" in limitations and "__decompress0" in limitations
    assert manifest["minimumbinaryninjaversion"] == 10601
    assert manifest["author"] == "Kazuma Matsumoto"


def test_name_and_description(manifest):
    name = manifest["name"]
    assert name == "RAM Init Recovery" and 1 <= len(name) <= 64
    assert not [word for word in FORBIDDEN_NAME_WORDS if word in name.lower()]
    assert manifest["description"] == "Rebuild initialized RAM from startup init tables"
    assert 0 < len(manifest["description"]) <= 50 and "\n" not in manifest["description"]


def test_version(manifest):
    version = manifest["version"]
    assert VERSION_RE.match(version) and SERVER_VERSION_RE.match(version) and len(version) <= 16
    assert version == "1.0.1"
    from ram_init_recover import __version__

    assert __version__ == version


def test_license(manifest):
    raw = (ROOT / "LICENSE").read_bytes()
    assert b"\r" not in raw and raw.decode("utf-8") == MIT_TEXT
    assert manifest["license"] == {"name": "MIT", "text": MIT_TEXT}


def test_manifest_formatting(manifest):
    """UTF-8 without BOM, 2-space indent, non-ASCII kept, one trailing newline: exactly what the writer produces."""
    expected = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    assert (ROOT / "plugin.json").read_bytes() == expected


def test_no_long_dashes_in_published_text(manifest):
    for text in (_readme(), (ROOT / "plugin.json").read_text(encoding="utf-8"), manifest["longdescription"]):
        assert chr(0x2014) not in text and chr(0x2013) not in text


def test_repository_files_exist():
    for name in ("README.md", "LICENSE", "plugin.json", "__init__.py", ".gitignore", ".gitattributes",
                 "pyproject.toml", ".github/workflows/ci.yml", ".github/workflows/release.yml",
                 ".github/PROVENANCE.md", "tests/fake_binaryninja/PROVENANCE.md"):
        assert (ROOT / name).is_file(), name
    assert (ROOT / ".gitattributes").read_bytes() == b"* text=auto eol=lf\n"
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage",
            "htmlcov/"} <= set(gitignore)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert pyproject.splitlines()[0] == \
        "# RAM Init Recovery is a Binary Ninja plugin, not an installable Python distribution."
    assert 'testpaths = ["tests"]' in pyproject and 'addopts = "--import-mode=importlib -q"' in pyproject
    for line in ('source = ["ram_init_recover/core"]', "branch = true", 'include = ["ram_init_recover/core/*"]',
                 "fail_under = 90", "show_missing = true"):
        assert line in pyproject, line
    assert (ROOT / "ram_init_recover" / "__init__.py").is_file()
    assert (ROOT / "ram_init_recover" / "core" / "__init__.py").is_file()
    for unwanted in (".venv", "venv"):  # a .git directory is expected in a checkout
        assert not (ROOT / unwanted).exists(), unwanted


def test_readme_documents_commands_settings_and_test_variables():
    readme = _readme()
    from ram_init_recover import plugin

    for _method, name, *_rest in plugin.COMMANDS:
        assert f"Plugins > {plugin.MENU} > {name}" in readme, name
    for key, properties in plugin.SETTINGS:
        assert f"`ram_init_recover.{key}`" in readme and properties["title"] in readme, key
    variables = set()
    for path in sorted((ROOT / "tests").glob("*.py")):
        variables |= set(re.findall(r"""os\.environ(?:\.get\(|\[)\s*["']([A-Z][A-Z0-9_]*)["']""",
                                    path.read_text(encoding="utf-8")))
    for ignored in ("LOCALAPPDATA", "ProgramFiles", "ProgramFiles(x86)"):
        variables.discard(ignored)  # where Binary Ninja is looked for, not switches
    assert {"RAM_INIT_RECOVER_SAMPLES", "RAM_INIT_RECOVER_PERF", "BN_PYTHON_API"} <= variables
    for variable in sorted(variables):
        assert f"| `{variable}` |" in readme, variable
    assert 'bv.query_metadata("ram_init_recover.state")' in readme


def test_readme_says_the_cpu_time_bounds_are_opt_in():
    """The default suite checks the work bounds functionally; every clock comparison needs the PERF switch set to 1."""
    development = _readme().split("\n## Development\n", 1)[1].split("\n## ", 1)[0]
    text = " ".join(development.split())
    assert "within a time bound" not in text
    assert "CPU-time bounds are asserted only when `RAM_INIT_RECOVER_PERF` is `1`" in text
    row = next(line for line in development.splitlines() if line.startswith("| `RAM_INIT_RECOVER_PERF` |"))
    assert all(word in row for word in ("64 MiB", "hostile-input", "fuzz", "still run"))
    switch = 'environ.get("' + "RAM_INIT_RECOVER_PERF" + '")'
    for path in sorted((ROOT / "tests").glob("*.py")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if switch in line:
                assert re.search(re.escape(switch) + r' [!=]= "1"', line), (path.name, line)


def test_prior_art_is_credited_humbly(manifest):
    readme = _readme()
    prior = readme.split("\n## Prior art\n", 1)[1].split("\n## ", 1)[0]
    for text in ("dojoe", "Joachim Fenkes", "Nicolas Viennot", "BaseSpec", "SysSec Lab, KAIST", "Alexander Pick",
                 "Grant Hernandez", "KAIST Hacking Lab", "themmokhtar", "flowswitch", "abedegno",
                 "Kudelski Security", "Nagravision SA", "Firmware Ninja", "GNU GPL v3", "MIT license", "BSD 3-Clause",
                 "Apache-2.0",
                 "No code from these projects is used", "not affiliated with or endorsed by", "thanks"):
        assert text in prior, text
    for text in (readme, manifest["longdescription"]):
        assert not BOASTS.search(text), BOASTS.search(text)
    assert "found in the analyzed images" not in readme  # no real image was analyzed for these formats
    assert "Development Guide's description of initialization tables" not in readme
    assert "Kazuma Matsumoto" not in readme
    assert readme.endswith("\nMIT, see [LICENSE](LICENSE).\n")


def test_no_machine_paths_in_shipped_files():
    """No file of the repository names a home directory or a path of the development machine."""
    patterns = [p.lower() for p in ("C:" + "/Users", "C:" + "\\Users", "C:" + "\\\\Users", "C:" + "/Tools",
                                    "C:" + "\\Tools", "/" + "home/", "/" + "Users/", "$" + "HOME", "~" + "/")]
    skipped = {".git", "__pycache__", ".pytest_cache", "htmlcov"}
    checked = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or skipped & set(path.relative_to(ROOT).parts) or path.suffix == ".pyc" \
                or path.name == ".coverage":
            continue
        text = path.read_bytes().decode("utf-8", "replace").lower()
        assert not [p for p in patterns if p in text], path
        checked += 1
    assert checked >= 40


def test_workflows():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "python -m coverage run -m pytest tests/" in ci and "python -m coverage report" in ci
    assert 'python -m pip install pytest "coverage[toml]"' in ci and "Core coverage (at least 90%)" in ci
    for version in ("3.10", "3.11", "3.12", "3.13"):
        assert f'"{version}"' in ci, version
    assert "os: [ubuntu-latest, windows-latest]" in ci and "fail-fast: false" in ci
    assert "macos" not in ci
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "uses: Vector35/plugin_actions@v1" in release and "workflow_dispatch:" in release
