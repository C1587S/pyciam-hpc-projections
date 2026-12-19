import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINES = sorted((ROOT / "config" / "engines").glob("*.toml"))
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_engines_exist():
    assert ENGINES


@pytest.mark.parametrize("path", ENGINES, ids=lambda p: p.stem)
def test_engine_is_a_pinned_group(path):
    engine = tomllib.loads(path.read_text())
    assert engine["name"] == path.stem
    assert engine["requires"]
    pyciam, *others = PYPROJECT["dependency-groups"][path.stem]
    assert pyciam == "python-ciam"
    # what an engine imports without declaring it, pinned like everything else
    assert all(re.fullmatch(r"[\w.-]+==[\w.]+", other) for other in others)
    sources = [
        s for s in PYPROJECT["tool"]["uv"]["sources"]["python-ciam"] if s.get("group") == path.stem
    ]
    assert len(sources) == 1
    # a branch or tag would move under us; only a full commit pins
    assert len(sources[0]["rev"]) == 40


@pytest.mark.parametrize("path", ENGINES, ids=lambda p: p.stem)
def test_an_engine_lists_what_its_stages_import(path):
    imported = set()
    # an engine with another's interface runs with that engine's stages
    stages = tomllib.loads(path.read_text()).get("stages", path.stem)
    for module in (ROOT / "src" / "pyciam_hpc" / "stages").glob("*.py"):
        text = module.read_text()
        engines = re.search(r"^ENGINES = \((.*)\)$", text, re.MULTILINE)
        if engines is None or f'"{stages}"' not in engines.group(1):
            continue
        for source, names in re.findall(r"from (pyCIAM[\w.]*) import ([\w, ]+)", text):
            imported |= {f"{source}.{name.strip()}" for name in names.split(",")}
    assert imported == set(tomllib.loads(path.read_text())["requires"])


def test_every_stage_module_names_its_engines():
    for module in (ROOT / "src" / "pyciam_hpc" / "stages").glob("*.py"):
        text = module.read_text()
        if module.name != "__init__.py":
            assert re.search(r"^ENGINES = \(.+\)$", text, re.MULTILINE), module.name
