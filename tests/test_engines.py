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


def test_the_inequality_engine_lists_what_the_stages_import():
    imported = set()
    for path in (ROOT / "src" / "pyciam_hpc" / "stages").glob("*.py"):
        for module, names in re.findall(r"from (pyCIAM[\w.]*) import ([\w, ]+)", path.read_text()):
            imported |= {f"{module}.{name.strip()}" for name in names.split(",")}
    engine = tomllib.loads((ROOT / "config" / "engines" / "inequality.toml").read_text())
    assert imported == set(engine["requires"])
