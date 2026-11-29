import tomllib
from pathlib import Path

import pyciam_hpc

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_pyproject():
    # Jobs import the package from the clone, uninstalled, so __version__ is
    # what gets recorded, and build.sh names images after it.
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert pyciam_hpc.__version__ == project["version"]
