"""uv ignores a [tool.uv] table it cannot read with only a warning, so these tests
ask uv itself and read the lock it wrote."""

import os
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCK = tomllib.loads((ROOT / "uv.lock").read_text())
ENGINES = sorted(p.stem for p in (ROOT / "config" / "engines").glob("*.toml"))


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not on PATH")
def test_uv_reads_its_settings_and_the_lock_is_current():
    # offline: checking a current lock needs only the lock
    env = {**os.environ, "VIRTUAL_ENV": ""}
    result = subprocess.run(
        ["uv", "lock", "--check", "--offline"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    warnings = [line for line in result.stderr.splitlines() if line.startswith("warning")]
    assert not warnings, result.stderr
    assert result.returncode == 0, result.stderr


def test_lock_keeps_the_rhg_compute_tools_override():
    override = [
        m for m in LOCK["manifest"]["dependency-metadata"] if m["name"] == "rhg-compute-tools"
    ]
    assert override
    assert not override[0].get("requires-dist")
    package = [p for p in LOCK["package"] if p["name"] == "rhg-compute-tools"]
    assert package
    assert not package[0].get("dependencies")


def test_lock_keeps_the_engine_conflicts():
    if len(ENGINES) < 2:
        pytest.skip("a single engine has nothing to conflict with")
    sets = [{(c["package"], c["group"]) for c in s} for s in LOCK.get("conflicts", [])]
    assert {("pyciam-hpc", e) for e in ENGINES} in sets
