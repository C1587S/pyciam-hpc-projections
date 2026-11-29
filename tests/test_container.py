import re
from pathlib import Path

DEF = (Path(__file__).resolve().parents[1] / "container" / "pyciam.def").read_text()


def test_base_is_pinned_by_digest():
    # build.sh reads both lines into the build record
    assert re.search(r"^From: \S+@sha256:[0-9a-f]{64}$", DEF, re.MULTILINE)
    assert re.search(r"^# base: \S+:\S+$", DEF, re.MULTILINE)


def test_image_python_matches_the_laptop():
    # the laptop environment and the image should run the same interpreter
    tag = re.search(r"^# base: python:(\d+\.\d+\.\d+)-", DEF, re.MULTILINE)
    pinned = (Path(__file__).resolve().parents[1] / ".python-version").read_text().strip()
    assert tag
    assert tag.group(1) == pinned


def test_environment_is_installed_only_by_install_env():
    assert "install-env.sh" in DEF
    assert "uv sync" not in DEF
