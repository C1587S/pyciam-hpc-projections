import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_image", Path(__file__).resolve().parents[1] / "container" / "check_image.py"
)
check_image = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_image)

GITLAB = "ssh://git@gitlab.com/x/pyciam.git?rev=aaa#" + "a" * 40
GITHUB = "https://github.com/x/pyCIAM?rev=bbb#" + "b" * 40


def project(groups):
    return {"name": "pyciam-hpc", "version": "0.1.0", "dev-dependencies": groups}


def test_pin_with_one_engine():
    # uv names the source only on the package entry when it is unambiguous
    lock = {
        "package": [
            project({"inequality": [{"name": "python-ciam"}]}),
            {"name": "python-ciam", "version": "0.1.dev63", "source": {"git": GITLAB}},
        ]
    }
    versions, commit = check_image.locked(lock, "inequality")
    assert commit == "a" * 40
    assert versions["python-ciam"] == {"0.1.dev63"}


def test_pin_with_two_engines():
    lock = {
        "package": [
            project(
                {
                    "inequality": [{"name": "python-ciam", "source": {"git": GITLAB}}],
                    "regional-scc": [{"name": "python-ciam", "source": {"git": GITHUB}}],
                }
            ),
            {"name": "python-ciam", "version": "0.1.dev63", "source": {"git": GITLAB}},
            {"name": "python-ciam", "version": "1.5.0", "source": {"git": GITHUB}},
        ]
    }
    assert check_image.locked(lock, "regional-scc")[1] == "b" * 40
    assert check_image.locked(lock, "inequality")[1] == "a" * 40


def test_names_are_normalized():
    assert check_image.normalize("python_CIAM") == "python-ciam"
