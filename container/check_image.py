"""Check, inside an image, that it can run the stages of one pyCIAM engine."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import platform
import re
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUILD_INFO = Path("/opt/pyciam-hpc/build-info.json")

# xarray imports these only inside the computations that use them (ffill and
# bfill, groupby), so importing pyCIAM proves nothing about them.
LAZY_IMPORTS = ("bottleneck", "flox")


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def resolve(dotted):
    module, _, attr = dotted.rpartition(".")
    return getattr(importlib.import_module(module), attr)


def locked(lock, engine):
    """Versions per package in the lock, and the pyCIAM commit the engine pins."""
    versions = {}
    pyciam_sources = []
    group = []
    for pkg in lock["package"]:
        name = normalize(pkg["name"])
        versions.setdefault(name, set()).add(pkg["version"])
        if name == "python-ciam" and "git" in pkg.get("source", {}):
            pyciam_sources.append(pkg["source"]["git"])
        if name == "pyciam-hpc":
            group = pkg.get("dev-dependencies", {}).get(engine, [])
    # The group entry names its source only when several pyCIAMs are locked;
    # with one, the package entry is the only place it appears.
    pins = [d["source"]["git"] for d in group if "source" in d and "git" in d["source"]]
    if not pins and len(pyciam_sources) == 1:
        pins = pyciam_sources
    return versions, pins[0].rpartition("#")[2] if pins else None


def sources_digest(package_dir):
    """sha256 of the .py files' paths and contents, to compare two images' pyCIAM."""
    h = hashlib.sha256()
    files = sorted(package_dir.rglob("*.py"))
    for f in files:
        h.update(f.relative_to(package_dir).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest(), len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    args = parser.parse_args()
    engine = tomllib.loads((REPO / "config" / "engines" / f"{args.engine}.toml").read_text())
    lock_versions, lock_commit = locked(tomllib.loads((REPO / "uv.lock").read_text()), args.engine)
    failures = []

    print(f"python {sys.version.split()[0]} at {sys.executable}")
    print(f"platform {platform.platform()}")
    if BUILD_INFO.exists():
        print("build record:")
        for k, v in json.loads(BUILD_INFO.read_text()).items():
            print(f"  {k}: {v}")
    else:
        print(f"build record: none ({BUILD_INFO} is absent)")

    print("distributions (* differs from uv.lock, + not in uv.lock):")
    differ = []
    for d in sorted(importlib.metadata.distributions(), key=lambda d: normalize(d.name or "")):
        name = normalize(d.name or "?")
        mark = " "
        if name not in lock_versions:
            mark = "+"
        elif d.version not in lock_versions[name]:
            mark = "*"
            differ.append(f"{name} {d.version} (lock {', '.join(sorted(lock_versions[name]))})")
        print(f" {mark} {name}=={d.version}")
    failures += [f"version differs from uv.lock: {x}" for x in differ]

    try:
        dist = importlib.metadata.distribution("python-ciam")
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        commit = direct.get("vcs_info", {}).get("commit_id")
        print(f"pyCIAM {dist.version} from {direct.get('url', 'unknown')}, commit {commit}")
        print(f"uv.lock pins {args.engine} to {lock_commit}")
        if commit != lock_commit:
            failures.append(f"pyCIAM commit {commit}, uv.lock pins {lock_commit}")
    except importlib.metadata.PackageNotFoundError:
        failures.append("python-ciam is not installed")

    try:
        import pyCIAM

        digest, n = sources_digest(Path(pyCIAM.__file__).parent)
        print(f"pyCIAM sources: {n} .py files, digest {digest}")
    except Exception as e:
        failures.append(f"import pyCIAM: {e!r}")

    # the numpy and scipy wheels each bundle their own BLAS
    try:
        import numpy  # noqa: F401
        import scipy.linalg  # noqa: F401
        from threadpoolctl import threadpool_info

        libs = threadpool_info()
        for lib in libs:
            print(
                f"threadpool: {lib['internal_api']} {lib.get('version')} "
                f"{lib.get('threading_layer', '')} {lib.get('architecture', '')} {lib['filepath']}"
            )
        if not libs:
            print("threadpool: none detected (macOS wheels use Accelerate, which it cannot see)")
    except Exception as e:
        print(f"threadpool: unavailable ({e!r})")

    checks = [(resolve, name) for name in engine["requires"]]
    checks += [(importlib.import_module, name) for name in LAZY_IMPORTS]
    for load, name in checks:
        try:
            load(name)
        except Exception as e:
            failures.append(f"{name}: {e!r}")
    print(f"checked {len(engine['requires'])} engine entries and {len(LAZY_IMPORTS)} lazy imports")

    for f in failures:
        print(f"FAIL {f}")
    print("image check " + ("failed" if failures else "passed"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
