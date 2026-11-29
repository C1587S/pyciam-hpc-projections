"""Every path a run reads and writes, from its config and run id."""

import dataclasses
import getpass
import os
import re
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import MappingProxyType

from pyciam_hpc.config import ConfigError

STAGES = {1: "slr", 2: "inputs", 3: "refa", 4: "calc", 5: "optimize", 6: "aggregate"}

# the gadmid and coastal-gadmid views of each final store
FINAL_VIEWS = ("gadmid", "gadmid_coastal")

PLACEHOLDER = re.compile(r"\{(\w+)\}")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class Step:
    """One unit of a stage: the stores it reads and the stores it writes."""

    stage: int
    name: str
    reads: MappingProxyType
    writes: MappingProxyType


def fill(template, values, where):
    def sub(match):
        key = match.group(1)
        if key not in values:
            raise ConfigError(f"{where}: unknown placeholder {{{key}}} in {template}")
        return str(values[key])

    return PLACEHOLDER.sub(sub, template)


def _path(text, where):
    path = Path(os.path.normpath(os.path.expanduser(text)))
    if not path.is_absolute():
        raise ConfigError(f"{where} is not an absolute path: {text}")
    return path


def expand_roots(roots):
    """Absolute root paths; a root may name {user} and any other root."""
    templates = dataclasses.asdict(roots)
    known = {"user", *templates}
    for name, template in templates.items():
        unknown = set(PLACEHOLDER.findall(template)) - known
        if unknown:
            raise ConfigError(f"site.roots.{name}: unknown placeholder {{{unknown.pop()}}}")
    values = {"user": getpass.getuser()}
    pending = dict(templates)
    while pending:
        ready = {
            name: template
            for name, template in pending.items()
            if set(PLACEHOLDER.findall(template)) <= values.keys()
        }
        if not ready:
            raise ConfigError(f"site.roots: {', '.join(sorted(pending))} refer to each other")
        for name, template in ready.items():
            values[name] = fill(template, values, f"site.roots.{name}")
            del pending[name]
    return {name: _path(values[name], f"site.roots.{name}") for name in templates}


class RunPaths:
    """Where one run keeps its stores, each named by what decides its contents so
    that scenarios share what they can."""

    def __init__(self, config, run_id):
        if not RUN_ID.fullmatch(run_id):
            raise ConfigError(f"run id {run_id!r}: letters, digits, '.', '_' and '-' only")
        self.config = config
        self.roots = expand_roots(config.site.roots)
        values = {name: str(path) for name, path in self.roots.items()}
        self.read_only = tuple(
            _path(fill(t, values, "site.read_only"), "site.read_only")
            for t in config.site.read_only
        )
        self.run = self.roots["work"] / config.project / run_id
        self.outputs = self.roots["outputs"] / config.project / run_id
        self.check_writable(self.run)
        self.check_writable(self.outputs)

    def check_writable(self, path):
        """Refuse a write outside the work and outputs roots or under a read-only path."""
        path = _path(str(path), "a write")
        if not any(path.is_relative_to(self.roots[r]) for r in ("work", "outputs")):
            raise ConfigError(f"{path} is outside the work and outputs roots")
        for read_only in self.read_only:
            if path.is_relative_to(read_only):
                raise ConfigError(f"{path} is under {read_only}, which is read-only")
        return path

    def input(self, name, **fields):
        template = self.config.inputs.get(name)
        if template is None:
            raise ConfigError(f"inputs.{name} is not set")
        values = {**{k: str(v) for k, v in self.roots.items()}, **fields}
        return _path(fill(template, values, f"inputs.{name}"), f"inputs.{name}")

    @property
    def config_file(self):
        return self.run / "config.json"

    @property
    def logs(self):
        return self.run / "logs"

    @property
    def state(self):
        return self.run / "state"

    @property
    def tmp(self):
        return self.run / "tmp"

    @property
    def stores(self):
        return self.run / "stores"

    def slr(self, climate):
        """Stage 1: local climate is the base store; global climate is derived from it."""
        return self.stores / "slr" / f"climate-{climate}.zarr"

    def ir_store(self, scenario):
        return self._ir_store(scenario.income_key)

    def seg_store(self, scenario):
        return self._seg_store(scenario.refa_key)

    def refa(self, scenario):
        return self._refa(scenario.refa_key)

    def costs_by_case(self, scenario):
        return self.stores / "runs" / scenario.id / "costs-by-case.zarr"

    def costs_filtered(self, scenario):
        return self.stores / "runs" / scenario.id / "costs-filtered.zarr"

    def final(self, scenario, view=None):
        if view is not None and view not in FINAL_VIEWS:
            raise ValueError(f"view {view!r} is not one of {', '.join(FINAL_VIEWS)}")
        return self.outputs / (f"{scenario.id}_{view}.zarr" if view else f"{scenario.id}.zarr")

    def _ir_store(self, key):
        return self.stores / "sliiders" / f"{key}.zarr"

    def _seg_store(self, key):
        return self.stores / "sliiders-seg" / f"{key}.zarr"

    def _refa(self, key):
        return self.stores / "refa" / f"{key}.zarr"

    def plan(self):
        """The steps of stages 1 to 6 for the config's scenarios, in order."""
        scenarios = self.config.scenarios
        steps = {}

        def add(stage, name, reads, writes):
            for path in writes.values():
                self.check_writable(path)
            steps.setdefault(
                name, Step(stage, name, MappingProxyType(reads), MappingProxyType(writes))
            )

        slr = self.config.slr
        raw = {}
        for workflow, tlim in product(slr.workflows, slr.tlim):
            for name in ("ar6_local", "ar6_global"):
                raw[f"{name}/{workflow}/{tlim}"] = self.input(name, workflow=workflow, tlim=tlim)
        raw["ar6_vlm"] = self.input("ar6_vlm")
        add(1, "slr", raw, {"slr": self.slr("local")})
        if any(s.climate == "global" for s in scenarios):
            add(1, "slr:climate-global", {"slr": self.slr("local")}, {"slr": self.slr("global")})

        # the income stores the scenarios read, plus the ones their refA collapses
        # from (local income when shared)
        for key in sorted({s.income_key for s in scenarios} | {s.refa_key for s in scenarios}):
            add(
                2,
                f"sliiders:{key}",
                {"sliiders_ir": self.input("sliiders_ir")},
                {"ir": self._ir_store(key)},
            )
        for key in sorted({s.refa_key for s in scenarios}):
            add(
                2, f"sliiders-seg:{key}", {"ir": self._ir_store(key)}, {"seg": self._seg_store(key)}
            )
        for key in sorted({s.refa_key for s in scenarios}):
            # refA is optimised under no climate change, the same in both SLR stores
            reads = {
                "seg": self._seg_store(key),
                "slr": self.slr("local"),
                "surge_lookup": self.input("surge_lookup_seg"),
            }
            add(3, f"refa:{key}", reads, {"refa": self._refa(key)})

        for s in scenarios:
            reads = {
                "ir": self.ir_store(s),
                "slr": self.slr(s.climate),
                "refa": self.refa(s),
                "surge_lookup": self.input("surge_lookup_seg_ir"),
            }
            add(4, f"calc:{s.id}", reads, {"costs": self.costs_by_case(s)})
        for s in scenarios:
            add(
                5,
                f"optimize:{s.id}",
                {"costs": self.costs_by_case(s), "ir": self.ir_store(s)},
                {"costs": self.costs_by_case(s)},
            )
        for s in scenarios:
            reads = {
                "costs": self.costs_by_case(s),
                "ir": self.ir_store(s),
                "coastal_gadmids": self.input("coastal_gadmids"),
            }
            writes = {"filtered": self.costs_filtered(s), "final": self.final(s)}
            writes |= {view: self.final(s, view) for view in FINAL_VIEWS}
            add(6, f"aggregate:{s.id}", reads, writes)
        return list(steps.values())
