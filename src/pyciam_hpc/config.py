"""Run configuration: layered TOML files resolved into one frozen config.

Unknown keys fail and overrides must name a key the files set, so a typo is an error.
"""

import collections.abc
import copy
import dataclasses
import hashlib
import json
import tomllib
import typing
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pyciam_hpc import registry

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"

SLR_SOURCES = ("ar6_tlim",)


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Roots:
    cil: str
    project: str
    inputs: str
    outputs: str
    work: str


@dataclass(frozen=True)
class Site:
    name: str
    read_only: tuple[str, ...]
    roots: Roots


@dataclass(frozen=True)
class Grid:
    seg_var: str
    agg_var: str
    mc_dim: str


@dataclass(frozen=True)
class SLR:
    source: str
    tlim: tuple[str, ...]
    workflows: tuple[str, ...]
    samples_per_workflow: int
    draws: int
    seed: int
    years: tuple[int, int]

    @property
    def samples(self):
        return self.samples_per_workflow * len(self.workflows)


@dataclass(frozen=True)
class Chunks:
    seg: int
    sample: int
    refa_seg: int
    optimize_sample: int


@dataclass(frozen=True)
class Output:
    years: tuple[int, ...]
    ssps: tuple[str, ...]
    cases: tuple[str, ...]
    iam_names: typing.Mapping[str, str]


@dataclass(frozen=True)
class Subset:
    name: str = "full"
    segments: tuple[str, ...] = ()


@dataclass(frozen=True)
class Config:
    site: Site
    project: str
    engine: str
    scenarios: tuple[registry.Scenario, ...]
    grid: Grid
    slr: SLR
    chunks: Chunks
    output: Output
    inputs: typing.Mapping[str, str]
    params: typing.Mapping[str, Any]
    subset: Subset = Subset()

    def to_dict(self):
        return _plain(self)

    @property
    def hash(self):
        """sha256 of what decides the stores' contents.

        Not the site, which only says where they are, nor the scenarios, whose
        stores are named by scenario.
        """
        payload = {k: v for k, v in self.to_dict().items() if k not in ("site", "scenarios")}
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()


def resolve(site, project, subset=None, overrides=(), scenarios=None, config_dir=CONFIG_DIR):
    """The config of a run, from layer names under config_dir."""
    config_dir = Path(config_dir)
    merged = {"site": _read(config_dir / "sites", site)}
    _merge(merged, _read(config_dir / "projects", project))
    if subset:
        _merge(merged, _read(config_dir / "subsets", subset))
    for text in overrides:
        _override(merged, text)
    if scenarios is not None:
        merged["scenarios"] = list(scenarios)

    if merged.get("project") != project:
        raise ConfigError(f"projects/{project}.toml sets project = {merged.get('project')!r}")
    if not (config_dir / "engines" / f"{merged.get('engine')}.toml").is_file():
        raise ConfigError(
            f"engine {merged.get('engine')!r} has no file in {config_dir / 'engines'}"
        )
    merged["scenarios"] = _scenarios(merged.get("scenarios"), project, config_dir)

    config = _build(Config, merged, "")
    if config.slr.source not in SLR_SOURCES:
        raise ConfigError(
            f"slr.source = {config.slr.source!r} is not one of {', '.join(SLR_SOURCES)}"
        )
    if config.slr.years[0] > config.slr.years[1]:
        raise ConfigError(f"slr.years runs backwards: {list(config.slr.years)}")
    return config


def _scenarios(texts, project, config_dir):
    if not isinstance(texts, list) or not texts:
        raise ConfigError("scenarios: expected a non-empty list of names or ids")
    names = registry.load_names(config_dir / "scenarios.toml")
    unique = {}
    for text in texts:
        if not isinstance(text, str):
            raise ConfigError(f"scenarios: {text!r} is not a name or id")
        try:
            scenario = registry.parse(text, project, names)
        except registry.ScenarioError as e:
            raise ConfigError(f"scenarios: {e}") from None
        unsupported = scenario.unsupported()
        if unsupported:
            raise ConfigError(
                f"scenarios: the stages do not support {text} ({', '.join(unsupported)})"
            )
        unique[scenario.id] = scenario
    return [unique[k] for k in sorted(unique)]


def _read(directory, name):
    path = directory / f"{name}.toml"
    if not path.is_file():
        known = sorted(p.stem for p in directory.glob("*.toml"))
        raise ConfigError(f"no {directory.name}/{name}.toml; known: {', '.join(known) or 'none'}")
    try:
        return tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None


def _merge(base, layer):
    for key, value in layer.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def _override(merged, text):
    """Apply one KEY=VALUE override; VALUE is read as TOML, else as a string."""
    dotted, sep, raw = text.partition("=")
    if not sep:
        raise ConfigError(f"override {text!r} is not KEY=VALUE")
    keys = dotted.strip().split(".")
    table = merged
    for i, key in enumerate(keys):
        if not isinstance(table, dict) or key not in table:
            raise ConfigError(
                f"override {dotted}: the config files set no {'.'.join(keys[: i + 1])}"
            )
        if i < len(keys) - 1:
            table = table[key]
    try:
        value = tomllib.loads(f"v = {raw.strip()}")["v"]
    except tomllib.TOMLDecodeError:
        value = raw.strip()
    table[keys[-1]] = value


def _build(cls, data, where):
    if not isinstance(data, dict):
        raise ConfigError(f"{where or 'config'}: expected a table")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ConfigError(f"{where or 'config'}: unknown keys {', '.join(unknown)}")
    hints = typing.get_type_hints(cls)
    values = {}
    for f in dataclasses.fields(cls):
        key = f"{where}.{f.name}" if where else f.name
        if f.name in data:
            values[f.name] = _convert(hints[f.name], data[f.name], key)
        elif f.default is dataclasses.MISSING:
            raise ConfigError(f"{key}: missing")
    return cls(**values)


def _convert(tp, value, where):
    if dataclasses.is_dataclass(tp):
        if isinstance(value, tp):
            return value
        return _build(tp, value, where)
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin is tuple:
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list")
        if len(args) == 2 and args[1] is Ellipsis:
            args = (args[0],) * len(value)
        elif len(value) != len(args):
            raise ConfigError(f"{where}: expected {len(args)} values, got {len(value)}")
        return tuple(
            _convert(t, v, f"{where}[{i}]")
            for i, (t, v) in enumerate(zip(args, value, strict=True))
        )
    if origin is collections.abc.Mapping:
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a table")
        return MappingProxyType({k: _convert(args[1], v, f"{where}.{k}") for k, v in value.items()})
    if tp is Any:
        return value
    if tp is int and (not isinstance(value, int) or isinstance(value, bool)):
        raise ConfigError(f"{where}: expected an integer, got {value!r}")
    if tp is str and not isinstance(value, str):
        raise ConfigError(f"{where}: expected a string, got {value!r}")
    return value


def _plain(obj):
    """JSON-ready copy: dataclasses and mappings as dicts, tuples as lists."""
    if isinstance(obj, registry.Scenario):
        return obj.id
    if dataclasses.is_dataclass(obj):
        return {f.name: _plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, collections.abc.Mapping):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, tuple | list):
        return [_plain(v) for v in obj]
    return obj
