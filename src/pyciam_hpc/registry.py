"""Scenarios as combinations of axes, and the names earlier runs gave them."""

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

AXES = {
    "income": ("local", "own_2000_2014", "global"),
    "climate": ("local", "global"),
    "weights": ("coastal_pop_2014", "national_pop_ssp2_iiasa_2010"),
    "refa": ("shared", "own"),
    "method": ("full", "rescale"),
}

# What the stages support. The registry takes every combination; a run refuses
# the rest before anything starts.
SUPPORTED = {
    "income": {"local", "own_2000_2014", "global"},
    "climate": {"local", "global"},
    "weights": {None, "coastal_pop_2014", "national_pop_ssp2_iiasa_2010"},
    "refa": {"shared", "own"},
    "method": {"full", "rescale"},
}


class ScenarioError(ValueError):
    pass


@dataclass(frozen=True)
class Scenario:
    income: str
    climate: str
    weights: str | None = None
    refa: str = "shared"
    method: str = "full"

    def __post_init__(self):
        for axis, values in AXES.items():
            value = getattr(self, axis)
            if value is not None and value not in values:
                raise ScenarioError(f"{axis}={value} is not one of {', '.join(values)}")
        if (self.income == "global") != (self.weights is not None):
            raise ScenarioError("weights is set exactly when income=global")
        if self.method == "rescale" and self.income != "own_2000_2014":
            raise ScenarioError("method=rescale approximates income=own_2000_2014 only")
        if self.refa == "own" and self.income == "local":
            raise ScenarioError("refa=own is refa=shared when income=local")
        if self.refa == "own" and self.method == "rescale":
            raise ScenarioError("method=rescale keeps the shared refA")

    @property
    def id(self):
        """Every axis that is set and not at its default, in a fixed order."""
        parts = [f"income-{self.income}", f"climate-{self.climate}"]
        if self.weights:
            parts.append(f"weights-{self.weights}")
        if self.refa != "shared":
            parts.append(f"refa-{self.refa}")
        if self.method != "full":
            parts.append(f"method-{self.method}")
        return ".".join(parts)

    @property
    def income_key(self):
        """Names the stage 2 store: it depends on income and weights only."""
        key = f"income-{self.income}"
        return f"{key}.weights-{self.weights}" if self.weights else key

    @property
    def base(self):
        """The scenario whose costs by case this one starts from: itself, or with
        method=rescale the one of local income, whose storm costs it rescales."""
        if self.method == "rescale":
            return Scenario(income="local", climate=self.climate)
        return self

    @property
    def refa_key(self):
        """Names the seg store and refA. A shared refA comes from local income."""
        return self.income_key if self.refa == "own" else "income-local"

    def unsupported(self):
        return [
            f"{axis}={getattr(self, axis)}"
            for axis in AXES
            if getattr(self, axis) not in SUPPORTED[axis]
        ]


def from_id(text):
    """The scenario an id names; the inverse of Scenario.id."""
    axes = {}
    for part in text.split("."):
        axis, sep, value = part.partition("-")
        if not sep or axis not in AXES:
            raise ScenarioError(f"{text}: {part!r} is not axis-value, axes are {', '.join(AXES)}")
        if axis in axes:
            raise ScenarioError(f"{text}: {axis} given twice")
        axes[axis] = value
    missing = [a for a in ("income", "climate") if a not in axes]
    if missing:
        raise ScenarioError(f"{text}: missing {', '.join(missing)}")
    return Scenario(**axes)


def income_of(key):
    """(income, weights) from an income key; the inverse of Scenario.income_key."""
    scenario = from_id(f"{key}.climate-local")
    if scenario.income_key != key:
        raise ScenarioError(f"{key} is not an income key")
    return scenario.income, scenario.weights


def load_names(path):
    """{project: {name: Scenario}} from a names file such as config/scenarios.toml."""
    names = {}
    axes = {f.name for f in fields(Scenario)}
    for project, table in tomllib.loads(Path(path).read_text()).items():
        names[project] = {}
        for name, spec in table.items():
            spec = dict(spec)
            aka = spec.pop("aka", [])
            unknown = sorted(set(spec) - axes)
            if unknown:
                raise ScenarioError(f"{project}.{name}: unknown keys {', '.join(unknown)}")
            scenario = Scenario(**spec)
            for n in [name, *aka]:
                if n in names[project]:
                    raise ScenarioError(f"{project}.{n} is defined twice")
                names[project][n] = scenario
    return names


def parse(text, project, names):
    """A scenario from one of the project's names or from an id."""
    known = names.get(project, {})
    if text in known:
        return known[text]
    if "-" in text:
        return from_id(text)
    raise ScenarioError(
        f"{text} is not a scenario name for {project} ({', '.join(known) or 'none'}) "
        "nor an id such as income-local.climate-local"
    )
