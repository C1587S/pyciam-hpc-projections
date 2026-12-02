import contextlib
from itertools import product
from pathlib import Path

import pytest

from pyciam_hpc import registry
from pyciam_hpc.registry import Scenario, ScenarioError

NAMES = registry.load_names(Path(__file__).resolve().parents[1] / "config" / "scenarios.toml")


def every_scenario():
    """Every valid combination of axes."""
    out = []
    for values in product(*([None, *v] if a == "weights" else v for a, v in registry.AXES.items())):
        with contextlib.suppress(ScenarioError):
            out.append(Scenario(**dict(zip(registry.AXES, values, strict=True))))
    return out


def test_inequality_names_keep_their_weighting():
    inequality = NAMES["inequality"]
    assert inequality["fulladapt"] == Scenario("local", "local")
    assert inequality["glocal"] == Scenario("global", "local", "coastal_pop_2014")
    assert inequality["global"] == Scenario("global", "global", "coastal_pop_2014")
    assert inequality["global_income_local_climate"] == inequality["glocal"]
    assert inequality["global_income_global_climate"] == inequality["global"]


def test_regional_scc_names_keep_their_weighting():
    regional = NAMES["regional-scc"]
    assert regional["optimal"] == NAMES["inequality"]["fulladapt"]
    assert regional["globaladapt"] == Scenario(
        "global", "local", "national_pop_ssp2_iiasa_2010", refa="own"
    )
    assert regional["fixedadapt"] == Scenario("own_2000_2014", "local", method="rescale")


def test_names_are_scoped_per_project():
    with pytest.raises(ScenarioError, match="not a scenario name for inequality"):
        registry.parse("globaladapt", "inequality", NAMES)
    with pytest.raises(ScenarioError, match="not a scenario name for regional-scc"):
        registry.parse("glocal", "regional-scc", NAMES)


@pytest.mark.parametrize("project", ["inequality", "regional-scc"])
def test_any_scenario_by_id_in_any_project(project):
    for scenario in every_scenario():
        assert registry.parse(scenario.id, project, NAMES) == scenario


def test_ids_are_unique_and_round_trip():
    scenarios = every_scenario()
    assert len({s.id for s in scenarios}) == len(scenarios)
    for s in scenarios:
        assert registry.from_id(s.id) == s


def test_ids_leave_out_defaults():
    assert Scenario("local", "local").id == "income-local.climate-local"
    assert NAMES["regional-scc"]["globaladapt"].id == (
        "income-global.climate-local.weights-national_pop_ssp2_iiasa_2010.refa-own"
    )


@pytest.mark.parametrize(
    "axes, message",
    [
        ({"income": "local", "climate": "local", "weights": "coastal_pop_2014"}, "weights"),
        ({"income": "global", "climate": "local"}, "weights"),
        ({"income": "local", "climate": "local", "method": "rescale"}, "rescale"),
        ({"income": "local", "climate": "local", "refa": "own"}, "refa=own"),
        (
            {"income": "own_2000_2014", "climate": "local", "method": "rescale", "refa": "own"},
            "rescale",
        ),
        ({"income": "regional", "climate": "local"}, "income=regional"),
    ],
)
def test_invalid_combinations(axes, message):
    with pytest.raises(ScenarioError, match=message):
        Scenario(**axes)


@pytest.mark.parametrize(
    "text", ["income-local", "income-local.climate-local.income-global", "colour-red.income-local"]
)
def test_bad_ids(text):
    with pytest.raises(ScenarioError):
        registry.from_id(text)


def test_store_keys_share_what_is_the_same():
    fulladapt, glocal, global_ = (NAMES["inequality"][n] for n in ("fulladapt", "glocal", "global"))
    # the climate axis does not reach stage 2
    assert glocal.income_key == global_.income_key != fulladapt.income_key
    # one refA for all three, from local income
    assert {fulladapt.refa_key, glocal.refa_key, global_.refa_key} == {"income-local"}
    # a regenerated refA comes from the scenario's own store
    globaladapt = NAMES["regional-scc"]["globaladapt"]
    assert globaladapt.refa_key == globaladapt.income_key != "income-local"


def test_what_is_supported():
    for name in ("fulladapt", "glocal", "global"):
        assert NAMES["inequality"][name].unsupported() == []
    for name in ("optimal", "fixedadapt", "globaladapt"):
        assert NAMES["regional-scc"][name].unsupported() == []


def test_a_rescaled_scenario_starts_from_the_one_of_local_income():
    regional = NAMES["regional-scc"]
    assert regional["fixedadapt"].base == regional["optimal"]
    assert regional["fixedadapt"].refa_key == "income-local"
    for name in ("optimal", "globaladapt"):
        assert regional[name].base == regional[name]


def test_names_file_is_strict(tmp_path):
    path = tmp_path / "scenarios.toml"
    path.write_text('[inequality.a]\nincome = "local"\nclimate = "local"\nrho = "x"\n')
    with pytest.raises(ScenarioError, match="unknown keys rho"):
        registry.load_names(path)
    path.write_text(
        '[inequality.a]\nincome = "local"\nclimate = "local"\n'
        '[inequality.b]\naka = ["a"]\nincome = "local"\nclimate = "local"\n'
    )
    with pytest.raises(ScenarioError, match="defined twice"):
        registry.load_names(path)
