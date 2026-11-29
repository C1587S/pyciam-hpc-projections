import re
import shutil
from collections.abc import Mapping

import pytest

from pyciam_hpc import config as cfg
from pyciam_hpc.config import ConfigError


@pytest.fixture
def config_dir(tmp_path):
    """A copy of config/ to break."""
    return shutil.copytree(cfg.CONFIG_DIR, tmp_path / "config")


def test_inequality_defaults():
    c = cfg.resolve("rcc", "inequality")
    assert [s.id for s in c.scenarios] == [
        "income-global.climate-global.weights-coastal_pop_2014",
        "income-global.climate-local.weights-coastal_pop_2014",
        "income-local.climate-local",
    ]
    assert c.slr.samples == 1000
    assert c.slr.tlim == ("tlim1.5", "tlim2.0", "tlim3.0", "tlim4.0", "tlim5.0")
    assert c.subset == cfg.Subset()
    # the value earlier runs read from params.json through pandas.read_json
    assert c.params["pcfixedfrac"] == 0.30000000000000004
    assert len(c.params) == 25


def test_layers_in_order():
    smoke = cfg.resolve("rcc", "inequality", subset="smoke")
    assert smoke.subset.segments == ("seg_00001", "seg_00002")
    assert smoke.slr.samples == 5
    assert smoke.slr.seed == 11222023
    over = cfg.resolve("rcc", "inequality", "smoke", ["slr.samples_per_workflow=3"])
    assert over.slr.samples == 3


@pytest.mark.parametrize(
    "override, key, expected",
    [
        ("chunks.seg=4", ("chunks", "seg"), 4),
        ('slr.tlim=["tlim2.0"]', ("slr", "tlim"), ("tlim2.0",)),
        ("site.roots.work=/tmp/w", ("site", "roots", "work"), "/tmp/w"),
        ("params.dr=0.03", ("params", "dr"), 0.03),
    ],
)
def test_overrides_are_read_as_toml(override, key, expected):
    value = cfg.resolve("rcc", "inequality", overrides=[override])
    for k in key:
        value = value[k] if isinstance(value, Mapping) else getattr(value, k)
    assert value == expected


@pytest.mark.parametrize("override", ["slr.samples=5", "params.d_r=0.03", "site.root.work=/x"])
def test_overrides_name_existing_keys(override):
    with pytest.raises(ConfigError, match="the config files set no"):
        cfg.resolve("rcc", "inequality", overrides=[override])


def test_override_types_are_checked():
    with pytest.raises(ConfigError, match=re.escape("slr.seed: expected an integer")):
        cfg.resolve("rcc", "inequality", overrides=["slr.seed=abc"])
    with pytest.raises(ConfigError, match=re.escape("slr.years: expected 2 values")):
        cfg.resolve("rcc", "inequality", overrides=["slr.years=[2020]"])


def test_unknown_key_in_a_file_fails(config_dir):
    path = config_dir / "projects" / "inequality.toml"
    path.write_text(path.read_text().replace("[chunks]\n", "[chunks]\nsegs = 2\n"))
    with pytest.raises(ConfigError, match="chunks: unknown keys segs"):
        cfg.resolve("rcc", "inequality", config_dir=config_dir)


def test_missing_key_fails(config_dir):
    path = config_dir / "projects" / "inequality.toml"
    path.write_text(path.read_text().replace("seed = 11222023\n", ""))
    with pytest.raises(ConfigError, match=re.escape("slr.seed: missing")):
        cfg.resolve("rcc", "inequality", config_dir=config_dir)


def test_unknown_layer_names_list_the_known_ones():
    with pytest.raises(ConfigError, match=re.escape("no sites/midway2.toml; known: local, rcc")):
        cfg.resolve("midway2", "inequality")
    with pytest.raises(ConfigError, match=re.escape("no subsets/tiny.toml; known: smoke")):
        cfg.resolve("rcc", "inequality", "tiny")


def test_engine_must_exist():
    with pytest.raises(ConfigError, match="engine 'regional-scc' has no file"):
        cfg.resolve("rcc", "inequality", overrides=["engine=regional-scc"])


def test_scenarios_by_name_or_id_once_each():
    c = cfg.resolve(
        "rcc", "inequality", scenarios=["glocal", "global_income_local_climate", "fulladapt"]
    )
    assert [s.id for s in c.scenarios] == [
        "income-global.climate-local.weights-coastal_pop_2014",
        "income-local.climate-local",
    ]


def test_unsupported_scenarios_are_refused():
    with pytest.raises(ConfigError, match="not a scenario name for inequality"):
        cfg.resolve("rcc", "inequality", scenarios=["globaladapt"])
    globaladapt = "income-global.climate-local.weights-national_pop_ssp2_iiasa_2010.refa-own"
    unsupported = "(weights=national_pop_ssp2_iiasa_2010, refa=own)"
    with pytest.raises(ConfigError, match=re.escape(f"do not support {globaladapt} {unsupported}")):
        cfg.resolve("rcc", "inequality", scenarios=[globaladapt])


def test_hash_ignores_site_and_scenarios():
    base = cfg.resolve("rcc", "inequality").hash
    assert cfg.resolve("local", "inequality").hash == base
    assert cfg.resolve("rcc", "inequality", scenarios=["fulladapt"]).hash == base
    assert cfg.resolve("rcc", "inequality", overrides=["site.roots.work=/tmp/w"]).hash == base


@pytest.mark.parametrize("override", ["params.dr=0.03", "slr.seed=1", "chunks.sample=50"])
def test_hash_follows_what_decides_the_stores(override):
    base = cfg.resolve("rcc", "inequality").hash
    assert cfg.resolve("rcc", "inequality", overrides=[override]).hash != base
    assert cfg.resolve("rcc", "inequality", "smoke").hash != base


def test_hash_is_stable():
    # changes only when a stage's inputs or settings change; update it then
    assert cfg.resolve("rcc", "inequality").hash[:12] == "fbe41d1605df"


def test_config_is_frozen():
    c = cfg.resolve("rcc", "inequality")
    with pytest.raises(AttributeError):
        c.engine = "other"
    with pytest.raises(TypeError):
        c.params["dr"] = 0.03
