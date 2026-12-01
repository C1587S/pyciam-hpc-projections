"""Stage 1 on a small store of samples laid out as the real one: sites in chunks of
three, one chunk file per scenario with every workflow in it."""

import numpy as np
import pytest
import xarray as xr
from conftest import OVERRIDES, SEGS

from pyciam_hpc import config as cfg
from pyciam_hpc import stages
from pyciam_hpc.paths import RunPaths
from pyciam_hpc.stages import slr

WORKFLOWS, SSPS = ["wf_1", "wf_2", "wf_3"], ["ssp1", "ssp2"]
# wf_2 has ssp2 from ssp1 and wf_3 has ssp1 from ssp2: those pairs are left out
SOURCE = [["ssp1", "ssp2"], ["ssp1", "ssp1"], ["ssp2", "ssp2"]]
KEPT = ["ssp1_wf_1", "ssp2_wf_1", "ssp1_wf_2", "ssp2_wf_3"]
LONS, LATS = [1.0, 1.25, 1.5, 1.75, 2.0], [1.0, 1.5, 2.0]
DECADES = [2020, 2030, 2040]


def samples(rng):
    lat, lon = (a.ravel() for a in np.meshgrid(LATS, LONS, indexing="ij"))
    shape = (len(lat), 4, len(DECADES), len(SSPS), len(WORKFLOWS))
    return xr.Dataset(
        {
            "sea_level_change": (
                ("location", "sample", "year", "scenario", "workflow"),
                # a quarter of the values are not whole, and half are negative
                (rng.integers(-1200, 1200, shape) / 4).astype("float32"),
                {"units": "mm"},
            ),
            "correlation_source": (("workflow", "scenario"), np.array(SOURCE)),
        },
        coords={
            "location": [f"{x}_{y}" for x, y in zip(lon, lat, strict=True)],
            "lon": ("location", lon),
            "lat": ("location", lat),
            "sample": np.arange(4, dtype="int16"),
            "year": np.array(DECADES, dtype="int16"),
            "scenario": SSPS,
            "workflow": WORKFLOWS,
        },
    )


@pytest.fixture
def regional(run, monkeypatch):
    """Run paths of the regional-scc project over the fixture's stores, with a store of
    samples, and tasks of two chunks of two sites."""
    monkeypatch.setattr(slr, "SITE_CHUNK", 2)
    monkeypatch.setattr(slr, "TASK_SITES", 4)

    def make(**kwargs):
        config = cfg.resolve("test", "regional-scc", overrides=OVERRIDES, **kwargs)
        return RunPaths(config, "r1")

    paths = make()
    raw = samples(np.random.default_rng(1))
    chunks = {"sea_level_change": {"chunks": (3, 4, len(DECADES), 1, len(WORKFLOWS))}}
    raw.to_zarr(paths.input("slr_samples"), zarr_format=2, encoding=chunks)
    return make


def nearest(paths, segments=None):
    """The position in the store of samples of the site nearest to each seg_ir."""
    econ = xr.open_zarr(paths.input("sliiders_ir"), chunks=None)
    raw = xr.open_zarr(paths.input("slr_samples"), chunks=None)
    lon, lat = np.deg2rad(raw.lon.values), np.deg2rad(raw.lat.values)
    found = []
    for seg, x, y in zip(SEGS, econ.seg_lon.values, econ.seg_lat.values, strict=True):
        x, y = np.deg2rad(x), np.deg2rad(y)
        haversine = (
            np.sin((lat - y) / 2) ** 2 + np.cos(y) * np.cos(lat) * np.sin((lon - x) / 2) ** 2
        )
        if segments is None or seg in segments:
            found.append(int(np.argmin(haversine)))
    return np.unique(found)


def build(paths):
    step = stages.load(paths.config, paths, paths.step("slr"))
    step.prepare()
    stages.run_tasks(step, step.unfinished(), log=lambda line: None)
    return step


def test_the_plan_reads_the_store_of_samples():
    step = RunPaths(cfg.resolve("rcc", "regional-scc"), "r1").step("slr")
    assert not step.existing
    assert set(step.reads) == {"samples", "sliiders_ir"}
    assert step.reads["samples"].name == "all-workflows-all-ssps-v0.1.zarr"


def test_stage_1_keeps_the_site_nearest_to_each_segment(regional):
    paths = regional()
    positions = nearest(paths)
    assert 2 < len(positions) <= len(SEGS)
    step = build(paths)
    assert not step.unfinished() and len(step.grid()) == -(-len(positions) // 4)
    raw = xr.open_zarr(paths.input("slr_samples"), chunks=None)
    out = xr.open_zarr(paths.slr("local"), chunks=None)
    # in the order of the store of samples, with what pyCIAM needs to find them again
    assert list(out.site_id.values) == list(raw.location.values[positions])
    np.testing.assert_array_equal(out.lon.values, raw.lon.values[positions])
    np.testing.assert_array_equal(out.lat.values, raw.lat.values[positions])
    assert list(out.scenario.values) == KEPT
    sea = out.lsl_msl05
    assert sea.dims == ("site_id", "sample", "year", "scenario")
    assert sea.dtype == "int16" and sea.attrs["units"] == "mm"
    assert sea.encoding["chunks"][0] == 2
    assert (paths.slr("local") / ".zgroup").is_file()
    for name in KEPT:
        ssp, workflow = name.split("_", 1)
        source = raw.sea_level_change.sel(scenario=ssp, workflow=workflow).isel(location=positions)
        # towards zero: -1.75 is stored as -1
        np.testing.assert_array_equal(sea.sel(scenario=name).values, np.trunc(source.values))
    assert (raw.sea_level_change.values != np.trunc(raw.sea_level_change.values)).any()


def test_a_subset_keeps_the_sites_of_its_segments(regional):
    paths = regional(subset="pair")
    out = xr.open_zarr(build(paths).store, chunks=None)
    raw = xr.open_zarr(paths.input("slr_samples"), chunks=None)
    positions = nearest(paths, paths.config.subset.segments)
    assert list(out.site_id.values) == list(raw.location.values[positions])
    # every sample: the subset's count is of the samples pyCIAM runs
    assert out.sizes["sample"] == raw.sizes["sample"]


def test_a_task_names_the_chunk_files_of_its_sites(regional):
    paths = regional()
    step = stages.load(paths.config, paths, paths.step("slr"))
    task = step.grid().task((0,))
    blocks = sorted({int(p) // 3 for p in nearest(paths)[:4]})
    names = [f"{b}.0.0.{s}.0" for b in blocks for s in range(len(SSPS))]
    assert [f.name for f in step.chunk_files(task)] == names
    assert all(f.is_file() for f in step.chunk_files(task))


def test_a_site_whose_chunk_file_is_absent_is_refused(regional, capsys):
    paths = regional()
    step = stages.load(paths.config, paths, paths.step("slr"))
    step.prepare()
    step.chunk_files(step.grid().task((0,)))[0].unlink()
    with pytest.raises(stages.StepError, match="1 of"):
        stages.run_tasks(step, step.unfinished(), log=lambda line: None)
    assert "the sample store lacks 1 chunk files of these sites" in capsys.readouterr().err
    # the other tasks ran, and the refused one wrote nothing
    assert [t.index for t in step.unfinished()] == [(0,)]


def test_nulls_are_refused_only_where_they_are_kept(regional, capsys):
    paths = regional()
    raw = xr.open_zarr(paths.input("slr_samples"), chunks=None).load()
    site = int(nearest(paths)[0])
    # ssp2 of wf_2 is left out, so a null there is never read into the store
    raw.sea_level_change[{"location": site, "scenario": 1, "workflow": 1}] = np.nan
    chunks = {"sea_level_change": {"chunks": (3, 4, len(DECADES), 1, len(WORKFLOWS))}}
    raw.to_zarr(paths.input("slr_samples"), zarr_format=2, mode="w", encoding=chunks)
    assert not build(paths).unfinished()

    raw.sea_level_change[{"location": site, "scenario": 0, "workflow": 1}] = np.nan
    raw.to_zarr(paths.input("slr_samples"), zarr_format=2, mode="w", encoding=chunks)
    step = stages.load(paths.config, paths, paths.step("slr"))
    step.prepare(overwrite=True)
    with pytest.raises(stages.StepError):
        stages.run_tasks(step, step.unfinished(), log=lambda line: None)
    assert "nulls in the sample store" in capsys.readouterr().err


def test_stage_1_runs_with_its_engine_only(run):
    paths = run()
    samples_step = RunPaths(cfg.resolve("test", "regional-scc"), "r1").step("slr")
    with pytest.raises(cfg.ConfigError, match="do not produce it with the inequality engine"):
        stages.load(paths.config, paths, samples_step)
    regional = RunPaths(cfg.resolve("test", "regional-scc"), "r1")
    with pytest.raises(cfg.ConfigError, match="do not produce it with the regional-scc engine"):
        stages.load(regional.config, regional, regional.step("sliiders:income-local"))
