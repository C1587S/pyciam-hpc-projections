"""The stages of the regional-scc engine, with pyCIAM's model calls replaced by arithmetic
that takes the arguments pyCIAM 1.5.0 does."""

import numpy as np
import pytest
import xarray as xr
from conftest import SEGS

from pyciam_hpc import stages
from pyciam_hpc.paths import Step

UNIQUE_SEGS = sorted(set(SEGS))


def refa_height(seg):
    return int(seg[-1]) / 4


def get_refa(segs, econ_input_path, slr_input_path, params, **kwargs):
    """pyCIAM.run.get_refA of 1.5.0: a dataset by segment, nothing written."""
    assert kwargs["quantile"] == 0.5 and kwargs["eps"] == 1 and kwargs["mc_dim"] == "sample"
    assert kwargs["storage_options"] is None and "output_path" not in kwargs
    assert set(segs) <= set(xr.open_zarr(econ_input_path, chunks=None).seg.values)
    assert params["refA_scenario_selectors"] == {"ssp": "SSP2", "iam": "IIASA"}
    for path in (slr_input_path, kwargs["surge_input_path"]):
        xr.open_zarr(path, chunks=None)
    heights = np.array([refa_height(seg) for seg in segs])
    if kwargs.get("nulls"):
        heights[0] = np.nan
    return xr.Dataset(
        {"refA": ("seg", heights), "case": ("seg", np.arange(len(segs), dtype="uint8"))},
        coords={"seg": np.array(segs, dtype=object)},
    )


@pytest.fixture
def engine(monkeypatch):
    """pyCIAM's functions as the regional-scc stages call them, with arithmetic in place
    of the model. They are looked up when a task runs, so either engine's package takes
    the patch."""
    import pyCIAM.run

    monkeypatch.setattr(pyCIAM.run, "get_refA", get_refa)


@pytest.fixture
def staged(regional):
    """Regional run paths with the stores stage 3 reads: segments, and sea level."""

    def make(*args, **kwargs):
        paths = regional(*args, **kwargs)
        for scenario in paths.config.scenarios:
            seg = xr.Dataset(coords={"seg": np.array(UNIQUE_SEGS, dtype=object)})
            if not paths.seg_store(scenario).exists():
                seg.to_zarr(paths.seg_store(scenario), zarr_format=2)
        if not paths.slr("local").exists():
            xr.Dataset({"lsl_msl05": ("site_id", [0])}).to_zarr(paths.slr("local"), zarr_format=2)
        return paths

    return make


def step(paths, kind):
    (name,) = [s.name for s in paths.plan() if s.kind == kind and not s.existing]
    return stages.load(paths.config, paths, paths.step(name))


def run(runner):
    runner.prepare()
    stages.run_tasks(runner, runner.unfinished(), log=lambda line: None)
    assert not runner.unfinished()
    return runner


def test_refa_is_one_height_per_segment(staged, engine):
    paths = staged()
    runner = step(paths, "refa")
    runner.prepare()
    # chunks of two segments, a task each
    assert len(runner.grid()) == len(runner.unfinished()) == 2
    stages.run_tasks(runner, runner.shard(1, 2), log=lambda line: None)
    assert [t.index for t in runner.unfinished()] == [(0,)]
    run(runner)
    refa = xr.open_zarr(runner.store, chunks=None)
    assert refa.refA.dims == ("seg",) and refa.refA.dtype == "float64"
    assert refa.case.dtype == "uint8" and refa.refA.encoding["chunks"] == (2,)
    assert list(refa.seg.values) == UNIQUE_SEGS
    np.testing.assert_array_equal(refa.refA.values, [refa_height(s) for s in UNIQUE_SEGS])
    # the case pyCIAM picked for each segment of a task, as it gave them
    np.testing.assert_array_equal(refa.case.values, [0, 1, 0, 1])


def test_refa_of_a_subset_holds_its_segments(staged, engine):
    paths = staged(subset="pair")
    refa = xr.open_zarr(run(step(paths, "refa")).store, chunks=None)
    assert list(refa.seg.values) == ["seg_00001", "seg_00003"]
    np.testing.assert_array_equal(refa.refA.values, [0.25, 0.75])


def test_null_refa_is_refused(staged, engine, monkeypatch, capsys):
    import pyCIAM.run

    monkeypatch.setattr(
        pyCIAM.run, "get_refA", lambda *args, **kwargs: get_refa(*args, nulls=True, **kwargs)
    )
    runner = step(staged(), "refa")
    runner.prepare()
    with pytest.raises(stages.StepError):
        stages.run_tasks(runner, runner.unfinished(), log=lambda line: None)
    assert "pyCIAM gave 1 null refA" in capsys.readouterr().err
    assert len(runner.unfinished()) == 2


def test_a_scenario_with_its_own_refa_runs_stage_3_twice(staged, engine):
    national = "income-global.climate-local.weights-national_pop_ssp2_iiasa_2010.refa-own"
    paths = staged(["optimal", national])
    names = [s.name for s in paths.plan() if s.kind == "refa"]
    assert names == [
        "refa:income-global.weights-national_pop_ssp2_iiasa_2010",
        "refa:income-local",
    ]
    for name in names:
        refa = xr.open_zarr(run(stages.load(paths.config, paths, paths.step(name))).store)
        assert refa.sizes == {"seg": 4}


def test_stage_3_of_the_other_engine_is_not_offered(staged):
    paths = staged()
    assert type(step(paths, "refa")).__name__ == "MedianRefa"
    stray = Step(3, "refa:income-local", {}, {"refa": paths.stores / "x.zarr"})
    assert type(stages.load(paths.config, paths, stray)).__module__.endswith("refa_median")
