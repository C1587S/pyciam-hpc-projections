from itertools import combinations

import numpy as np
import pytest
import xarray as xr

from pyciam_hpc import zarrio
from pyciam_hpc.probe import probe, read_array
from pyciam_hpc.tasks import TaskGrid

GRIDS = [
    # sizes, chunks, task sizes
    ({"seg_ir": 11, "sample": 10}, {"seg_ir": 2, "sample": 5}, {"seg_ir": 2, "sample": 5}),
    ({"seg_ir": 11, "sample": 10}, {"seg_ir": 2, "sample": 5}, {"seg_ir": 4, "sample": 10}),
    ({"seg_ir": 7, "sample": 1000}, {"seg_ir": 2, "sample": 100}, {"seg_ir": 2, "sample": 200}),
    ({"seg": 31}, {"seg": 15}, {"seg": 15}),
    # tasks of unequal lengths along seg_ir, by where each starts
    ({"seg_ir": 9, "sample": 6}, {"seg_ir": 1, "sample": 3}, {"seg_ir": [0, 1, 4, 5], "sample": 3}),
]


def grid(i):
    sizes, chunks, task_sizes = GRIDS[i]
    return TaskGrid(sizes, chunks, task_sizes, column=next(iter(task_sizes)))


def all_chunks(g):
    return {c for t in g.tasks() for c in g.chunks_of(t)}


@pytest.mark.parametrize("i", range(len(GRIDS)))
def test_tasks_tile_the_chunks(i):
    g = grid(i)
    tasks = g.tasks()
    assert len(tasks) == len(g)
    chunk_lists = [g.chunks_of(t) for t in tasks]
    assert sum(len(c) for c in chunk_lists) == len(all_chunks(g))
    expected = np.prod([-(-g.sizes[d] // g.chunks[d]) for d in g.dims])
    assert len(all_chunks(g)) == expected
    for dim in g.dims:
        assert max(t.region[dim].stop for t in tasks) == g.sizes[dim]


@pytest.mark.parametrize("i", range(len(GRIDS)))
@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 40])
def test_every_task_in_one_shard_and_no_chunk_in_two(i, n):
    g = grid(i)
    shards = [g.shard(k, n) for k in range(n)]
    indices = [t.index for s in shards for t in s]
    assert sorted(indices) == sorted(t.index for t in g.tasks())
    chunk_sets = [{c for t in s for c in g.chunks_of(t)} for s in shards]
    for a, b in combinations(chunk_sets, 2):
        assert not a & b
    assert set().union(*chunk_sets) == all_chunks(g)


def test_shards_own_columns_by_stride():
    g = grid(0)
    seg_groups = list(range(g.shape[0]))
    for k in range(3):
        assert {t.index[0] for t in g.shard(k, 3)} == set(seg_groups[k::3])
        assert all(
            len([t for t in g.shard(k, 3) if t.index[0] == c]) == 2 for c in seg_groups[k::3]
        )


def test_the_last_task_is_partial():
    t = grid(0).task((5, 1))
    assert t.region == {"seg_ir": slice(10, 11), "sample": slice(5, 10)}


def test_tasks_of_unequal_lengths_start_where_they_are_told():
    g = grid(4)
    assert g.shape == (4, 2) and g.columns == 4
    spans = [g.task((i, 0)).region["seg_ir"] for i in range(4)]
    assert spans == [slice(0, 1), slice(1, 4), slice(4, 5), slice(5, 9)]
    assert g.chunks_of(g.task((1, 1))) == [(1, 1), (2, 1), (3, 1)]
    # a shard takes whole tasks, however long
    assert [t.index for t in g.shard(1, 2)] == [(1, 0), (1, 1), (3, 0), (3, 1)]


def test_unfinished_tasks_of_unequal_lengths(tmp_path):
    ds = zarrio.template(
        {"seg_ir": [f"s{i}" for i in range(9)], "sample": range(6)},
        {"seg_ir": 1, "sample": 3},
        {"costs": (("seg_ir", "sample"), "float32")},
    )
    zarrio.write_template(ds, tmp_path / "costs.zarr")
    g = grid(4)
    for index in [(0, 0), (1, 1), (3, 0)]:
        region = g.task(index).region
        segs = [f"s{i}" for i in range(region["seg_ir"].start, region["seg_ir"].stop)]
        samples = list(range(region["sample"].start, region["sample"].stop))
        block = xr.Dataset(
            {"costs": (("seg_ir", "sample"), np.ones((len(segs), len(samples)), "float32"))},
            coords={"seg_ir": segs, "sample": samples},
        )
        zarrio.write_region(block, tmp_path / "costs.zarr")
    unfinished = g.unfinished(probe(tmp_path / "costs.zarr", "costs"))
    assert [t.index for t in unfinished] == [(0, 1), (1, 0), (2, 0), (2, 1), (3, 1)]


def test_bad_grids():
    with pytest.raises(ValueError, match="task starts must rise from 0 within 9"):
        TaskGrid({"seg_ir": 9}, {"seg_ir": 1}, {"seg_ir": [0, 4, 4]}, "seg_ir")
    with pytest.raises(ValueError, match="task starts must rise from 0 within 9"):
        TaskGrid({"seg_ir": 9}, {"seg_ir": 1}, {"seg_ir": [0, 9]}, "seg_ir")
    with pytest.raises(ValueError, match="a task does not start on a chunk of 2"):
        TaskGrid({"seg_ir": 9}, {"seg_ir": 2}, {"seg_ir": [0, 3]}, "seg_ir")
    with pytest.raises(ValueError, match="do not cover whole chunks of 100"):
        TaskGrid({"sample": 1000}, {"sample": 100}, {"sample": 250}, "sample")
    with pytest.raises(ValueError, match="not a task dimension"):
        TaskGrid({"sample": 10}, {"sample": 5}, {"sample": 5}, "seg_ir")
    with pytest.raises(ValueError, match="shard 3 of 3"):
        grid(0).shard(3, 3)
    with pytest.raises(IndexError):
        grid(0).task((6, 0))


@pytest.fixture
def store(tmp_path):
    ds = zarrio.template(
        {"case": ["a", "b", "optimal"], "seg_ir": [f"s{i}" for i in range(5)], "sample": range(6)},
        {"case": 2, "seg_ir": 2, "sample": 3},
        {
            "costs": (("case", "seg_ir", "sample"), "float32"),
            "npv": (("case", "seg_ir", "sample"), "float64"),
        },
    )
    zarrio.write_template(ds, tmp_path / "costs.zarr")
    return tmp_path / "costs.zarr"


def land(store, task, value=1.0, names=("costs", "npv")):
    segs = [f"s{i}" for i in range(task.region["seg_ir"].start, task.region["seg_ir"].stop)]
    samples = list(range(task.region["sample"].start, task.region["sample"].stop))
    shape = (2, len(segs), len(samples))
    data = {n: (("case", "seg_ir", "sample"), np.full(shape, value)) for n in names}
    ds = xr.Dataset(data, coords={"case": ["a", "b"], "seg_ir": segs, "sample": samples})
    zarrio.write_region(ds, store)


def test_unfinished_tasks_from_missing_chunks(store):
    g = TaskGrid.for_array(read_array(store, "costs"), {"seg_ir": 2, "sample": 3}, "seg_ir")
    assert g.shape == (3, 2)
    land(store, g.task((0, 0)))
    land(store, g.task((0, 1)), np.nan)  # all fill values, still written
    land(store, g.task((1, 0)), names=("costs",))  # npv never landed
    land(store, g.task((2, 1)))
    solve = {"case": slice(0, 2)}
    probes = [probe(store, "costs", solve), probe(store, "npv", solve)]
    unfinished = g.unfinished(*probes)
    assert [t.index for t in unfinished] == [(1, 0), (1, 1), (2, 0)]
    assert [t.index for t in g.shard(1, 3, unfinished)] == [(1, 0), (1, 1)]
    # no task wrote the optimal slot, a separate chunk along case
    assert len(g.unfinished(probe(store, "costs", {"case": slice(2, 3)}))) == len(g)


def test_unfinished_needs_the_grid_layout(store):
    g = TaskGrid(
        {"seg_ir": 5, "sample": 6}, {"seg_ir": 1, "sample": 3}, {"seg_ir": 2, "sample": 3}, "seg_ir"
    )
    with pytest.raises(ValueError, match="laid out unlike the grid"):
        g.unfinished(probe(store, "costs"))
    g = TaskGrid({"segment": 5}, {"segment": 1}, {"segment": 1}, "segment")
    with pytest.raises(ValueError, match="no dimension segment"):
        g.unfinished(probe(store, "costs"))


def test_a_dimension_shorter_than_its_chunk(tmp_path):
    # the store records the chunk as the dimension's length
    ds = zarrio.template({"seg": ["a", "b"], "sample": range(5)}, {"seg": 15, "sample": 100}, {
        "refA": (("sample", "seg"), "float64")
    })  # fmt: skip
    zarrio.write_template(ds, tmp_path / "refa.zarr")
    assert read_array(tmp_path / "refa.zarr", "refA").chunks == (5, 2)
    g = TaskGrid(
        {"seg": 2, "sample": 5}, {"seg": 15, "sample": 100}, {"seg": 15, "sample": 100}, "seg"
    )
    (task,) = g.tasks()
    assert dict(task.region) == {"seg": slice(0, 2), "sample": slice(0, 5)}
    assert g.unfinished(probe(tmp_path / "refa.zarr", "refA")) == [task]
