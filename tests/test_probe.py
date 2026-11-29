import dask.array as da
import numpy as np
import pytest
import xarray as xr
import zarr

from pyciam_hpc.probe import absent, probe, read_array

LAYOUTS = {
    "v2 dot": (2, {"name": "v2", "separator": "."}),
    "v2 slash": (2, {"name": "v2", "separator": "/"}),
    "v3 default": (3, None),
    "v3 default dot": (3, {"name": "default", "separator": "."}),
    "v3 v2 keys": (3, {"name": "v2", "separator": "."}),
}


def array(path, zarr_format, encoding=None, shape=(5, 4), chunks=(2, 2), **kwargs):
    dims = ["seg", "sample"][: len(shape)]
    named = (
        {"dimension_names": dims}
        if zarr_format == 3
        else {"attributes": {"_ARRAY_DIMENSIONS": dims}}
    )
    return zarr.create_array(
        store=str(path),
        name="x",
        shape=shape,
        chunks=chunks,
        dtype="float32",
        fill_value=np.nan,
        zarr_format=zarr_format,
        chunk_key_encoding=encoding,
        **named,
        **kwargs,
    )


@pytest.mark.parametrize("layout", LAYOUTS, ids=list(LAYOUTS))
def test_missing_chunks_in_every_layout(tmp_path, layout):
    zarr_format, encoding = LAYOUTS[layout]
    x = array(tmp_path / "s.zarr", zarr_format, encoding)
    x[0:2, 2:4] = 1
    x[4:5, 0:2] = 2  # the partial last chunk along seg
    p = probe(tmp_path / "s.zarr", "x")
    assert p.array.dims == ("seg", "sample")
    assert p.array.grid == (3, 2)
    assert p.expected == 6
    assert set(p.missing) == {(0, 0), (1, 0), (1, 1), (2, 1)}
    assert not p.strays and not p.complete


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_scalar_arrays(tmp_path, zarr_format):
    x = array(tmp_path / "s.zarr", zarr_format, shape=(), chunks=())
    assert probe(tmp_path / "s.zarr", "x").missing == ((),)
    x[...] = 1
    assert probe(tmp_path / "s.zarr", "x").complete


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_a_chunk_of_fill_values_is_missing_unless_written(tmp_path, zarr_format):
    x = array(tmp_path / "s.zarr", zarr_format)
    x[0:2, 0:2] = np.nan
    assert (0, 0) in probe(tmp_path / "s.zarr", "x").missing
    with zarr.config.set({"array.write_empty_chunks": True}):
        array(tmp_path / "s.zarr", zarr_format, overwrite=True)
        zarr.open_array(str(tmp_path / "s.zarr" / "x"))[0:2, 0:2] = np.nan
    assert (0, 0) not in probe(tmp_path / "s.zarr", "x").missing


def test_strays_are_listed_not_counted(tmp_path):
    x = array(tmp_path / "s.zarr", 2)
    x[0:2, 0:2] = 1
    (tmp_path / "s.zarr" / "x" / "9.0").write_text("")
    (tmp_path / "s.zarr" / "x" / "0.0.partial").write_text("")
    p = probe(tmp_path / "s.zarr", "x")
    assert p.strays == ("0.0.partial", "9.0")
    assert len(p.missing) == 5


def test_a_selection_counts_only_its_chunks(tmp_path):
    x = array(tmp_path / "s.zarr", 3)
    x[0:2, :] = 1
    assert probe(tmp_path / "s.zarr", "x", {"seg": slice(0, 2)}).complete
    p = probe(tmp_path / "s.zarr", "x", {"seg": slice(1, 3)})
    assert p.expected == 2 * 2 and set(p.missing) == {(1, 0), (1, 1)}
    with pytest.raises(ValueError, match="no dimension case"):
        probe(tmp_path / "s.zarr", "x", {"case": slice(0, 1)})


def test_stores_written_by_xarray(tmp_path):
    costs = da.empty((3, 4), chunks=(2, 2), dtype="float32")
    ds = xr.Dataset(
        {"costs": (("seg_ir", "sample"), costs)},
        coords={"seg_ir": ["a", "b", "c"], "sample": [1, 2, 3, 4]},
    )
    ds.to_zarr(tmp_path / "v2.zarr", compute=False, zarr_format=2)
    ds.to_zarr(tmp_path / "v3.zarr", compute=False, zarr_format=3, consolidated=False)
    for store in ("v2.zarr", "v3.zarr"):
        p = probe(tmp_path / store, "costs")
        assert p.array.dims == ("seg_ir", "sample") and p.array.chunks == (2, 2)
        assert len(p.missing) == p.expected == 4
        assert probe(tmp_path / store, "seg_ir").complete


def test_layouts_the_probe_cannot_read(tmp_path):
    zarr.create_array(
        store=str(tmp_path / "sharded.zarr"),
        name="x",
        shape=(4, 4),
        chunks=(2, 2),
        shards=(4, 4),
        dtype="float32",
        dimension_names=["a", "b"],
    )
    with pytest.raises(ValueError, match="sharded"):
        read_array(tmp_path / "sharded.zarr", "x")
    zarr.create_array(
        store=str(tmp_path / "nameless.zarr"), name="x", shape=(2,), dtype="f4", zarr_format=2
    )
    with pytest.raises(ValueError, match="does not name its dimensions"):
        read_array(tmp_path / "nameless.zarr", "x")
    xr.Dataset({"g": ("a", [1])}).to_zarr(
        tmp_path / "group.zarr", zarr_format=3, consolidated=False
    )
    with pytest.raises(ValueError, match="group"):
        read_array(tmp_path, "group.zarr")
    with pytest.raises(FileNotFoundError):
        read_array(tmp_path / "group.zarr", "nothing")


@pytest.mark.parametrize("layout", LAYOUTS, ids=list(LAYOUTS))
def test_absent_asks_for_each_chunk_file(tmp_path, layout):
    zarr_format, encoding = LAYOUTS[layout]
    x = array(tmp_path / "s.zarr", zarr_format, encoding)
    x[0:2, 2:4] = 1
    layout = read_array(tmp_path / "s.zarr", "x")
    key = layout.file((0, 1)).relative_to(layout.path).as_posix()
    assert layout.file((0, 1)).is_file() and layout.index(key) == (0, 1)
    assert absent(layout) == list(probe(tmp_path / "s.zarr", "x").missing)
    assert absent(layout, {"seg": slice(0, 2)}) == [(0, 0)]
    assert absent(layout, {"seg": slice(0, 2), "sample": slice(2, 4)}) == []
    with pytest.raises(ValueError, match="no dimension case"):
        absent(layout, {"case": slice(0, 1)})
