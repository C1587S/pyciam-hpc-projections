import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import write_v3

from pyciam_hpc import zarrio
from pyciam_hpc.probe import probe

SEGS = ["seg_1_IR_1", "seg_1_IR_2", "seg_2_IR_3", "seg_3_IR_3", "seg_4_IR_5"]


@pytest.fixture
def store(tmp_path):
    """Costs by case, seg_ir and sample; the last seg_ir chunk is partial."""
    ds = zarrio.template(
        {"case": ["a", "b", "optimal"], "seg_ir": np.array(SEGS, dtype=object), "sample": range(6)},
        {"case": 2, "seg_ir": 2, "sample": 3},
        {
            "costs": (("case", "seg_ir", "sample"), "float32"),
            "optimal_case": (("seg_ir", "sample"), "uint8"),
        },
    )
    zarrio.write_template(ds, tmp_path / "costs.zarr")
    return tmp_path / "costs.zarr"


def block(segs, samples, value=1.0, cases=("a", "b")):
    shape = (len(cases), len(segs), len(samples))
    return xr.Dataset(
        {
            "costs": (("case", "seg_ir", "sample"), np.full(shape, value, "float32")),
            "optimal_case": (("seg_ir", "sample"), np.zeros(shape[1:], "uint8")),
        },
        coords={"case": list(cases), "seg_ir": list(segs), "sample": list(samples)},
    )


def test_template_has_coordinates_and_no_data_chunks(store):
    ds = xr.open_zarr(store, chunks=None)
    assert list(ds.seg_ir.values) == SEGS
    assert ds.seg_ir.dtype.kind == "U"
    assert probe(store, "costs").expected == len(probe(store, "costs").missing) == 2 * 3 * 2
    assert not probe(store, "optimal_case").array.path.joinpath("0.0").exists()


def test_template_is_never_overwritten_by_default(store):
    ds = xr.open_zarr(store)
    with pytest.raises(FileExistsError):
        zarrio.write_template(ds, store)
    zarrio.write_template(ds, store, overwrite=True)


def test_region_from_coordinates_in_any_order(store):
    region = zarrio.write_region(block(SEGS[3:1:-1], [5, 3, 4], 7.0), store)
    assert region == {"case": slice(0, 2), "seg_ir": slice(2, 4), "sample": slice(3, 6)}
    costs = xr.open_zarr(store, chunks=None).costs
    assert (costs.isel(case=slice(0, 2), seg_ir=slice(2, 4), sample=slice(3, 6)) == 7).all()
    assert costs.isel(seg_ir=slice(0, 2)).isnull().all()


def test_chunks_of_fill_values_are_written(store):
    zarrio.write_region(block(SEGS[:2], range(3), np.nan), store)
    assert (0, 0, 0) not in probe(store, "costs").missing
    assert (0, 0) not in probe(store, "optimal_case").missing


def test_regions_cover_whole_chunks(store):
    with pytest.raises(ValueError, match="does not cover whole chunks of 2"):
        zarrio.write_region(block(SEGS[1:3], range(3)), store)
    with pytest.raises(ValueError, match="does not cover whole chunks of 3"):
        zarrio.write_region(block(SEGS[:2], range(1, 4)), store)
    zarrio.write_region(block(SEGS[4:], range(3)), store)
    assert (0, 2, 0) not in probe(store, "costs").missing


def test_regions_must_be_in_the_store(store):
    with pytest.raises(ValueError, match="not in"):
        zarrio.write_region(block(["seg_9_IR_9", SEGS[0]], range(3)), store)
    with pytest.raises(ValueError, match="contiguous"):
        zarrio.write_region(block([SEGS[0], SEGS[2]], range(3)), store)
    with pytest.raises(ValueError, match="dims"):
        zarrio.write_region(block(SEGS[:2], range(3)).isel(case=0, drop=True), store)


def test_write_empty_chunks_reaches_plain_region_writes(store):
    # pyCIAM writes regions through xarray without the option
    def plain(segs):
        ds = block(segs, range(3), np.nan)
        ds.drop_vars(ds.coords).to_zarr(
            store,
            region={
                "case": slice(0, 2),
                "seg_ir": slice(SEGS.index(segs[0]), SEGS.index(segs[-1]) + 1),
                "sample": slice(0, 3),
            },
            mode="r+",
        )

    plain(SEGS[:2])
    assert (0, 0, 0) in probe(store, "costs").missing
    with zarrio.write_empty_chunks():
        plain(SEGS[2:4])
    assert (0, 1, 0) not in probe(store, "costs").missing
    assert zarr.config.get("array.write_empty_chunks") is False


def test_a_whole_store_is_placed_complete(tmp_path, monkeypatch):
    ds = xr.Dataset(
        {"n": ("seg_ir", np.zeros(5, "int64")), "x": ("seg_ir", np.full(5, np.nan))},
        coords={"seg_ir": np.array(SEGS, dtype=object)},
    )
    path = tmp_path / "nested" / "whole.zarr"
    monkeypatch.setattr(xr.Dataset, "to_zarr", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        zarrio.write_store(ds, path)
    assert not path.exists()
    monkeypatch.undo()
    zarrio.write_store(ds, path)
    # chunks equal to the fill value are written too
    assert probe(path, "n").complete and probe(path, "x").complete
    assert xr.open_zarr(path, chunks=None).seg_ir.dtype.kind == "U"
    assert zarr.config.get("array.write_empty_chunks") is False
    with pytest.raises(FileExistsError):
        zarrio.write_store(ds, path)
    zarrio.write_store(ds.isel(seg_ir=slice(2)), path, overwrite=True)
    assert xr.open_zarr(path, chunks=None).sizes["seg_ir"] == 2


@pytest.fixture
def v3(tmp_path):
    """A zarr v3 store with variable-length strings, chunked unlike the stores written here."""
    ds = xr.Dataset(
        {
            "costs": (("seg_ir", "sample"), np.arange(30, dtype="float64").reshape(5, 6)),
            "n": ("seg_ir", np.zeros(5, "int64")),
            "seg": ("seg_ir", np.array([s[:5] for s in SEGS], dtype=object)),
        },
        coords={
            "seg_ir": np.array(SEGS, dtype=object),
            "sample": range(6),
            "ssp": ("ssp", np.array(["SSP2", "SSP3"], dtype=object)),
        },
    )
    path = tmp_path / "v3.zarr"
    write_v3(ds, path, encoding={"costs": {"chunks": (5, 4)}})
    assert (path / "zarr.json").is_file() and (path / "costs" / "c" / "0" / "1").is_file()
    return xr.open_zarr(path, chunks=None)


def test_a_zarr_v3_input_is_written_as_v2(v3, tmp_path):
    assert "serializer" in v3.costs.encoding and v3.seg_ir.dtype.kind in "OT"
    zarrio.write_store(v3, tmp_path / "v2.zarr")
    assert (tmp_path / "v2.zarr" / ".zgroup").is_file()
    assert not list((tmp_path / "v2.zarr").rglob("zarr.json"))
    out = xr.open_zarr(tmp_path / "v2.zarr", chunks=None)
    assert set(out.variables) == set(v3.variables)
    for name in v3.variables:
        np.testing.assert_array_equal(
            zarrio.strings(out[name].values), zarrio.strings(v3[name].values)
        )
    assert out.seg_ir.dtype.kind == "U" and out.ssp.dtype.kind == "U"
    assert out.costs.dtype == "float64" and probe(tmp_path / "v2.zarr", "n").complete
    # a template made from what a v3 store gave
    zarrio.write_template(v3.chunk({"seg_ir": 2, "sample": 3}), tmp_path / "t.zarr")
    assert (tmp_path / "t.zarr" / "costs" / ".zarray").is_file()
    assert len(probe(tmp_path / "t.zarr", "costs").missing) == 3 * 2


def test_a_region_takes_data_read_from_a_zarr_v3_store(v3, store):
    block = v3[["costs"]].isel(seg_ir=slice(0, 2), sample=slice(0, 3)).expand_dims(case=["a", "b"])
    assert block.costs.encoding["chunks"] == (5, 4)
    zarrio.write_region(block, store)
    assert (0, 0, 0) not in probe(store, "costs").missing
    costs = xr.open_zarr(store, chunks=None).costs
    np.testing.assert_array_equal(costs.sel(case="b").isel(seg_ir=1, sample=slice(0, 3)), [6, 7, 8])
