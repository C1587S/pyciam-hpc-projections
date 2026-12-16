"""Zarr stores the stages write: whole stores, metadata-only templates and whole-chunk
region writes."""

import os
import shutil
from pathlib import Path

import dask.array as da
import numcodecs
import numpy as np
import xarray as xr
import zarr

# the format of the reference stores
ZARR_FORMAT = 2
# for arrays that are null but for scattered cells: what zarr's default compressor leaves
# of those is several times what this does
SPARSE = numcodecs.Zstd(level=5)


def write_empty_chunks():
    """Make every zarr array opened afterwards write chunks equal to the fill value.

    zarr leaves those chunks out by default, and a chunk left out looks unwritten to the
    probe. Region writes that do not set the option themselves, pyCIAM's included, follow
    this setting. Used as a context manager, it restores the previous setting on exit.
    """
    return zarr.config.set({"array.write_empty_chunks": True})


def template(coords, chunks, variables, compressor=None):
    """An empty, dask-backed dataset.

    coords maps each dimension to its values; chunks maps a dimension to its chunk length,
    the whole dimension when absent; variables maps each name to (dims, dtype). With a
    compressor, the store written from it compresses its variables with that one.
    """
    coords = {dim: strings(values) for dim, values in coords.items()}
    data = {}
    for name, (dims, dtype) in variables.items():
        shape = [len(coords[d]) for d in dims]
        chunk = [chunks.get(d, n) for d, n in zip(dims, shape, strict=True)]
        data[name] = (dims, da.empty(shape, chunks=chunk, dtype=dtype))
    ds = xr.Dataset(data, coords=coords)
    if compressor is not None:
        for name in variables:
            ds[name].encoding["compressor"] = compressor
    return ds


def write_template(ds, path, overwrite=False):
    """Write a template's coordinates and metadata; no data chunk is written."""
    chosen = {
        name: {"compressor": var.encoding["compressor"]}
        for name, var in ds.data_vars.items()
        if "compressor" in var.encoding
    }
    _place(ds, path, overwrite, compute=False, encoding=chosen)


def write_store(ds, path, overwrite=False):
    """Write a whole dataset, every chunk included, with string coordinates as fixed-width
    unicode."""
    fixed = {
        name: (var.dims, strings(var.values))
        for name, var in ds.coords.items()
        if var.dtype.kind in "OT"
    }
    with write_empty_chunks():
        _place(ds.assign_coords(fixed), path, overwrite)


def _place(ds, path, overwrite, **kwargs):
    """Write next to path and rename, so a store that exists at path is whole.

    Nothing is kept of the encoding the dataset was read with: a zarr v3 input carries
    codecs that a v2 store cannot take.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists")
    tmp = path.with_name(path.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    ds.drop_encoding().to_zarr(tmp, zarr_format=ZARR_FORMAT, **kwargs)
    if path.exists():
        shutil.rmtree(path)
    os.rename(tmp, path)


def write_region(ds, path):
    """Write ds into the region of an existing store that its coordinates give.

    Every chunk in the region is written, fill values included, and the region must cover
    whole chunks, so a chunk that exists was written in full by one write. Returns the
    region as {dim: slice}.
    """
    store = xr.open_zarr(path, chunks=None)
    region, order = {}, {}
    for dim in ds.dims:
        if dim not in store.indexes:
            raise ValueError(f"{path} has no {dim} coordinate")
        values = strings(ds[dim].values)
        pos = store.indexes[dim].get_indexer(values)
        if (pos < 0).any():
            raise ValueError(f"{dim}: {list(values[pos < 0][:3])} not in {path}")
        start = int(pos.min())
        if not np.array_equal(np.sort(pos), np.arange(start, start + len(pos))):
            raise ValueError(f"{dim}: the values are not a contiguous run of the store's")
        region[dim] = slice(start, start + len(pos))
        order[dim] = np.argsort(pos)
    ds = ds.isel(order)

    out = xr.Dataset()
    for name, var in ds.data_vars.items():
        if name not in store.data_vars:
            raise ValueError(f"{path} has no variable {name}")
        target = store[name]
        if set(var.dims) != set(target.dims):
            raise ValueError(f"{name}: dims {var.dims}, the store has {target.dims}")
        for dim, chunk in zip(target.dims, target.encoding["chunks"], strict=True):
            r = region[dim]
            if r.start % chunk or (r.stop % chunk and r.stop != target.sizes[dim]):
                raise ValueError(
                    f"{name}: {dim} {r.start}:{r.stop} does not cover whole chunks of {chunk}"
                )
        out[name] = var.transpose(*target.dims).astype(target.dtype)
    # the store's own encoding applies, not the one the data was read with
    out.drop_vars(out.coords).drop_encoding().to_zarr(
        path, region={d: region[d] for d in out.dims}, mode="r+", write_empty_chunks=True
    )
    return region


def strings(values):
    """Strings as fixed-width unicode, as in the reference stores; other values as they are.

    zarr-python 3 reads strings back as object or StringDType arrays.
    """
    values = np.asarray(values)
    if values.dtype.kind in "OTU":
        return np.array([str(v) for v in values.ravel()], dtype=str).reshape(values.shape)
    return values
