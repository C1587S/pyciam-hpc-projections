"""Which chunks of a zarr array exist on disk, in zarr v2 and v3 stores.

Completeness is read from chunk files, never from values: a cell that was never written
reads back as the fill value, which can be a valid result. zarr leaves out a chunk equal
to the fill value unless its write_empty_chunks option is set, and such a chunk counts as
missing here.
"""

import json
import math
import os
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

METADATA = {".zarray", ".zattrs", ".zgroup", ".zmetadata", "zarr.json"}


@dataclass(frozen=True)
class Array:
    """A zarr array's chunk layout, from its metadata."""

    path: Path
    dims: tuple[str, ...]
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    prefix: str
    separator: str

    @property
    def grid(self):
        """Number of chunks along each dimension."""
        return tuple(math.ceil(n / c) for n, c in zip(self.shape, self.chunks, strict=True))

    def index(self, key):
        """The chunk index a file names, or None if it is not a chunk of the grid."""
        parts = key.split(self.separator)
        if self.prefix:
            if parts[0] != self.prefix:
                return None
            parts = parts[1:]
        elif not self.shape and parts == ["0"]:
            parts = []
        if len(parts) != len(self.shape) or not all(p.isdigit() for p in parts):
            return None
        index = tuple(int(p) for p in parts)
        if any(i >= n for i, n in zip(index, self.grid, strict=True)):
            return None
        return index

    def file(self, index):
        """The file of a chunk; the inverse of index."""
        parts = [str(i) for i in index] or ([] if self.prefix else ["0"])
        return self.path / self.separator.join([self.prefix, *parts] if self.prefix else parts)

    def ranges(self, select=None):
        """The chunk indices, per dimension, that overlap a selection of elements."""
        select = dict(select or {})
        unknown = set(select) - set(self.dims)
        if unknown:
            raise ValueError(f"{self.path.name} has no dimension {', '.join(sorted(unknown))}")
        ranges = []
        for dim, size, chunk in zip(self.dims, self.shape, self.chunks, strict=True):
            start, stop, step = select.get(dim, slice(None)).indices(size)
            if step != 1:
                raise ValueError(f"{dim}: a selection takes contiguous elements")
            ranges.append(range(start // chunk, -(-stop // chunk)) if stop > start else range(0))
        return ranges


@dataclass(frozen=True)
class Probe:
    """The chunks of an array, or of a selection of it, that do not exist."""

    array: Array
    missing: tuple[tuple[int, ...], ...]
    expected: int
    strays: tuple[str, ...]

    @property
    def complete(self):
        return not self.missing


def read_array(store, name):
    """The chunk layout of array name in store, for zarr v2 or v3."""
    path = Path(store) / name
    if (path / ".zarray").is_file():
        meta = json.loads((path / ".zarray").read_text())
        attrs = path / ".zattrs"
        dims = json.loads(attrs.read_text()).get("_ARRAY_DIMENSIONS") if attrs.is_file() else None
        chunks = meta["chunks"]
        prefix, separator = "", meta.get("dimension_separator") or "."
    elif (path / "zarr.json").is_file():
        meta = json.loads((path / "zarr.json").read_text())
        if meta.get("node_type") != "array":
            raise ValueError(f"{path} is a zarr group, not an array")
        # a shard file holds many chunks, so its existence says nothing about each one
        if any(c.get("name") == "sharding_indexed" for c in meta.get("codecs", [])):
            raise ValueError(f"{path} is sharded; the probe reads unsharded arrays only")
        if meta["chunk_grid"]["name"] != "regular":
            raise ValueError(f"{path}: chunk grid {meta['chunk_grid']['name']!r} is not regular")
        chunks = meta["chunk_grid"]["configuration"]["chunk_shape"]
        encoding = meta["chunk_key_encoding"]
        default = encoding["name"] == "default"
        prefix = "c" if default else ""
        separator = encoding.get("configuration", {}).get("separator", "/" if default else ".")
        dims = meta.get("dimension_names")
    else:
        raise FileNotFoundError(f"{path} is not a zarr array")
    shape = tuple(meta["shape"])
    if dims is None and not shape:
        dims = ()
    if dims is None or len(dims) != len(shape) or None in dims:
        raise ValueError(f"{path} does not name its dimensions")
    return Array(path, tuple(dims), shape, tuple(chunks), prefix, separator)


def scan(array):
    """The chunks that exist, as a boolean array over the chunk grid, and the files in the
    array's directory that are neither metadata nor chunks of the grid."""
    written = np.zeros(array.grid, dtype=bool)
    strays = []
    for directory, _, files in os.walk(array.path):
        rel = os.path.relpath(directory, array.path)
        for name in files:
            key = name if rel == "." else f"{rel}/{name}".replace(os.sep, "/")
            if key in METADATA:
                continue
            index = array.index(key)
            if index is None:
                strays.append(key)
            else:
                written[index] = True
    return written, sorted(strays)


def probe(store, name, select=None):
    """The chunks of array name in store that do not exist.

    select maps dimension names to slices of elements; only chunks overlapping it count.
    """
    array = read_array(store, name)
    ranges = array.ranges(select)
    written, strays = scan(array)
    part = written[np.ix_(*ranges)] if ranges else written
    missing = tuple(
        tuple(r[i] for r, i in zip(ranges, idx, strict=True)) for idx in np.argwhere(~part)
    )
    return Probe(array, missing, int(part.size), tuple(strays))


def absent(array, select=None):
    """The chunks overlapping a selection that do not exist, asking for each file.

    For a few chunks of a large array, where probe would list the whole directory.
    """
    return [index for index in product(*array.ranges(select)) if not array.file(index).is_file()]
