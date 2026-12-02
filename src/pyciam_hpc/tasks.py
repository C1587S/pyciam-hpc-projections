"""Tasks that tile an array in whole chunks, and the shards that own them."""

import bisect
import math
from dataclasses import dataclass
from itertools import pairwise, product
from types import MappingProxyType


@dataclass(frozen=True)
class Task:
    """One unit of work: its position in the grid and the elements it writes."""

    index: tuple[int, ...]
    region: MappingProxyType


class TaskGrid:
    """Tasks over some dimensions of an array, each a block of whole chunks.

    A task spans task_sizes[dim] elements of each task dimension, a multiple of the chunk
    length, so no two tasks share a chunk and a chunk that exists was written by its task.
    For tasks of unequal lengths, task_sizes[dim] is the list of the positions where they
    start. Shard k of n owns the task columns along `column` whose index is k modulo n,
    with all their tasks, so no two shards ever write the same chunk.
    """

    def __init__(self, sizes, chunks, task_sizes, column):
        self.dims = tuple(task_sizes)
        if column not in self.dims:
            raise ValueError(f"column {column!r} is not a task dimension ({', '.join(self.dims)})")
        self._starts = {}
        for dim in self.dims:
            if dim not in sizes or dim not in chunks:
                raise ValueError(f"{dim}: no size or chunk length")
            size, chunk, task = sizes[dim], chunks[dim], task_sizes[dim]
            if min(size, chunk) < 1:
                raise ValueError(f"{dim}: size, chunk and task length must be positive")
            if isinstance(task, int):
                if task < 1:
                    raise ValueError(f"{dim}: size, chunk and task length must be positive")
                if task % chunk:
                    raise ValueError(f"{dim}: tasks of {task} do not cover whole chunks of {chunk}")
                starts = list(range(0, size, task))
            else:
                starts = [int(start) for start in task]
                ordered = all(a < b for a, b in pairwise(starts))
                if not starts or starts[0] != 0 or not ordered or starts[-1] >= size:
                    raise ValueError(f"{dim}: task starts must rise from 0 within {size}")
                if any(start % chunk for start in starts):
                    raise ValueError(f"{dim}: a task does not start on a chunk of {chunk}")
            self._starts[dim] = [*starts, size]
        self.sizes = {d: sizes[d] for d in self.dims}
        self.chunks = {d: chunks[d] for d in self.dims}
        self.task_sizes = dict(task_sizes)
        self.shape = tuple(len(self._starts[d]) - 1 for d in self.dims)
        self._axis = self.dims.index(column)

    @classmethod
    def for_array(cls, array, task_sizes, column):
        """The grid over an array read by probe.read_array."""
        sizes = dict(zip(array.dims, array.shape, strict=True))
        chunks = dict(zip(array.dims, array.chunks, strict=True))
        return cls(sizes, chunks, task_sizes, column)

    def __len__(self):
        return math.prod(self.shape)

    @property
    def columns(self):
        """The number of task columns, which is the most shards with a task each."""
        return self.shape[self._axis]

    def task(self, index):
        index = tuple(index)
        if len(index) != len(self.dims) or not all(
            0 <= i < n for i, n in zip(index, self.shape, strict=True)
        ):
            raise IndexError(f"task {index} is outside the grid {self.shape}")
        region = {}
        for dim, i in zip(self.dims, index, strict=True):
            starts = self._starts[dim]
            region[dim] = slice(starts[i], starts[i + 1])
        return Task(index, MappingProxyType(region))

    def tasks(self):
        return [self.task(index) for index in product(*(range(n) for n in self.shape))]

    def owner(self, task, n):
        """The shard of n that runs a task."""
        if n < 1:
            raise ValueError(f"{n} shards")
        return task.index[self._axis] % n

    def shard(self, k, n, tasks=None):
        """The tasks shard k of n runs, in order: all of them, or those of a given list."""
        if not 0 <= k < n:
            raise ValueError(f"shard {k} of {n}: k must be in 0..{n - 1}")
        tasks = self.tasks() if tasks is None else tasks
        return [t for t in tasks if self.owner(t, n) == k]

    def chunks_of(self, task):
        """The chunk indices a task writes, along the task dimensions."""
        ranges = []
        for dim in self.dims:
            r, chunk = task.region[dim], self.chunks[dim]
            ranges.append(range(r.start // chunk, -(-r.stop // chunk)))
        return list(product(*ranges))

    def unfinished(self, *probes):
        """The tasks with a missing chunk in any of the probes, in grid order."""
        hit = set()
        for p in probes:
            axes = []
            for dim in self.dims:
                if dim not in p.array.dims:
                    raise ValueError(f"{p.array.path.name} has no dimension {dim}")
                axis = p.array.dims.index(dim)
                # a store records a chunk no longer than its dimension
                if (
                    p.array.chunks[axis] != min(self.chunks[dim], self.sizes[dim])
                    or p.array.shape[axis] != self.sizes[dim]
                ):
                    raise ValueError(f"{p.array.path.name}: {dim} is laid out unlike the grid")
                axes.append(axis)
            for chunk in p.missing:
                hit.add(
                    tuple(
                        bisect.bisect_right(self._starts[dim], chunk[axis] * self.chunks[dim]) - 1
                        for dim, axis in zip(self.dims, axes, strict=True)
                    )
                )
        return [self.task(index) for index in sorted(hit)]
