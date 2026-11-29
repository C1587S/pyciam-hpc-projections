"""The steps of a run.

A store step writes a whole store at once. A task step fills template stores in tasks of
whole chunks, so a chunk that exists is a finished one and the unfinished tasks can be
read from the chunk files.
"""

import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import pandas as pd
import xarray as xr

from pyciam_hpc import probe, zarrio
from pyciam_hpc.config import ConfigError


class StepError(RuntimeError):
    pass


@dataclass(frozen=True)
class Target:
    """An array a task step fills: each task writes the chunks of its region within select."""

    store: Path
    name: str
    select: MappingProxyType = MappingProxyType({})


class StoreStep:
    """A step that writes one store, which exists only when it is whole."""

    def __init__(self, config, paths, step):
        self.config, self.paths, self.step = config, paths, step
        (self.store,) = step.writes.values()

    def dataset(self):
        raise NotImplementedError

    def done(self):
        return self.store.exists()

    def run(self, overwrite=False):
        zarrio.write_store(self.dataset(), self.store, overwrite)


class TaskStep:
    """A step that fills stores task by task.

    Subclasses give templates(), the stores to create as {path: dataset}; grid(), the
    tasks; targets(), the arrays a task writes; and run(task).
    """

    def __init__(self, config, paths, step):
        self.config, self.paths, self.step = config, paths, step

    def templates(self):
        return {}

    def prepare(self, overwrite=False):
        """Write the template stores that do not exist yet."""
        for path, ds in self.templates().items():
            if overwrite or not Path(path).exists():
                zarrio.write_template(ds, path, overwrite)

    def unfinished(self, tasks=None):
        """The tasks with a chunk missing: of all tasks from a listing of the stores, or
        of the given ones by asking for each of their chunk files."""
        grid, targets = self.grid(), self.targets()
        if tasks is None:
            return grid.unfinished(*(probe.probe(t.store, t.name, t.select) for t in targets))
        arrays = [(probe.read_array(t.store, t.name), t.select) for t in targets]
        return [
            task
            for task in tasks
            if any(probe.absent(array, {**select, **task.region}) for array, select in arrays)
        ]

    def shard(self, k, n):
        """The unfinished tasks of shard k of n."""
        return self.unfinished(self.grid().shard(k, n))


def run_tasks(step, tasks, log=print):
    """Run tasks one after another, reporting each. A failed task does not stop the
    rest; the failures are raised together at the end."""
    failed = 0
    started = time.time()
    with zarrio.write_empty_chunks(), warnings.catch_warnings():
        # the pinned pyCIAM raises them on every task
        warnings.filterwarnings("ignore", category=FutureWarning, module="pyCIAM")
        for done, task in enumerate(tasks, 1):
            t0 = time.time()
            try:
                step.run(task)
                outcome = "done"
            except Exception as e:
                failed += 1
                outcome = f"failed: {type(e).__name__}: {str(e)[:300]}"
                if failed <= 2:
                    traceback.print_exc()
            elapsed = time.time() - started
            left = elapsed / done * (len(tasks) - done)
            log(
                f"{done}/{len(tasks)} task {task.index} {outcome} in {time.time() - t0:.0f} s"
                f" | {elapsed / 60:.1f} min, about {left / 60:.0f} min left"
            )
    if failed:
        raise StepError(f"{step.step.name}: {failed} of {len(tasks)} tasks failed")


def params(config):
    """pyCIAM's parameters as the series its functions take."""
    return pd.Series(dict(config.params))


def samples(config, slr):
    """The SLR samples of the run: the store's, or the subset's first ones."""
    values = xr.open_zarr(str(slr), chunks=None)[config.grid.mc_dim].values
    return values[: config.subset.samples] if config.subset.samples else values


def scenarios(config, slr):
    """The scenarios pyCIAM computes: no climate change, then the SLR store's."""
    store = xr.open_zarr(str(slr), chunks=None)
    return [f"ncc_{config.slr.name}", *zarrio.strings(store.scenario.values)]


def load(config, paths, step):
    """The runner of a step of the plan."""
    from pyciam_hpc.stages import aggregate, calc, inputs, optimize, refa

    kinds = {
        "sliiders": inputs.IRStore,
        "sliiders-seg": inputs.SegStore,
        "refa": refa.Refa,
        "calc": calc.Calc,
        "optimize": optimize.Optimize,
        "aggregate": aggregate.Aggregate,
    }
    if step.existing:
        raise ConfigError(f"{step.name} is an existing result and does not run")
    if step.kind not in kinds:
        raise ConfigError(f"{step.name}: the stages do not produce it; give it under [existing]")
    for name, path in step.reads.items():
        if not Path(path).exists():
            raise ConfigError(f"{step.name} reads {name}, which does not exist: {path}")
    return kinds[step.kind](config, paths, step)
